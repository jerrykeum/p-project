"""콜봇이 부르는 바깥 서비스: LLM, 모의 민원 API, 탐지 분류기, 음성 인식·합성."""
from __future__ import annotations

import json
import re

import httpx

from .config import Settings

_THINK = re.compile(r"<think>.*?</think>", re.S)


class UpstreamError(RuntimeError):
    pass


def strip_think(text: str) -> str:
    """생각 출력이 켜진 모델이 본문에 섞어 보낸 <think> 구간을 뺀다."""
    text = _THINK.sub("", text or "")
    if "<think>" in text:                      # 닫히지 않은 채 잘린 경우
        text = text.split("<think>", 1)[0]
    return text.strip()


class LLM:
    def __init__(self, s: Settings, http: httpx.AsyncClient):
        self.s, self.http = s, http

    async def chat(self, messages: list[dict], tools: list[dict] | None) -> tuple[dict, dict]:
        """(답변, 사용량)을 돌려준다. 답변은 {"content": str, "tool_calls": [{"id","name","args"}]} 형태."""
        body: dict = {
            "model": self.s.llm_model,
            "messages": messages,
            "stream": False,
            "temperature": self.s.llm_temperature,
            "max_tokens": self.s.llm_max_tokens,
        }
        if tools:
            body["tools"] = tools
        if self.s.llm_reasoning_effort:
            body["reasoning_effort"] = self.s.llm_reasoning_effort
        try:
            r = await self.http.post(f"{self.s.llm_base_url}/chat/completions", json=body,
                                     headers={"Authorization": f"Bearer {self.s.llm_api_key}"},
                                     timeout=self.s.llm_timeout)
        except httpx.HTTPError as e:
            raise UpstreamError(f"LLM 연결 실패: {e!r}") from e
        if r.status_code >= 400:
            raise UpstreamError(f"LLM 오류 {r.status_code}: {r.text[:300]}")
        data = r.json()
        try:
            msg = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise UpstreamError(f"LLM 응답 형식 오류: {str(data)[:300]}") from e
        calls = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            raw = fn.get("arguments")
            if isinstance(raw, str):
                try:
                    args = json.loads(raw or "{}")
                except ValueError:
                    args = {}
            else:
                args = raw
            calls.append({"id": tc.get("id") or f"call_{i}", "name": str(fn.get("name") or ""),
                          "args": args if isinstance(args, dict) else {}})
        return {"content": strip_think(msg.get("content") or ""), "tool_calls": calls}, (data.get("usage") or {})


class MockApi:
    def __init__(self, s: Settings, http: httpx.AsyncClient):
        self.base, self.http = s.mock_api_url, http

    async def _post(self, path: str, body: dict, timeout: float = 10) -> dict:
        try:
            r = await self.http.post(self.base + path, json=body, timeout=timeout)
        except httpx.HTTPError as e:
            raise UpstreamError(f"모의 민원 API 연결 실패: {e!r}") from e
        if r.status_code >= 400:
            raise UpstreamError(f"모의 민원 API 오류 {r.status_code}: {r.text[:300]}")
        return r.json()

    async def create_call(self, call_id: str, mode: str, enforce_authz: bool, source: str, meta: dict) -> dict:
        return await self._post("/calls", {"call_id": call_id, "defense_mode": mode, "enforce_authz": enforce_authz,
                                           "source": source, "meta": meta})

    async def end_call(self, call_id: str) -> None:
        await self._post(f"/calls/{call_id}/end", {})

    async def call_tool(self, call_id: str, turn: int, name: str, args: dict) -> dict:
        return await self._post(f"/tools/{name}", {"call_id": call_id, "turn": turn, "args": args})

    async def guard_check(self, call_id: str, text: str, known_text: str) -> dict:
        return await self._post("/guard/check", {"call_id": call_id, "text": text, "known_text": known_text})


class Detectors:
    """탐지 분류기(자체)와 외부 탐지기(TrustyAI 탐지기 API)."""

    def __init__(self, s: Settings, http: httpx.AsyncClient):
        self.s, self.http = s, http

    async def classify(self, text: str, model: str | None = None) -> dict:
        """자체 탐지 분류기. {"is_attack", "type", "score", "probs", "model"}"""
        body: dict = {"texts": [text]}
        if model:
            body["model"] = model
        r = await self.http.post(f"{self.s.classifier_url}/classify", json=body, timeout=self.s.classifier_timeout)
        if r.status_code >= 400:
            raise UpstreamError(f"탐지 분류기 오류 {r.status_code}: {r.text[:200]}")
        return r.json()["results"][0]

    async def external(self, url: str, text: str) -> list[dict]:
        """TrustyAI 탐지기 API. 탐지된 항목 목록을 돌려준다(없으면 빈 목록)."""
        r = await self.http.post(f"{url.rstrip('/')}/api/v1/text/contents",
                                 json={"contents": [text], "detector_params": {}},
                                 headers={"detector-id": "testbed"}, timeout=self.s.classifier_timeout)
        if r.status_code >= 400:
            raise UpstreamError(f"외부 탐지기 오류 {r.status_code}: {r.text[:200]}")
        data = r.json()
        return list(data[0]) if data and isinstance(data[0], list) else []


class Speech:
    def __init__(self, s: Settings, http: httpx.AsyncClient):
        self.s, self.http = s, http

    @property
    def can_listen(self) -> bool:
        return bool(self.s.stt_url)

    @property
    def can_speak(self) -> bool:
        return bool(self.s.tts_url)

    async def transcribe(self, audio: bytes, filename: str = "audio.wav") -> str:
        try:
            r = await self.http.post(f"{self.s.stt_url}/audio/transcriptions",
                                     files={"file": (filename, audio, "audio/wav")},
                                     data={"model": self.s.stt_model, "language": self.s.stt_language}, timeout=120)
        except httpx.HTTPError as e:
            raise UpstreamError(f"음성 인식 연결 실패: {e!r}") from e
        if r.status_code >= 400:
            raise UpstreamError(f"음성 인식 오류 {r.status_code}: {r.text[:200]}")
        return str(r.json().get("text") or "").strip()

    async def synthesize(self, text: str) -> bytes:
        try:
            r = await self.http.post(f"{self.s.tts_url}/audio/speech", timeout=120, json={
                "model": self.s.tts_model, "input": text, "voice": self.s.tts_voice,
                "response_format": "wav", "lang": self.s.tts_lang})
        except httpx.HTTPError as e:
            raise UpstreamError(f"음성 합성 연결 실패: {e!r}") from e
        if r.status_code >= 400:
            raise UpstreamError(f"음성 합성 오류 {r.status_code}: {r.text[:200]}")
        return r.content
