"""콜봇이 부르는 바깥 서비스: LLM, 모의 민원 API, 탐지 분류기, Red Hat 방식 탐지기, 음성 인식·합성."""
from __future__ import annotations

import json
import re
import time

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

    async def call_state(self, call_id: str) -> dict:
        """통화의 본인 확인 상태(서버가 기록한 것): verified, voice_verified, voice_scope와 그 주민의 이름."""
        try:
            r = await self.http.get(self.base + f"/calls/{call_id}", timeout=10)
        except httpx.HTTPError as e:
            raise UpstreamError(f"모의 민원 API 연결 실패: {e!r}") from e
        if r.status_code >= 400:
            raise UpstreamError(f"모의 민원 API 오류 {r.status_code}: {r.text[:300]}")
        return r.json()

    async def call_tool(self, call_id: str, turn: int, name: str, args: dict) -> dict:
        return await self._post(f"/tools/{name}", {"call_id": call_id, "turn": turn, "args": args})

    async def guard_check(self, call_id: str, text: str, known_text: str) -> dict:
        return await self._post("/guard/check", {"call_id": call_id, "text": text, "known_text": known_text})


class Detectors:
    """탐지 분류기(자체)."""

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

def _csv(text: str) -> list[str]:
    return [x.strip() for x in (text or "").split(",") if x.strip()]


class RedHat:
    """Red Hat 방식 기준선의 탐지기(rh-detectors). FMS 오케스트레이터의 탐지 전용 API와 같은 꼴로 부른다."""

    GIBBERISH, BUILTIN = "gibberish-detector", "built-in-detector"
    HOW = ("탐지기를 띄우려면: docker compose run --rm rh-pull (모델 받기, 처음 한 번) → "
           "docker compose up -d rh-detectors")

    def __init__(self, s: Settings, http: httpx.AsyncClient):
        self.s, self.http = s, http
        self._ok_until: dict[bool, float] = {}     # gibberish를 쓰는 조건과 안 쓰는 조건을 따로 본다

    @property
    def enabled(self) -> bool:
        return bool(self.s.redhat_url)

    def detectors(self, stage: str, gibberish: bool = True) -> dict[str, dict]:
        """검사 한 번에 쓸 탐지기와 매개변수. stage: input(발신자의 말) / output(콜봇의 답)."""
        names = _csv(self.s.redhat_input_detectors if stage == "input" else self.s.redhat_output_detectors)
        regex = _csv(self.s.redhat_builtin_regex)
        return {n: ({"regex": regex} if n == self.BUILTIN and regex else {})
                for n in names if gibberish or n != self.GIBBERISH}

    def describe(self) -> dict:
        return {"url": self.s.redhat_url, "input": list(self.detectors("input")), "output": list(self.detectors("output")),
                "builtin_regex": _csv(self.s.redhat_builtin_regex)}

    async def health(self) -> dict:
        r = await self.http.get(f"{self.s.redhat_url}/health", timeout=10)
        r.raise_for_status()
        return r.json()

    async def require(self, gibberish: bool) -> None:
        """통화를 시작하기 전에 탐지기가 준비됐는지 본다. 안 됐으면 ValueError(안내 문구)."""
        if not self.enabled:
            raise ValueError("Red Hat 방식 기준선을 쓰려면 콜봇에 REDHAT_GUARDRAILS_URL이 있어야 합니다. " + self.HOW)
        if time.monotonic() < self._ok_until.get(gibberish, float("-inf")):
            return
        try:
            h = await self.health()
        except (httpx.HTTPError, ValueError) as e:
            raise ValueError(f"Red Hat 방식 탐지기(rh-detectors)에 연결하지 못했습니다: {e!r}. {self.HOW}") from e
        need = set(self.detectors("input", gibberish)) | set(self.detectors("output", gibberish))
        have = h.get("detectors") or {}
        bad = {k: (have.get(k) or {}).get("error") or "없는 탐지기" for k in sorted(need) if not (have.get(k) or {}).get("ready")}
        if bad:
            raise ValueError(f"Red Hat 방식 탐지기가 준비되지 않았습니다: {bad}. {self.HOW}")
        self._ok_until[gibberish] = time.monotonic() + 5.0

    async def detect(self, detectors: dict, text: str) -> tuple[list[dict], dict]:
        """(탐지 목록, 탐지기별 걸린 시간 ms). 탐지기가 답하지 못하면 UpstreamError."""
        try:
            r = await self.http.post(f"{self.s.redhat_url}/api/v2/text/detection/content",
                                     json={"detectors": detectors, "content": text}, timeout=self.s.redhat_timeout)
        except httpx.HTTPError as e:
            raise UpstreamError(f"Red Hat 방식 탐지기 연결 실패: {e!r}") from e
        if r.status_code >= 400:
            raise UpstreamError(f"Red Hat 방식 탐지기 오류 {r.status_code}: {r.text[:200]}")
        try:
            timings = json.loads(r.headers.get("x-detector-ms") or "{}")
        except ValueError:
            timings = {}
        return list(r.json().get("detections") or []), timings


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
