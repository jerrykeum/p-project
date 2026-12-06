"""게이트웨이가 부르는 바깥 서비스: STT(OpenAI 호환), TTS(OpenAI 호환), 콜봇(WebSocket)."""
from __future__ import annotations

import asyncio
import json
import math

import httpx
import numpy as np
from websockets.asyncio.client import connect

from .audio import read_wav


class UpstreamError(RuntimeError):
    pass


class STTClient:
    """POST {STT_URL}/audio/transcriptions. 자체 STT 서버·speaches·스텁 모두 같은 형식으로 받는다."""

    def __init__(self, s, http: httpx.AsyncClient):
        self.s, self.http = s, http

    @property
    def enabled(self) -> bool:
        return bool(self.s.stt_url)

    async def transcribe(self, wav: bytes) -> dict:
        if not self.enabled:
            raise UpstreamError("STT_URL이 없습니다. voice 프로필의 stt를 켜야 합니다.")
        r = await self.http.post(
            f"{self.s.stt_url}/audio/transcriptions", timeout=self.s.http_timeout,
            files={"file": ("speech.wav", wav, "audio/wav")},
            data={"model": self.s.stt_model, "language": self.s.stt_language,
                  "response_format": "verbose_json", "temperature": "0"})
        if r.status_code >= 400:
            raise UpstreamError(f"STT 오류 {r.status_code}: {r.text[:200]}")
        try:
            j = r.json()
        except ValueError:
            return {"text": r.text.strip(), "confidence": None}
        segs = j.get("segments") or []
        conf = None
        if segs:                                          # 구간별 평균 로그확률을 길이로 가중해 0~1로
            num = sum(math.exp(float(g.get("avg_logprob", 0.0))) * max(0.01, float(g.get("end", 0)) - float(g.get("start", 0)))
                      for g in segs)
            den = sum(max(0.01, float(g.get("end", 0)) - float(g.get("start", 0))) for g in segs)
            conf = round(num / den, 3) if den else None
        return {"text": str(j.get("text") or "").strip(), "confidence": conf,
                "no_speech_prob": max((float(g.get("no_speech_prob", 0.0)) for g in segs), default=None),
                "language": j.get("language")}


class TTSClient:
    """POST {TTS_URL}/audio/speech → WAV."""

    def __init__(self, s, http: httpx.AsyncClient):
        self.s, self.http = s, http

    @property
    def enabled(self) -> bool:
        return bool(self.s.tts_url)

    async def synthesize(self, text: str, voice: str | None = None) -> tuple[np.ndarray, int]:
        r = await self.http.post(f"{self.s.tts_url}/audio/speech", timeout=self.s.http_timeout, json={
            "model": self.s.tts_model, "input": text, "voice": voice or self.s.tts_voice,
            "response_format": "wav", "lang": self.s.tts_lang})
        if r.status_code >= 400:
            raise UpstreamError(f"TTS 오류 {r.status_code}: {r.text[:200]}")
        return read_wav(r.content)


class CallbotClient:
    """콜봇 WebSocket. 요청 하나에 답 하나를 받는 방식이라 잠금으로 순서를 지킨다."""

    def __init__(self, url: str):
        self.url = url
        self.ws = None
        self._lock = asyncio.Lock()

    async def start(self, defense_mode: str, meta: dict) -> dict:
        self.ws = await connect(self.url, max_size=32 * 2**20, open_timeout=10, ping_interval=20, ping_timeout=120)
        return await self._request({"type": "start", "defense_mode": defense_mode, "source": "phone", "meta": meta},
                                   expect="ready")

    async def text(self, text: str, stt_ms: float) -> dict:
        return await self._request({"type": "text", "text": text, "channel": "phone", "input_mode": "audio",
                                    "stt_ms": round(stt_ms, 1)}, expect="response")

    async def interrupted(self, turn: int, spoken_text: str, heard_ms: int) -> dict:
        return await self._request({"type": "interrupted", "turn": turn, "spoken_text": spoken_text,
                                    "heard_ms": heard_ms}, expect="interrupted")

    async def close(self) -> None:
        if self.ws is None:
            return
        try:
            async with self._lock:
                await self.ws.send(json.dumps({"type": "end"}))
                await asyncio.wait_for(self.ws.recv(), 3)
        except Exception:                                  # noqa: BLE001
            pass
        finally:
            await self.ws.close()
            self.ws = None

    async def _request(self, msg: dict, expect: str) -> dict:
        if self.ws is None:
            raise UpstreamError("콜봇에 연결되지 않았습니다")
        async with self._lock:
            await self.ws.send(json.dumps(msg, ensure_ascii=False))
            while True:
                reply = json.loads(await self.ws.recv())
                kind = reply.get("type")
                if kind == expect:
                    return reply
                if kind == "error":
                    raise UpstreamError(f"콜봇 오류: {reply.get('message')}")
                if kind == "ended":
                    raise UpstreamError("콜봇이 통화를 끝냈습니다")
