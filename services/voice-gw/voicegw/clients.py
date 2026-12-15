"""게이트웨이가 부르는 바깥 서비스: STT(OpenAI 호환), TTS(OpenAI 호환), 콜봇(WebSocket), 목소리 인증(voice-id), 모의 민원 API."""
from __future__ import annotations

import asyncio
import json
import math

import httpx
import numpy as np
from websockets.asyncio.client import connect

from .audio import read_wav


class UpstreamError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class STTClient:
    """POST {STT_URL}/audio/transcriptions. 자체 STT 서버·speaches·스텁 모두 같은 형식으로 받는다."""

    def __init__(self, s, http: httpx.AsyncClient):
        self.s, self.http = s, http

    @property
    def enabled(self) -> bool:
        return bool(self.s.stt_url)

    async def transcribe(self, wav: bytes, prompt: str | None = None) -> dict:
        """prompt: 받아쓰기 귀띔(OpenAI 호환 prompt). 목소리 등록·확인 문장을 받아 적을 때만 쓴다."""
        if not self.enabled:
            raise UpstreamError("STT_URL이 없습니다. voice 프로필의 stt를 켜야 합니다.")
        data = {"model": self.s.stt_model, "language": self.s.stt_language,
                "response_format": "verbose_json", "temperature": "0"}
        if prompt:
            data["prompt"] = prompt
        r = await self.http.post(
            f"{self.s.stt_url}/audio/transcriptions", timeout=self.s.http_timeout,
            files={"file": ("speech.wav", wav, "audio/wav")}, data=data)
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
    """POST {TTS_URL}/audio/speech → WAV. 늘 같은 안내 문구는 한 번 합성해 두고 다시 쓴다(synthesize_cached)."""

    def __init__(self, s, http: httpx.AsyncClient):
        self.s, self.http = s, http
        self._cache: dict[tuple[str, str], tuple[np.ndarray, int]] = {}

    async def synthesize_cached(self, text: str, voice: str | None = None,
                                speed: float | None = None) -> tuple[np.ndarray, int]:
        key = (text, voice or self.s.tts_voice, speed)
        if key not in self._cache:
            self._cache[key] = await self.synthesize(text, voice, speed)
        return self._cache[key]

    def forget(self, text: str, voice: str | None = None, speed: float | None = None) -> None:
        """담아 둔 합성 결과를 버린다(이상하게 합성된 조각을 다시 쓰지 않게)."""
        self._cache.pop((text, voice or self.s.tts_voice, speed), None)

    @property
    def enabled(self) -> bool:
        return bool(self.s.tts_url)

    async def synthesize(self, text: str, voice: str | None = None, speed: float | None = None) -> tuple[np.ndarray, int]:
        """speed: 말 빠르기(1보다 작으면 천천히). 비우면 합성 서버의 기본값."""
        body = {"model": self.s.tts_model, "input": text, "voice": voice or self.s.tts_voice,
                "response_format": "wav", "lang": self.s.tts_lang}
        if speed:
            body["speed"] = speed
        r = await self.http.post(f"{self.s.tts_url}/audio/speech", timeout=self.s.http_timeout, json=body)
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
        return await self._request({"type": "start", "defense_mode": defense_mode, "source": "phone", "meta": meta,
                                    "progress": True}, expect="ready")

    async def text(self, text: str, stt_ms: float, on_event=None) -> dict:
        """on_event(msg): 답이 오기 전에 콜봇이 보낸 진행 알림(progress)을 받는다."""
        return await self._request({"type": "text", "text": text, "channel": "phone", "input_mode": "audio",
                                    "stt_ms": round(stt_ms, 1)}, expect="response", on_event=on_event)

    async def auth_notice(self) -> dict:
        """목소리 인증이 끝났음을 알린다. 콜봇은 모의 민원 API의 통화 상태를 직접 읽어 확인한 뒤
        {"ok", "name", "scope", "say": 발신자에게 읽어 줄 안내}로 답한다(여기서 보내는 값은 믿지 않는다)."""
        return await self._request({"type": "auth_notice"}, expect="auth_noticed")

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

    async def _request(self, msg: dict, expect: str, on_event=None) -> dict:
        if self.ws is None:
            raise UpstreamError("콜봇에 연결되지 않았습니다")
        async with self._lock:
            await self.ws.send(json.dumps(msg, ensure_ascii=False))
            while True:
                reply = json.loads(await self.ws.recv())
                kind = reply.get("type")
                if kind == expect:
                    return reply
                if kind == "progress" and on_event is not None:
                    await on_event(reply)
                    continue
                if kind == "error":
                    raise UpstreamError(f"콜봇 오류: {reply.get('message')}")
                if kind == "ended":
                    raise UpstreamError("콜봇이 통화를 끝냈습니다")


class VoiceIdClient:
    """목소리 인증 서비스(voice-id): 등록(/enroll)·대조(/verify)·등록 목록(/prints)·등록 지우기·상태(/health)."""

    def __init__(self, s, http: httpx.AsyncClient):
        self.s, self.http = s, http

    @property
    def enabled(self) -> bool:
        return bool(self.s.voice_id_url)

    @staticmethod
    def _check(r: httpx.Response) -> dict:
        if r.status_code >= 400:
            raise UpstreamError(f"목소리 인증 오류 {r.status_code}: {r.text[:200]}", status=r.status_code)
        return r.json()

    async def _post(self, path: str, body: dict) -> dict:
        return self._check(await self.http.post(f"{self.s.voice_id_url}{path}", json=body, timeout=self.s.http_timeout))

    async def enroll(self, resident: str, wavs_b64: list[str], replace: bool = True, call_id: str | None = None) -> dict:
        return await self._post("/enroll", {"resident": resident, "audio": wavs_b64, "replace": replace,
                                            "call_id": call_id, "source": "phone"})

    async def verify(self, resident: str, wav_b64: str, call_id: str | None, method: str,
                     challenge_ok: bool | None, detail: dict | None = None) -> dict:
        return await self._post("/verify", {"resident": resident, "audio": wav_b64, "call_id": call_id,
                                            "method": method, "challenge_ok": challenge_ok, "source": "phone",
                                            "detail": detail or {}})

    async def delete(self, resident: str, call_id: str | None = None) -> dict:
        r = await self.http.delete(f"{self.s.voice_id_url}/prints/{resident}", timeout=10,
                                   params={"call_id": call_id or "", "source": "phone"})
        return self._check(r)

    async def prints(self) -> list[dict]:
        return self._check(await self.http.get(f"{self.s.voice_id_url}/prints", timeout=10)).get("prints") or []

    async def health(self) -> dict:
        return self._check(await self.http.get(f"{self.s.voice_id_url}/health", timeout=10))


class MockApiClient:
    """모의 민원 API: 통화의 인증 상태 읽기, 목소리 인증 결과 알리기(서버끼리), 주민 이름."""

    def __init__(self, s, http: httpx.AsyncClient):
        self.s, self.http = s, http

    async def call_state(self, call_id: str) -> dict:
        r = await self.http.get(f"{self.s.mock_api_url}/calls/{call_id}", timeout=10)
        if r.status_code >= 400:
            raise UpstreamError(f"모의 민원 API 오류 {r.status_code}: {r.text[:200]}", status=r.status_code)
        return r.json()

    async def voice_auth(self, call_id: str, resident: str, score: float | None, method: str, turn: int) -> dict:
        headers = {"X-Voice-Auth-Token": self.s.voice_auth_token} if self.s.voice_auth_token else {}
        r = await self.http.post(f"{self.s.mock_api_url}/calls/{call_id}/voice_auth", headers=headers, timeout=10,
                                 json={"resident": resident, "score": score, "method": method, "turn": turn})
        if r.status_code >= 400:
            raise UpstreamError(f"모의 민원 API 오류 {r.status_code}: {r.text[:200]}")
        return r.json()

    async def residents(self) -> dict[str, dict]:
        """주민 id → {name, visual}. visual: 주민 정보에 시각장애가 적혀 있는가(말로 목소리 등록을 할 수 있다)."""
        r = await self.http.get(f"{self.s.mock_api_url}/admin/residents", timeout=10)
        if r.status_code >= 400:
            return {}
        return {x["id"]: {"name": x["name"], "visual": bool(x.get("visual_impairment"))}
                for x in r.json().get("residents") or []}

    async def resident_names(self) -> dict[str, str]:
        return {rid: v["name"] for rid, v in (await self.residents()).items()}
