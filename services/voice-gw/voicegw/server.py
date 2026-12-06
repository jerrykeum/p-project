"""음성 게이트웨이 서버 (기본 포트 8766).

  GET  /            브라우저 전화기(실시간 통화 화면)
  GET  /static/...  전화기 스크립트·스타일
  GET  /health      상태(VAD·턴 모델·STT·TTS 연결 여부)
  WS   /ws          통화. 글자 프레임은 JSON, 바이트 프레임은 오디오.

WS 메시지
  브라우저 → 게이트웨이
    {"type": "start", "defense_mode": "full", "phone_line": true, "barge_in": true, "voice": "F1"}
    (바이트) 16kHz 모노 16비트 PCM(리틀 엔디언), 길이는 자유(보통 20ms)
    {"type": "playback_ended" | "playback_stopped", "resp": N, "played_ms": M}
    {"type": "hangup"}
  게이트웨이 → 브라우저
    ready / state(listening|thinking|speaking) / vad / caller_text / bot_text / metrics / audio_end /
    stop_playback / interrupted / error / ended
    (바이트) [resp uint32][문장 번호 uint32][표본화율 uint32] + 16비트 PCM — 콜봇의 목소리, 문장 하나
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .clients import STTClient, TTSClient
from .config import Settings
from .session import MODES, PhoneSession
from .smart_turn import load_turn_model
from .store import VoiceStore
from .vad import load_vad

log = logging.getLogger("voice-gw")
STATIC = Path(__file__).parent / "static"


class VoiceApp:
    """여러 통화가 함께 쓰는 것: HTTP 클라이언트, 턴 모델, 기록 저장소, 추론용 스레드."""

    def __init__(self, s: Settings | None = None, http: httpx.AsyncClient | None = None):
        self.s = s or Settings()
        self.http = http
        self.turn_model = load_turn_model(self.s.use_smart_turn, self.s.turn_model)
        self.store = VoiceStore(self.s.database_url)
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="turn")
        self.stt = self.tts = None
        self.calls = 0
        self.vad_name: str | None = None

    def new_vad(self):
        return load_vad(self.s.vad_engine, self.s.vad_model)

    async def start(self) -> None:
        if self.http is None:
            self.http = httpx.AsyncClient(timeout=self.s.http_timeout)
        self.stt, self.tts = STTClient(self.s, self.http), TTSClient(self.s, self.http)
        await self.store.open()
        probe = self.new_vad()
        self.vad_name = probe.name
        log.info("음성 게이트웨이 준비: VAD=%s 턴 모델=%s STT=%s TTS=%s 콜봇=%s", probe.name,
                 "smart-turn-v3" if self.turn_model else "없음(침묵 길이)", self.s.stt_url or "-",
                 self.s.tts_url or "-", self.s.callbot_url)

    async def close(self) -> None:
        await self.store.close()
        await self.http.aclose()
        self.executor.shutdown(wait=False, cancel_futures=True)


def origin_ok(origin: str | None, host: str | None, allowed: tuple = ()) -> bool:
    """브라우저의 Origin이 이 게이트웨이와 같은 호스트:포트이거나 허용 목록에 있어야 한다.
    Origin이 없으면(브라우저가 아닌 스크립트) 받는다."""
    if not origin:
        return True
    origin = origin.rstrip("/")
    if origin in allowed or "*" in allowed:
        return True
    return bool(host) and urlsplit(origin).netloc.lower() == host.lower()


def create_app(voice: VoiceApp | None = None) -> FastAPI:
    voice = voice or VoiceApp()

    @asynccontextmanager
    async def lifespan(_):
        logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                            format="%(asctime)s %(name)s %(levelname)s %(message)s")
        logging.getLogger("httpx").setLevel(logging.WARNING)
        await voice.start()
        yield
        await voice.close()

    app = FastAPI(title="voice-gw", lifespan=lifespan)
    app.state.voice = voice
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def phone() -> FileResponse:
        return FileResponse(STATIC / "phone.html", headers={"Cache-Control": "no-store"})

    @app.get("/health")
    def health() -> dict:
        s = voice.s
        if voice.vad_name is None:
            voice.vad_name = voice.new_vad().name
        return {"ok": True, "vad": voice.vad_name, "turn_model": bool(voice.turn_model),
                "stt": bool(s.stt_url), "tts": bool(s.tts_url), "callbot": s.callbot_url, "calls": voice.calls,
                "defaults": {"defense_mode": s.default_defense_mode, "phone_line": s.phone_line,
                             "barge_in": s.barge_in, "voice": s.tts_voice}, "modes": list(MODES)}

    @app.websocket("/ws")
    async def ws(websocket: WebSocket) -> None:
        origin, host = websocket.headers.get("origin"), websocket.headers.get("host")
        if not origin_ok(origin, host, voice.s.allowed_origins):
            # 다른 웹사이트가 사용자의 브라우저로 이 콜봇에 전화를 거는 것(교차 출처 WebSocket)을 막는다
            log.warning("다른 출처의 통화 요청을 막음: origin=%s host=%s", origin, host)
            await websocket.close(code=1008)
            return
        await websocket.accept()
        voice.calls += 1
        session = PhoneSession(voice, lambda p: websocket.send_text(json.dumps(p, ensure_ascii=False)),
                               websocket.send_bytes)
        try:
            while not session.closed:
                msg = await websocket.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    await session.on_audio(msg["bytes"])
                elif msg.get("text") is not None:
                    try:
                        data = json.loads(msg["text"])
                    except ValueError:
                        await session.send({"type": "error", "message": "JSON이 아닙니다"})
                        continue
                    await session.on_message(data)
        except (WebSocketDisconnect, RuntimeError, asyncio.CancelledError):
            pass
        finally:
            await session.close("disconnected")
            try:
                await websocket.close()
            except RuntimeError:
                pass

    return app


app = create_app()


def main() -> None:
    import uvicorn
    s = app.state.voice.s
    uvicorn.run(app, host=s.host, port=s.port, log_level=os.environ.get("LOG_LEVEL", "info").lower(),
                ws_max_size=4 * 2**20)


if __name__ == "__main__":
    main()
