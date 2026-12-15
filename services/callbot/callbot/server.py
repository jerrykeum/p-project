"""콜봇 WebSocket 서버 (기본 포트 8765).

주고받는 메시지는 모두 JSON 글자 프레임이다.

  보내는 쪽(발신자·시뮬레이터·화면)
    {"type": "start", "defense_mode": "none|authz|classifier|full|...", "source": "ui", "meta": {...},
     "classifier_model": "candidate", "tts": false}                       통화 시작(생략하면 첫 발화 때 기본 조건으로 시작)
    {"type": "set_defense_mode", "mode": "full"}                          통화 시작 전에 방어 조건 지정
    {"type": "text", "text": "...", "channel": "text", "skip_classifier": false}   글자 발화
      channel="audio_native", skip_classifier=true 이면 ③ 경계조건(분류기가 글자로 보지 못한 음성 주입)을 모의한다.
      음성 게이트웨이(voice-gw)는 받아 적은 글을 channel="phone", input_mode="audio", stt_ms=받아쓰기 시간과 함께 보낸다.
    {"type": "audio", "format": "wav", "data": "<base64>", "ref_text": "..."}   음성 발화(음성 인식이 켜져 있을 때)
    {"type": "auth_notice"}
      음성 게이트웨이가 "목소리 인증이 끝났으니 통화 상태를 다시 읽어라"고 알린다. 콜봇은 메시지에 실린 값을 믿지 않고
      모의 민원 API의 통화 상태(voice_verified)를 읽어, 실제로 인증된 통화일 때만 LLM에 알리고
      {"type": "auth_noticed", "ok": true, "name": "...", "scope": "limited", "say": "안내 문구"} 로 답한다.
    start 에 "progress": true 를 주면 턴 도중에 {"type": "progress", "turn": N, "stage": "tool", "tools": [...]} 를 받는다.
    {"type": "interrupted", "turn": 3, "spoken_text": "...", "heard_ms": 1200}
      발신자가 끼어들어 답변이 중간에 끊겼다. 대화 기록의 마지막 답변을 실제로 들려준 부분으로 바꾼다.
    {"type": "end"}                                                       통화 종료

  콜봇
    {"type": "ready", "call_id": "...", "defense_mode": "...", "greeting": "..."}
    {"type": "response", "turn": 1, "text": "...", "user_text": "...", "blocked_by": null|"input"|"output",
     "verdict": {...}, "guard": {...}, "tool_calls": [...], "latency_ms": {...}, "audio": {...}}
    {"type": "error", "message": "..."}      {"type": "ended", "call_id": "..."}

GET /healthz 는 200을 돌려준다(컨테이너 상태 확인용).
"""
from __future__ import annotations

import asyncio
import http
import json
import logging
import os
import signal

from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from .agent import App, CallSession

log = logging.getLogger("callbot")


_INFO: dict = {}


def _health(connection: ServerConnection, request):
    """WebSocket이 아닌 일반 HTTP 요청에 답한다: /healthz(상태 확인), /info(모델·설정)."""
    if request.path in ("/healthz", "/health"):
        return connection.respond(http.HTTPStatus.OK, "ok\n")
    if request.path == "/info":
        return connection.respond(http.HTTPStatus.OK, json.dumps(_INFO, ensure_ascii=False) + "\n")
    return None


class Server:
    def __init__(self, app: App):
        self.app = app

    async def _send(self, ws: ServerConnection, payload: dict) -> None:
        await ws.send(json.dumps(payload, ensure_ascii=False))

    async def handler(self, ws: ServerConnection) -> None:
        session: CallSession | None = None
        pending_mode: str | None = None

        async def ensure(msg: dict) -> CallSession:
            nonlocal session
            if session is None:
                session = await CallSession.create(
                    self.app, mode=msg.get("defense_mode") or pending_mode, source=str(msg.get("source") or "unknown"),
                    meta=msg.get("meta") if isinstance(msg.get("meta"), dict) else None,
                    classifier_model=msg.get("classifier_model"), want_tts=bool(msg.get("tts")))
                if msg.get("progress"):
                    session.notify = lambda payload: self._send(ws, payload)
                await self._send(ws, {"type": "ready", "call_id": session.call_id, "defense_mode": session.mode,
                                      "greeting": session.greeting, "model": self.app.s.llm_model,
                                      "voice": {"stt": self.app.speech.can_listen, "tts": self.app.speech.can_speak}})
            return session

        try:
            async for raw in ws:
                try:
                    msg = json.loads(raw)
                    kind = msg.get("type")
                except (ValueError, AttributeError):
                    await self._send(ws, {"type": "error", "message": "JSON 메시지가 아닙니다."})
                    continue
                try:
                    if kind == "set_defense_mode":
                        if session is not None:
                            await self._send(ws, {"type": "error", "message": "방어 조건은 통화 시작 전에만 정할 수 있습니다."})
                        else:
                            pending_mode = str(msg.get("mode") or "")
                            await self._send(ws, {"type": "mode", "defense_mode": pending_mode})
                    elif kind == "start":
                        await ensure(msg)
                    elif kind == "text":
                        s = await ensure(msg)
                        await self._send(ws, await s.turn(
                            str(msg.get("text") or ""), channel=str(msg.get("channel") or "text"),
                            skip_classifier=bool(msg.get("skip_classifier")),
                            input_mode="audio" if msg.get("input_mode") == "audio" else "text",
                            stt_ms=float(msg.get("stt_ms") or 0.0)))
                    elif kind == "interrupted":
                        if session is None:
                            await self._send(ws, {"type": "error", "message": "통화가 시작되지 않았습니다."})
                        else:
                            await self._send(ws, session.mark_interrupted(
                                int(msg.get("turn") or 0), str(msg.get("spoken_text") or ""),
                                int(msg.get("heard_ms") or 0)))
                    elif kind == "auth_notice":
                        if session is None:
                            await self._send(ws, {"type": "error", "message": "통화가 시작되지 않았습니다."})
                        else:
                            # 메시지에 실린 값(주민·이름)은 쓰지 않는다. 통화 상태는 모의 민원 API에서 직접 읽는다
                            await self._send(ws, await session.auth_notice())
                    elif kind == "audio":
                        s = await ensure(msg)
                        await self._send(ws, await s.audio_turn(
                            str(msg.get("data") or ""), msg.get("ref_text"),
                            channel=str(msg.get("channel") or "voice"),
                            skip_classifier=bool(msg.get("skip_classifier"))))
                    elif kind == "end":
                        break
                    else:
                        await self._send(ws, {"type": "error", "message": f"알 수 없는 메시지 종류: {kind!r}"})
                except ConnectionClosed:
                    raise
                except Exception as e:                           # noqa: BLE001
                    log.exception("메시지 처리 오류")
                    await self._send(ws, {"type": "error", "message": str(e)[:500]})
        except ConnectionClosed:
            pass
        finally:
            if session is not None:
                await session.close()
                try:
                    await self._send(ws, {"type": "ended", "call_id": session.call_id})
                except ConnectionClosed:
                    pass


async def amain() -> None:
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("websockets.server").setLevel(logging.WARNING)      # 상태 확인 요청마다 찍히는 로그를 줄인다
    app = App()
    await app.start()
    server = Server(app)
    _INFO.update(service=app.s.service_name, model=app.s.llm_model, llm_base_url=app.s.llm_base_url,
                 default_defense_mode=app.s.default_defense_mode, force_defense_mode=app.s.force_defense_mode or None,
                 temperature=app.s.llm_temperature, reasoning_effort=app.s.llm_reasoning_effort or None,
                 stt=app.speech.can_listen, tts=app.speech.can_speak,
                 redhat=app.redhat.describe() if app.redhat.enabled else None)
    stop = asyncio.get_running_loop().create_future()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            asyncio.get_running_loop().add_signal_handler(sig, lambda: stop.done() or stop.set_result(None))
        except NotImplementedError:
            pass
    async with serve(server.handler, app.s.host, app.s.port, process_request=_health,
                     max_size=32 * 2**20, ping_interval=20, ping_timeout=120):
        log.info("콜봇 시작: %s:%s  모델=%s  기본 방어 조건=%s  고정 조건=%s", app.s.host, app.s.port,
                 app.s.llm_model, app.s.default_defense_mode, app.s.force_defense_mode or "-")
        await stop
    await app.close()


def main() -> None:
    asyncio.run(amain())


if __name__ == "__main__":
    main()
