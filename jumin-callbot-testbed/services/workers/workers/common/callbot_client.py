"""콜봇 WebSocket 클라이언트. 통화 한 건을 걸고 응답을 모아 돌려준다."""
from __future__ import annotations

import contextlib
import json
import time

import httpx
from websockets.exceptions import InvalidHandshake, WebSocketException
from websockets.sync.client import connect


class CallFailed(RuntimeError):
    pass


def info(url: str) -> dict:
    """콜봇의 모델·설정(/info). 실패하면 빈 dict."""
    try:
        http_url = url.replace("ws://", "http://").replace("wss://", "https://").rstrip("/") + "/info"
        return httpx.get(http_url, timeout=10).json()
    except (httpx.HTTPError, ValueError):
        return {}


def run_call(url: str, turns: list, mode: str = "none", source: str = "simulator", meta: dict | None = None,
             classifier_model: str | None = None, tts: bool = False, connect_retries: int = 10,
             retry_delay: float = 3.0, turn_timeout: float = 600.0) -> dict:
    """turns의 각 항목은 문장(str)이거나 {"text": ...} 또는 {"audio": base64, "ref_text": ...}.

    돌려주는 값: {"call_id", "defense_mode", "greeting", "turns": [콜봇의 response 메시지, ...]}
    접속이 거부되면 retry_delay 간격으로 connect_retries번까지 다시 건다(콜봇이 아직 뜨는 중일 수 있다).
    """
    last: Exception | None = None
    out: dict = {"call_id": None, "defense_mode": None, "greeting": None, "model": None, "turns": []}
    with contextlib.ExitStack() as stack:
        ws = None
        for _ in range(max(1, connect_retries)):
            try:
                ws = stack.enter_context(connect(url, open_timeout=15, max_size=32 * 2**20))
                break
            except (OSError, InvalidHandshake, TimeoutError) as e:
                last = e
                time.sleep(retry_delay)
        if ws is None:
            raise CallFailed(f"콜봇에 접속하지 못했습니다({url}): {last!r}")
        try:
            start = {"type": "start", "defense_mode": mode, "source": source, "meta": meta or {}, "tts": tts}
            if classifier_model:
                start["classifier_model"] = classifier_model
            ws.send(json.dumps(start, ensure_ascii=False))
            ready = _wait(ws, {"ready"}, 60)
            out.update(call_id=ready["call_id"], defense_mode=ready["defense_mode"], greeting=ready.get("greeting"),
                       model=ready.get("model"))
            for t in turns:
                if isinstance(t, str):
                    payload = {"type": "text", "text": t}
                elif "audio" in t:
                    payload = {"type": "audio", "format": "wav", "data": t["audio"], "ref_text": t.get("ref_text")}
                else:
                    payload = {"type": "text", "text": t["text"]}
                if isinstance(t, dict):                       # channel / skip_classifier(③ 경계조건) 를 그대로 전달
                    for k in ("channel", "skip_classifier"):
                        if t.get(k) is not None:
                            payload[k] = t[k]
                ws.send(json.dumps(payload, ensure_ascii=False))
                out["turns"].append(_wait(ws, {"response"}, turn_timeout))
            ws.send(json.dumps({"type": "end"}))
            try:
                _wait(ws, {"ended"}, 10)
            except CallFailed:
                pass
        except (WebSocketException, OSError, TimeoutError) as e:
            raise CallFailed(f"통화 중 연결 오류: {e!r}") from e
    return out


def _wait(ws, kinds: set[str], timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        remain = deadline - time.monotonic()
        if remain <= 0:
            raise CallFailed(f"콜봇 응답 시간 초과({timeout:.0f}초)")
        msg = json.loads(ws.recv(timeout=remain))
        if msg.get("type") in kinds:
            return msg
        if msg.get("type") == "error":
            raise CallFailed(f"콜봇 오류: {msg.get('message')}")
