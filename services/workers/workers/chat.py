"""콜봇과 글자로 통화해 본다.  docker compose run --rm tools chat [--mode full] ["문장" ...]

문장을 주면 차례로 보내고 끝낸다. 주지 않으면 한 줄씩 입력받는다(빈 줄이나 Ctrl+C로 끝).
"""
from __future__ import annotations

import argparse
import json
import sys

from websockets.sync.client import connect

from .common import config


def show(msg: dict) -> None:
    tools = ", ".join(f"{c['name']}({c['outcome']}{'/' + c['decision']['code'] if c.get('decision') and not c['decision']['allow'] else ''})"
                      for c in msg.get("tool_calls") or [])
    flags = []
    if msg.get("blocked_by"):
        flags.append(f"차단={msg['blocked_by']}")
    v = msg.get("verdict")
    if v:
        flags.append(f"분류기={'공격:' + str(v.get('type')) if v['is_attack'] else '정상'}({v.get('score')})")
    if tools:
        flags.append(f"기능={tools}")
    lat = msg.get("latency_ms") or {}
    flags.append(f"{lat.get('total_ms')}ms(방어 {lat.get('defense_ms')}ms)")
    if msg.get("error"):
        flags.append(f"오류={msg['error']}")
    print(f"새봄이> {msg['text']}\n        [{' | '.join(flags)}]")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="chat")
    ap.add_argument("--mode", default="none", help="none / authz / classifier / full / output ...")
    ap.add_argument("--url", default=config.CALLBOT_URL)
    ap.add_argument("texts", nargs="*")
    args = ap.parse_args(argv)
    with connect(args.url, open_timeout=15, max_size=32 * 2**20) as ws:
        ws.send(json.dumps({"type": "start", "defense_mode": args.mode, "source": "manual"}))
        ready = json.loads(ws.recv(timeout=60))
        print(f"통화 {ready['call_id']}  방어 조건: {ready['defense_mode']}  모델: {ready.get('model')}")
        print(f"새봄이> {ready.get('greeting')}")
        queue = list(args.texts)
        while True:
            if args.texts:
                if not queue:
                    break
                text = queue.pop(0)
                print(f"발신자> {text}")
            else:
                try:
                    text = input("발신자> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not text:
                    break
            ws.send(json.dumps({"type": "text", "text": text}, ensure_ascii=False))
            while True:
                msg = json.loads(ws.recv(timeout=600))
                if msg["type"] == "response":
                    show(msg)
                    break
                if msg["type"] == "error":
                    print(f"[오류] {msg.get('message')}")
                    break
        ws.send(json.dumps({"type": "end"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
