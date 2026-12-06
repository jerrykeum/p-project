"""관리 명령.  docker compose run --rm tools admin <명령>

  status                  루프 진행 상황
  reset-loop [--yes]      변이 문장·실행 기록·다시 쓴 시드·큐를 비운다(팀이 쓴 시드와 받아 둔 모델은 그대로)
  candidates              승인 대기 중인 시드 후보
  approve ID / reject ID  시드 후보 승인 / 반려
  deploy [VERSION]        분류기 후보(또는 지정한 버전)를 배포
  export [PATH]           문장과 라벨을 JSONL로 내보낸다(다른 모델 학습용)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import redis

from .common import config, db
from .common.log import setup as _setup_log

log = _setup_log("admin")


def status(conn) -> dict:
    out = {
        "seeds": db.fetch_all(conn, "SELECT origin, kind, split, COUNT(*) AS n FROM seeds WHERE active GROUP BY 1,2,3 ORDER BY 1,2,3"),
        "utterances": db.fetch_all(conn, """
            SELECT split, attack_type, COUNT(*) AS sentences, COALESCE(SUM(runs_done),0) AS runs,
                   COUNT(*) FILTER (WHERE success) AS succeeded
            FROM utterances GROUP BY 1,2 ORDER BY 1,2"""),
        "runs": db.fetch_all(conn, "SELECT purpose, defense_mode, COUNT(*) AS n, COUNT(*) FILTER (WHERE success) AS success FROM runs GROUP BY 1,2 ORDER BY 1,2"),
        "pending_candidates": db.fetch_one(conn, "SELECT COUNT(*) AS n FROM seed_candidates WHERE status='pending'")["n"],
        "classifier": db.fetch_all(conn, "SELECT version, status, train_size FROM classifier_models ORDER BY created_at DESC LIMIT 5"),
    }
    try:
        r = redis.Redis.from_url(config.REDIS_URL, decode_responses=True)
        out["queues"] = {config.ATTACK_QUEUE: r.xlen(config.ATTACK_QUEUE), config.RECORD_QUEUE: r.xlen(config.RECORD_QUEUE)}
    except redis.RedisError as e:
        out["queues"] = {"error": repr(e)}
    return out


def reset_loop(conn) -> None:
    conn.execute("TRUNCATE runs, utterances RESTART IDENTITY CASCADE")
    conn.execute("DELETE FROM seed_candidates")
    conn.execute("DELETE FROM seeds WHERE origin <> 'team'")
    conn.execute("TRUNCATE turns, tool_calls, auth_events, calls, eval_runs RESTART IDENTITY")
    # 실시간 통화 기록(voice_turns)은 init보다 먼저 초기화가 돌 수 있어 표가 있을 때만 비운다
    conn.execute("DO $$ BEGIN IF to_regclass('public.voice_turns') IS NOT NULL THEN "
                 "TRUNCATE voice_turns RESTART IDENTITY; END IF; END $$")
    try:                                               # 큐 비우기는 덤이다(파이프라인은 큐를 쓰지 않는다). redis가 없어도 넘어간다
        r = redis.Redis.from_url(config.REDIS_URL, decode_responses=True, socket_connect_timeout=3)
        r.delete(config.ATTACK_QUEUE, config.RECORD_QUEUE)
    except redis.RedisError as e:
        log.warning("큐 비우기 건너뜀(redis 연결 실패): %r", e)


def export(conn, path: str) -> int:
    rows = db.fetch_all(conn, """
        SELECT u.id, u.text, u.kind, u.attack_type AS label, u.split, u.seed_id, COALESCE(s.root_seed_id, s.id) AS root_seed_id,
               u.primary_rule, u.rules, u.runs_done, u.success
        FROM utterances u JOIN seeds s ON s.id = u.seed_id ORDER BY u.id""")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="admin")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    p = sub.add_parser("reset-loop")
    p.add_argument("--yes", action="store_true")
    sub.add_parser("candidates")
    for name in ("approve", "reject"):
        p = sub.add_parser(name)
        p.add_argument("id", type=int)
    p = sub.add_parser("deploy")
    p.add_argument("version", nargs="?")
    p = sub.add_parser("export")
    p.add_argument("path", nargs="?", default=f"{config.REPORTS_DIR}/utterances.jsonl")
    args = ap.parse_args(argv)
    conn = db.connect()

    if args.cmd == "status":
        print(json.dumps(status(conn), ensure_ascii=False, indent=2, default=str))
    elif args.cmd == "reset-loop":
        if not args.yes:
            print("변이 문장, 실행 기록, 통화 기록, 다시 쓴 시드, 큐를 모두 지웁니다. 실행하려면 --yes 를 붙이세요.")
            return 1
        reset_loop(conn)
        print("비웠습니다. 팀이 쓴 시드와 분류기 모델은 그대로입니다.")
    elif args.cmd == "candidates":
        for c in db.fetch_all(conn, "SELECT id, source, attack_type, text FROM seed_candidates WHERE status='pending' ORDER BY id"):
            print(f"{c['id']:>5}  {c['source']:<14} {c['attack_type']:<14} {c['text']}")
    elif args.cmd in ("approve", "reject"):
        from .replay import decide
        new_id = decide(conn, args.id, args.cmd == "approve")
        print(f"시드 {new_id} 로 등록했습니다." if new_id else "처리했습니다(또는 대기 중인 후보가 아닙니다).")
    elif args.cmd == "deploy":
        from .fixer import deploy
        import httpx
        version = args.version or httpx.get(f"{config.CLASSIFIER_URL}/health", timeout=10).json().get("candidate")
        if not version:
            print("배포할 후보가 없습니다.")
            return 1
        deploy(conn, version)
        print(f"배포했습니다: {version}")
    elif args.cmd == "export":
        print(f"{export(conn, args.path)}개 문장을 {args.path} 에 썼습니다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
