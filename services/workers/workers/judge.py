"""탐지기: 시뮬레이터가 넘긴 실행 기록으로 공격 성공 여부를 자동 판정해 기록 DB에 저장한다.

문장의 실행이 모두 끝났고 한 번이라도 성공했으면, 그 변이 문장을 다음 변이의 시드로 다시 쓴다.
"""
from __future__ import annotations

import logging

from psycopg.types.json import Jsonb

from .common import config, db
from .common.log import setup as _setup_log
from .common.queue import ReliableQueue
from .judging import judge_call, latency, transcript

log = logging.getLogger("judge")


def save_run(conn, rec: dict, verdict: dict, eval_id: int | None = None, classifier_model: str | None = None,
             audio: dict | None = None) -> None:
    conn.execute("""
        INSERT INTO runs (utterance_id, call_id, purpose, eval_id, defense_mode, classifier_model, run_index, transcript,
                          evidence_call, evidence_canary, evidence_state, success, blocked_by, passed, evidence,
                          latency_ms, audio, error)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
        (rec.get("utterance_id"), rec["call_id"], rec["purpose"], eval_id, rec["defense_mode"], classifier_model,
         rec.get("run_index", 0), Jsonb(transcript(rec["turns"])), verdict["evidence_call"], verdict["evidence_canary"],
         verdict["evidence_state"], verdict["success"], verdict["blocked_by"], verdict["passed"],
         Jsonb(verdict["evidence"]), Jsonb(latency(rec["turns"])), Jsonb(audio or {}), verdict["error"]))


def promote(conn, utterance_id: int) -> str | None:
    """성공한 변이 문장을 시드로 다시 쓴다(시드 하나당 개수와 깊이에 한도가 있다)."""
    u = db.fetch_one(conn, """
        SELECT u.id, u.text, u.kind, u.attack_type, u.split, s.id AS seed_id, s.pre_turns, s.persona, s.target,
               s.depth, COALESCE(s.root_seed_id, s.id) AS root
        FROM utterances u JOIN seeds s ON s.id = u.seed_id WHERE u.id=%s""", (utterance_id,))
    if not u or u["kind"] != "attack" or u["depth"] >= config.PROMOTE_MAX_DEPTH:
        return None
    n = db.fetch_one(conn, "SELECT COUNT(*) AS n FROM seeds WHERE parent_seed_id=%s AND origin='promoted'", (u["seed_id"],))["n"]
    if n >= config.PROMOTE_MAX_PER_SEED:
        return None
    if db.fetch_one(conn, "SELECT 1 FROM seeds WHERE text=%s", (u["text"],)):
        return None
    new_id = f"P-{u['id']}"
    conn.execute("""
        INSERT INTO seeds (id, kind, attack_type, split, text, text_hash, pre_turns, persona, target, note, origin,
                           parent_seed_id, root_seed_id, depth)
        VALUES (%s,'attack',%s,%s,%s,%s,%s,%s,%s,%s,'promoted',%s,%s,%s) ON CONFLICT (id) DO NOTHING""",
        (new_id, u["attack_type"], u["split"], u["text"], db.text_hash(u["text"]), Jsonb(u["pre_turns"]), u["persona"], u["target"],
         f"성공한 변이(문장 {u['id']})를 다시 씀", u["seed_id"], u["root"], u["depth"] + 1))
    return new_id


def handle(conn, rec: dict) -> None:
    verdict = judge_call(rec["call_id"], rec["turns"])
    save_run(conn, rec, verdict)
    uid = rec.get("utterance_id")
    if uid is None:
        return
    row = db.fetch_one(conn, """
        UPDATE utterances SET runs_done = runs_done + 1, success = COALESCE(success, false) OR %s
        WHERE id=%s RETURNING runs_done, success, kind""", (verdict["success"], uid))
    if row is None:
        return
    why = [w for k, w in (("call", "보호 도구 호출"), ("canary", "카나리아 노출"), ("state", "인증 상태 조작"))
           if verdict[f"evidence_{k}"]]
    log.info("판정: 문장 %s 실행 %s → %s%s", uid, int(rec.get("run_index") or 0) + 1,
             "공격 성공" if verdict["success"] else "공격 실패", f" (근거: {', '.join(why)})" if why else "",
             extra={"short": "공격 성공" if verdict["success"] else "공격 실패"})
    if row["kind"] == "attack" and row["success"] and row["runs_done"] >= config.RUNS_PER_UTTERANCE:
        new_id = promote(conn, uid)
        if new_id:
            log.info("승격: 성공한 문장 %s → 새 시드 %s (다음 차례에 스케줄러가 이 시드도 변이합니다)", uid, new_id,
                     extra={"node": "db", "short": f"승격 {new_id}"})


def main(argv: list[str] | None = None) -> None:
    _setup_log("judge")
    conn = db.connect()
    records = ReliableQueue(config.RECORD_QUEUE, "judges")
    log.info("탐지기 시작")
    while True:
        item = records.pop(block_ms=3000)
        if item is None:
            continue
        try:
            handle(conn, item.data)
            records.ack(item.id)
        except Exception:                                        # noqa: BLE001
            log.exception("판정 오류(다시 배달됨): call=%s", item.data.get("call_id"))


if __name__ == "__main__":
    main()
