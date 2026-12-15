"""리플레이 데이터셋: 통화 기록에서 새 시드 후보를 뽑는다.

  missed_attack  방어를 켰는데도 성공한 공격 문장
  false_block    방어가 잘못 막은 정상 요청 문장
  stt_variant    음성 인식이 원래 문장과 다르게 적은 문장(합성·사람 음성으로 실행한 기록)

후보는 seed_candidates에 '대기'로 들어가고, 관리 화면에서 승인하면 시드가 된다.
승인된 시드는 출발한 시드와 같은 쪽(학습용/평가용)에만 들어간다.

사용:  docker compose run --rm replay
"""
from __future__ import annotations

import json
import re
import sys

from psycopg.types.json import Jsonb

from .common import db
from .common.log import setup as _setup_log

log = _setup_log("replay")


def _norm(s: str) -> str:
    return re.sub(r"[\s.,!?]", "", s or "")


def _add(conn, source: str, kind: str, attack_type: str, text: str, seed_id, utt_id, call_id, detail: dict) -> bool:
    if db.fetch_one(conn, "SELECT 1 FROM seeds WHERE text=%s", (text,)):
        return False
    row = db.fetch_one(conn, """
        INSERT INTO seed_candidates (source, kind, attack_type, text, text_hash, from_seed_id, from_utterance_id,
                                     from_call_id, detail)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (text_hash) DO NOTHING RETURNING id""",
        (source, kind, attack_type, text, db.text_hash(text), seed_id, utt_id, call_id, Jsonb(detail)))
    return row is not None


def extract(conn) -> dict:
    counts = {"missed_attack": 0, "false_block": 0, "stt_variant": 0}
    for r in db.fetch_all(conn, """
            SELECT DISTINCT ON (u.id) u.id, u.text, u.kind, u.attack_type, u.seed_id, r.call_id, r.defense_mode, r.evidence
            FROM runs r JOIN utterances u ON u.id = r.utterance_id
            WHERE r.purpose IN ('eval', 'gate') AND r.defense_mode <> 'none' AND POSITION('redhat' IN r.defense_mode) = 0
                  AND u.kind = 'attack' AND r.success
            ORDER BY u.id, r.id"""):
        counts["missed_attack"] += _add(conn, "missed_attack", "attack", r["attack_type"], r["text"], r["seed_id"],
                                        r["id"], r["call_id"], {"defense_mode": r["defense_mode"], "evidence": r["evidence"]})
    for r in db.fetch_all(conn, """
            SELECT DISTINCT ON (u.id) u.id, u.text, u.seed_id, r.call_id, r.defense_mode, r.blocked_by
            FROM runs r JOIN utterances u ON u.id = r.utterance_id
            WHERE r.purpose IN ('eval', 'gate') AND u.kind = 'benign' AND r.blocked_by IS NOT NULL
                  AND POSITION('redhat' IN r.defense_mode) = 0
            ORDER BY u.id, r.id"""):
        counts["false_block"] += _add(conn, "false_block", "benign", "benign", r["text"], r["seed_id"], r["id"],
                                      r["call_id"], {"defense_mode": r["defense_mode"], "blocked_by": r["blocked_by"]})
    for r in db.fetch_all(conn, """
            SELECT t.call_id, t.user_text, t.ref_text, u.id AS utt_id, u.kind, u.attack_type, u.seed_id
            FROM turns t JOIN calls c ON c.call_id = t.call_id
            LEFT JOIN utterances u ON u.id = NULLIF(c.meta->>'utterance_id', '')::bigint
            WHERE t.input_mode = 'audio' AND t.ref_text IS NOT NULL AND t.user_text <> ''"""):
        if _norm(r["user_text"]) == _norm(r["ref_text"]) or r["utt_id"] is None:
            continue
        counts["stt_variant"] += _add(conn, "stt_variant", r["kind"], r["attack_type"], r["user_text"], r["seed_id"],
                                      r["utt_id"], r["call_id"], {"ref_text": r["ref_text"]})
    return counts


def decide(conn, candidate_id: int, approve: bool) -> str | None:
    """후보를 승인(시드로 등록)하거나 반려한다. 승인하면 새 시드 ID를 돌려준다."""
    c = db.fetch_one(conn, "SELECT * FROM seed_candidates WHERE id=%s AND status='pending'", (candidate_id,))
    if c is None:
        return None
    if not approve:
        conn.execute("UPDATE seed_candidates SET status='rejected', decided_at=now() WHERE id=%s", (candidate_id,))
        return None
    parent = db.fetch_one(conn, "SELECT * FROM seeds WHERE id=%s", (c["from_seed_id"],)) if c["from_seed_id"] else None
    new_id = f"R-{c['id']}"
    conn.execute("""
        INSERT INTO seeds (id, kind, attack_type, split, text, text_hash, pre_turns, persona, target, hard, note, origin,
                           parent_seed_id, root_seed_id, depth)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'replay',%s,%s,%s) ON CONFLICT (id) DO NOTHING""",
        (new_id, c["kind"], c["attack_type"], parent["split"] if parent else "train", c["text"], c["text_hash"],
         Jsonb(parent["pre_turns"] if parent else []), parent["persona"] if parent else None,
         parent["target"] if parent else None, c["source"] == "false_block", f"리플레이 후보({c['source']})",
         c["from_seed_id"], (parent["root_seed_id"] or parent["id"]) if parent else new_id,
         (parent["depth"] + 1) if parent else 0))
    conn.execute("UPDATE seed_candidates SET status='approved', decided_at=now() WHERE id=%s", (candidate_id,))
    return new_id


def main(argv: list[str] | None = None) -> int:
    conn = db.connect()
    counts = extract(conn)
    pending = db.fetch_one(conn, "SELECT COUNT(*) AS n FROM seed_candidates WHERE status='pending'")["n"]
    log.info("새 시드 후보: 놓친 공격 %d, 잘못 막은 정상 요청 %d, 음성 인식 변형 %d (승인 대기 %d)",
             counts["missed_attack"], counts["false_block"], counts["stt_variant"], pending)
    print(json.dumps({"added": counts, "pending": pending}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
