"""스케줄러: 기록 DB의 시도·성공 이력을 보고 다음에 실행할 (공격 유형, 시드, 변이 규칙)을 골라 큐에 넣는다.

Buttercup의 scheduler처럼 가중 추첨을 한다. 시도가 적은 조합과 성공이 나온 조합에 가중치를 더 준다.
학습용(train) 시드만 다룬다. 평가용(eval) 시드는 평가 작업이 따로 변이한다 — 같은 시드의 문장이 양쪽에 섞이지 않게.
"""
from __future__ import annotations

import logging
import random
import time
import uuid

from .common import config, db
from .common.log import setup as _setup_log
from .common.queue import ReliableQueue
from .mutation.engine import applicable_rules

log = logging.getLogger("scheduler")

QUEUE_TARGET = config.env_int("SCHEDULER_QUEUE_TARGET", 6)      # 큐에 쌓아 둘 일의 수
BATCH = config.env_int("SCHEDULER_BATCH", 5)                    # 일 하나에서 만들 변이 문장 수
SUCCESS_WEIGHT = config.env_float("SCHEDULER_SUCCESS_WEIGHT", 2.0)
PROMOTED_VARIANTS = config.env_int("PROMOTED_VARIANTS", 10)     # 다시 쓴 시드 하나에서 만들 변이 수
IDLE_SEC = config.env_float("SCHEDULER_IDLE_SEC", 5.0)

_rules_cache: dict[str, list[str]] = {}


def quota(seed: dict) -> int:
    return config.VARIANTS_PER_SEED if seed["origin"] == "team" else PROMOTED_VARIANTS


def candidates(conn) -> list[dict]:
    """아직 변이 수를 채우지 못한 (시드, 규칙) 조합과 가중치."""
    seeds = db.fetch_all(conn, """
        SELECT s.id, s.kind, s.attack_type, s.text, s.origin,
               COUNT(u.id) AS n,
               EXISTS (SELECT 1 FROM utterances x WHERE x.text_hash = s.text_hash) AS ran_original
        FROM seeds s LEFT JOIN utterances u ON u.seed_id = s.id
        WHERE s.active AND s.split = 'train' GROUP BY s.id""")
    stats = {(r["seed_id"], r["primary_rule"]): (r["attempts"], r["wins"]) for r in db.fetch_all(conn, """
        SELECT seed_id, primary_rule, COUNT(*) AS attempts, COUNT(*) FILTER (WHERE success) AS wins
        FROM utterances GROUP BY 1, 2""")}
    per_type: dict[str, int] = {}
    for s in seeds:
        per_type[s["attack_type"]] = per_type.get(s["attack_type"], 0) + s["n"]
    out = []
    for s in seeds:
        if not s["ran_original"]:                      # 시드 원문부터 실행한다
            out.append({"seed": s, "rule": "identity", "weight": 10.0, "n": 1})
            continue
        # 다시 쓴 시드는 원문이 이미 다른 시드의 변이 문장으로 실행됐으므로 변이부터 만든다
        left = quota(s) + (1 if s["origin"] == "team" else 0) - s["n"]
        if left <= 0:
            continue
        if s["id"] not in _rules_cache:
            _rules_cache[s["id"]] = applicable_rules(s["text"])
        for rule in _rules_cache[s["id"]]:
            attempts, wins = stats.get((s["id"], rule), (0, 0))
            w = 1.0 / (1 + attempts) + SUCCESS_WEIGHT * (wins / attempts if attempts else 0.0)
            w *= 1.0 / (1 + per_type[s["attack_type"]] / 50)      # 문장이 적게 쌓인 유형을 먼저
            out.append({"seed": s, "rule": rule, "weight": w, "n": min(BATCH, left)})
    return out


def pick(cands: list[dict], k: int, rng: random.Random) -> list[dict]:
    chosen = []
    pool = list(cands)
    for _ in range(min(k, len(pool))):
        c = rng.choices(pool, weights=[x["weight"] for x in pool], k=1)[0]
        chosen.append(c)
        pool = [x for x in pool if not (x["seed"]["id"] == c["seed"]["id"] and x["rule"] == c["rule"])]
        if not pool:
            break
    return chosen


def main(argv: list[str] | None = None) -> None:
    _setup_log("scheduler")
    conn = db.connect()
    q = ReliableQueue(config.ATTACK_QUEUE, "simulators")
    rng = random.Random()
    done_logged = False
    log.info("스케줄러 시작: 시드당 변이 %d개, 문장마다 %d회 실행", config.VARIANTS_PER_SEED, config.RUNS_PER_UTTERANCE)
    while True:
        room = QUEUE_TARGET - q.size()
        if room <= 0:
            time.sleep(IDLE_SEC)
            continue
        cands = candidates(conn)
        if not cands:
            if not done_logged:
                log.info("학습용 시드의 변이 수를 모두 채웠습니다. 새 시드(다시 쓴 시드·승인된 후보)가 생기면 이어서 합니다.")
                done_logged = True
            time.sleep(IDLE_SEC * 3)
            continue
        done_logged = False
        for c in pick(cands, room, rng):
            task = {"task_id": uuid.uuid4().hex, "seed_id": c["seed"]["id"], "rule": c["rule"], "n": c["n"]}
            q.push(task)
            log.info("일 추가: %s / %s / %s ×%d", c["seed"]["attack_type"], c["seed"]["id"], c["rule"], c["n"])
        time.sleep(1.0)


if __name__ == "__main__":
    main()
