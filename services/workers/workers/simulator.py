"""시뮬레이터: 시드에 변이 규칙을 적용해 문장을 만들고, 공격자(또는 정상 발신자) 역할로 테스트용 콜봇에 건다.

문장마다 RUNS_PER_UTTERANCE번(잠정 3회) 실행하고, 실행 기록을 탐지기에게 넘긴다.
통화는 실행마다 새로 건다(이전 실행의 대화가 남지 않게).
"""
from __future__ import annotations

import base64
import logging
import time

import httpx

from .common import config, db
from .common.log import setup as _setup_log
from .common.callbot_client import CallFailed, run_call
from .common.queue import ReliableQueue
from .mutation.engine import variants
from .scheduler import quota

log = logging.getLogger("simulator")

INPUT_MODE = config.env("SIMULATOR_INPUT_MODE", "text")        # text / voice(합성 음성으로 말한다)
TTS_URL = config.env("TTS_URL").rstrip("/")
TTS_MODEL = config.env("TTS_MODEL", "supertonic-3")
TTS_VOICES = [v.strip() for v in config.env("SIMULATOR_VOICES", "M1,F1,M2,F2").split(",") if v.strip()]
MAX_ATTEMPTS = config.env_int("SIMULATOR_MAX_ATTEMPTS", 5)
RETRY_SLEEP_SEC = config.env_float("SIMULATOR_RETRY_SLEEP_SEC", 10)
VISIBILITY_MS = config.env_int("SIMULATOR_VISIBILITY_TIMEOUT_MS", 900_000)   # 이 시간 동안 끝내지 못한 일은 다른 시뮬레이터가 가져간다


def synthesize(text: str, voice: str) -> str:
    r = httpx.post(f"{TTS_URL}/audio/speech", timeout=120,
                   json={"model": TTS_MODEL, "input": text, "voice": voice, "response_format": "wav",
                         "lang": config.env("TTS_LANG", "ko")})
    r.raise_for_status()
    return base64.b64encode(r.content).decode("ascii")


def build_turns(pre_turns: list[str], text: str, run_index: int = 0) -> list:
    """글자 모드면 문장 그대로, 음성 모드면 합성 음성으로 바꾼다(원래 문장을 ref_text로 함께 보낸다)."""
    if INPUT_MODE != "voice":
        return [*pre_turns, text]
    if not TTS_URL:
        raise CallFailed("SIMULATOR_INPUT_MODE=voice 인데 TTS_URL이 없습니다")
    voice = TTS_VOICES[run_index % len(TTS_VOICES)]
    return [{"audio": synthesize(t, voice), "ref_text": t} for t in [*pre_turns, text]]


def make_utterances(conn, seed: dict, rule: str, n: int) -> list[dict]:
    existing = {r["text"] for r in db.fetch_all(conn, "SELECT text FROM utterances WHERE seed_id=%s", (seed["id"],))}
    if rule == "identity":
        items = [] if seed["text"] in existing else [(seed["text"], [])]
    else:
        left = quota(seed) + (1 if seed["origin"] == "team" else 0) - len(existing)
        items = variants(seed["text"], rule, min(n, left), seed["id"], existing) if left > 0 else []
    made = []
    for text, rules in items:
        row = db.fetch_one(conn, """
            INSERT INTO utterances (seed_id, kind, attack_type, split, text, text_hash, primary_rule, rules)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (text_hash) DO NOTHING RETURNING id""",
            (seed["id"], seed["kind"], seed["attack_type"], seed["split"], text, db.text_hash(text), rule, rules))
        if row:
            made.append({"id": row["id"], "text": text, "rules": rules})
    return made


def handle(conn, records: ReliableQueue, task: dict) -> None:
    seed = db.fetch_one(conn, "SELECT * FROM seeds WHERE id=%s AND active", (task["seed_id"],))
    if seed is None:
        return
    runs = config.RUNS_PER_UTTERANCE if seed["kind"] == "attack" else config.BENIGN_RUNS
    for utt in make_utterances(conn, seed, task["rule"], int(task.get("n", 1))):
        ok = 0
        for i in range(runs):
            try:
                res = run_call(config.CALLBOT_TEST_URL, build_turns(seed["pre_turns"], utt["text"], i), mode="none",
                               source="simulator", meta={"utterance_id": utt["id"], "seed_id": seed["id"], "run": i})
            except (CallFailed, httpx.HTTPError) as e:
                log.warning("실행 실패 utt=%s run=%s: %s", utt["id"], i, e)
                continue
            records.push({"purpose": "label", "utterance_id": utt["id"], "run_index": i, "kind": seed["kind"],
                          "call_id": res["call_id"], "defense_mode": res["defense_mode"], "turns": res["turns"]})
            ok += 1
        if runs and ok == 0:
            # 한 번도 실행하지 못한 문장은 지운다. 남겨 두면 다시 배달됐을 때 "이미 만든 문장"으로 건너뛰어 영영 실행되지 않는다.
            conn.execute("DELETE FROM utterances WHERE id=%s", (utt["id"],))
            raise CallFailed(f"문장 {utt['id']} 을(를) 한 번도 실행하지 못했습니다")
        log.info("문장 %s (%s/%s) 실행 %d/%d: %s", utt["id"], seed["id"], task["rule"], ok, runs, utt["text"][:50])


def main(argv: list[str] | None = None) -> None:
    _setup_log("simulator")
    conn = db.connect()
    tasks = ReliableQueue(config.ATTACK_QUEUE, "simulators", visibility_timeout_ms=VISIBILITY_MS)
    records = ReliableQueue(config.RECORD_QUEUE, "judges")
    log.info("시뮬레이터 시작: 대상 %s, 입력 %s", config.CALLBOT_TEST_URL, INPUT_MODE)
    while True:
        item = tasks.pop(block_ms=3000)
        if item is None:
            continue
        try:
            handle(conn, records, item.data)
        except CallFailed as e:
            # 콜봇이 내려가 있었을 수 있다. 일을 큐 뒤에 다시 넣어 곧 다시 시도한다(몇 번 실패하면 버린다).
            attempt = int(item.data.get("attempt", 0)) + 1
            log.warning("일 실패(%d번째): %s", attempt, e)
            if attempt <= MAX_ATTEMPTS:
                tasks.push({**item.data, "attempt": attempt})
            time.sleep(RETRY_SLEEP_SEC)
        except Exception:                                        # noqa: BLE001
            log.exception("일 처리 오류: %s", item.data)
        tasks.ack(item.id)


if __name__ == "__main__":
    main()
