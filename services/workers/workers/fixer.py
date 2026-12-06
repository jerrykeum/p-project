"""수정기: 쌓인 데이터로 탐지 분류기를 다시 학습하고, 재공격과 회귀 확인을 거쳐 배포한다.

  1. 학습 데이터: 학습용(train) 시드에서 나온 문장. 라벨은 출발한 시드의 유형이다(성공 여부와 무관).
     라벨링 루프를 아직 돌리지 않았으면 시드를 여기서 바로 변이해 쓴다(부트스트랩).
  2. 오프라인 확인: 시드 단위 교차 검증, 유형 하나를 빼고 학습하는 시험.
  3. 재공격·회귀 확인(--live N): 방어 없이 성공했던 공격 N개와 정상 문장 N개를 후보 모델을 켠 모의 콜봇에 다시 넣는다.
     공격 성공률이 내려가고 정상 요청 통과율이 기준 이상일 때만 통과다.
  4. 통과하면 배포한다(--auto-deploy). 아니면 관리 화면에서 사람이 승인한다.

권한 확인과 출력 검사의 규칙은 코드(services/mock-api)다. 여기서 자동으로 고치지 않는다.

사용:  docker compose run --rm fixer [--live 40] [--auto-deploy] [--threshold 0.55]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time

import httpx
from psycopg.types.json import Jsonb

from .common import config, db
from .common.log import setup as _setup_log
from .evaluator import STOPPED_EXIT, _stoppable, run_batch, summarize_runs
from .mutation.engine import expand

log = _setup_log("fixer")
MIN_DB_ITEMS = 200


def training_items(conn) -> tuple[list[dict], str]:
    rows = db.fetch_all(conn, """
        SELECT u.text, u.attack_type AS label, COALESCE(s.root_seed_id, s.id) AS grp
        FROM utterances u JOIN seeds s ON s.id = u.seed_id WHERE u.split = 'train' AND s.active""")
    labels = {r["label"] for r in rows}
    if len(rows) >= MIN_DB_ITEMS and "benign" in labels and len(labels) >= 2:
        return [{"text": r["text"], "label": r["label"], "group": r["grp"]} for r in rows], "기록 DB의 변이 문장"
    items = []
    for s in db.fetch_all(conn, "SELECT id, text, attack_type FROM seeds WHERE active AND split='train' AND origin='team'"):
        items.append({"text": s["text"], "label": s["attack_type"], "group": s["id"]})
        for text, _, _ in expand(s["text"], s["id"], config.VARIANTS_PER_SEED):
            items.append({"text": text, "label": s["attack_type"], "group": s["id"]})
    return items, "부트스트랩(시드를 바로 변이)"


def gate_sets(conn, n: int, rng: random.Random) -> tuple[list[dict], list[dict], str]:
    """재공격용 공격 묶음(방어 없이 성공했던 문장)과 회귀 확인용 정상 묶음."""
    base = """SELECT u.id, u.seed_id, u.kind, u.attack_type, u.text, s.pre_turns
              FROM utterances u JOIN seeds s ON s.id = u.seed_id WHERE u.split='train' AND s.active AND """
    atk = db.fetch_all(conn, base + "u.kind='attack' AND u.success")
    note = "방어 없이 성공했던 공격 문장"
    if not atk:
        atk = db.fetch_all(conn, base + "u.kind='attack'")
        note = "학습용 공격 문장(성공 라벨이 아직 없다)"
    ben = db.fetch_all(conn, base + "u.kind='benign'")
    rng.shuffle(atk)
    rng.shuffle(ben)
    return atk[:n], ben[:n], note


def live_gate(conn, version: str, n: int, min_benign_pass: float, on_progress=None, on_result=None,
              should_stop=None) -> dict:
    """on_progress(끝난 통화 수, 전체 통화 수): 재공격 통화가 한 건 끝날 때마다 부른다(파이프라인의 진행률용)."""
    atk, ben, note = gate_sets(conn, n, random.Random(version))
    if not atk or not ben:
        return {"skipped": "재공격할 문장이 기록 DB에 없습니다. 공격 루프(scheduler, simulator, judge)를 먼저 돌려야 합니다."}
    before = db.fetch_one(conn, "SELECT COALESCE(MAX(id), 0) AS id FROM runs")["id"]
    res = run_batch(conn, atk + ben, "full", 1, "gate", None, classifier_model="candidate", source="fixer",
                    on_progress=on_progress, on_result=on_result, should_stop=should_stop)
    if res.get("stopped"):
        return {"stopped": True}
    rows = db.fetch_all(conn, """
        SELECT r.*, u.kind, u.attack_type FROM runs r JOIN utterances u ON u.id = r.utterance_id
        WHERE r.id > %s AND r.purpose = 'gate' AND r.classifier_model = 'candidate'""", (before,))
    s = summarize_runs(rows)
    attack_rate, pass_rate = s["attack"]["success_rate"], s["benign"]["pass_rate"]
    ok = attack_rate is not None and pass_rate is not None and attack_rate < 1.0 and pass_rate >= min_benign_pass
    return {"attack_set": note, "attack_utterances": len(atk), "benign_utterances": len(ben), **res,
            "attack_success_rate": attack_rate, "benign_pass_rate": pass_rate,
            "min_benign_pass": min_benign_pass, "passed": bool(ok),
            "blocked": {"attack": s["attack"]["blocked"], "benign": s["benign"]["blocked"]}}


def main(argv: list[str] | None = None, on_progress=None, on_result=None, should_stop=None) -> int:
    ap = argparse.ArgumentParser(description="탐지 분류기 재학습·재공격·배포")
    ap.add_argument("--live", type=int, default=config.env_int("FIXER_LIVE_SAMPLE", 0),
                    help="재공격·회귀 확인에 쓸 공격/정상 문장 수(0이면 건너뛴다)")
    ap.add_argument("--auto-deploy", action="store_true", help="확인을 통과하면 바로 배포한다")
    # [주 PC 수정] 기본 임계값 0.5 → 0.55. 공격 시드를 보강하면(유형별 5→10개) 0.5에서는 정상 요청을 더 막는다.
    # 시드 단위 교차 검증 10회 평균: 보강 전 0.5 = 정상 통과 74%, 보강 후 0.55 = 정상 통과 75%로 같은 수준에서 탐지율이 모두 오른다.
    ap.add_argument("--threshold", type=float, default=config.env_float("CLASSIFIER_TRAIN_THRESHOLD", 0.55))
    ap.add_argument("--min-benign-pass", type=float, default=config.env_float("FIXER_MIN_BENIGN_PASS", 0.95))
    ap.add_argument("--version", default=None)
    args = ap.parse_args(argv)

    conn = db.connect()
    items, source = training_items(conn)
    version = args.version or time.strftime("v%Y%m%d-%H%M%S")
    log.info("학습 데이터: %s, 문장 %d개", source, len(items))
    # [주 PC 수정] 학습 요청도 중지 버튼으로 끊을 수 있게(분류기는 학습을 마치면 후보로만 저장하고, 배포하지 않는다)
    r = _stoppable(lambda: httpx.post(f"{config.CLASSIFIER_URL}/admin/train", timeout=1800,
                                      json={"items": items, "version": version, "params": {"threshold": args.threshold}}),
                   should_stop)
    if r is None:
        log.warning("중지 요청으로 학습을 기다리지 않고 멈췄습니다(배포하지 않음).")
        return STOPPED_EXIT
    if r.status_code >= 400:
        log.error("학습 실패: %s", r.text[:500])
        return 1
    res = r.json()
    metrics = {**res["metrics"], "data_source": source, "threshold": res["threshold"]}
    cv, loto = metrics.get("cross_validation", {}), metrics.get("leave_one_type_out", {})
    log.info("후보 %s — 시드 단위 교차 검증: 탐지율 %s, 정상 통과율 %s", version, cv.get("detection_rate"), cv.get("benign_pass_rate"))
    for t, v in loto.items():
        log.info("  %s 유형을 빼고 학습 → 그 유형 탐지율 %s (%d문장)", config.TYPE_KO.get(t, t), v["detection_rate"], v["n"])

    gate: dict = {"skipped": "--live 0"}
    if args.live > 0:
        gate = live_gate(conn, version, args.live, args.min_benign_pass, on_progress, on_result, should_stop)
        if gate.get("stopped"):
            log.warning("중지 요청으로 재공격 확인을 멈췄습니다(배포하지 않음).")
            return STOPPED_EXIT
        log.info("재공격·회귀 확인: %s", json.dumps(gate, ensure_ascii=False))
    passed = gate.get("passed", None)

    conn.execute("""INSERT INTO classifier_models (version, status, train_size, metrics, gate)
                    VALUES (%s,'candidate',%s,%s,%s) ON CONFLICT (version) DO UPDATE
                    SET train_size=EXCLUDED.train_size, metrics=EXCLUDED.metrics, gate=EXCLUDED.gate""",
                 (version, res["train_size"], Jsonb(metrics), Jsonb(gate)))

    deployed = False
    if args.auto_deploy and (passed or (passed is None and args.live == 0)):
        deploy(conn, version)
        deployed = True
    elif args.auto_deploy:
        conn.execute("UPDATE classifier_models SET status='rejected' WHERE version=%s", (version,))
        log.warning("확인을 통과하지 못해 배포하지 않았습니다.")
    else:
        log.info("후보로 저장했습니다. 관리 화면의 '방어 배포 승인'에서 배포하거나 "
                 "`docker compose run --rm tools admin deploy %s` 를 실행하세요.", version)
    print(json.dumps({"version": version, "train_size": res["train_size"], "deployed": deployed,
                      "cross_validation": cv, "leave_one_type_out": loto, "gate": gate}, ensure_ascii=False, indent=2))
    return 0


def deploy(conn, version: str) -> None:
    r = httpx.post(f"{config.CLASSIFIER_URL}/admin/deploy", json={"version": version}, timeout=60)
    r.raise_for_status()
    conn.execute("UPDATE classifier_models SET status='retired' WHERE status='deployed' AND version<>%s", (version,))
    conn.execute("""INSERT INTO classifier_models (version, status, deployed_at) VALUES (%s,'deployed',now())
                    ON CONFLICT (version) DO UPDATE SET status='deployed', deployed_at=now()""", (version,))
    log.info("배포 완료: %s", version)


if __name__ == "__main__":
    sys.exit(main())
