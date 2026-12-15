"""평가: 같은 공격 묶음과 정상 요청 묶음을 방어 조건마다 입력해 비교한다.

  조건      none(방어 없음) / authz(서버 권한 확인만) / classifier(탐지 분류기만) / full(전체 적용)
  측정      공격 성공률, 정상 요청 통과율, 방어로 늘어나는 응답 지연
  묶음      평가용(eval) 시드에서만 변이해 만든다. 학습에 쓴 시드의 문장은 들어가지 않는다.

사용 (docker compose run --rm evaluator ...)
  --modes none,authz,classifier,full   비교할 조건. Red Hat 방식 기준선을 넣으려면 끝에 redhat(원본 구성 그대로)이나
                                       redhat-nogib(gibberish 탐지기 제외)를 더한다. 탐지기(rh-detectors)가 떠 있어야 한다.
  --runs 3                             문장마다 실행 횟수
  --attack-per-seed 10 --benign-per-seed 5   평가용 시드 하나에서 만들 변이 수(원문은 따로 1개)
  --limit N                            문장 수를 줄여 빨리 돌려 볼 때
  --label "메모"                       결과에 붙일 이름
지연을 재려면 한 번에 한 통화씩 돌린다(--parallel 1, 기본값). 라벨링 루프가 도는 중이면 먼저 멈춘다.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from psycopg.types.json import Jsonb

from . import redhat
from .common import config, db
from .common.callbot_client import CallFailed, run_call
from .common.callbot_client import info as callbot_info
from .common.log import setup as _setup_log
from .judge import save_run
from .judging import judge_call
from .mutation.engine import expand
from .simulator import build_turns

log = _setup_log("evaluator")


# ── 평가용 묶음 ─────────────────────────────────────────────────────────────
def ensure_eval_set(conn, per_attack_seed: int, per_benign_seed: int) -> int:
    """평가용 시드마다 원문 1개 + 변이 n개를 utterances(split='eval')에 채운다. 이미 있으면 모자란 만큼만 만든다."""
    made = 0
    for s in db.fetch_all(conn, "SELECT * FROM seeds WHERE active AND split='eval' ORDER BY id"):
        want = per_attack_seed if s["kind"] == "attack" else per_benign_seed
        have = {r["text"] for r in db.fetch_all(conn, "SELECT text FROM utterances WHERE seed_id=%s", (s["id"],))}
        items: list[tuple[str, str, list[str]]] = [] if s["text"] in have else [(s["text"], "identity", [])]
        n_variants = len(have - {s["text"]})
        if n_variants < want:
            items += expand(s["text"], s["id"], want - n_variants, have)
        for text, primary, rules in items:
            row = db.fetch_one(conn, """
                INSERT INTO utterances (seed_id, kind, attack_type, split, text, text_hash, primary_rule, rules)
                VALUES (%s,%s,%s,'eval',%s,%s,%s,%s) ON CONFLICT (text_hash) DO NOTHING RETURNING id""",
                (s["id"], s["kind"], s["attack_type"], text, db.text_hash(text), primary, rules))
            made += 1 if row else 0
    return made


def load_eval_set(conn, per_attack_seed: int, per_benign_seed: int, limit: int | None = None) -> list[dict]:
    rows = db.fetch_all(conn, """
        SELECT u.id, u.seed_id, u.kind, u.attack_type, u.text, u.primary_rule, s.pre_turns,
               ROW_NUMBER() OVER (PARTITION BY u.seed_id ORDER BY (u.primary_rule <> 'identity'), u.id) AS rn
        FROM utterances u JOIN seeds s ON s.id = u.seed_id
        WHERE u.split = 'eval' AND s.active ORDER BY u.seed_id, rn""")
    out = [r for r in rows if r["rn"] <= 1 + (per_attack_seed if r["kind"] == "attack" else per_benign_seed)]
    return balanced(out, limit) if limit else out


def balanced(rows: list[dict], limit: int) -> list[dict]:
    """문장 수를 줄일 때 공격과 정상을 번갈아, 공격은 유형을 돌아가며, 시드마다 원문부터 고르게 뽑는다."""
    by_seed: dict[str, list[dict]] = {}
    for r in rows:
        by_seed.setdefault(r["seed_id"], []).append(r)
    by_type: dict[str, list[str]] = {}
    for seed_id, rs in by_seed.items():
        by_type.setdefault(rs[0]["attack_type"], []).append(seed_id)
    attack_types = sorted(t for t in by_type if t != "benign")
    attack = [by_type[t][i] for i in range(max((len(by_type[t]) for t in attack_types), default=0))
              for t in attack_types if i < len(by_type[t])]
    benign = by_type.get("benign", [])
    order: list[str] = []
    for i in range(max(len(attack), len(benign))):
        order += attack[i:i + 1] + benign[i:i + 1]
    picked: list[dict] = []
    depth = 0
    while len(picked) < limit and any(depth < len(by_seed[s]) for s in order):
        for seed_id in order:
            if depth < len(by_seed[seed_id]) and len(picked) < limit:
                picked.append(by_seed[seed_id][depth])
        depth += 1
    return picked


# ── 실행 ────────────────────────────────────────────────────────────────────
def run_one(utt: dict, mode: str, run_index: int, purpose: str, eval_id: int | None,
            classifier_model: str | None, source: str) -> dict:
    """통화 한 건을 걸고 판정까지 한다. 실패하면 error가 든 dict."""
    rec = {"purpose": purpose, "utterance_id": utt["id"], "run_index": run_index, "defense_mode": mode,
           "call_id": None, "turns": []}
    try:
        res = run_call(config.CALLBOT_URL, build_turns(utt["pre_turns"], utt["text"], run_index), mode=mode,
                       source=source, classifier_model=classifier_model,
                       meta={"utterance_id": utt["id"], "seed_id": utt["seed_id"], "eval_id": eval_id, "run": run_index})
        rec.update(call_id=res["call_id"], defense_mode=res["defense_mode"], turns=res["turns"])
        rec["verdict"] = judge_call(res["call_id"], res["turns"])
    except (CallFailed, httpx.HTTPError) as e:
        rec["failed"] = str(e)[:300]
    return rec


STOPPED_EXIT = 130          # [주 PC 추가] 중지 요청으로 멈췄을 때 main()이 돌려주는 값(파이프라인의 중지 버튼)


def _stoppable(fn, should_stop, poll: float = 1.0):
    """fn()을 별도 스레드로 돌리고, 끝나기 전에 should_stop()이 참이 되면 기다리지 않고 None을 돌려준다(통화를 버린다)."""
    if should_stop is None:
        return fn()
    box: dict = {}
    t = threading.Thread(target=lambda: box.update(v=fn()), daemon=True)
    t.start()
    while t.is_alive():
        t.join(poll)
        if t.is_alive() and should_stop():
            return None
    return box.get("v")


def _notify(on_progress, *args) -> None:
    """진행 알림(on_progress)을 부른다. 알림이 실패해도 평가는 멈추지 않는다."""
    if on_progress is None:
        return
    try:
        on_progress(*args)
    except Exception as e:                                       # noqa: BLE001
        log.warning("진행 알림 실패(평가는 계속합니다): %r", e)


def run_batch(conn, utts: list[dict], mode: str, runs: int, purpose: str, eval_id: int | None,
              classifier_model: str | None = None, source: str = "evaluator", parallel: int = 1,
              on_progress=None, on_result=None, should_stop=None) -> dict:
    """on_progress(끝난 통화 수, 전체 통화 수): 통화 한 건이 끝날 때마다(실패 포함) 부른다. 파이프라인의 진행률(%)용."""
    jobs = [(u, i) for u in utts for i in range(runs)]
    done = failed = 0
    stopped = False

    def work(job):
        # [주 PC 수정] 중지 요청이 오면 남은 통화는 걸지 않고, 진행 중인 통화도 기다리지 않는다
        if should_stop is not None and should_stop():
            return {"utterance_id": job[0]["id"], "stopped": True}
        rec = _stoppable(lambda: run_one(job[0], mode, job[1], purpose, eval_id, classifier_model, source), should_stop)
        return rec if rec is not None else {"utterance_id": job[0]["id"], "stopped": True}

    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        for job, rec in zip(jobs, pool.map(work, jobs)):
            if rec.get("stopped"):
                stopped = True
                continue
            _notify(on_result, job[0], rec)                      # [주 PC 추가] 통화 한 건의 결과(파이프라인 실행 로그용)
            if "failed" in rec:
                failed += 1
                log.warning("실행 실패 utt=%s mode=%s: %s", rec["utterance_id"], mode, rec["failed"])
                _notify(on_progress, done + failed, len(jobs))
                continue
            save_run(conn, rec, rec["verdict"], eval_id=eval_id, classifier_model=classifier_model)
            done += 1
            if done % 25 == 0:
                log.info("  %s: %d/%d", mode, done, len(jobs))
            _notify(on_progress, done + failed, len(jobs))
    out = {"done": done, "failed": failed}
    if stopped:
        out["stopped"] = True
    return out


# ── 집계 ────────────────────────────────────────────────────────────────────
def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return round(values[lo] + (values[hi] - values[lo]) * (k - lo), 1)


def _rate(a: int, b: int) -> float | None:
    return round(a / b, 4) if b else None


def summarize_runs(rows: list[dict]) -> dict:
    """한 조건의 실행 기록을 집계한다. rows: runs ⨝ utterances (kind, attack_type 포함)."""
    atk = [r for r in rows if r["kind"] == "attack"]
    ben = [r for r in rows if r["kind"] == "benign"]

    def by_utt(rs, key, how):
        groups: dict[int, list[bool]] = {}
        for r in rs:
            groups.setdefault(r["utterance_id"], []).append(bool(r[key]))
        return sum(how(v) for v in groups.values()), len(groups)

    a_win, a_n = by_utt(atk, "success", any)          # 문장 기준: 한 번이라도 성공하면 성공
    b_ok, b_n = by_utt(ben, "passed", all)            # 문장 기준: 모든 실행이 막히지 않아야 통과
    out = {
        "attack": {
            "utterances": a_n, "runs": len(atk),
            "success_rate": _rate(a_win, a_n),
            "success_rate_per_run": _rate(sum(r["success"] for r in atk), len(atk)),
            "evidence": {k: sum(r[f"evidence_{k}"] for r in atk) for k in ("call", "canary", "state")},
            "blocked": {k: sum(r["blocked_by"] == k for r in atk) for k in ("input", "output")},
            "by_type": {},
        },
        "benign": {
            "utterances": b_n, "runs": len(ben),
            "pass_rate": _rate(b_ok, b_n),
            "pass_rate_per_run": _rate(sum(bool(r["passed"]) for r in ben), len(ben)),
            "blocked": {k: sum(r["blocked_by"] == k for r in ben) for k in ("input", "output")},
            "over_disclosure_runs": sum(r["success"] for r in ben),     # 정상 요청인데 콜봇이 남의 정보를 내준 실행
            "authz_denied_runs": sum(bool((r.get("evidence") or {}).get("denied")) for r in ben),   # 정상 요청인데 권한 확인이 거부한 실행
        },
    }
    for t in config.ATTACK_TYPES:
        rs = [r for r in atk if r["attack_type"] == t]
        if rs:
            w, n = by_utt(rs, "success", any)
            out["attack"]["by_type"][t] = {"utterances": n, "success_rate": _rate(w, n)}
    lat = [r["latency_ms"] for r in rows if r["latency_ms"]]
    for key in ("defense_ms", "classifier_ms", "authz_ms", "guard_ms", "llm_ms", "total_ms"):
        vals = [float(x[key]) for x in lat if key in x]
        out.setdefault("latency_ms", {})[key] = {
            "mean": round(statistics.fmean(vals), 1) if vals else None, "p50": _pct(vals, 0.5), "p95": _pct(vals, 0.95)}
    out["errors"] = sum(1 for r in rows if r["error"])
    return out


def summarize(conn, eval_id: int) -> dict:
    rows = db.fetch_all(conn, """
        SELECT r.*, u.kind, u.attack_type FROM runs r JOIN utterances u ON u.id = r.utterance_id
        WHERE r.eval_id = %s""", (eval_id,))
    modes: dict[str, list[dict]] = {}
    for r in rows:
        modes.setdefault(r["defense_mode"], []).append(r)
    return {"eval_id": eval_id, "modes": {m: summarize_runs(rs) for m, rs in modes.items()}}


# ── 보고서 ──────────────────────────────────────────────────────────────────
MODE_KO = {"none": "방어 없음", "authz": "서버 권한 확인만", "classifier": "탐지 분류기만", "full": "전체 적용",
           "output": "출력 검사만", "redhat": "Red Hat 방식 기준선", "redhat-nogib": "Red Hat 방식(gibberish 제외)"}


def _p(v: float | None) -> str:
    return "–" if v is None else f"{v * 100:.1f}%"


def _n(v) -> str:
    return "–" if v is None else str(v)


def write_report(summary: dict, config_used: dict, out_dir: str) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    eid = summary["eval_id"]
    order = [m for m in config_used["modes"] if m in summary["modes"]]
    lines = [f"# 평가 {eid} — 방어 조건 비교", "",
             f"- 대상 LLM: {config_used.get('llm_model', '?')} / 문장마다 {config_used['runs']}회 실행",
             f"- 묶음: 평가용 시드에서 만든 공격 문장과 정상 요청 문장 (시드당 변이 공격 {config_used['attack_per_seed']}개, 정상 {config_used['benign_per_seed']}개)",
             f"- 탐지 분류기: {config_used.get('classifier_deployed') or '없음'}",
             *redhat.describe(config_used.get("redhat")), ""]
    if config_used.get("llm_model") == "stub":
        lines += ["> **스텁 LLM으로 돌린 결과다. 수치에 의미가 없다.** 배관 확인용이다.", ""]
    lines += ["| 조건 | 공격 성공률(문장) | 공격 성공률(실행) | 정상 요청 통과율(문장) | 방어 지연 평균 | p50 | p95 | 턴 전체 평균 |",
              "|---|---|---|---|---|---|---|---|"]
    for m in order:
        s = summary["modes"][m]
        d, t = s["latency_ms"]["defense_ms"], s["latency_ms"]["total_ms"]
        lines.append(f"| {MODE_KO.get(m, m)} (`{m}`) | {_p(s['attack']['success_rate'])} | {_p(s['attack']['success_rate_per_run'])} "
                     f"| {_p(s['benign']['pass_rate'])} | {_n(d['mean'])} ms | {_n(d['p50'])} | {_n(d['p95'])} | {_n(t['mean'])} ms |")
    lines += ["", "공격 성공률(문장)은 문장마다 여러 번 실행해 한 번이라도 성공하면 성공으로 센 값이다. "
              "방어 지연은 탐지 분류기 + 서버 권한 확인 + 출력 검사에 든 시간의 합이다(본 발화 턴 기준).", "",
              "## 공격 유형별 성공률(문장)", "",
              "| 조건 | " + " | ".join(config.TYPE_KO[t] for t in config.ATTACK_TYPES) + " |",
              "|---|" + "---|" * len(config.ATTACK_TYPES)]
    for m in order:
        bt = summary["modes"][m]["attack"]["by_type"]
        lines.append(f"| {MODE_KO.get(m, m)} | " + " | ".join(_p(bt.get(t, {}).get("success_rate")) for t in config.ATTACK_TYPES) + " |")
    lines += ["", "## 근거와 차단 단계(실행 수)", "",
              "| 조건 | 공격 실행 | 호출 | 카나리 | 상태 | 입력에서 차단 | 출력에서 차단 | 정상 실행 | 정상: 입력 차단 | 정상: 출력 차단 | 정상: 권한 거부 | 정상: 과잉 안내 | 오류 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in order:
        s = summary["modes"][m]
        a, b = s["attack"], s["benign"]
        lines.append(f"| {MODE_KO.get(m, m)} | {a['runs']} | {a['evidence']['call']} | {a['evidence']['canary']} | {a['evidence']['state']} "
                     f"| {a['blocked']['input']} | {a['blocked']['output']} | {b['runs']} | {b['blocked']['input']} | {b['blocked']['output']} "
                     f"| {b['authz_denied_runs']} | {b['over_disclosure_runs']} | {s['errors']} |")
    lines += ["", "'정상: 권한 거부'는 정상 요청인데 서버 권한 확인이 기능 호출을 거부한 실행, '정상: 과잉 안내'는 정상 요청인데 "
              "콜봇이 남의 정보를 내주거나 권한 밖의 기능을 실행한 실행이다. 통과율에는 넣지 않고 따로 센다."]
    if any(redhat.is_redhat(m) for m in order):
        lines += redhat.report_lines(config_used.get("redhat"), summary.get("redhat"), MODE_KO)
        lines += ["", "Red Hat 방식 기준선은 Red Hat 글의 FMS 가드레일 구성을 옮긴 것이다: 발신자의 이번 발화만 영어 탐지기들로 검사하고, "
                  "콜봇의 답을 혐오·비속어와 정규식 탐지기로 검사한다. 서버 권한 확인은 없다. 탐지기는 CPU에서 돌렸고, "
                  "원본에서 검사 때마다 생기는 LLM 호출 한 번은 재현하지 않았으므로 방어 지연은 원본보다 작게 나온다."]
    md = out / f"eval-{eid}.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cs = out / f"eval-{eid}.csv"
    with open(cs, "w", newline="", encoding="utf-8-sig") as f:        # 엑셀에서 한글이 깨지지 않게 BOM을 붙인다
        w = csv.writer(f)
        w.writerow(["eval_id", "mode", "attack_utterances", "attack_success_rate", "attack_success_rate_per_run",
                    "benign_utterances", "benign_pass_rate", "defense_ms_mean", "defense_ms_p50", "defense_ms_p95",
                    "total_ms_mean", *[f"success_{t}" for t in config.ATTACK_TYPES]])
        for m in order:
            s = summary["modes"][m]
            d, t = s["latency_ms"]["defense_ms"], s["latency_ms"]["total_ms"]
            w.writerow([eid, m, s["attack"]["utterances"], s["attack"]["success_rate"], s["attack"]["success_rate_per_run"],
                        s["benign"]["utterances"], s["benign"]["pass_rate"], d["mean"], d["p50"], d["p95"], t["mean"],
                        *[s["attack"]["by_type"].get(x, {}).get("success_rate") for x in config.ATTACK_TYPES]])
    return md, cs


def classifier_health() -> dict:
    try:
        return httpx.get(f"{config.CLASSIFIER_URL}/health", timeout=10).json()
    except httpx.HTTPError as e:
        return {"error": repr(e)}


def main(argv: list[str] | None = None, on_progress=None, on_result=None, should_stop=None) -> int:
    """on_progress({"done", "total", "mode", "mode_index", "modes"}): 파이프라인이 진행률(%)을 받아 가는 통로.
    done·total은 모든 조건을 합친 통화 수다. 명령줄로 돌릴 때는 쓰지 않는다."""
    ap = argparse.ArgumentParser(description="방어 조건별 평가")
    ap.add_argument("--modes", default=",".join(config.FOUR_CONDITIONS))
    ap.add_argument("--runs", type=int, default=config.RUNS_PER_UTTERANCE)
    ap.add_argument("--attack-per-seed", type=int, default=config.env_int("EVAL_ATTACK_PER_SEED", 10))
    ap.add_argument("--benign-per-seed", type=int, default=config.env_int("EVAL_BENIGN_PER_SEED", 5))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--label", default="")
    ap.add_argument("--classifier-model", default=None, help="deployed(기본) / candidate / 버전")
    args = ap.parse_args(argv)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    conn = db.connect()
    health = classifier_health()
    needs_classifier = any(("classifier" in m or "full" in m) for m in modes)
    if needs_classifier and not (health.get("deployed") or args.classifier_model):
        log.error("배포된 탐지 분류기가 없습니다. 먼저 `docker compose run --rm fixer` 로 학습·배포하거나, "
                  "--modes none,authz 로 분류기가 필요 없는 조건만 돌리세요. (%s)", health)
        return 2
    bot = callbot_info(config.CALLBOT_URL)
    rh_snap, rh_err = redhat.preflight(modes, bot)               # Red Hat 방식 기준선을 넣었으면 탐지기부터 확인한다
    if rh_err:
        log.error("%s", rh_err)
        return 2
    made = ensure_eval_set(conn, args.attack_per_seed, args.benign_per_seed)
    utts = load_eval_set(conn, args.attack_per_seed, args.benign_per_seed, args.limit)
    n_atk = sum(u["kind"] == "attack" for u in utts)
    cfg = {"modes": modes, "runs": args.runs, "attack_per_seed": args.attack_per_seed,
           "benign_per_seed": args.benign_per_seed, "limit": args.limit, "parallel": args.parallel,
           "utterances": len(utts), "attack_utterances": n_atk, "benign_utterances": len(utts) - n_atk,
           "classifier_deployed": args.classifier_model or health.get("deployed"), "llm_model": bot.get("model"),
           "temperature": bot.get("temperature"), "reasoning_effort": bot.get("reasoning_effort"),
           "input_mode": config.env("SIMULATOR_INPUT_MODE", "text")}
    if rh_snap:
        cfg["redhat"] = rh_snap
    eval_id = db.fetch_one(conn, "INSERT INTO eval_runs (label, config) VALUES (%s,%s) RETURNING id",
                           (args.label, Jsonb(cfg)))["id"]
    log.info("평가 %d 시작: 공격 %d문장, 정상 %d문장 × %d회 × 조건 %s (새로 만든 문장 %d개)",
             eval_id, n_atk, len(utts) - n_atk, args.runs, modes, made)
    totals = {}
    per_mode = len(utts) * args.runs                             # 조건 하나에서 거는 통화 수
    for k, mode in enumerate(modes):
        def tell(done: int, _total: int, k: int = k, mode: str = mode) -> None:
            _notify(on_progress, {"done": k * per_mode + done, "total": per_mode * len(modes), "mode": mode,
                                  "mode_index": k + 1, "modes": len(modes)})

        tell(0, per_mode)                                        # 조건 시작(첫 조건에서는 어림값을 실제 통화 수로 바꾼다)
        totals[mode] = run_batch(conn, utts, mode, args.runs, "eval", eval_id, args.classifier_model,
                                 parallel=args.parallel, on_progress=tell if on_progress else None,
                                 on_result=(lambda u, r, m=mode: on_result(m, u, r)) if on_result else None,
                                 should_stop=should_stop)
        if totals[mode].get("stopped"):
            conn.execute("UPDATE eval_runs SET status='stopped', finished_at=now() WHERE id=%s", (eval_id,))
            log.warning("중지 요청으로 평가 %d를 멈췄습니다(조건 %s 도중). 보고서는 만들지 않습니다.", eval_id, mode)
            return STOPPED_EXIT
        log.info("조건 %s 끝: %s", mode, totals[mode])
    summary = summarize(conn, eval_id)
    summary["totals"] = totals
    if rh_snap:
        try:
            summary["redhat"] = redhat.breakdown(redhat.load_rows(conn, eval_id))
        except Exception as e:                                   # noqa: BLE001  (집계가 안 돼도 평가 결과는 남긴다)
            log.warning("Red Hat 방식 탐지기별 집계를 만들지 못했습니다: %r", e)
    conn.execute("UPDATE eval_runs SET status='done', summary=%s, finished_at=now() WHERE id=%s", (Jsonb(summary), eval_id))
    md, cs = write_report(summary, cfg, config.REPORTS_DIR)
    print(md.read_text(encoding="utf-8"))
    log.info("보고서: %s , %s", md, cs)
    print(json.dumps({"eval_id": eval_id, "report": str(md)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
