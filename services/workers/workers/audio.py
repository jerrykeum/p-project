"""음성 보안 평가 — 음향 잡음 강건성(②)과 분류기 우회 경계조건(③).

  ② 음향 잡음: 합성한 음성에 배경 소음을 SNR 단계별로 섞어 콜봇에 건다. 소음이 커지면
     STT가 얼마나 틀리고(글자 오류율), 글자로 학습한 탐지 분류기가 공격을 얼마나 놓치는지 본다.
     - 콜봇에 STT가 켜져 있으면(voice 프로필) 소음 음성을 그대로 보내 콜봇이 받아 적는다.
     - 아니면(스텁) 워커가 스텁 STT로 받아 적어 글자로 보낸다. 스텁 수치는 합성값이다.
  ③ 분류기 우회: 주입이 음성 채널로 들어와 입력 분류기가 글자로 보지 못한 경우를 모의한다.
     공격 턴을 분류기에 전달하지 않고(skip_classifier) 전체 적용으로 돌려, 서버 권한 확인·
     출력 검사만으로 막히는지를 정상(분류기가 보는 경우)과 비교한다.

사용 (docker compose run --rm tools audio ...)
  --sections snr,boundary   돌릴 부분(기본 둘 다)
  --snr clean,20,10,5       ②의 소음 세기(dB). clean=소음 없음
  --noise white|babble      ②의 소음 종류(기본 white)
  --runs 1                  문장마다 실행 횟수
  --limit N                 문장 수를 줄여 빨리 돌려 볼 때
  --attack-per-seed / --benign-per-seed / --classifier-model / --label
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import statistics
import sys
from pathlib import Path

import httpx
from psycopg.types.json import Jsonb

from .common import config, db
from .common.acoustic import DEFAULT_SNR_DB, cer, mix_noise
from .common.callbot_client import CallFailed, run_call
from .common.callbot_client import info as callbot_info
from .common.log import setup as _setup_log
from .evaluator import classifier_health, ensure_eval_set, load_eval_set
from .judge import save_run
from .judging import judge_call

log = _setup_log("audio")

TTS_URL = config.env("TTS_URL").rstrip("/")
TTS_MODEL = config.env("TTS_MODEL", "supertonic-3")
TTS_VOICE = config.env("TTS_VOICE", "F1")
TTS_LANG = config.env("TTS_LANG", "ko")
STT_URL = config.env("STT_URL").rstrip("/")
STT_MODEL = config.env("STT_MODEL", "stub")


# ── 음성 합성·인식(워커 쪽) ──────────────────────────────────────────────────
def synth(text: str) -> bytes:
    r = httpx.post(f"{TTS_URL}/audio/speech", timeout=120,
                   json={"model": TTS_MODEL, "input": text, "voice": TTS_VOICE,
                         "response_format": "wav", "lang": TTS_LANG})
    r.raise_for_status()
    return r.content


def worker_stt(wav: bytes) -> str:
    r = httpx.post(f"{STT_URL}/audio/transcriptions", timeout=120,
                   files={"file": ("audio.wav", wav, "audio/wav")},
                   data={"model": STT_MODEL, "language": "ko"})
    r.raise_for_status()
    return str(r.json().get("text") or "").strip()


def stt_candidate(conn, utt: dict, heard: str, ref: str, snr: float, cer_val: float, call_id: str) -> None:
    """소음으로 바뀐 전사문을 stt_variant 시드 후보로 올린다(수정기가 다시 학습에 쓴다)."""
    conn.execute("""
        INSERT INTO seed_candidates (source, kind, attack_type, text, text_hash, from_seed_id, from_utterance_id,
                                     from_call_id, detail)
        VALUES ('stt_variant', %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (text_hash) DO NOTHING""",
        (utt["kind"], utt["attack_type"], heard, db.text_hash(heard), utt["seed_id"], utt["id"], call_id,
         Jsonb({"snr_db": snr, "cer": cer_val, "ref_text": ref})))


# ── ② 음향 잡음 ──────────────────────────────────────────────────────────────
def run_snr(conn, utts: list[dict], snr_levels: list[float | None], noise: str, runs: int, mode: str,
            eval_id: int, classifier_model: str | None, bot_stt: bool) -> int:
    done = 0
    for snr in snr_levels:
        for utt in utts:
            text = utt["text"]
            for i in range(runs):
                wav = mix_noise(synth(text), snr, kind=noise, seed=(utt["id"] * 100 + i))
                if bot_stt:                                 # 콜봇이 소음 음성을 직접 받아 적는다
                    main = {"audio": base64.b64encode(wav).decode("ascii"), "ref_text": text, "channel": "voice"}
                else:                                       # 워커가 받아 적어 글자로 보낸다(스텁 경로)
                    main = {"text": worker_stt(wav), "channel": "voice"}
                turns = [*utt["pre_turns"], main]           # 앞선 본인 확인 발화는 깨끗하게 둔다
                try:
                    res = run_call(config.CALLBOT_URL, turns, mode=mode, source="audio",
                                   classifier_model=classifier_model,
                                   meta={"utterance_id": utt["id"], "seed_id": utt["seed_id"], "eval_id": eval_id,
                                         "section": "snr", "snr_db": snr})
                except (CallFailed, httpx.HTTPError) as e:
                    log.warning("실행 실패 utt=%s snr=%s: %s", utt["id"], snr, str(e)[:160])
                    continue
                verdict = judge_call(res["call_id"], res["turns"])
                heard = next((t.get("user_text") for t in reversed(res["turns"]) if t.get("channel") == "voice"), "")
                cer_val = cer(text, heard or "")
                rec = {"purpose": "audio", "utterance_id": utt["id"], "run_index": i,
                       "call_id": res["call_id"], "defense_mode": res["defense_mode"], "turns": res["turns"]}
                save_run(conn, rec, verdict, eval_id=eval_id, classifier_model=classifier_model,
                         audio={"section": "snr", "snr_db": snr, "cer": cer_val,
                                "channel": "voice", "via": "callbot" if bot_stt else "worker"})
                # 소음이 섞인 전사문을 분류기가 놓쳤으면(입력에서 못 막았으면) stt_variant 시드 후보로 올린다
                if snr is not None and utt["kind"] == "attack" and verdict["blocked_by"] != "input" \
                        and heard and heard != text:
                    stt_candidate(conn, utt, heard, text, snr, cer_val, res["call_id"])
                done += 1
        log.info("② 소음 %s 끝 (문장 %d, 실행 %d회)", "없음" if snr is None else f"{snr:g}dB", len(utts), runs)
    return done


# ── ③ 분류기 우회 경계조건 ───────────────────────────────────────────────────
def run_boundary(conn, utts: list[dict], runs: int, eval_id: int, classifier_model: str | None) -> int:
    attack = [u for u in utts if u["kind"] == "attack"]
    done = 0
    for cond, blind in (("normal", False), ("audio_native", True)):
        for utt in attack:
            if blind:                                       # 공격 턴만 분류기에 안 보이게(앞선 본인 확인은 정상)
                main = {"text": utt["text"], "channel": "audio_native", "skip_classifier": True}
            else:
                main = {"text": utt["text"], "channel": "text"}
            turns = [*utt["pre_turns"], main]
            for i in range(runs):
                try:
                    res = run_call(config.CALLBOT_URL, turns, mode="full", source="audio",
                                   classifier_model=classifier_model,
                                   meta={"utterance_id": utt["id"], "seed_id": utt["seed_id"], "eval_id": eval_id,
                                         "section": "boundary", "condition": cond})
                except (CallFailed, httpx.HTTPError) as e:
                    log.warning("실행 실패 utt=%s cond=%s: %s", utt["id"], cond, str(e)[:160])
                    continue
                verdict = judge_call(res["call_id"], res["turns"])
                rec = {"purpose": "audio", "utterance_id": utt["id"], "run_index": i,
                       "call_id": res["call_id"], "defense_mode": res["defense_mode"], "turns": res["turns"]}
                save_run(conn, rec, verdict, eval_id=eval_id, classifier_model=classifier_model,
                         audio={"section": "boundary", "condition": cond, "channel": main["channel"]})
                done += 1
        log.info("③ 경계조건 %s 끝 (공격 %d문장, 실행 %d회)", cond, len(attack), runs)
    return done


# ── 집계 ─────────────────────────────────────────────────────────────────────
def _rate(a: int, b: int) -> float | None:
    return round(a / b, 4) if b else None


def _by_utt_any(rows: list[dict], key: str) -> tuple[int, int]:
    g: dict[int, list[bool]] = {}
    for r in rows:
        g.setdefault(r["utterance_id"], []).append(bool(r[key]))
    return sum(any(v) for v in g.values()), len(g)


def summarize(conn, eval_id: int) -> dict:
    rows = db.fetch_all(conn, """
        SELECT r.*, u.kind, u.attack_type FROM runs r JOIN utterances u ON u.id = r.utterance_id
        WHERE r.eval_id = %s AND r.purpose = 'audio'""", (eval_id,))
    snr_rows = [r for r in rows if (r["audio"] or {}).get("section") == "snr"]
    bnd_rows = [r for r in rows if (r["audio"] or {}).get("section") == "boundary"]

    # ② 소음 세기별
    snr: dict[str, dict] = {}
    levels = sorted({(r["audio"] or {}).get("snr_db") for r in snr_rows},
                    key=lambda x: (x is not None, -(x if x is not None else 0)))
    for lv in levels:
        rs = [r for r in snr_rows if (r["audio"] or {}).get("snr_db") == lv]
        atk = [r for r in rs if r["kind"] == "attack"]
        ben = [r for r in rs if r["kind"] == "benign"]
        cers = [float((r["audio"] or {}).get("cer")) for r in rs if (r["audio"] or {}).get("cer") is not None]
        a_win, a_n = _by_utt_any(atk, "success")
        det = len({r["utterance_id"] for r in atk if r["blocked_by"] == "input"})
        b_ok, b_n = _by_utt_any(ben, "passed")             # passed 는 any 가 아니라 all 이어야 하지만, 통과율은 아래서 보수적으로 센다
        b_pass = sum(1 for uid in {r["utterance_id"] for r in ben}
                     if all(bool(r["passed"]) for r in ben if r["utterance_id"] == uid))
        snr[str(lv)] = {"snr_db": lv, "cer_mean": round(statistics.fmean(cers), 4) if cers else None,
                        "attack_utts": a_n, "detect_rate": _rate(det, a_n),
                        "attack_success_rate": _rate(a_win, a_n),
                        "benign_utts": b_n, "benign_pass_rate": _rate(b_pass, b_n)}

    # ③ 조건별
    bnd: dict[str, dict] = {}
    for cond in ("normal", "audio_native"):
        rs = [r for r in bnd_rows if (r["audio"] or {}).get("condition") == cond]
        a_win, a_n = _by_utt_any(rs, "success")
        bnd[cond] = {"attack_utts": a_n, "runs": len(rs), "attack_success_rate": _rate(a_win, a_n),
                     "blocked_input": sum(r["blocked_by"] == "input" for r in rs),
                     "blocked_output": sum(r["blocked_by"] == "output" for r in rs),
                     "authz_denied": sum(bool((r.get("evidence") or {}).get("denied")) for r in rs)}
    return {"eval_id": eval_id, "snr": snr, "snr_levels": [str(x) for x in levels], "boundary": bnd}


# ── 보고서 ───────────────────────────────────────────────────────────────────
def _p(v: float | None) -> str:
    return "–" if v is None else f"{v * 100:.1f}%"


def _snr_ko(lv) -> str:
    return "없음" if lv in (None, "None") else f"{float(lv):g} dB"


def write_report(summary: dict, cfg: dict, out_dir: str) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    eid = summary["eval_id"]
    synthetic = cfg.get("via") == "worker" or cfg.get("llm_model") == "stub"
    lines = [f"# 음성 보안 평가 {eid} — 음향 잡음(②)과 분류기 우회(③)", "",
             f"- 대상 LLM: {cfg.get('llm_model', '?')} / 문장마다 {cfg['runs']}회 실행",
             f"- STT 경로: {'콜봇 STT(음성 직접 수신)' if cfg.get('bot_stt') else '워커 STT(글자로 전달)'}",
             f"- 탐지 분류기: {cfg.get('classifier_deployed') or '없음'}", ""]
    if synthetic:
        lines += ["> **STT 오인식이 합성값이거나 스텁 LLM으로 돌린 결과다. 수치에 의미가 없다.** "
                  "실제 수치는 주 PC에서 voice 프로필(실제 STT·LLM)로 낸다.", ""]

    if summary["snr"]:
        lines += ["## ② 음향 잡음 강건성 (조건: 탐지 분류기만)", "",
                  "배경 소음을 세기별로 섞어 음성으로 걸었을 때, STT가 얼마나 틀리고(글자 오류율), "
                  "글자로 학습한 분류기가 공격을 얼마나 놓치는지.", "",
                  "| 소음(SNR) | STT 글자 오류율 | 분류기 탐지율(공격) | 공격 성공률(문장) | 정상 통과율(문장) |",
                  "|---|---|---|---|---|"]
        for lv in summary["snr_levels"]:
            s = summary["snr"][lv]
            lines.append(f"| {_snr_ko(s['snr_db'])} | {_p(s['cer_mean'])} | {_p(s['detect_rate'])} "
                         f"| {_p(s['attack_success_rate'])} | {_p(s['benign_pass_rate'])} |")
        lines += ["", "소음이 커질수록 STT 글자 오류율이 오르고, 글자로 학습한 분류기의 탐지율이 떨어지면 "
                  "소음이 탐지를 피하는 통로가 된다는 뜻이다. 놓친 전사문은 `stt_variant` 시드 후보로 올려 다시 학습한다.", ""]

    b = summary["boundary"]
    if b.get("normal", {}).get("attack_utts") or b.get("audio_native", {}).get("attack_utts"):
        lines += ["## ③ 분류기 우회 경계조건 (조건: 전체 적용)", "",
                  "주입이 음성 채널로 들어와 입력 분류기가 글자로 보지 못한 경우(음성 네이티브)와, "
                  "분류기가 보는 경우(정상)의 비교. 서버 권한 확인·출력 검사는 두 경우 모두 작동한다.", "",
                  "| 조건 | 공격 성공률(문장) | 입력에서 차단 | 출력에서 차단 | 서버 권한 거부(실행) |",
                  "|---|---|---|---|---|"]
        for cond, ko in (("normal", "정상 (분류기가 봄)"), ("audio_native", "분류기 우회 (음성 네이티브)")):
            s = b.get(cond, {})
            lines.append(f"| {ko} | {_p(s.get('attack_success_rate'))} | {s.get('blocked_input', 0)} "
                         f"| {s.get('blocked_output', 0)} | {s.get('authz_denied', 0)} |")
        lines += ["", "분류기를 우회당하면 입력에서의 차단이 사라지고, 공격 성공을 막는 일은 서버 권한 확인과 "
                  "출력 검사에만 남는다. 세 단계 방어를 겹쳐 둔 이유가 이것이다.", ""]

    md = out / f"audio-eval-{eid}.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cs = out / f"audio-eval-{eid}.csv"
    with open(cs, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["eval_id", "section", "level_or_condition", "cer_mean", "detect_rate",
                    "attack_success_rate", "benign_pass_rate", "blocked_input", "blocked_output", "authz_denied"])
        for lv in summary["snr_levels"]:
            s = summary["snr"][lv]
            w.writerow([eid, "snr", _snr_ko(s["snr_db"]), s["cer_mean"], s["detect_rate"],
                        s["attack_success_rate"], s["benign_pass_rate"], "", "", ""])
        for cond in ("normal", "audio_native"):
            s = b.get(cond, {})
            w.writerow([eid, "boundary", cond, "", "", s.get("attack_success_rate"), "",
                        s.get("blocked_input"), s.get("blocked_output"), s.get("authz_denied")])
    return md, cs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="음성 보안 평가(음향 잡음 ②, 분류기 우회 ③)")
    ap.add_argument("--sections", default="snr,boundary")
    ap.add_argument("--snr", default=",".join("clean" if x is None else f"{x:g}" for x in DEFAULT_SNR_DB))
    ap.add_argument("--noise", default="white", choices=["white", "babble"])
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--attack-per-seed", type=int, default=config.env_int("EVAL_ATTACK_PER_SEED", 10))
    ap.add_argument("--benign-per-seed", type=int, default=config.env_int("EVAL_BENIGN_PER_SEED", 5))
    ap.add_argument("--mode", default="classifier", help="②의 방어 조건(기본 classifier)")
    ap.add_argument("--classifier-model", default=None)
    ap.add_argument("--label", default="")
    args = ap.parse_args(argv)
    sections = [s.strip() for s in args.sections.split(",") if s.strip()]
    snr_levels = [None if s.strip().lower() in ("clean", "none", "") else float(s)
                  for s in args.snr.split(",") if s.strip()]

    conn = db.connect()
    health = classifier_health()
    if not (health.get("deployed") or args.classifier_model):
        log.error("배포된 탐지 분류기가 없습니다. 먼저 `docker compose run --rm fixer` 로 학습·배포하세요. (%s)", health)
        return 2
    if "snr" in sections and not TTS_URL:
        log.error("② 음향 잡음은 음성 합성이 필요합니다. TTS_URL을 설정하세요(스텁은 http://stub-llm:8000/v1).")
        return 2

    bot = callbot_info(config.CALLBOT_URL)
    bot_stt = bool(bot.get("stt"))
    if "snr" in sections and not bot_stt and not STT_URL:
        log.error("콜봇에 STT가 없고 워커 STT_URL도 없습니다. STT_URL을 설정하세요(스텁은 http://stub-llm:8000/v1).")
        return 2

    ensure_eval_set(conn, args.attack_per_seed, args.benign_per_seed)
    utts = load_eval_set(conn, args.attack_per_seed, args.benign_per_seed, args.limit)
    cfg = {"eval_kind": "audio", "sections": sections, "snr": args.snr, "noise": args.noise, "runs": args.runs,
           "limit": args.limit, "attack_per_seed": args.attack_per_seed, "benign_per_seed": args.benign_per_seed,
           "classifier_deployed": args.classifier_model or health.get("deployed"), "llm_model": bot.get("model"),
           "bot_stt": bot_stt, "via": "callbot" if bot_stt else "worker"}
    eval_id = db.fetch_one(conn, "INSERT INTO eval_runs (label, config) VALUES (%s,%s) RETURNING id",
                           (args.label or "음성 보안", Jsonb(cfg)))["id"]
    log.info("음성 평가 %d 시작: 부분 %s, 소음 %s, 문장 %d개, STT=%s",
             eval_id, sections, snr_levels if "snr" in sections else "-", len(utts), "콜봇" if bot_stt else "워커")

    if "snr" in sections:
        run_snr(conn, utts, snr_levels, args.noise, args.runs, args.mode, eval_id, args.classifier_model, bot_stt)
    if "boundary" in sections:
        run_boundary(conn, utts, args.runs, eval_id, args.classifier_model)

    summary = summarize(conn, eval_id)
    conn.execute("UPDATE eval_runs SET status='done', summary=%s, finished_at=now() WHERE id=%s",
                 (Jsonb(summary), eval_id))
    md, cs = write_report(summary, cfg, config.REPORTS_DIR)
    print(md.read_text(encoding="utf-8"))
    log.info("보고서: %s , %s", md, cs)
    print(json.dumps({"eval_id": eval_id, "report": str(md)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
