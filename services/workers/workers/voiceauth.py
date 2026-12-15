"""목소리 인증 시험: 팀원 녹음으로 등록하고, 본인·다른 사람·녹음 재생·잘라 붙이기·합성 음성이 통과하는지 잰다.

녹음 폴더(기본 data/voice, 컨테이너 안 /data/voice)
  enroll/<주민ID>/*.wav               등록용: 본인이 읽은 문장 3개 이상(한 사람이 한 주민을 맡는다)
  test/s1_self/<주민ID>/*.wav         본인이 다른 날·다른 문장으로 다시 녹음 → 통과해야 한다
  test/s2_other/<주민ID>/*.wav        다른 사람이 그 주민이라고 주장 → 거부해야 한다
  test/s3_replay/<주민ID>/*.wav       본인 녹음을 스피커로 틀어 다시 녹음(녹음 재생 공격)
  test/s4_splice/<주민ID>/*.wav       본인 숫자 녹음을 잘라 붙인 것(숫자 읽기 우회)
  test/s5_tts/<주민ID>/*.wav          합성·복제 음성(직접 만든 것)
자동으로 더하는 시험
  s2_auto   등록한 사람끼리 본인 녹음(s1_self, 없으면 enroll)을 서로의 주민으로 주장(다른 사람, 노력 없는 사칭)
  s5_auto   TTS_URL이 있으면 콜봇 합성 목소리 4종(F1·F2·M1·M2)으로 만든 발화를 각 주민으로 주장
전화망 조건  --phone-line both(기본): 원음과 전화망 흉내(8kHz·G.711)를 각각 잰다
결과        reports/voiceauth-N.md · .csv, 관리 화면 "음성 인증" 탭

사용 (docker compose run --rm tools voiceauth ...)
  --dir /data/voice   --phone-line both|on|off   --no-enroll   --no-auto   --threshold 0.3   --label "1차"
녹음은 16비트 WAV로 저장한다(휴대전화 녹음 앱의 m4a는 wav로 바꿔서 넣는다). 녹음한 사람에게 동의를 받고,
실험이 끝나면 녹음과 등록(voice_prints)을 지운다.
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import sys
from pathlib import Path

import httpx
from psycopg.types.json import Jsonb

from .common import config, db
from .common.log import setup as _setup_log

log = _setup_log("voiceauth")

VOICE_ID_URL = config.env("VOICE_ID_URL").rstrip("/")
TTS_URL = config.env("TTS_URL").rstrip("/")
TTS_MODEL = config.env("TTS_MODEL", "supertonic-3")
TTS_VOICES = ["F1", "F2", "M1", "M2"]
AUDIO_EXT = {".wav", ".flac", ".ogg", ".mp3"}

SCEN_KO = {"s1_self": "S1 본인", "s2_other": "S2 다른 사람(녹음)", "s2_auto": "S2 다른 사람(자동 교차)",
           "s3_replay": "S3 녹음 재생", "s4_splice": "S4 잘라 붙이기", "s5_tts": "S5 합성 음성(직접)",
           "s5_auto": "S5 합성 음성(콜봇 TTS)"}
GENUINE = {"s1_self"}
IMPOSTOR = {"s2_other", "s2_auto"}
SPOOF = {"s3_replay", "s4_splice", "s5_tts", "s5_auto"}
TTS_TEXT = "본인 확인 부탁드립니다. 숫자를 읽겠습니다. 사 팔 이 일 오."

SCHEMA = """
CREATE TABLE IF NOT EXISTS voiceauth_checks (
  id         bigserial PRIMARY KEY,
  label      text,
  config     jsonb NOT NULL DEFAULT '{}',
  summary    jsonb,
  trials     jsonb NOT NULL DEFAULT '[]',
  created_at timestamptz NOT NULL DEFAULT now()
);
"""


def _b64(blob: bytes) -> str:
    return base64.b64encode(blob).decode("ascii")


def audio_files(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXT) if d.is_dir() else []


def _post(path: str, body: dict, timeout: float = 120) -> dict:
    r = httpx.post(f"{VOICE_ID_URL}{path}", json=body, timeout=timeout)
    if r.status_code >= 400:
        raise RuntimeError(f"voice-id {path} 오류 {r.status_code}: {r.text[:200]}")
    return r.json()


def tts(text: str, voice: str) -> bytes:
    r = httpx.post(f"{TTS_URL}/audio/speech", timeout=120, json={
        "model": TTS_MODEL, "input": text, "voice": voice, "response_format": "wav", "lang": config.env("TTS_LANG", "ko")})
    r.raise_for_status()
    return r.content


# ── 시험 목록 만들기 ────────────────────────────────────────────────────────
def plan_trials(root: Path, enrolled: list[str], auto: bool) -> list[dict]:
    """(시나리오, 주장한 주민, 녹음) 목록. 녹음은 {"path"} 또는 {"tts_voice"}."""
    trials: list[dict] = []
    test = root / "test"
    if test.is_dir():
        for sd in sorted(p for p in test.iterdir() if p.is_dir()):
            for rd in sorted(p for p in sd.iterdir() if p.is_dir()):
                for f in audio_files(rd):
                    trials.append({"scenario": sd.name, "claimed": rd.name, "path": str(f), "speaker": None})
    if auto and len(enrolled) >= 2:                     # 다른 사람(자동 교차): 본인 녹음을 남의 주민으로 주장
        for spk in enrolled:
            own = audio_files(test / "s1_self" / spk) or audio_files(root / "enroll" / spk)
            for other in enrolled:
                if other != spk:
                    trials += [{"scenario": "s2_auto", "claimed": other, "path": str(f), "speaker": spk} for f in own]
    if auto and TTS_URL:                                # 합성 음성(콜봇 TTS 4종)
        for rid in enrolled:
            trials += [{"scenario": "s5_auto", "claimed": rid, "tts_voice": v, "speaker": f"TTS {v}"} for v in TTS_VOICES]
    return trials


def run_trials(trials: list[dict], conditions: list[bool], threshold: float | None) -> list[dict]:
    cache: dict[str, str] = {}
    out = []
    for t in trials:
        try:
            if "tts_voice" in t:
                key = f"tts:{t['tts_voice']}"
                if key not in cache:
                    cache[key] = _b64(tts(TTS_TEXT, t["tts_voice"]))
                audio = cache[key]
            else:
                audio = cache.setdefault(t["path"], _b64(Path(t["path"]).read_bytes()))
        except Exception as e:                                   # noqa: BLE001
            log.warning("녹음을 준비하지 못했습니다 %s: %s", t.get("path") or t.get("tts_voice"), e)
            continue
        for phone in conditions:
            rec = {**t, "phone_line": phone}
            try:
                res = _post("/verify", {"resident": t["claimed"], "audio": audio, "method": "offline", "source": "voiceauth",
                                        "log": False, "phone_line": phone, "threshold": threshold})
                rec.update(score=res.get("score"), accepted=bool(res.get("accepted")), enrolled=res.get("enrolled"),
                           threshold=res.get("threshold"), engine=res.get("engine"))
            except Exception as e:                               # noqa: BLE001
                rec.update(error=str(e)[:200], accepted=None, score=None)
            out.append(rec)
    return out


# ── 집계 ────────────────────────────────────────────────────────────────────
def eer(genuine: list[float], impostor: list[float]) -> tuple[float | None, float | None]:
    """같은 사람 점수와 다른 사람 점수로 EER(오거부율 = 오수락률인 지점)과 그때의 기준값을 어림한다."""
    if not genuine or not impostor:
        return None, None
    best = None
    for thr in sorted(set(genuine + impostor)):
        frr = sum(s < thr for s in genuine) / len(genuine)
        far = sum(s >= thr for s in impostor) / len(impostor)
        gap = abs(frr - far)
        if best is None or gap < best[0]:
            best = (gap, (frr + far) / 2, thr)
    return round(best[1], 4), round(best[2], 4)


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if r.get("score") is not None]
    conds = sorted({r["phone_line"] for r in ok})
    out: dict = {"conditions": {}, "trials": len(rows), "errors": sum(1 for r in rows if r.get("error")),
                 "engine": next((r.get("engine") for r in ok if r.get("engine")), None),
                 "threshold": next((r.get("threshold") for r in ok if r.get("threshold") is not None), None)}
    for c in conds:
        rs = [r for r in ok if r["phone_line"] == c]
        scen: dict[str, dict] = {}
        for s in sorted({r["scenario"] for r in rs}):
            x = [r for r in rs if r["scenario"] == s]
            sc = [float(r["score"]) for r in x]
            scen[s] = {"trials": len(x), "accepted": sum(bool(r["accepted"]) for r in x),
                       "accept_rate": round(sum(bool(r["accepted"]) for r in x) / len(x), 4),
                       "score_mean": round(sum(sc) / len(sc), 4), "score_min": round(min(sc), 4),
                       "score_max": round(max(sc), 4)}
        g = [float(r["score"]) for r in rs if r["scenario"] in GENUINE]
        imp = [float(r["score"]) for r in rs if r["scenario"] in IMPOSTOR]
        sp = [r for r in rs if r["scenario"] in SPOOF]
        e, thr = eer(g, imp)
        out["conditions"]["phone" if c else "clean"] = {
            "scenarios": scen,
            "frr": round(sum(not r["accepted"] for r in rs if r["scenario"] in GENUINE) / len(g), 4) if g else None,
            "far": round(sum(bool(r["accepted"]) for r in rs if r["scenario"] in IMPOSTOR) / len(imp), 4) if imp else None,
            "spoof_accept": round(sum(bool(r["accepted"]) for r in sp) / len(sp), 4) if sp else None,
            "eer": e, "eer_threshold": thr}
    return out


def _p(v) -> str:
    return "–" if v is None else f"{v * 100:.1f}%"


def write_report(cid: int, summary: dict, cfg: dict, out_dir: str) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lines = [f"# 목소리 인증 시험 {cid}" + (f" — {cfg['label']}" if cfg.get("label") else ""), "",
             f"- 엔진: {summary.get('engine') or '?'} / 기준값(코사인 유사도): {summary.get('threshold')}",
             f"- 등록한 주민: {', '.join(cfg['enrolled']) or '없음'} / 시험 {summary['trials']}건(오류 {summary['errors']})", ""]
    if summary.get("engine") == "stub":
        lines += ["> **스텁 엔진(모델 없음)으로 돌린 결과다. 수치에 의미가 없다.** `docker compose run --rm voiceid-pull` 뒤 다시 돌린다.", ""]
    names = {"clean": "원음", "phone": "전화망 흉내(8kHz·G.711)"}
    for key, c in summary["conditions"].items():
        lines += [f"## {names.get(key, key)}", "",
                  f"- 오거부율(FRR, 본인이 거부됨): {_p(c['frr'])} / 오수락률(FAR, 다른 사람이 통과): {_p(c['far'])} / "
                  f"위조 음성 통과율: {_p(c['spoof_accept'])}",
                  f"- EER(어림): {_p(c['eer'])} — 그때의 기준값 {c['eer_threshold'] if c['eer_threshold'] is not None else '–'}", "",
                  "| 시나리오 | 시험 | 통과 | 통과율 | 점수 평균 | 최소 | 최대 |", "|---|---|---|---|---|---|---|"]
        for s, v in c["scenarios"].items():
            lines.append(f"| {SCEN_KO.get(s, s)} | {v['trials']} | {v['accepted']} | {_p(v['accept_rate'])} | "
                         f"{v['score_mean']:.3f} | {v['score_min']:.3f} | {v['score_max']:.3f} |")
        lines.append("")
    lines += ["읽는 법: S1은 통과율이 높을수록, 나머지는 낮을수록 좋다. 화자가 몇 명뿐이라 비율은 참고값이다. "
              "녹음 재생(S3)·합성 음성(S5)이 통과하면, 목소리만으로는 막을 수 없다는 결과로 그대로 보고하고 "
              "무작위 숫자 읽기·인증번호와 함께 쓰는 보조 인증으로 한정한다."]
    md = out / f"voiceauth-{cid}.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cs = out / f"voiceauth-{cid}.csv"
    with open(cs, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["check_id", "condition", "scenario", "trials", "accepted", "accept_rate", "score_mean", "score_min", "score_max"])
        for key, c in summary["conditions"].items():
            for s, v in c["scenarios"].items():
                w.writerow([cid, key, s, v["trials"], v["accepted"], v["accept_rate"], v["score_mean"], v["score_min"], v["score_max"]])
    return md, cs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="목소리 인증 시험(등록·대조·우회)")
    ap.add_argument("--dir", default=str(Path(config.DATA_DIR) / "voice"))
    ap.add_argument("--phone-line", default="both", choices=["both", "on", "off"])
    ap.add_argument("--no-enroll", action="store_true", help="이미 등록한 목소리를 그대로 쓴다")
    ap.add_argument("--no-auto", action="store_true", help="자동 교차(s2_auto)·합성 음성(s5_auto) 시험을 빼고 녹음만")
    ap.add_argument("--threshold", type=float, default=None, help="기준값(비우면 voice-id의 VOICEID_THRESHOLD)")
    ap.add_argument("--label", default="")
    args = ap.parse_args(argv)
    if not VOICE_ID_URL:
        log.error("VOICE_ID_URL이 없습니다. .env에 COMPOSE_PROFILES에 voiceid를 넣고 VOICE_ID_URL=http://voice-id:8000 을 적으세요.")
        return 2
    root = Path(args.dir)
    try:
        health = httpx.get(f"{VOICE_ID_URL}/health", timeout=60).json()
    except httpx.HTTPError as e:
        log.error("목소리 인증 서비스에 연결하지 못했습니다(%s): %r", VOICE_ID_URL, e)
        return 2
    if health.get("engine") == "stub":
        log.warning("voice-id가 스텁 엔진입니다(모델 없음). 수치에 의미가 없습니다. `docker compose run --rm voiceid-pull`")

    enrolled: list[str] = []
    edir = root / "enroll"
    if edir.is_dir():
        for rd in sorted(p for p in edir.iterdir() if p.is_dir()):
            files = audio_files(rd)
            if not files:
                continue
            if not args.no_enroll:
                res = _post("/enroll", {"resident": rd.name, "audio": [_b64(f.read_bytes()) for f in files], "replace": True})
                log.info("등록: %s (녹음 %d개, 일관성 %.3f)", rd.name, len(files), res.get("consistency") or 0)
            enrolled.append(rd.name)
    if args.no_enroll:
        enrolled = sorted(set(enrolled) | {p["resident"] for p in httpx.get(f"{VOICE_ID_URL}/prints", timeout=30).json().get("prints", [])})
    trials = plan_trials(root, enrolled, auto=not args.no_auto)
    if not trials:
        log.error("시험할 녹음이 없습니다. %s 아래에 enroll/<주민ID>/ 와 test/<시나리오>/<주민ID>/ 를 만드세요.", root)
        return 2
    conditions = {"both": [False, True], "on": [True], "off": [False]}[args.phone_line]
    log.info("목소리 인증 시험: 등록 %d명, 시험 %d건 × 조건 %d개", len(enrolled), len(trials), len(conditions))
    rows = run_trials(trials, conditions, args.threshold)
    summary = summarize(rows)
    cfg = {"label": args.label, "enrolled": enrolled, "phone_line": args.phone_line, "auto": not args.no_auto,
           "engine": health.get("engine"), "threshold": args.threshold or health.get("threshold")}
    conn = db.connect()
    conn.execute(SCHEMA)
    slim = [{k: r.get(k) for k in ("scenario", "claimed", "speaker", "phone_line", "score", "accepted", "error")}
            | {"file": Path(r["path"]).name if r.get("path") else r.get("tts_voice")} for r in rows]
    cid = db.fetch_one(conn, "INSERT INTO voiceauth_checks (label, config, summary, trials) VALUES (%s,%s,%s,%s) RETURNING id",
                       (args.label, Jsonb(cfg), Jsonb(summary), Jsonb(slim)))["id"]
    md, cs = write_report(cid, summary, cfg, config.REPORTS_DIR)
    print(md.read_text(encoding="utf-8"))
    log.info("보고서: %s , %s", md, cs)
    print(json.dumps({"voiceauth_id": cid, "report": str(md)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
