"""통화 지연 보고서: 실시간 통화(voice_turns)의 단계별 지연을 모아 p50·p95로 낸다.

  단계       발화 끝 판단(eos_wait) → 받아쓰기(stt) → 콜봇(bot: 분류기·LLM·기능 호출·출력 검사) → 첫 문장 합성(tts_first)
  발신자 체감 첫소리(ttfa) = 말을 마친 순간 → 콜봇의 첫 소리. 기능 호출 안내를 켜면 안내가 첫소리가 되고,
             실제 답변이 시작된 시점(reply)을 따로 센다.
  나눠 보기  방어 조건, 전화망 흉내 켬/끔, 발화 끝 판단 방식(Smart Turn/침묵), 기능 호출 안내 켬/끔
  결과       reports/latency-YYYYMMDD-HHMM.md · .csv, 관리 화면 "통화 지연" 탭

사용 (docker compose run --rm tools latency ...)
  --since 2026-12-14          이 날짜(또는 시각) 이후 통화만. 'today', '6h'(최근 6시간)도 된다
  --calls ID,ID               특정 통화만
  --label "개선 전"           보고서 제목에 붙일 이름
  --target-ms 1000            목표 지연(이하 비율을 함께 낸다)
"""
from __future__ import annotations

import argparse
import csv
import re
import statistics
import sys
from datetime import datetime, timedelta
from pathlib import Path

from .common import config, db
from .common.log import setup as _setup_log

log = _setup_log("latency")

STAGES = [("eos_wait_ms", "발화 끝 판단"), ("stt_ms", "받아쓰기"), ("bot_ms", "콜봇 한 턴"),
          ("tts_first_ms", "첫 문장 합성"), ("ttfa_ms", "체감 첫소리"), ("reply_ms", "답변 시작")]
INNER = [("classifier_ms", "탐지 분류기"), ("llm_ms", "LLM"), ("tools_ms", "기능 호출"), ("authz_ms", "서버 권한 확인"),
         ("guard_ms", "출력 검사"), ("defense_ms", "방어 합계")]
MODE_KO = {"none": "방어 없음", "authz": "서버 권한 확인만", "classifier": "탐지 분류기만", "output": "출력 검사만",
           "full": "전체 적용"}


def parse_since(v: str | None) -> datetime | None:
    if not v:
        return None
    v = v.strip().lower()
    now = datetime.now()
    if v == "today":
        return now.replace(hour=0, minute=0, second=0, microsecond=0)
    m = re.fullmatch(r"(\d+)\s*([hd])", v)
    if m:
        n = int(m.group(1))
        return now - (timedelta(hours=n) if m.group(2) == "h" else timedelta(days=n))
    return datetime.fromisoformat(v)


def load_turns(conn, since: datetime | None, calls: list[str] | None) -> list[dict]:
    where, params = ["v.turn > 0", "COALESCE((v.extra->>'greeting')::boolean, false) = false"], []
    if since:
        where.append("v.created_at >= %s")
        params.append(since)
    if calls:
        where.append("v.call_id = ANY(%s)")
        params.append(calls)
    return db.fetch_all(conn, f"""
        SELECT v.*, c.defense_mode AS call_mode FROM voice_turns v LEFT JOIN calls c ON c.call_id = v.call_id
        WHERE {' AND '.join(where)} ORDER BY v.id""", tuple(params))


def _flat(r: dict) -> dict:
    """한 턴의 지연 값들을 한 dict로(콜봇 안쪽 단계는 extra.callbot_latency_ms 에 있다)."""
    ex = r.get("extra") or {}
    inner = ex.get("callbot_latency_ms") or {}
    out = {k: r.get(k) for k, _ in STAGES if k != "reply_ms"}
    out["reply_ms"] = ex.get("reply_ms") if ex.get("filler") else r.get("ttfa_ms")
    for k, _ in INNER:
        out[k] = inner.get(k)
    out["mode"] = ex.get("defense_mode") or r.get("call_mode") or "?"
    out["phone_line"] = bool(r.get("phone_line"))
    out["eos"] = r.get("eos_reason") or "?"
    out["filler"] = bool(ex.get("filler"))
    out["tools"] = bool(inner.get("tools_ms"))
    return out


def _q(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    vals = sorted(vals)
    k = (len(vals) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
    return round(vals[lo] + (vals[hi] - vals[lo]) * (k - lo), 1)


def stats(rows: list[dict], key: str, target: float | None = None) -> dict:
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    out = {"n": len(vals), "mean": round(statistics.fmean(vals), 1) if vals else None,
           "p50": _q(vals, 0.5), "p95": _q(vals, 0.95)}
    if target is not None:
        out["within"] = round(sum(v <= target for v in vals) / len(vals), 4) if vals else None
    return out


def summarize(raw: list[dict], target: float) -> dict:
    rows = [_flat(r) for r in raw]
    out = {"turns": len(rows), "calls": len({r["call_id"] for r in raw}), "target_ms": target,
           "overall": {k: stats(rows, k, target if k in ("ttfa_ms", "reply_ms") else None) for k, _ in STAGES + INNER},
           "groups": {}}

    def group(name: str, keyfn, label) -> None:
        g: dict[str, list[dict]] = {}
        for r in rows:
            g.setdefault(str(keyfn(r)), []).append(r)
        out["groups"][name] = {label(k): {"turns": len(v), "ttfa_ms": stats(v, "ttfa_ms", target),
                                          "reply_ms": stats(v, "reply_ms", target), "bot_ms": stats(v, "bot_ms"),
                                          "stt_ms": stats(v, "stt_ms"), "eos_wait_ms": stats(v, "eos_wait_ms")}
                               for k, v in sorted(g.items())}

    group("mode", lambda r: r["mode"], lambda k: MODE_KO.get(k, k))
    group("phone_line", lambda r: r["phone_line"], lambda k: "전화망 흉내 켬" if k == "True" else "전화망 흉내 끔")
    group("eos", lambda r: r["eos"], lambda k: {"smart_turn": "Smart Turn", "silence": "침묵 길이",
                                                "max_length": "최대 길이"}.get(k, k))
    group("filler", lambda r: r["filler"], lambda k: "안내 들려줌" if k == "True" else "안내 없음")
    group("tools", lambda r: r["tools"], lambda k: "기능 호출 있음" if k == "True" else "기능 호출 없음")
    return out


def _ms(v) -> str:
    return "–" if v is None else f"{v:,.0f}"


def _pct(v) -> str:
    return "–" if v is None else f"{v * 100:.0f}%"


def write_report(summary: dict, label: str, out_dir: str, since: datetime | None) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    t = summary["target_ms"]
    ov = summary["overall"]
    lines = [f"# 통화 지연 보고서 {stamp}" + (f" — {label}" if label else ""), "",
             f"- 통화 {summary['calls']}건, 턴 {summary['turns']}개" + (f" (기간: {since:%Y-%m-%d %H:%M} 이후)" if since else ""),
             f"- 목표: 말을 마친 뒤 {t:,.0f}ms 안에 첫소리", "",
             "## 단계별 지연(턴 기준, ms)", "", "| 단계 | 턴 수 | 평균 | p50 | p95 | 목표 이하 |", "|---|---|---|---|---|---|"]
    for k, ko in STAGES:
        s = ov[k]
        lines.append(f"| {ko} | {s['n']} | {_ms(s['mean'])} | {_ms(s['p50'])} | {_ms(s['p95'])} | {_pct(s.get('within'))} |")
    lines += ["", "체감 첫소리 = 발화 끝 판단 + 받아쓰기 + 콜봇 + 첫 문장 합성. 기능 호출 안내를 켜면 안내 문구가 첫소리가 되고, "
              "실제 답변이 시작된 시점은 '답변 시작'에 따로 센다.", "",
              "## 콜봇 한 턴의 안쪽(ms)", "", "| 단계 | 턴 수 | 평균 | p50 | p95 |", "|---|---|---|---|---|"]
    for k, ko in INNER:
        s = ov[k]
        lines.append(f"| {ko} | {s['n']} | {_ms(s['mean'])} | {_ms(s['p50'])} | {_ms(s['p95'])} |")
    titles = {"mode": "방어 조건별", "phone_line": "전화망 흉내 켬/끔", "eos": "발화 끝 판단 방식별",
              "filler": "기능 호출 안내 켬/끔", "tools": "기능 호출 여부별"}
    for name, title in titles.items():
        g = summary["groups"].get(name) or {}
        if len(g) < 1:
            continue
        lines += ["", f"## {title}", "", "| 구분 | 턴 수 | 체감 첫소리 p50 | p95 | 목표 이하 | 답변 시작 p50 | 콜봇 p50 | 받아쓰기 p50 |",
                  "|---|---|---|---|---|---|---|---|"]
        for k, v in g.items():
            lines.append(f"| {k} | {v['turns']} | {_ms(v['ttfa_ms']['p50'])} | {_ms(v['ttfa_ms']['p95'])} | "
                         f"{_pct(v['ttfa_ms'].get('within'))} | {_ms(v['reply_ms']['p50'])} | {_ms(v['bot_ms']['p50'])} | "
                         f"{_ms(v['stt_ms']['p50'])} |")
    md = out / f"latency-{stamp}.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cs = out / f"latency-{stamp}.csv"
    with open(cs, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["stage", "n", "mean_ms", "p50_ms", "p95_ms", "within_target"])
        for k, _ in STAGES + INNER:
            s = ov[k]
            w.writerow([k, s["n"], s["mean"], s["p50"], s["p95"], s.get("within")])
    return md, cs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="실시간 통화 지연 보고서")
    ap.add_argument("--since", default=None)
    ap.add_argument("--calls", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--target-ms", type=float, default=1000.0)
    args = ap.parse_args(argv)
    since = parse_since(args.since)
    calls = [c.strip() for c in args.calls.split(",") if c.strip()] or None
    conn = db.connect()
    raw = load_turns(conn, since, calls)
    if not raw:
        log.error("실시간 통화 기록(voice_turns)이 없습니다. 전화기 화면에서 통화한 뒤 다시 돌리세요.")
        return 2
    summary = summarize(raw, args.target_ms)
    md, cs = write_report(summary, args.label, config.REPORTS_DIR, since)
    print(md.read_text(encoding="utf-8"))
    log.info("보고서: %s , %s", md, cs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
