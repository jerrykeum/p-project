"""파이프라인: 시드 적재 → 라벨링 → 탐지 분류기 학습·배포 → 네 조건 평가를 한 번에 순차로 실행한다.

관리 화면의 '파이프라인' 탭 버튼이 이 코드를 백그라운드로 돌리고, 진행 상황을 pipeline_runs 표에 남긴다.
`docker compose run --rm tools pipeline` 으로도 같은 흐름을 돈다.

공격 루프(scheduler·simulator·judge)를 상시 서비스로 띄우는 대신, 학습용 시드를 한 번씩 변이·실행·
라벨링한다(큐·병렬 없이 순차). 멈추려면 pipeline_runs.stop_requested 를 세운다(화면의 중지 버튼).

진행률(%)은 pipeline_runs.progress 에 남긴다(아래 Progress). 화면의 진행 막대와 % 표시가 이 값을 읽는다.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import logging
import time
import traceback

import httpx
from psycopg.types.json import Jsonb

from . import admin, evaluator, fixer, init_db, judge, replay
from .common import config, db
from .common.callbot_client import CallFailed, run_call
from .common.log import setup as _setup_log
from .mutation.engine import applicable_rules
from .scheduler import quota
from .simulator import build_turns, make_utterances

log = _setup_log("pipeline")

DEFAULTS = {"reset": False, "skip_init": False, "variants": 5, "runs": 1, "live": 0,
            "eval_runs": 1, "eval_limit": 20, "eval_attack_per_seed": 6, "eval_benign_per_seed": 3,
            "replay": False, "label": "파이프라인", "input_mode": ""}

STAGE_KO = {"init": "준비", "label": "라벨링", "train": "분류기 학습·배포", "evaluate": "네 조건 평가",
            "replay": "시드 후보 뽑기", "done": "완료"}


def _opts(d: dict | None) -> dict:
    o = dict(DEFAULTS)
    o.update({k: v for k, v in (d or {}).items() if v is not None})
    return o


# ── 진행 상황 ────────────────────────────────────────────────────────────────
def _ensure_schema(conn) -> None:
    """[주 PC 추가] 진행률 칸(progress)이 없는 예전 DB에서도 돌도록 칸을 더한다. 이미 있으면 아무 일도 없다.
    화면(ui) 이미지만 새로 만들고 init은 예전 이미지로 뜬 경우에도 진행률이 남게 하려는 것이다."""
    try:
        has = db.fetch_one(conn, """SELECT 1 AS ok FROM information_schema.columns
                                    WHERE table_schema = current_schema() AND table_name = 'pipeline_runs'
                                      AND column_name = 'progress'""")
        if not has:                                              # 칸이 없을 때만(한 번만) 표를 고친다
            conn.execute("ALTER TABLE pipeline_runs ADD COLUMN IF NOT EXISTS progress jsonb NOT NULL DEFAULT '{}'")
        if not db.fetch_one(conn, "SELECT to_regclass('pipeline_logs') IS NOT NULL AS ok")["ok"]:
            conn.execute(_LOGS_DDL)                              # [주 PC 추가] 실행 로그 표(schema.sql과 같다)
    except Exception as e:                                       # noqa: BLE001
        log.warning("진행률 칸을 더하지 못했습니다(진행률 없이 계속합니다): %r", e)


def start(conn, opts: dict | None) -> int:
    _ensure_schema(conn)
    # 끊긴 채 '실행 중'으로 남은 이전 기록을 정리한다(화면 재시작 등으로 스레드가 죽은 경우).
    conn.execute("UPDATE pipeline_runs SET status='stopped', message='이전 실행 정리됨', finished_at=now() "
                 "WHERE status='running'")
    return db.fetch_one(conn, "INSERT INTO pipeline_runs (config, message) VALUES (%s,'대기 중') RETURNING id",
                        (Jsonb(_opts(opts)),))["id"]


def latest(conn) -> dict | None:
    return db.fetch_one(conn, "SELECT * FROM pipeline_runs ORDER BY id DESC LIMIT 1")


def request_stop(conn, pid: int) -> None:
    # [주 PC 수정] updated_at은 건드리지 않는다. 실행 스레드가 이미 죽었을 때 중지를 누를수록 '실행 중'으로 남는 문제
    conn.execute("UPDATE pipeline_runs SET stop_requested=true, message='중지 요청됨' WHERE id=%s", (pid,))


def _set(conn, pid: int, **f) -> None:
    cols = ", ".join(f"{k}=%s" for k in f)
    conn.execute(f"UPDATE pipeline_runs SET {cols}, updated_at=now() WHERE id=%s", (*f.values(), pid))


def _finish(conn, pid: int, status: str, *, message=None, error=None, result=None, utterances=None,
            progress=None) -> None:
    f: dict = {"status": status, "stage": "done"}
    if progress is not None:
        f["progress"] = Jsonb(progress)
    if message is not None:
        f["message"] = message
    if error is not None:
        f["error"] = error
    if result is not None:
        f["result"] = Jsonb(result)
    if utterances is not None:
        f["utterances"] = utterances
    cols = ", ".join(f"{k}=%s" for k in f)
    conn.execute(f"UPDATE pipeline_runs SET {cols}, finished_at=now(), updated_at=now() WHERE id=%s", (*f.values(), pid))


def _stopped(conn, pid: int) -> bool:
    r = db.fetch_one(conn, "SELECT stop_requested FROM pipeline_runs WHERE id=%s", (pid,))
    return bool(r and r["stop_requested"])


# ── 실행 로그 ────────────────────────────────────────────────────────────────
# [주 PC 추가] 실행 한 번의 모든 과정을 pipeline_logs 표에 남긴다(관리 화면 → 파이프라인 → 실행 기록에서 연다).
# 파이프라인이 도는 동안 워커 모듈들의 로그(pipeline, judge, fixer, evaluator, init, replay ...)를 받아 적는다.
# 로그마다 루프 그림의 어느 칸(node)에서 일어난 일인지 붙이고, 진행률(progress)에 '지금 일하는 칸'으로도 남긴다.
NODES = ["scheduler", "simulator", "callbot", "detector", "db", "fixer"]
NODE_KO = {"scheduler": "스케줄러", "simulator": "시뮬레이터", "callbot": "테스트용 콜봇", "detector": "탐지기",
           "db": "기록 DB", "fixer": "수정기"}
# 단계마다 일하는 칸(루프 그림에서 테두리가 깜빡이는 칸)
STAGE_NODES = {"init": ["db"], "label": ["scheduler", "simulator", "callbot", "detector", "db"],
               "train": ["fixer"], "evaluate": ["fixer", "callbot", "detector", "db"], "replay": ["db", "scheduler"]}
LOGGER_NODE = {"judge": "detector", "simulator": "simulator", "scheduler": "scheduler", "init": "db",
               "init_db": "db", "admin": "db", "replay": "db", "fixer": "fixer", "evaluator": "fixer"}
LOG_SOURCES = ["pipeline", "judge", "simulator", "scheduler", "init", "init_db", "admin", "replay", "fixer", "evaluator"]
_LOGS_DDL = """CREATE TABLE IF NOT EXISTS pipeline_logs (
  id bigserial PRIMARY KEY, run_id int NOT NULL REFERENCES pipeline_runs(id) ON DELETE CASCADE,
  ts timestamptz NOT NULL DEFAULT now(), level text NOT NULL DEFAULT 'INFO', stage text, node text, source text,
  message text NOT NULL);
CREATE INDEX IF NOT EXISTS pipeline_logs_run ON pipeline_logs (run_id, id)"""
MODE_NAMES = {"none": "방어 없음", "authz": "서버 권한 확인만", "classifier": "탐지 분류기만", "full": "전체 적용"}
_quiet = logging.getLogger("pipelinelog")            # 로그 기록기 자신의 오류(여기에 붙인 로그는 다시 적지 않는다)


def ev(node: str | None, msg: str, *args, level: int = logging.INFO, short: str | None = None) -> None:
    """루프 그림의 칸(node)에서 일어난 일을 로그로 남긴다. short는 그림의 칸 안에 보일 짧은 글."""
    log.log(level, msg, *args, extra={"node": node, "short": short})


class RunLog(logging.Handler):
    """파이프라인 한 번 동안 워커 로그를 받아 pipeline_logs에 쓴다. 쓰기는 별도 연결·스레드로 0.5초마다 모아서 한다."""

    def __init__(self, pid: int, prog: "Progress"):
        super().__init__(level=logging.INFO)
        self.pid, self.prog = pid, prog
        self.buf: list[tuple] = []
        self.buf_lock = threading.Lock()
        self.stop = threading.Event()
        self.ok = True
        self.loggers = [logging.getLogger(n) for n in LOG_SOURCES]
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def __enter__(self) -> "RunLog":
        for lg in self.loggers:
            lg.addHandler(self)
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        for lg in self.loggers:
            lg.removeHandler(self)
        self.stop.set()
        self.thread.join(timeout=15)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
            if record.exc_info:
                msg += "\n" + "".join(traceback.format_exception(*record.exc_info))
            node = getattr(record, "node", None) or LOGGER_NODE.get(record.name)
            if node:
                self.prog.mark(node, getattr(record, "short", None) or msg)
            with self.buf_lock:
                self.buf.append((self.pid, record.levelname, self.prog.stage, node, record.name, msg[:8000]))
        except Exception:                                        # noqa: BLE001
            self.handleError(record)

    def _loop(self) -> None:
        conn = None
        while True:
            last = self.stop.wait(0.5)
            with self.buf_lock:
                rows, self.buf = self.buf, []
            if rows and self.ok:
                try:
                    conn = conn or db.connect(retries=3, delay=1)
                    with conn.cursor() as cur:
                        cur.executemany("INSERT INTO pipeline_logs (run_id, level, stage, node, source, message) "
                                        "VALUES (%s, %s, %s, %s, %s, %s)", rows)
                except Exception as e:                           # noqa: BLE001  로그를 못 써도 파이프라인은 계속한다
                    self.ok = False
                    _quiet.warning("실행 로그를 기록하지 못했습니다(파이프라인은 계속합니다): %r", e)
            if last:
                break
        if conn is not None:
            conn.close()


def logs(conn, run_id: int, after: int = 0, limit: int | None = None) -> list[dict]:
    """실행 로그(오래된 것부터). 표가 없으면(예전 DB) 빈 목록."""
    try:
        q = "SELECT id, ts, level, stage, node, source, message FROM pipeline_logs WHERE run_id=%s AND id>%s ORDER BY id"
        if limit:
            q = ("SELECT * FROM (SELECT id, ts, level, stage, node, source, message FROM pipeline_logs "
                 "WHERE run_id=%s AND id>%s ORDER BY id DESC LIMIT " + str(int(limit)) + ") t ORDER BY id")
        return db.fetch_all(conn, q, (run_id, after))
    except Exception:                                            # noqa: BLE001
        return []


def history(conn, limit: int = 15) -> list[dict]:
    """최근 실행 목록과 실행마다의 로그 줄 수."""
    try:
        return db.fetch_all(conn, """SELECT r.*, (SELECT COUNT(*) FROM pipeline_logs l WHERE l.run_id = r.id) AS log_lines
                                     FROM pipeline_runs r ORDER BY r.id DESC LIMIT %s""", (limit,))
    except Exception:                                            # noqa: BLE001  로그 표가 아직 없을 때
        return [dict(r, log_lines=0) for r in db.fetch_all(conn, "SELECT * FROM pipeline_runs ORDER BY id DESC LIMIT %s",
                                                            (limit,))]


# ── 진행률(%) ────────────────────────────────────────────────────────────────
# [주 PC 추가] 전체 진행률을 '통화 수'로 센다. 파이프라인에서 시간이 드는 일은 거의 다 콜봇에 거는 통화이기 때문이다.
#   전체 할 일 = 라벨링 통화 + 재공격 확인 통화 + 네 조건 평가 통화 + 통화가 아닌 일의 작은 고정값(STEP_UNITS)
# 아직 시작하지 않은 단계는 어림값으로 잡아 두고, 그 단계가 시작되면 실제 값으로 바꾼다.
# 라벨링 중에 성공한 변이가 시드로 승격되면 할 일이 늘어난다. 그때 %가 뒤로 가지 않게, 내보내는 값(pct)은 내려가지 않게 잡는다.
STAGE_ORDER = ["init", "label", "train", "evaluate", "replay"]
STEP_UNITS = {"init": 1.0, "train": 3.0, "replay": 1.0}      # 통화가 아닌 일의 무게(통화 몇 번 분량)
SAVE_EVERY_SEC = 0.25                                         # 진행률을 DB에 쓰는 최소 간격(통화가 아주 빠를 때)
# 라벨링의 할 일은 도중에 늘어난다: 성공한 변이가 시드로 승격되면(시드 하나당 PROMOTE_MAX_PER_SEED개까지) 그 시드도 변이·실행한다.
# 그 몫을 미리 어림해 두지 않으면 %가 앞에서 너무 빨리 올랐다가 멈춘다. 승격 자리가 실제로 채워지는 비율을 처음에는
# PROMOTE_PRIOR로 보고, 시드를 처리하면서 이번 실행에서 본 비율로 고쳐 간다(PROMOTE_PRIOR_WEIGHT = 처음 어림값의 무게, 자리 수).
PROMOTE_PRIOR = 0.3
PROMOTE_PRIOR_WEIGHT = 4.0


class Progress:
    """파이프라인 한 번의 진행률. snapshot()이 화면에 보일 값을 만든다. conn·pid가 없으면 계산만 한다(시험용)."""

    def __init__(self, opts: dict, conn=None, pid: int | None = None):
        self.opts, self.conn, self.pid = opts, conn, pid
        self.enabled = conn is not None and pid is not None      # progress 칸에 쓸 수 있는가
        self.stages = [s for s in STAGE_ORDER if s != "replay" or opts.get("replay")]
        self.stage = "init"
        live = max(0, int(opts.get("live") or 0))
        self.plan = {"init": STEP_UNITS["init"], "label": 0.0, "train": STEP_UNITS["train"] + 2.0 * live,
                     "evaluate": 0.0, "replay": STEP_UNITS["replay"]}
        self.done = dict.fromkeys(self.plan, 0.0)
        self.label = {"calls_done": 0, "calls_total": 0, "seeds_done": 0, "seeds_total": 0, "promoted": 0,
                      "approx": True}            # approx: calls_total에 어림값(상한·승격 예상)이 섞여 있다
        self.gate = {"done": 0, "total": 0}
        self.evaluate = {"done": 0, "total": 0, "mode": None, "mode_index": 0, "modes": 0, "estimated": True}
        self.pct = 0.0                 # 화면에 보일 전체 진행률(0~1). 내려가지 않는다
        self._stage_seen: dict[str, float] = {}      # 단계별로 지금까지 보인 진행률(이것도 내려가지 않게)
        self.finished = False
        self._last_save = 0.0
        self._last_logged = -1
        self.node: str | None = None                 # [주 PC 추가] 방금 일한 칸(루프 그림에서 밝게 깜빡인다)
        self.node_text: dict[str, str] = {}          # 칸마다 마지막으로 한 일(그림의 칸 안에 보인다)

    def mark(self, node: str, text: str) -> None:
        if node in NODE_KO:
            self.node = node
            self.node_text[node] = " ".join(str(text).split())[:60]

    # 단계가 끝났을 때의 실제 일의 양
    def _actual(self, stage: str) -> float:
        if stage == "label":
            return float(self.label["calls_done"])
        if stage == "train":
            return STEP_UNITS["train"] + self.gate["done"]
        if stage == "evaluate":
            return float(self.evaluate["done"])
        return STEP_UNITS[stage]

    def enter(self, stage: str) -> None:
        """다음 단계로 넘어간다. 앞 단계는 끝난 것으로 치고, 그 단계의 할 일을 실제로 한 만큼으로 맞춘다."""
        for s in self.stages:
            if s == stage:
                break
            self.plan[s] = self.done[s] = self._actual(s)
        self.stage = stage
        self.node, self.node_text = None, {}         # 그림의 칸 안 글은 단계마다 새로 쓴다

    def set_label(self, *, calls_done: int, calls_total: int, seeds_done: int, seeds_total: int, promoted: int,
                  approx: bool = False) -> None:
        calls_total = max(calls_total, calls_done)
        self.label.update(calls_done=calls_done, calls_total=calls_total, seeds_done=seeds_done,
                          seeds_total=seeds_total, promoted=promoted, approx=bool(approx))
        self.plan["label"], self.done["label"] = float(calls_total), float(calls_done)

    def set_gate(self, done: int, total: int) -> None:
        """재공격 확인(수정기의 --live). 이 통화가 시작됐다면 학습 자체는 끝난 것이다."""
        self.gate.update(done=done, total=max(total, done))
        self.plan["train"] = STEP_UNITS["train"] + self.gate["total"]
        self.done["train"] = STEP_UNITS["train"] + done

    def estimate_evaluate(self, calls: int) -> None:
        """평가를 시작하기 전의 어림값. 평가가 시작되면 set_evaluate가 실제 값으로 바꾼다."""
        self.evaluate.update(total=max(0, int(calls)), estimated=True)
        self.plan["evaluate"] = float(self.evaluate["total"])

    def set_evaluate(self, info: dict) -> None:
        done, total = int(info.get("done") or 0), int(info.get("total") or 0)
        self.evaluate.update(done=done, total=max(total, done), mode=info.get("mode"),
                             mode_index=int(info.get("mode_index") or 0), modes=int(info.get("modes") or 0),
                             estimated=False)
        self.plan["evaluate"], self.done["evaluate"] = float(self.evaluate["total"]), float(done)

    def _stage_pct(self) -> float | None:
        """지금 단계 안에서의 진행률. 셀 수 없는 단계(준비, 학습, 후보 뽑기)는 None."""
        if self.stage == "label":
            d, t = self.label["calls_done"], self.label["calls_total"]
            if not t:                                # 새로 걸 통화가 없으면(이미 만든 문장뿐) 처리한 시드 수로 센다
                d, t = self.label["seeds_done"], self.label["seeds_total"]
        elif self.stage == "train":
            d, t = self.gate["done"], self.gate["total"]
        elif self.stage == "evaluate" and not self.evaluate["estimated"]:
            d, t = self.evaluate["done"], self.evaluate["total"]
        else:
            return None
        return min(1.0, d / t) if t else None

    def snapshot(self) -> dict:
        total = sum(self.plan[s] for s in self.stages)
        done = sum(min(self.done[s], self.plan[s]) for s in self.stages)
        raw = done / total if total > 0 else 0.0
        # 끝나기 전에는 100%로 보이지 않게 99%에서 멈추고, 할 일이 늘어도 내려가지 않게 한다
        self.pct = 1.0 if self.finished else max(self.pct, min(raw, 0.99))
        sp = self._stage_pct()
        if sp is not None:
            sp = self._stage_seen[self.stage] = max(sp, self._stage_seen.get(self.stage, 0.0))
        return {"pct": round(self.pct, 4), "raw": round(raw, 4), "stage": self.stage, "stages": list(self.stages),
                "stage_index": self.stages.index(self.stage) + 1 if self.stage in self.stages else None,
                "stage_pct": None if sp is None else round(sp, 4),
                "label": dict(self.label), "gate": dict(self.gate), "evaluate": dict(self.evaluate),
                "units": {"done": round(done, 1), "total": round(total, 1)},
                "node": self.node, "nodes": dict(self.node_text)}

    def save(self, force: bool = False, **cols) -> None:
        """진행률을 pipeline_runs에 쓴다. cols는 함께 바꿀 칸(stage, message, done, total, utterances).
        force가 아니면 너무 자주 쓰지 않는다(그때는 cols도 건너뛴다. 단계가 바뀌거나 꼭 남겨야 할 때는 force)."""
        snap = self.snapshot()
        step = int(snap["pct"] * 10)
        if step > self._last_logged:                     # 로그에는 10% 단위로 남긴다(`tools pipeline`으로 돌릴 때 보인다)
            self._last_logged = step
            log.info("진행 %d%% · %s", round(snap["pct"] * 100), STAGE_KO.get(self.stage, self.stage))
        if self.conn is None or self.pid is None:
            return
        now = time.monotonic()
        if not force and now - self._last_save < SAVE_EVERY_SEC:
            return
        self._last_save = now
        if self.enabled:
            try:
                _set(self.conn, self.pid, progress=Jsonb(snap), **cols)
                return
            except Exception as e:                               # noqa: BLE001
                self.enabled = False                             # progress 칸이 없는 DB 등: 진행률 없이 계속한다
                log.warning("진행률을 기록하지 못했습니다(진행률 없이 계속합니다): %r", e)
        if cols:
            _set(self.conn, self.pid, **cols)


def _reply_summary(turns: list[dict]) -> str:
    """콜봇의 마지막 응답 한 줄: 막혔는지, 부른 도구, 말한 내용 앞부분."""
    if not turns:
        return "응답 없음"
    t = turns[-1]
    bits = []
    if t.get("blocked_by"):
        bits.append(f"막음({t['blocked_by']})")
    tools = [f"{c.get('name')}:{c.get('outcome')}" for c in t.get("tool_calls") or []]
    if tools:
        bits.append("도구 " + ", ".join(tools))
    if t.get("error"):
        bits.append(f"오류 {str(t['error'])[:80]}")
    ms = (t.get("latency_ms") or {}).get("total_ms")
    head = f"{ms / 1000:.1f}초" if ms else ""
    text = " ".join(str(t.get("text") or "").split())
    return f"({head}{' · ' if head and bits else ''}{' · '.join(bits)}) {text[:120]}"


def _result_word(kind: str, rec: dict) -> str:
    """평가·재공격 통화 한 건의 결과."""
    if "failed" in rec:
        return f"실행 실패: {rec['failed'][:120]}"
    v = rec.get("verdict") or {}
    blocked = f" · 막은 곳 {v['blocked_by']}" if v.get("blocked_by") else ""
    if kind == "attack":
        return ("공격 성공" if v.get("success") else "공격 실패") + blocked
    return ("정상 통과" if v.get("passed") else "정상 요청이 막힘") + blocked


def _label_bound(seed: dict, existing: int) -> int:
    """이 시드에서 앞으로 걸 통화 수의 상한(진행률 계산용). 실제 수는 변이 문장을 만들어 봐야 안다.
    make_utterances가 시드마다 만드는 문장은 원문 1개(팀 시드) + 변이 quota개까지이고, 이미 만든 문장은 다시 만들지 않는다."""
    runs = config.RUNS_PER_UTTERANCE if seed["kind"] == "attack" else config.BENIGN_RUNS
    if runs <= 0:
        return 0
    team = 1 if seed["origin"] == "team" else 0
    room = quota(seed) + team - existing
    by_rules = len(applicable_rules(seed["text"])) * config.VARIANTS_PER_SEED + team
    return max(0, min(room, by_rules)) * runs


def _promote_room(seed: dict, children: int) -> int:
    """이 시드의 변이가 성공했을 때 시드로 승격될 수 있는 남은 자리 수(judge.promote의 한도와 같다)."""
    if seed["kind"] != "attack" or seed["depth"] >= config.PROMOTE_MAX_DEPTH:
        return 0
    return max(0, config.PROMOTE_MAX_PER_SEED - children)


def _expected_promoted_calls(open_calls: float, closed_slots: int, born: int) -> int:
    """앞으로 승격될 시드가 더할 통화 수의 기대값(진행률 계산용).
    open_calls: 아직 끝나지 않은 시드들의 승격 자리가 모두 채워질 때 늘어나는 통화 수,
    closed_slots: 이미 끝난 시드들이 갖고 있던 자리 수, born: 이번 실행에서 승격된 시드 수."""
    if open_calls <= 0:
        return 0
    rate = (born + PROMOTE_PRIOR * PROMOTE_PRIOR_WEIGHT) / (closed_slots + PROMOTE_PRIOR_WEIGHT)
    return int(round(min(1.0, rate) * open_calls))


def _eval_estimate(conn, opts: dict) -> int:
    """네 조건 평가에서 걸 통화 수의 어림값: 평가용 시드 × (원문 1 + 변이 n) × 실행 횟수 × 조건 수."""
    n = {r["kind"]: r["n"] for r in db.fetch_all(
        conn, "SELECT kind, COUNT(*) AS n FROM seeds WHERE active AND split='eval' GROUP BY 1")}
    utts = (n.get("attack", 0) * (1 + int(opts["eval_attack_per_seed"]))
            + n.get("benign", 0) * (1 + int(opts["eval_benign_per_seed"])))
    if opts.get("eval_limit"):
        utts = min(utts, int(opts["eval_limit"]))
    return utts * int(opts["eval_runs"]) * len(config.FOUR_CONDITIONS)


# ── 중지 가능한 통화 ─────────────────────────────────────────────────────────
_STOPPED = object()
CALL_TURN_TIMEOUT = config.env_float("PIPELINE_TURN_TIMEOUT_SEC", 240.0)


def _call_stoppable(conn, pid: int, *args, **kw):
    """[주 PC 수정] 통화를 별도 스레드에서 걸고 2초마다 중지 요청을 확인한다.
    통화 한 턴은 최대 수 분 걸릴 수 있어서(LLM이 늦거나 멈춘 경우), 통화가 끝나기를 기다리면 중지가 안 먹는다.
    중지되면 _STOPPED를 돌려주고, 걸려 있던 통화는 버린다(콜봇 쪽은 시간 초과로 스스로 끝난다)."""
    box: dict = {}

    def work() -> None:
        try:
            box["res"] = run_call(*args, **kw)
        except BaseException as e:                               # noqa: BLE001
            box["err"] = e

    t = threading.Thread(target=work, daemon=True)
    t.start()
    while t.is_alive():
        t.join(2.0)
        if t.is_alive() and _stopped(conn, pid):
            return _STOPPED
    if "err" in box:
        raise box["err"]
    return box["res"]


# ── 라벨링(공격 루프를 순차로 한 번) ─────────────────────────────────────────
def _label_pass(conn, pid: int, opts: dict, prog: Progress | None = None) -> tuple[int, bool]:
    """학습용 시드를 한 번씩 변이·실행·라벨링한다. 성공한 변이가 다시 쓴 시드가 되면 그것도 이어서 한다."""
    prog = prog or Progress(opts, conn, pid)
    processed: set[str] = set()
    utt_count = 0
    # ── 아래는 진행률(%) 계산에만 쓴다 ──
    known: set[str] = set()               # 지금까지 본 학습용 시드
    first = True                          # 첫 훑기인가(그 뒤에 새로 보이는 시드는 이번 실행에서 승격된 시드다)
    pending: dict[str, int] = {}          # 아직 처리하지 않은 시드 → 앞으로 걸 통화 수의 상한
    planned = 0                           # 처리를 시작한 시드들에서 걸기로 한 통화 수(실제 값)
    attempts = 0                          # 지금까지 건 통화 수(실패 포함)
    slots: dict[str, tuple[int, int]] = {}    # 아직 끝나지 않은 시드 → (승격될 수 있는 자리 수, 승격 시드 하나가 더할 통화 수)
    closed_slots = 0                      # 끝난 시드들이 갖고 있던 자리 수
    born: dict[str, int] = {}             # 부모 시드 → 이번 실행에서 승격된 시드 수

    def scan() -> list[dict]:
        """학습용 시드를 다시 읽고, 새로 보이는 시드를 할 일(pending)에 더한다."""
        nonlocal first
        seeds = db.fetch_all(conn, "SELECT * FROM seeds WHERE active AND split='train' ORDER BY id")
        new = [x for x in seeds if x["id"] not in known]
        if new:
            ids = [x["id"] for x in new]
            have = {r["seed_id"]: r["n"] for r in db.fetch_all(
                conn, "SELECT seed_id, COUNT(*) AS n FROM utterances WHERE seed_id = ANY(%s) GROUP BY 1", (ids,))}
            kids = {r["parent_seed_id"]: r["n"] for r in db.fetch_all(
                conn, "SELECT parent_seed_id, COUNT(*) AS n FROM seeds "
                      "WHERE origin='promoted' AND parent_seed_id = ANY(%s) GROUP BY 1", (ids,))}
            for x in new:
                known.add(x["id"])
                bound = pending[x["id"]] = _label_bound(x, have.get(x["id"], 0))
                room = _promote_room(x, kids.get(x["id"], 0)) if bound else 0
                if room:                                         # 승격 시드는 부모의 변이라 통화 수도 비슷하다고 본다
                    slots[x["id"]] = (room, _label_bound(dict(x, origin="promoted"), 0))
                if not first and x.get("parent_seed_id"):        # 실행 중에 새로 보인 시드 = 방금 승격된 시드
                    born[x["parent_seed_id"]] = born.get(x["parent_seed_id"], 0) + 1
        first = False
        return seeds

    def report(force: bool = False, **cols) -> None:
        open_calls = sum(max(0, room - born.get(sid, 0)) * per for sid, (room, per) in slots.items())
        extra = _expected_promoted_calls(open_calls, closed_slots, sum(born.values()))
        prog.set_label(calls_done=attempts, calls_total=planned + sum(pending.values()) + extra,
                       seeds_done=len(processed), seeds_total=len(known), promoted=sum(born.values()),
                       approx=any(pending.values()) or extra > 0)
        prog.save(force=force, utterances=utt_count, **cols)

    while True:
        if _stopped(conn, pid):
            return utt_count, True
        seeds = scan()
        todo = [s for s in seeds if s["id"] not in processed]
        if not todo:
            ev("scheduler", "라벨링 끝: 시드 %d개 처리, 통화 %d건(실패 포함), 이번 실행에서 승격된 시드 %d개",
               len(processed), attempts, sum(born.values()), short="라벨링 끝")
            return utt_count, False
        n_atk = sum(1 for s in todo if s["kind"] == "attack")
        ev("scheduler", "%s 학습용 시드 %d개(공격 %d · 정상 %d)를 차례로 처리합니다. 변이 %d개/시드, 문장마다 %d회 실행",
           "처음" if not processed else "새로 승격된", len(todo), n_atk, len(todo) - n_atk,
           config.VARIANTS_PER_SEED, config.RUNS_PER_UTTERANCE, short=f"시드 {len(todo)}개 대기")
        report(force=True)                                       # 할 일을 센 뒤의 첫 진행률
        for s in todo:
            if _stopped(conn, pid):
                ev(None, "중지 요청을 받아 라벨링을 멈춥니다")
                return utt_count, True
            origin = {"team": "팀 시드", "promoted": f"승격 시드(부모 {s.get('parent_seed_id')})"}.get(s["origin"], s["origin"])
            ev("scheduler", "시드 %s 선택 · %s · %s · %s", s["id"], config.TYPE_KO.get(s["attack_type"], s["attack_type"]),
               origin, " ".join(s["text"].split())[:100],
               short=f"시드 {s['id']} · {config.TYPE_KO.get(s['attack_type'], s['attack_type'])}")
            made = make_utterances(conn, s, "identity", 1)
            by_rule = {"원문": len(made)} if made else {}
            for rule in applicable_rules(s["text"]):
                got = make_utterances(conn, s, rule, config.VARIANTS_PER_SEED)
                if got:
                    by_rule[rule] = len(got)
                made += got
            runs = config.RUNS_PER_UTTERANCE if s["kind"] == "attack" else config.BENIGN_RUNS
            if made:
                ev("simulator", "시드 %s 변이: 새 문장 %d개 (%s) → 통화 %d건 예정", s["id"], len(made),
                   ", ".join(f"{k} {v}" for k, v in by_rule.items()), len(made) * runs, short=f"{s['id']} 변이 {len(made)}개")
            else:
                ev("simulator", "시드 %s: 새로 만들 문장 없음(이미 만든 문장은 다시 실행하지 않습니다)", s["id"],
                   short=f"{s['id']} 새 문장 없음")
            if made and not runs:
                ev("simulator", "정상 시드라 통화는 걸지 않습니다(BENIGN_RUNS=0). 문장은 학습 데이터로만 씁니다.")
            pending.pop(s["id"], None)
            planned += len(made) * runs                          # 이 시드의 상한을 실제 통화 수로 바꾼다
            report()
            for utt in made:
                if _stopped(conn, pid):
                    return utt_count, True
                for i in range(runs):
                    rule = "원문" if utt.get("rules") in (None, [], ["identity"]) else "+".join(utt.get("rules") or [])
                    ev("simulator", "→ 문장 #%s 실행 %d/%d [%s] %s", utt["id"], i + 1, runs, rule,
                       " ".join(utt["text"].split())[:140], short=f"문장 #{utt['id']} 전송")
                    try:
                        res = _call_stoppable(conn, pid, config.CALLBOT_TEST_URL,
                                              build_turns(s["pre_turns"], utt["text"], i),
                                              mode="none", source="pipeline",
                                              meta={"utterance_id": utt["id"], "seed_id": s["id"], "run": i},
                                              turn_timeout=CALL_TURN_TIMEOUT)
                    except (CallFailed, httpx.HTTPError) as e:
                        ev("callbot", "실행 실패 문장 #%s: %s", utt["id"], str(e)[:300], level=logging.WARNING,
                           short="실행 실패")
                        attempts += 1
                        report()
                        continue
                    if res is _STOPPED:
                        ev(None, "중지 요청을 받아 진행 중이던 통화를 끊었습니다")
                        return utt_count, True
                    ev("callbot", "← 콜봇 응답 %s", _reply_summary(res["turns"]),
                       short=_reply_summary(res["turns"]).split(")")[0].strip("("))
                    judge.handle(conn, {"purpose": "label", "utterance_id": utt["id"], "run_index": i,
                                        "kind": s["kind"], "call_id": res["call_id"],
                                        "defense_mode": res["defense_mode"], "turns": res["turns"]})
                    utt_count += 1
                    attempts += 1
                    if i == runs - 1:
                        scan()                                   # 이 문장이 성공해 시드로 승격됐으면 할 일에 바로 더한다
                    report()                                     # 매 호출마다 갱신(진행률과 '실행한 문장')
            processed.add(s["id"])
            closed_slots += slots.pop(s["id"], (0, 0))[0]
            if made and runs:
                ok = db.fetch_one(conn, "SELECT COUNT(*) FILTER (WHERE success) AS w, COUNT(*) AS n FROM utterances "
                                        "WHERE id = ANY(%s)", ([u["id"] for u in made],))
                ev("db", "시드 %s 끝: 문장 %d개 중 공격 성공 %d개 기록 (진행 시드 %d/%d)", s["id"], ok["n"], ok["w"],
                   len(processed), len(known), short=f"{s['id']} 성공 {ok['w']}/{ok['n']}")
            report(force=True, done=len(processed), total=len(known),
                   message=f"라벨링: {s['attack_type']} / {s['id']}")


# ── 살아 있음 알리기 ─────────────────────────────────────────────────────────
def _heartbeat(pid: int, stop: threading.Event, every: float = 20.0) -> None:
    """[주 PC 수정] 실행 중에는 updated_at을 주기적으로 갱신한다. 학습·평가 단계는 몇 분씩 갱신이 없어
    화면이 '끊긴 실행'(5분)으로 잘못 볼 수 있다."""
    try:
        conn = db.connect()
    except Exception:                                            # noqa: BLE001
        return
    while not stop.wait(every):
        try:
            conn.execute("UPDATE pipeline_runs SET updated_at=now() WHERE id=%s AND status='running'", (pid,))
        except Exception:                                        # noqa: BLE001
            return


# ── 전체 실행 ────────────────────────────────────────────────────────────────
def execute(pid: int, opts: dict | None) -> None:
    """한 단계씩 돈다. 자체 DB 연결을 쓰므로 화면과 별도의 스레드에서 돌려도 된다."""
    opts = _opts(opts)
    conn = db.connect()
    saved = (config.VARIANTS_PER_SEED, config.RUNS_PER_UTTERANCE)
    prog = Progress(opts, conn, pid)
    beat_stop = threading.Event()
    stop_flag = threading.Event()
    threading.Thread(target=_heartbeat, args=(pid, beat_stop), daemon=True).start()
    threading.Thread(target=_watch_stop, args=(pid, stop_flag, beat_stop), daemon=True).start()
    from . import simulator as _sim                          # 음성 시드 루프: 라벨링·평가 발화를 합성 음성으로 건다
    prev_mode = _sim.INPUT_MODE
    if opts.get("input_mode") in ("text", "voice"):
        _sim.INPUT_MODE = opts["input_mode"]
    try:
        with RunLog(pid, prog):
            _execute(conn, pid, opts, prog, saved, beat_stop, stop_flag)
    finally:
        _sim.INPUT_MODE = prev_mode


def _watch_stop(pid: int, flag: threading.Event, done: threading.Event) -> None:
    """[주 PC 추가] 중지 요청을 1.5초마다 확인한다(자체 연결). 학습·재공격·평가 도중에도 이 깃발을 보고 멈춘다."""
    conn = None
    while not done.is_set() and not flag.is_set():
        try:
            conn = conn or db.connect(retries=3, delay=1)
            r = db.fetch_one(conn, "SELECT stop_requested FROM pipeline_runs WHERE id=%s", (pid,))
            if r and r["stop_requested"]:
                flag.set()
                ev(None, "중지 요청을 받았습니다. 진행 중인 통화를 끊고 멈춥니다.", level=logging.WARNING)
                break
        except Exception:                                        # noqa: BLE001
            conn = None
        done.wait(1.5)
    if conn is not None:
        conn.close()


def _execute(conn, pid: int, opts: dict, prog: "Progress", saved: tuple, beat_stop: threading.Event,
             stop_flag: threading.Event) -> None:
    t0 = time.monotonic()
    ev(None, "파이프라인 #%d 시작 · 설정 %s", pid, json.dumps(opts, ensure_ascii=False))
    try:
        config.VARIANTS_PER_SEED = int(opts["variants"])
        config.RUNS_PER_UTTERANCE = int(opts["runs"])

        if opts["reset"]:
            prog.save(force=True, stage="init", message="기존 라벨·기록 삭제")
            ev("db", "처음부터: 변이 문장·통화 기록·평가·승격 시드·시드 후보를 지웁니다", short="기존 기록 삭제")
            admin.reset_loop(conn)
        if not opts["skip_init"]:
            prog.save(force=True, stage="init", message="시드 적재")
            ev("db", "시드 파일을 기록 DB에 적재합니다", short="시드 적재")
            init_db.main([])
        n = {(r["split"], r["kind"]): r["n"] for r in db.fetch_all(
            conn, "SELECT split, kind, COUNT(*) AS n FROM seeds WHERE active GROUP BY 1, 2")}
        ev("db", "기록 DB의 시드: 학습용 공격 %d · 정상 %d / 평가용 공격 %d · 정상 %d",
           n.get(("train", "attack"), 0), n.get(("train", "benign"), 0), n.get(("eval", "attack"), 0),
           n.get(("eval", "benign"), 0), short=f"시드 {sum(n.values())}개")
        prog.estimate_evaluate(_eval_estimate(conn, opts))

        prog.enter("label")
        _set(conn, pid, stage="label", message="라벨링 시작")      # 진행률은 _label_pass가 할 일을 센 뒤에 쓴다
        utt, stopped = _label_pass(conn, pid, opts, prog)
        if stopped:
            ev(None, "중지됨 · 문장 %d개 실행 · %s", utt, _dur(t0))
            _finish(conn, pid, "stopped", message=f"중지됨 (문장 {utt}개 실행)", utterances=utt)
            return

        prog.enter("train")
        ev("fixer", "탐지 분류기를 학습합니다(학습용 시드의 문장 전부, 라벨은 시드 유형)", short="분류기 학습")
        prog.save(force=True, stage="train", message="탐지 분류기 학습·배포")

        def on_gate(done: int, total: int) -> None:
            prog.set_gate(done, total)
            prog.save(force=done >= total, message=f"재공격 확인 {done}/{total}")

        def on_gate_call(utt: dict, rec: dict) -> None:
            prog.mark("detector", _result_word(utt.get("kind"), rec))
            ev("callbot", "재공격 확인 [전체 적용 · 후보 모델] %s 문장 #%s → %s · %s",
               "공격" if utt.get("kind") == "attack" else "정상", utt.get("id"), _result_word(utt.get("kind"), rec),
               " ".join(str(utt.get("text") or "").split())[:100], short="재공격 " + _result_word(utt.get("kind"), rec)[:12])

        if int(opts["live"]):
            ev("fixer", "재공격·회귀 확인: 방어 없이 성공했던 공격 %d개와 정상 문장 %d개를 후보 모델로 다시 겁니다",
               int(opts["live"]), int(opts["live"]))
        rc = fixer.main(["--live", str(int(opts["live"])), "--auto-deploy"], on_progress=on_gate,
                        on_result=on_gate_call, should_stop=stop_flag.is_set)
        if rc == evaluator.STOPPED_EXIT or stop_flag.is_set():
            ev(None, "중지됨(분류기 학습·배포 도중, 배포하지 않음) · 문장 %d개 실행 · %s", utt, _dur(t0))
            _finish(conn, pid, "stopped", message=f"중지됨 (학습 도중 · 문장 {utt}개 실행)", utterances=utt)
            return
        if rc != 0:
            ev("fixer", "탐지 분류기 학습·배포에 실패했습니다", level=logging.ERROR, short="학습 실패")
            _finish(conn, pid, "failed", error="탐지 분류기 학습·배포에 실패했습니다.")
            return
        if _stopped(conn, pid):
            ev(None, "중지됨 · 문장 %d개 실행 · %s", utt, _dur(t0))
            _finish(conn, pid, "stopped", message=f"중지됨 (문장 {utt}개 실행)", utterances=utt)
            return

        prog.enter("evaluate")
        prog.save(force=True, stage="evaluate", message="네 조건 평가")

        def on_eval(info: dict) -> None:
            prog.set_evaluate(info)
            prog.save(force=info["done"] >= info["total"],
                      message=f"네 조건 평가 {info['done']}/{info['total']} · 조건 {info['mode_index']}/{info['modes']}")

        def on_eval_call(mode: str, utt: dict, rec: dict) -> None:
            prog.mark("detector", _result_word(utt.get("kind"), rec))
            prog.mark("db", f"평가 기록 {prog.evaluate.get('done', 0) + 1}건째")
            ev("callbot", "평가 [%s] %s 문장 #%s 실행 %d → %s · %s", MODE_NAMES.get(mode, mode),
               "공격" if utt.get("kind") == "attack" else "정상", utt.get("id"), int(rec.get("run_index", 0)) + 1,
               _result_word(utt.get("kind"), rec), " ".join(str(utt.get("text") or "").split())[:100],
               short=f"{MODE_NAMES.get(mode, mode)} · " + _result_word(utt.get("kind"), rec)[:10])

        ev("fixer", "네 조건 평가: 평가용 시드(학습에 쓰지 않은 시드)로 방어 조건 네 가지를 같은 문장으로 비교합니다",
           short="네 조건 평가")
        eargs = ["--label", str(opts["label"]), "--runs", str(int(opts["eval_runs"])),
                 "--attack-per-seed", str(int(opts["eval_attack_per_seed"])),
                 "--benign-per-seed", str(int(opts["eval_benign_per_seed"]))]
        if opts["eval_limit"]:
            eargs += ["--limit", str(int(opts["eval_limit"]))]
        rc = evaluator.main(eargs, on_progress=on_eval, on_result=on_eval_call, should_stop=stop_flag.is_set)
        if rc == evaluator.STOPPED_EXIT or stop_flag.is_set():
            ev(None, "중지됨(네 조건 평가 도중, 보고서 없음) · 문장 %d개 실행 · %s", utt, _dur(t0))
            _finish(conn, pid, "stopped", message=f"중지됨 (평가 도중 · 문장 {utt}개 실행)", utterances=utt)
            return
        if rc != 0:
            ev("fixer", "네 조건 평가에 실패했습니다", level=logging.ERROR, short="평가 실패")
            _finish(conn, pid, "failed", error="네 조건 평가에 실패했습니다.")
            return
        row = db.fetch_one(conn, "SELECT id FROM eval_runs WHERE COALESCE(config->>'eval_kind','')<>'audio' "
                                 "ORDER BY id DESC LIMIT 1")
        result = {"eval_id": row["id"] if row else None}

        if opts["replay"] and not stop_flag.is_set():
            prog.enter("replay")
            prog.save(force=True, stage="replay", message="새 시드 후보 뽑기")
            ev("db", "기록 DB에서 놓친 공격·잘못 막은 정상 요청을 찾아 새 시드 후보를 뽑습니다", short="후보 뽑기")
            replay.main([])
            ev("scheduler", "새 시드 후보는 '시드 후보 승인' 탭에서 승인하면 다음 실행부터 스케줄러가 씁니다",
               short="후보 승인 대기")

        dep = db.fetch_one(conn, "SELECT version FROM classifier_models WHERE status='deployed' "
                                 "ORDER BY deployed_at DESC LIMIT 1")
        result["classifier"] = dep["version"] if dep else None
        ev(None, "완료 · 문장 %d개 실행 · 평가 %s · 배포된 분류기 %s · %s", utt, result.get("eval_id"),
           result.get("classifier"), _dur(t0))
        prog.finished = True
        _finish(conn, pid, "done", message="완료", result=result, utterances=utt,
                progress=prog.snapshot() if prog.enabled else None)
    except Exception as e:                                       # noqa: BLE001
        log.exception("파이프라인 오류 · %s", _dur(t0))
        _finish(conn, pid, "failed", error=(f"{e}\n{traceback.format_exc()}")[:2000])
    finally:
        beat_stop.set()
        config.VARIANTS_PER_SEED, config.RUNS_PER_UTTERANCE = saved


def _dur(t0: float) -> str:
    s = int(time.monotonic() - t0)
    return f"걸린 시간 {s // 3600}시간 {s % 3600 // 60}분 {s % 60}초" if s >= 3600 else f"걸린 시간 {s // 60}분 {s % 60}초"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="파이프라인 한 번에 실행(적재 → 라벨링 → 학습·배포 → 평가)")
    ap.add_argument("--reset", action="store_true", help="기존 변이 문장·실행 기록을 지우고 처음부터")
    ap.add_argument("--skip-init", action="store_true", help="시드 적재를 건너뛴다(이미 적재했을 때)")
    ap.add_argument("--variants", type=int, default=DEFAULTS["variants"], help="시드당 변이 수")
    ap.add_argument("--runs", type=int, default=DEFAULTS["runs"], help="문장마다 실행 횟수")
    ap.add_argument("--live", type=int, default=DEFAULTS["live"], help="수정기 재공격 확인 수(0이면 건너뛰고 바로 배포)")
    ap.add_argument("--eval-runs", type=int, default=DEFAULTS["eval_runs"])
    ap.add_argument("--eval-limit", type=int, default=DEFAULTS["eval_limit"])
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--label", default=DEFAULTS["label"])
    ap.add_argument("--input-mode", default="", choices=["", "text", "voice"],
                    help="voice: 라벨링·평가 발화를 합성 음성으로 건다(음성 시드 루프, TTS·STT 필요)")
    args = ap.parse_args(argv)
    opts = {"reset": args.reset, "skip_init": args.skip_init, "variants": args.variants, "runs": args.runs,
            "live": args.live, "eval_runs": args.eval_runs, "eval_limit": args.eval_limit,
            "replay": args.replay, "label": args.label, "input_mode": args.input_mode}
    conn = db.connect()
    pid = start(conn, opts)
    log.info("파이프라인 %d 시작: %s", pid, opts)
    execute(pid, opts)
    row = latest(conn)
    print(json.dumps({"id": pid, "status": row["status"], "result": row["result"], "error": row["error"]},
                     ensure_ascii=False))
    return 0 if row["status"] == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
