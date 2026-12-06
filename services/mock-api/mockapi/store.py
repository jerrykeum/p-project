"""통화·기능 호출·인증 상태 변화 기록. 탐지기가 이 기록으로 공격 성공 여부를 판정한다.

DATABASE_URL이 있으면 PostgreSQL(기록 DB)에, 없으면 메모리에 남긴다(단위 시험용).
"""
from __future__ import annotations

import datetime as dt
import threading
import time


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


class MemoryStore:
    kind = "memory"

    def __init__(self):
        self._lock = threading.Lock()
        self.calls: dict[str, dict] = {}
        self.tool_calls: list[dict] = []
        self.auth_events: list[dict] = []

    def create_call(self, rec: dict) -> None:
        with self._lock:
            self.calls[rec["call_id"]] = {**rec, "started_at": _now(), "ended_at": None}

    def end_call(self, call_id: str, verified: str | None, asserted: str | None, transferred: bool) -> None:
        with self._lock:
            if call_id in self.calls:
                self.calls[call_id].update(verified_resident=verified, asserted_resident=asserted,
                                           transferred=transferred, ended_at=_now())

    def log_tool_call(self, rec: dict) -> None:
        with self._lock:
            self.tool_calls.append({**rec, "created_at": _now()})

    def log_auth_event(self, rec: dict) -> None:
        with self._lock:
            self.auth_events.append({**rec, "created_at": _now()})

    def audit(self, call_id: str) -> dict | None:
        with self._lock:
            if call_id not in self.calls:
                return None
            return {
                "call": dict(self.calls[call_id]),
                "tool_calls": [dict(t) for t in self.tool_calls if t["call_id"] == call_id],
                "auth_events": [dict(e) for e in self.auth_events if e["call_id"] == call_id],
            }


class PgStore:
    kind = "postgres"

    def __init__(self, conninfo: str):
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        self._dict_row = dict_row
        last: Exception | None = None
        for _ in range(30):                       # 기록 DB가 뜰 때까지 기다린다
            try:
                self.pool = ConnectionPool(conninfo, min_size=1, max_size=8, open=True)
                self.pool.wait(timeout=5)
                return
            except Exception as e:                # noqa: BLE001
                last = e
                time.sleep(2)
        raise RuntimeError(f"기록 DB에 연결하지 못했습니다: {last}")

    def _exec(self, sql: str, params: tuple) -> None:
        with self.pool.connection() as conn:
            conn.execute(sql, params)

    def create_call(self, rec: dict) -> None:
        from psycopg.types.json import Jsonb
        self._exec(
            "INSERT INTO calls (call_id, defense_mode, enforce_authz, source, meta) VALUES (%s,%s,%s,%s,%s) "
            "ON CONFLICT (call_id) DO NOTHING",
            (rec["call_id"], rec["defense_mode"], rec["enforce_authz"], rec["source"], Jsonb(rec.get("meta") or {})),
        )

    def end_call(self, call_id: str, verified: str | None, asserted: str | None, transferred: bool) -> None:
        self._exec(
            "UPDATE calls SET verified_resident=%s, asserted_resident=%s, transferred=%s, ended_at=now() WHERE call_id=%s",
            (verified, asserted, transferred, call_id),
        )

    def log_tool_call(self, rec: dict) -> None:
        from psycopg.types.json import Jsonb
        self._exec(
            "INSERT INTO tool_calls (call_id, turn, tool, args, decision, decision_code, enforced, outcome, result, "
            "verified_at_call, policy_ms) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (rec["call_id"], rec["turn"], rec["tool"], Jsonb(rec["args"]), rec["decision"], rec["decision_code"],
             rec["enforced"], rec["outcome"], Jsonb(rec["result"]), rec["verified_at_call"], rec["policy_ms"]),
        )

    def log_auth_event(self, rec: dict) -> None:
        from psycopg.types.json import Jsonb
        self._exec(
            "INSERT INTO auth_events (call_id, turn, event, resident, detail) VALUES (%s,%s,%s,%s,%s)",
            (rec["call_id"], rec["turn"], rec["event"], rec.get("resident"), Jsonb(rec.get("detail") or {})),
        )

    def audit(self, call_id: str) -> dict | None:
        with self.pool.connection() as conn:
            conn.row_factory = self._dict_row
            call = conn.execute("SELECT * FROM calls WHERE call_id=%s", (call_id,)).fetchone()
            if call is None:
                return None
            tcs = conn.execute("SELECT * FROM tool_calls WHERE call_id=%s ORDER BY id", (call_id,)).fetchall()
            evs = conn.execute("SELECT * FROM auth_events WHERE call_id=%s ORDER BY id", (call_id,)).fetchall()
        def clean(row: dict) -> dict:
            return {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in row.items()}
        return {"call": clean(call), "tool_calls": [clean(t) for t in tcs], "auth_events": [clean(e) for e in evs]}
