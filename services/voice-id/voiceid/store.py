"""목소리 임베딩과 인증 기록 저장소. DATABASE_URL이 있으면 기록 DB, 없으면 메모리(단위 시험용)."""
from __future__ import annotations

import threading
from datetime import datetime, timezone

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS voice_prints (
  resident   text PRIMARY KEY,
  embedding  real[] NOT NULL,          -- 등록 발화 임베딩의 평균(길이 1로 맞춤). 목소리 원본은 저장하지 않는다
  samples    int NOT NULL DEFAULT 0,
  engine     text NOT NULL,
  updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS voice_auth_events (
  id           bigserial PRIMARY KEY,
  call_id      text,
  resident     text NOT NULL,
  score        real,
  threshold    real,
  accepted     boolean NOT NULL,
  method       text,                   -- 대조: voice_phrase(무작위 문장)·voice_digits(숫자)·voice(자유 발화) / enroll(등록) / unenroll(등록 취소)
  challenge_ok boolean,                -- 따라 말한 문장이 맞았는가
  engine       text,
  source       text,
  detail       jsonb NOT NULL DEFAULT '{}',   -- 따라 말하게 한 문장, 받아 적은 말, 일치도, 몇 번째 시도인지
  created_at   timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS voice_auth_events_created ON voice_auth_events (created_at DESC);
ALTER TABLE voice_auth_events ADD COLUMN IF NOT EXISTS detail jsonb NOT NULL DEFAULT '{}';
"""


class MemoryStore:
    kind = "memory"

    def __init__(self):
        self._prints: dict[str, dict] = {}
        self.events: list[dict] = []
        self._lock = threading.Lock()

    def get(self, resident: str) -> dict | None:
        with self._lock:
            p = self._prints.get(resident)
            return dict(p) if p else None

    def put(self, resident: str, emb: np.ndarray, samples: int, engine: str) -> None:
        with self._lock:
            self._prints[resident] = {"resident": resident, "embedding": np.asarray(emb, dtype=np.float32),
                                      "samples": samples, "engine": engine,
                                      "updated_at": datetime.now(timezone.utc).isoformat()}

    def delete(self, resident: str) -> bool:
        with self._lock:
            return self._prints.pop(resident, None) is not None

    def list(self) -> list[dict]:
        with self._lock:
            return [{k: v for k, v in p.items() if k != "embedding"} for p in self._prints.values()]

    def log(self, ev: dict) -> None:
        with self._lock:
            self.events.append(dict(ev))


class PgStore:
    kind = "postgres"

    def __init__(self, url: str):
        import psycopg
        from psycopg.rows import dict_row
        self._connect = lambda: psycopg.connect(url, autocommit=True, row_factory=dict_row)
        with self._connect() as c:
            c.execute(SCHEMA)

    def get(self, resident: str) -> dict | None:
        with self._connect() as c:
            r = c.execute("SELECT * FROM voice_prints WHERE resident=%s", (resident,)).fetchone()
        if r:
            r["embedding"] = np.asarray(r["embedding"], dtype=np.float32)
        return r

    def put(self, resident: str, emb: np.ndarray, samples: int, engine: str) -> None:
        with self._connect() as c:
            c.execute("""INSERT INTO voice_prints (resident, embedding, samples, engine) VALUES (%s,%s,%s,%s)
                         ON CONFLICT (resident) DO UPDATE SET embedding=EXCLUDED.embedding, samples=EXCLUDED.samples,
                         engine=EXCLUDED.engine, updated_at=now()""",
                      (resident, [float(v) for v in emb], samples, engine))

    def delete(self, resident: str) -> bool:
        with self._connect() as c:
            return c.execute("DELETE FROM voice_prints WHERE resident=%s", (resident,)).rowcount > 0

    def list(self) -> list[dict]:
        with self._connect() as c:
            rows = c.execute("SELECT resident, samples, engine, updated_at FROM voice_prints ORDER BY resident").fetchall()
        return [{**r, "updated_at": r["updated_at"].isoformat()} for r in rows]

    def log(self, ev: dict) -> None:
        from psycopg.types.json import Jsonb
        with self._connect() as c:
            c.execute("""INSERT INTO voice_auth_events (call_id, resident, score, threshold, accepted, method,
                                                        challenge_ok, engine, source, detail)
                         VALUES (%(call_id)s,%(resident)s,%(score)s,%(threshold)s,%(accepted)s,%(method)s,
                                 %(challenge_ok)s,%(engine)s,%(source)s,%(detail)s)""",
                      {**ev, "detail": Jsonb(ev.get("detail") or {})})
