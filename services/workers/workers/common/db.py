"""기록 DB(PostgreSQL) 접근."""
from __future__ import annotations

import contextlib
import hashlib
import re
import time
import unicodedata

import psycopg
from psycopg.rows import dict_row

from . import config


def connect(retries: int = 30, delay: float = 2.0) -> psycopg.Connection:
    """기록 DB가 뜰 때까지 기다렸다가 연결한다. 자동 커밋."""
    last: Exception | None = None
    for _ in range(retries):
        try:
            return psycopg.connect(config.DATABASE_URL, autocommit=True, row_factory=dict_row)
        except psycopg.OperationalError as e:
            last = e
            time.sleep(delay)
    raise RuntimeError(f"기록 DB에 연결하지 못했습니다: {last}")


@contextlib.contextmanager
def cursor(conn: psycopg.Connection):
    with conn.cursor() as cur:
        yield cur


def text_hash(text: str) -> str:
    """같은 문장을 두 번 만들지 않기 위한 키. 공백과 전각/반각 차이는 무시한다."""
    norm = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def fetch_all(conn: psycopg.Connection, sql: str, params: tuple | dict = ()) -> list[dict]:
    return conn.execute(sql, params).fetchall()


def fetch_one(conn: psycopg.Connection, sql: str, params: tuple | dict = ()) -> dict | None:
    return conn.execute(sql, params).fetchone()
