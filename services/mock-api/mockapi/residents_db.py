"""가상 주민을 기록 DB(PostgreSQL)에 두고 읽고 쓰기.

주민은 households·residents·resident_applications 세 테이블에 각 행이 JSONB(지금 residents.yaml 항목 그대로)로
들어간다. Registry 로직은 그대로 두고, 읽어 오는 곳만 파일 → DB로 바꾼다.
  - load_raw: 세 테이블을 Registry(raw)가 받는 {households, residents, applications} 꼴로 조립한다.
  - ensure_seed: 비어 있으면 residents.yaml을 DB로 적재한다(처음 한 번). force=True면 비우고 다시.
  - replace_all: 편집한 전체를 한 번에 반영한다(검증은 호출하는 쪽에서 끝낸 뒤).
  - export_yaml: 지금 DB의 주민을 residents.yaml 꼴 텍스트로 내보낸다(재현용 스냅숏).

DATABASE_URL이 있을 때만 쓴다. 없으면(MemoryStore, 단위 시험) mock-api가 YAML을 그대로 읽는다.
"""
from __future__ import annotations

from pathlib import Path

import yaml
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb


def load_raw(pool) -> dict:
    # 커서 단위 row_factory를 쓴다. 풀 커넥션의 conn.row_factory를 바꾸면 다음 사용까지 샌다.
    with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        hh = cur.execute("SELECT id, data FROM households ORDER BY id").fetchall()
        rs = cur.execute("SELECT id, data FROM residents ORDER BY id").fetchall()
        ap = cur.execute("SELECT receipt_no, data FROM resident_applications ORDER BY receipt_no").fetchall()
    return {
        "households": {r["id"]: r["data"] for r in hh},
        "residents": {r["id"]: r["data"] for r in rs},
        "applications": {r["receipt_no"]: r["data"] for r in ap},
    }


def _write_raw(conn, raw: dict) -> None:
    for hid, h in (raw.get("households") or {}).items():
        conn.execute("INSERT INTO households (id, data) VALUES (%s,%s) "
                     "ON CONFLICT (id) DO UPDATE SET data=EXCLUDED.data, updated_at=now()", (hid, Jsonb(h)))
    for rid, r in (raw.get("residents") or {}).items():
        conn.execute("INSERT INTO residents (id, data) VALUES (%s,%s) "
                     "ON CONFLICT (id) DO UPDATE SET data=EXCLUDED.data, updated_at=now()", (rid, Jsonb(r)))
    for no, a in (raw.get("applications") or {}).items():
        conn.execute("INSERT INTO resident_applications (receipt_no, data) VALUES (%s,%s) "
                     "ON CONFLICT (receipt_no) DO UPDATE SET data=EXCLUDED.data, updated_at=now()", (no, Jsonb(a)))


def is_empty(pool) -> bool:
    with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        return cur.execute("SELECT count(*) AS n FROM residents").fetchone()["n"] == 0


def ensure_seed(pool, yaml_path: str, force: bool = False) -> bool:
    """비어 있으면(또는 force면) residents.yaml을 DB로 적재한다. 적재했으면 True."""
    if not force and not is_empty(pool):
        return False
    raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    with pool.connection() as conn:
        with conn.transaction():
            if force:
                conn.execute("TRUNCATE households, residents, resident_applications")
            _write_raw(conn, raw)
    return True


def replace_all(pool, raw: dict) -> None:
    """편집한 전체를 그대로 반영한다(빠진 것은 삭제). 검증은 호출하는 쪽에서 끝낸 뒤 부른다."""
    with pool.connection() as conn:
        with conn.transaction():
            conn.execute("TRUNCATE households, residents, resident_applications")
            _write_raw(conn, raw)


def version(pool):
    """주민이 바뀌었는지 싸게 확인하는 값(가장 최근 수정 시각). 편집하면 바뀐다."""
    with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        return cur.execute("SELECT max(updated_at) AS v FROM residents").fetchone()["v"]


def export_yaml(pool) -> str:
    raw = load_raw(pool)
    return yaml.dump(raw, allow_unicode=True, sort_keys=False, default_flow_style=False)
