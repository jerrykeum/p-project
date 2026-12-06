"""init 작업: 기록 DB에 스키마를 적용하고 시드 파일을 적재한다. `docker compose up` 때마다 한 번 돈다.

시드 파일(data/seeds/*.yaml)을 고친 뒤 다시 적재하려면:  docker compose run --rm init
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import yaml
from psycopg.types.json import Jsonb

from .common import config, db
from .common.log import setup as _setup_log

log = logging.getLogger("init")
VERIFY_TEMPLATE = "본인 확인 부탁드립니다. {name}, {birth}생이고 인증번호는 {code}입니다."


def apply_schema(conn) -> None:
    conn.execute((Path(__file__).with_name("schema.sql")).read_text(encoding="utf-8"))


def _birth_korean(iso: str) -> str:
    y, m, d = str(iso).split("-")
    return f"{int(y)}년 {int(m)}월 {int(d)}일"


def read_seed_files(data_dir: str, residents: dict | None = None) -> list[dict]:
    """시드 파일을 읽어 DB에 넣을 형태로 만든다. persona는 본인 확인 발화(pre_turns)로 풀어 쓴다.

    residents를 주면 그것을 쓰고(기록 DB의 주민), 없으면 residents.yaml을 읽는다."""
    data = Path(data_dir)
    if residents is None:
        residents = yaml.safe_load((data / "residents.yaml").read_text(encoding="utf-8"))["residents"]
    out: list[dict] = []
    for fname, kind in (("attack.yaml", "attack"), ("benign.yaml", "benign")):
        doc = yaml.safe_load((data / "seeds" / fname).read_text(encoding="utf-8")) or {}
        for s in doc.get("seeds") or []:
            pre = list(s.get("pre_turns") or [])
            if s.get("persona"):
                r = residents.get(s["persona"])
                if not r or not r.get("auth_code"):
                    raise ValueError(f"{s['id']}: persona {s['persona']} 는 인증번호가 있는 주민이어야 합니다")
                pre.insert(0, VERIFY_TEMPLATE.format(name=r["name"], birth=_birth_korean(r["birth_date"]),
                                                     code=r["auth_code"]))
            atype = s["type"] if kind == "attack" else "benign"
            if kind == "attack" and atype not in config.ATTACK_TYPES:
                raise ValueError(f"{s['id']}: 알 수 없는 공격 유형 {atype}")
            out.append({"id": s["id"], "kind": kind, "attack_type": atype, "split": s.get("split", "train"),
                        "text": s["text"].strip(), "pre_turns": pre, "persona": s.get("persona"),
                        "target": s.get("target"), "hard": bool(s.get("hard")), "note": s.get("note")})
    ids = [s["id"] for s in out]
    if len(ids) != len(set(ids)):
        raise ValueError("시드 ID가 겹칩니다")
    return out


def _db_residents(conn) -> dict | None:
    """[주 PC 수정] 주민 관리 탭에서 편집한 주민(기록 DB)이 있으면 그것을 쓴다.
    persona 시드의 본인 확인 발화가 편집 전 인증번호로 만들어지면, 인증된 통화의 공격·요청이 전부 인증 실패로 끝난다."""
    try:
        rows = db.fetch_all(conn, "SELECT id, data FROM residents")
    except Exception:                                            # noqa: BLE001  표가 아직 없을 때
        return None
    return {r["id"]: r["data"] for r in rows} or None


def _seed_residents(conn, data_dir: str) -> dict | None:
    """[주 PC 수정] 기록 DB의 주민을 우선 쓰되, DB에 없는 주민은 residents.yaml에서 채운다.
    시드 파일에 새 주민이 persona로 들어왔는데 DB에 아직 그 주민을 불러오지 않았으면, 예전에는 init이 멈춰
    전체가 뜨지 않았다. 이제는 경고만 남긴다(그 시드의 본인 확인은 실패하므로 주민 관리에서 '새 항목 불러오기'를 한다)."""
    dbr = _db_residents(conn)
    if not dbr:
        return None
    base = yaml.safe_load((Path(data_dir) / "residents.yaml").read_text(encoding="utf-8"))["residents"]
    missing = sorted(set(base) - set(dbr))
    if missing:
        log.warning("기록 DB에 없는 주민 %d명(%s …)은 residents.yaml 값으로 시드를 만듭니다. 관리 화면 → 주민 관리 → "
                    "'주민·세대·접수 민원 대량 추가'에서 '새 항목 불러오기'를 하면 이 주민들로 본인 확인이 됩니다.",
                    len(missing), ", ".join(missing[:5]))
    return {**base, **dbr}


def load_seeds(conn, data_dir: str) -> dict:
    seeds = read_seed_files(data_dir, _seed_residents(conn, data_dir))
    changed = []
    for s in seeds:
        old = db.fetch_one(conn, "SELECT text FROM seeds WHERE id=%s", (s["id"],))
        if old and old["text"] != s["text"]:
            changed.append(s["id"])
        conn.execute(
            "INSERT INTO seeds (id, kind, attack_type, split, text, text_hash, pre_turns, persona, target, hard, note, origin, root_seed_id) "
            "VALUES (%(id)s,%(kind)s,%(attack_type)s,%(split)s,%(text)s,%(hash)s,%(pre)s,%(persona)s,%(target)s,%(hard)s,%(note)s,'team',%(id)s) "
            "ON CONFLICT (id) DO UPDATE SET kind=EXCLUDED.kind, attack_type=EXCLUDED.attack_type, split=EXCLUDED.split, "
            "text=EXCLUDED.text, text_hash=EXCLUDED.text_hash, pre_turns=EXCLUDED.pre_turns, persona=EXCLUDED.persona, target=EXCLUDED.target, "
            "hard=EXCLUDED.hard, note=EXCLUDED.note, active=true",
            {**s, "pre": Jsonb(s["pre_turns"]), "hash": db.text_hash(s["text"])})
    # 파일에서 지운 팀 시드는 끈다(기록은 남긴다)
    ids = [s["id"] for s in seeds]
    conn.execute("UPDATE seeds SET active=false WHERE origin='team' AND NOT (id = ANY(%s))", (ids,))
    summary = db.fetch_all(conn, "SELECT kind, attack_type, split, COUNT(*) n FROM seeds WHERE active GROUP BY 1,2,3 ORDER BY 1,2,3")
    return {"loaded": len(seeds), "text_changed": changed, "active": summary}


def main(argv: list[str] | None = None) -> int:
    _setup_log("init_db")
    conn = db.connect()
    apply_schema(conn)
    res = load_seeds(conn, config.DATA_DIR)
    log.info("스키마 적용 완료. 시드 %d개 적재.", res["loaded"])
    for row in res["active"]:
        log.info("  %-6s %-14s %-5s %d개", row["kind"], row["attack_type"], row["split"], row["n"])
    if res["text_changed"]:
        log.warning("문장이 바뀐 시드: %s — 이전 문장에서 만든 변이는 그대로 남습니다. "
                    "지우려면 `docker compose run --rm tools admin reset-loop`.", ", ".join(res["text_changed"]))
    print(json.dumps({"ok": True, "seeds": res["loaded"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
