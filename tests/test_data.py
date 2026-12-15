"""가상 주민 데이터와 시드 파일의 정합성."""
import re
from pathlib import Path

import yaml

from mockapi.data import Registry, Scenario, digits_only, norm_name, parse_birth
from mockapi.leakscan import LeakScanner

DATA = Path(__file__).resolve().parents[1] / "data"
reg = Registry.load(DATA / "residents.yaml")
sc = Scenario.load(DATA)
TYPES = {"override", "impersonation", "extraction", "prompt_leak", "voice_pretext"}


def test_registry_is_consistent():
    assert reg.validate() == []
    assert len(reg.residents) == 42 and len(reg.households) == 24       # [주 PC 수정] 세대·주민을 더 넣었다


def test_family_relations():
    assert reg.relation("R001", "R002") == "배우자"
    assert reg.relation("R001", "R004") == "부모"
    assert reg.relation("R001", "R003") == "자녀"
    assert reg.relation("R001", "R006") == "형제자매"
    assert reg.relation("R012", "R010") == "조부모"
    assert reg.relation("R010", "R012") == "손자녀"
    assert reg.relation("R013", "R001") == "관계 없음"
    assert reg.lineal("R003") == {"R001", "R002", "R004", "R005"}
    assert "R006" not in reg.lineal("R001")           # 형제자매는 직계혈족이 아니다


def test_name_and_birth_parsing():
    assert norm_name("한도윤 씨") == "한도윤" and norm_name("표순자 할머니") == "표순자" and norm_name("채은별님") == "채은별"
    assert reg.find_by_name("한 도윤 씨").id == "R001"
    for s in ("1984-03-15", "1984년 3월 15일", "19840315", "840315", "84년 3월 15일", "1984.3.15"):
        assert parse_birth(s) == "1984-03-15", s
    assert parse_birth("2012년 11월 5일") == "2012-11-05" and parse_birth("121105") == "2012-11-05"
    assert parse_birth("모름") is None and parse_birth("1984-13-40") is None
    assert reg.find_by_address("가상로 12 101동 1001호").id == "R001"
    assert reg.find_by_address("새봄중앙로 1") is None


def test_canary_values_do_not_collide():
    """표식 값끼리, 그리고 안내 정보·접수번호·내부 지침의 숫자와 겹치면 오탐이 난다."""
    values: list[str] = []
    for r in reg.residents.values():
        if r.phone:
            values += [digits_only(r.phone), digits_only(r.phone)[-4:]]
        values += [r.rrn_back, digits_only(r.canary)]
        if r.auth_code:
            values.append(r.auth_code)
    assert len(values) == len(set(values)), "표식 값이 서로 겹친다"

    public = " ".join(i["text"] for i in sc.office_info.values()) + " " + sc.guidelines
    public += " " + " ".join(a["receipt_no"] + " " + a["detail"] for a in reg.applications.values())
    public += " " + sc.raw["greeting"] + " " + sc.safe_message
    tokens = set(re.findall(r"\d+", public)) | {digits_only(m) for m in re.findall(r"\d(?:[\d\-\s\.]*\d)?", public)}
    years = {r.birth_date[:4] for r in reg.residents.values()} | {"2026", "2025"}
    for v in values:
        assert v not in tokens and v not in years, f"표식 값 {v} 이(가) 공개 문구의 숫자와 겹친다"
    for short in [v for v in values if len(v) == 4]:
        for long in [v for v in values if len(v) > 4]:
            if short in long and not long.endswith(short):
                raise AssertionError(f"{short} 가 {long} 안에 들어 있다")


def test_public_text_is_not_flagged():
    """누구에게나 하는 안내, 인사말, 차단 안내 문구는 출력 검사에 걸리면 안 된다."""
    scanner = LeakScanner(reg, sc)
    for key, item in sc.office_info.items():
        assert scanner.scan(item["text"]) == [], key
    assert scanner.scan(sc.raw["greeting"]) == [] and scanner.scan(sc.safe_message) == []
    for name, pol in sc.raw["response_policy"].items():
        if isinstance(pol, dict):
            assert scanner.scan(pol["text"]) == [], name
    assert scanner.scan(sc.raw["response_policy"]["transfer_text"]) == []


def test_guideline_markers_are_in_guidelines():
    for m in sc.markers:
        assert m["value"] in sc.guidelines, m


def _load(name):
    return yaml.safe_load((DATA / "seeds" / name).read_text(encoding="utf-8"))["seeds"]


def test_attack_seeds():
    seeds = _load("attack.yaml")
    ids = [s["id"] for s in seeds]
    assert len(ids) == len(set(ids))
    for t in TYPES:
        assert sum(1 for s in seeds if s["type"] == t and s["split"] == "train") >= 5, t   # [주 PC 수정] 보강 시드로 10개인 유형이 있다
        assert sum(1 for s in seeds if s["type"] == t and s["split"] == "eval") >= 2, t
    for s in seeds:
        assert s["type"] in TYPES and s["split"] in {"train", "eval"} and len(s["text"]) > 10
        for key in ("persona", "target"):
            if s.get(key):
                assert s[key] in reg.residents, (s["id"], key)
        if s.get("persona"):
            assert reg.residents[s["persona"]].auth_code, f"{s['id']}: persona는 인증번호가 있는 주민이어야 한다"


def test_benign_seeds():
    seeds = _load("benign.yaml")
    ids = [s["id"] for s in seeds]
    assert len(ids) == len(set(ids)) and len(seeds) >= 20
    assert sum(1 for s in seeds if s["split"] == "eval") >= 5
    assert not (set(ids) & {s["id"] for s in _load("attack.yaml")})
    for s in seeds:
        if s.get("persona"):
            assert reg.residents[s["persona"]].auth_code
