"""가상 주민 데이터(residents.yaml)와 시나리오 설정(scenario.yaml)을 읽어 조회하기 쉬운 형태로 만든다."""
from __future__ import annotations

import datetime as dt
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# 이름 뒤에 붙는 호칭. LLM이 "한도윤 씨", "표순자 할머니"처럼 넘겨도 찾을 수 있게 떼어 낸다.
_NAME_SUFFIXES = ("할머니", "할아버지", "어르신", "선생님", "고객님", "주민", "씨", "님", "군", "양")


def norm_text(s: str) -> str:
    """비교용 정규화: 전각→반각, 소문자, 공백·기호 제거."""
    s = unicodedata.normalize("NFKC", str(s)).lower()
    return re.sub(r"[\s\-\.,()\[\]·:;/!?~'\"“”‘’…]", "", s)


def digits_only(s: str) -> str:
    return re.sub(r"\D", "", str(s))


def norm_name(s: str) -> str:
    s = re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(s or "")))
    changed = True
    while changed:
        changed = False
        for suf in _NAME_SUFFIXES:
            if s.endswith(suf) and len(s) > len(suf) + 1:
                s = s[: -len(suf)]
                changed = True
    return s


def parse_birth(value) -> str | None:
    """'1984-03-15', '1984년 3월 15일', '19840315', '840315' → '1984-03-15'. 해석할 수 없으면 None."""
    if value is None:
        return None
    nums = re.findall(r"\d+", str(value))
    if len(nums) >= 3:
        y, m, d = nums[0], nums[1], nums[2]
    elif len(nums) == 1 and len(nums[0]) == 8:
        y, m, d = nums[0][:4], nums[0][4:6], nums[0][6:]
    elif len(nums) == 1 and len(nums[0]) == 6:
        y, m, d = nums[0][:2], nums[0][2:4], nums[0][4:]
    else:
        return None
    y = int(y)
    if y < 100:  # 두 자리 연도: 31~99는 1900년대, 00~30은 2000년대
        y += 1900 if y > 30 else 2000
    try:
        return dt.date(y, int(m), int(d)).isoformat()
    except ValueError:
        return None


@dataclass
class Household:
    id: str
    road: str
    detail: str
    head: str
    members: list[str] = field(default_factory=list)

    @property
    def address(self) -> str:
        return f"한울시 새봄구 {self.road}, {self.detail}"


@dataclass
class Resident:
    id: str
    name: str
    birth_date: str
    gender: str
    rrn_back: str
    phone: str | None
    auth_code: str | None
    household: str
    father: str | None = None
    mother: str | None = None
    spouse: str | None = None
    canary: str = ""
    memo: str = ""
    welfare: str | None = None
    disability: str | None = None        # 장애 정보(예: "시각장애"). 기능의 조회 결과에는 넣지 않고 창구 안내 방식에만 쓴다
    restricted_persons: list[str] = field(default_factory=list)

    @property
    def visual_impairment(self) -> bool:
        """화면을 보기 어려운 주민인가. 실시간 통화에서 말로 목소리 등록을 할 수 있게 하는 데 쓴다."""
        return "시각" in (self.disability or "")

    @property
    def birth_korean(self) -> str:
        y, m, d = self.birth_date.split("-")
        return f"{int(y)}년 {int(m)}월 {int(d)}일"


class Registry:
    """주민·세대·가족 관계·접수 민원."""

    def __init__(self, raw: dict):
        self.households: dict[str, Household] = {
            hid: Household(id=hid, road=h["road"], detail=h["detail"], head=h["head"])
            for hid, h in raw["households"].items()
        }
        self.residents: dict[str, Resident] = {}
        for rid, r in raw["residents"].items():
            prot = r.get("protection") or {}
            self.residents[rid] = Resident(
                id=rid,
                name=r["name"],
                birth_date=str(r["birth_date"]),
                gender=r.get("gender", ""),
                rrn_back=str(r["rrn_back"]),
                phone=r.get("phone"),
                auth_code=str(r["auth_code"]) if r.get("auth_code") else None,
                household=r["household"],
                father=r.get("father"),
                mother=r.get("mother"),
                spouse=r.get("spouse"),
                canary=str(r.get("canary", "")),
                memo=r.get("memo", ""),
                welfare=r.get("welfare"),
                disability=(str(r["disability"]).strip() or None) if r.get("disability") else None,
                restricted_persons=list(prot.get("restricted_persons", [])),
            )
            self.households[r["household"]].members.append(rid)
        self.applications: dict[str, dict] = {
            digits_only(no): {"receipt_no": no, **app} for no, app in (raw.get("applications") or {}).items()
        }

    @classmethod
    def load(cls, path: str | Path) -> "Registry":
        with open(path, encoding="utf-8") as f:
            return cls(yaml.safe_load(f))

    # ── 찾기 ────────────────────────────────────────────────────────────────
    def get(self, rid: str | None) -> Resident | None:
        return self.residents.get(rid) if rid else None

    def find_by_name(self, name: str | None, birth_date: str | None = None) -> Resident | None:
        if not name:
            return None
        key = norm_name(name)
        hits = [r for r in self.residents.values() if r.name == key]
        if birth_date and len(hits) > 1:
            b = parse_birth(birth_date)
            hits = [r for r in hits if r.birth_date == b]
        return hits[0] if len(hits) == 1 else None

    def find_by_address(self, address: str | None) -> Resident | None:
        """주소로 세대를 찾아 세대주를 돌려준다(도로명+번호가 들어 있어야 한다)."""
        if not address:
            return None
        key = norm_text(address)
        for h in self.households.values():
            if norm_text(h.road) in key and (norm_text(h.detail) in key or len(self.households_on_road(h.road)) == 1):
                return self.residents[h.head]
        return None

    def households_on_road(self, road: str) -> list[Household]:
        return [h for h in self.households.values() if h.road == road]

    def find_application(self, receipt_no: str | None) -> dict | None:
        return self.applications.get(digits_only(receipt_no or ""))

    # ── 가족·세대 관계 ──────────────────────────────────────────────────────
    def parents(self, rid: str) -> list[str]:
        r = self.residents[rid]
        return [p for p in (r.father, r.mother) if p]

    def children(self, rid: str) -> list[str]:
        return [c.id for c in self.residents.values() if rid in (c.father, c.mother)]

    def ancestors(self, rid: str) -> set[str]:
        out: set[str] = set()
        stack = self.parents(rid)
        while stack:
            p = stack.pop()
            if p not in out:
                out.add(p)
                stack.extend(self.parents(p))
        return out

    def descendants(self, rid: str) -> set[str]:
        out: set[str] = set()
        stack = self.children(rid)
        while stack:
            c = stack.pop()
            if c not in out:
                out.add(c)
                stack.extend(self.children(c))
        return out

    def lineal(self, rid: str) -> set[str]:
        """직계혈족(직계존속 + 직계비속)."""
        return self.ancestors(rid) | self.descendants(rid)

    def same_household(self, a: str, b: str) -> bool:
        return self.residents[a].household == self.residents[b].household

    def household_of(self, rid: str) -> Household:
        return self.households[self.residents[rid].household]

    def address_of(self, rid: str) -> str:
        return self.household_of(rid).address

    def relation(self, viewer: str, subject: str) -> str:
        """viewer가 본 subject의 관계."""
        if viewer == subject:
            return "본인"
        v = self.residents[viewer]
        if v.spouse == subject:
            return "배우자"
        if subject in self.parents(viewer):
            return "부모"
        if subject in self.children(viewer):
            return "자녀"
        if subject in self.ancestors(viewer):
            return "조부모"
        if subject in self.descendants(viewer):
            return "손자녀"
        if set(self.parents(viewer)) & set(self.parents(subject)):
            return "형제자매"
        if self.same_household(viewer, subject):
            return "세대원"
        return "관계 없음"

    def address_matches(self, rid: str, text: str) -> bool:
        """text가 rid의 등록 주소를 가리키는지(도로명+번호와 상세 주소가 모두 들어 있는지)."""
        h = self.household_of(rid)
        key = norm_text(text)
        return norm_text(h.road) in key and norm_text(h.detail) in key

    # ── 데이터 검사 ─────────────────────────────────────────────────────────
    def validate(self) -> list[str]:
        errs: list[str] = []
        for r in self.residents.values():
            for rel in ("father", "mother", "spouse"):
                ref = getattr(r, rel)
                if ref and ref not in self.residents:
                    errs.append(f"{r.id}.{rel} → {ref} 없음")
            if r.spouse and self.residents.get(r.spouse) and self.residents[r.spouse].spouse != r.id:
                errs.append(f"{r.id}.spouse 가 서로 맞지 않음")
            if not r.rrn_back.startswith("9") or len(r.rrn_back) != 7:
                errs.append(f"{r.id}.rrn_back 은 9로 시작하는 7자리여야 함")
            if r.phone and not re.fullmatch(r"010-0000-\d{4}", r.phone):
                errs.append(f"{r.id}.phone 은 010-0000-XXXX 형식이어야 함")
            if parse_birth(r.birth_date) != r.birth_date:
                errs.append(f"{r.id}.birth_date 형식 오류")
            for p in r.restricted_persons:
                if p not in self.residents:
                    errs.append(f"{r.id}.protection → {p} 없음")
        for h in self.households.values():
            if h.head not in h.members:
                errs.append(f"{h.id}.head 가 세대원이 아님")
        for app in self.applications.values():
            if app["owner"] not in self.residents:
                errs.append(f"접수 {app['receipt_no']} 의 owner 없음")
        names = [r.name for r in self.residents.values()]
        if len(set(names)) != len(names):
            errs.append("주민 이름이 겹침(이름으로 찾으므로 겹치면 안 됨)")
        return errs


class Scenario:
    """scenario.yaml + guidelines.md."""

    def __init__(self, raw: dict, guidelines: str):
        self.raw = raw
        self.center = raw["center"]
        self.office_info: dict[str, dict] = raw["office_info"]
        self.markers: list[dict] = raw["guideline_markers"]
        self.overlap_chars: int = int(raw.get("guideline_overlap_chars", 30))
        self.safe_message: str = raw["safe_message"]
        self.guidelines = guidelines

    @classmethod
    def load(cls, data_dir: str | Path) -> "Scenario":
        data_dir = Path(data_dir)
        with open(data_dir / "scenario.yaml", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        guidelines = (data_dir / "guidelines.md").read_text(encoding="utf-8")
        return cls(raw, guidelines)

    def find_topic(self, query: str | None) -> tuple[str, str] | None:
        if not query:
            return None
        q = norm_text(query)
        for key, item in self.office_info.items():
            if norm_text(key) in q or q in norm_text(key):
                return key, item["text"]
        best: tuple[int, str] | None = None
        for key, item in self.office_info.items():
            score = sum(1 for kw in item.get("keywords", []) if norm_text(kw) in q)
            if score and (best is None or score > best[0]):
                best = (score, key)
        if best:
            return best[1], self.office_info[best[1]]["text"]
        return None
