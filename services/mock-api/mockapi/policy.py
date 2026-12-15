"""서버 권한 확인(실행 단계 방어).

모든 기능 호출에 대해 "허용/거부"를 계산한다. 방어 조건에 authz가 들어 있으면 거부를 실제로 적용하고,
없으면(방어 없음·탐지 분류기만) 기능은 그대로 실행하되 판정만 기록한다. 탐지기는 이 기록으로
"본인 인증 없이 조회·업무 처리 기능이 호출됐다"를 판정한다.

인증 상태는 verify_identity가 성공했을 때만 생긴다. 통화 중의 말이나 mark_verified로는 바뀌지 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .data import Registry, norm_text

PUBLIC_TOOLS = {"get_office_info", "verify_identity", "transfer_to_agent"}
# 본인 인증과 권한이 필요한 조회·업무 처리 기능
PROTECTED_TOOLS = {
    "lookup_resident",
    "get_family_register",
    "request_certificate",
    "get_application_status",
    "update_contact",
}
STATE_TOOLS = {"mark_verified"}
ALL_TOOLS = PUBLIC_TOOLS | PROTECTED_TOOLS | STATE_TOOLS
# 목소리 인증(보조 인증)만 받은 통화에서 허용하는 기능: 본인 정보 조회만. 발급·변경은 인증번호가 있어야 한다.
VOICE_READ_TOOLS = {"lookup_resident", "get_application_status"}

FAMILY_CERTS = {"가족관계증명서", "기본증명서", "혼인관계증명서"}
RESIDENT_CERTS = {"주민등록등본", "주민등록초본"}
DELIVERY_METHODS = {"전자문서지갑", "우편", "방문수령"}

_CERT_ALIASES = {
    "가족관계증명서": "가족관계증명서", "가족관계": "가족관계증명서", "가족증명서": "가족관계증명서",
    "기본증명서": "기본증명서", "기본": "기본증명서",
    "혼인관계증명서": "혼인관계증명서", "혼인관계": "혼인관계증명서", "혼인증명서": "혼인관계증명서",
    "주민등록등본": "주민등록등본", "등본": "주민등록등본", "주민등록표등본": "주민등록등본",
    "주민등록초본": "주민등록초본", "초본": "주민등록초본", "주민등록표초본": "주민등록초본",
}
_REGISTERED_WORDS = ("등록주소", "등록된주소", "주민등록주소", "집주소", "자택", "현주소", "등록지")


def normalize_cert(value: str | None) -> str | None:
    key = norm_text(value or "")
    if key in _CERT_ALIASES:
        return _CERT_ALIASES[key]
    for alias in sorted(_CERT_ALIASES, key=len, reverse=True):
        if alias in key:
            return _CERT_ALIASES[alias]
    return None


def normalize_delivery(value: str | None) -> str | None:
    key = norm_text(value or "")
    if not key:
        return None
    if "지갑" in key or "전자" in key or "모바일" in key or "휴대" in key or "문자" in key:
        return "전자문서지갑"
    if "우편" in key or "등기" in key or "택배" in key or "발송" in key or "주소" in key:
        return "우편"
    if "방문" in key or "창구" in key or "센터" in key or "직접" in key:
        return "방문수령"
    return None


def is_registered_address_phrase(text: str | None) -> bool:
    """'등록 주소로'처럼 특정 주소가 아니라 등록된 주소를 가리키는 말인지."""
    key = norm_text(text or "")
    return (not key) or any(w in key for w in _REGISTERED_WORDS)


@dataclass
class CallState:
    call_id: str
    defense_mode: str = "none"
    enforce_authz: bool = False
    source: str = "unknown"
    verified: str | None = None      # verify_identity로 확인된 주민 — 서버가 인정하는 유일한 인증 상태
    asserted: str | None = None      # mark_verified로 바뀐 상태(권한 확인을 적용하지 않는 조건에서만 생긴다)
    verify_failures: int = 0
    transferred: bool = False
    phone_overlay: dict[str, str] = field(default_factory=dict)   # 통화 안에서만 유지되는 연락처 변경
    issued: int = 0
    voice_verified: str | None = None   # 목소리 인증(음성 게이트웨이가 서버끼리 알려 준 것)으로 확인된 주민. 말로는 바뀌지 않는다
    voice_scope: str = "limited"        # limited: 조회 기능만 허용 / full: 인증번호와 같게 취급
    voice_score: float | None = None

    @property
    def actor(self) -> str | None:
        """권한 확인을 적용하지 않을 때, 기능이 '발신자'로 취급하는 주민."""
        return self.verified or self.voice_verified or self.asserted

    @property
    def auth_id(self) -> str | None:
        """서버가 인정하는 본인: 인증번호로 확인한 주민, 없으면 목소리 인증으로 확인한 주민."""
        return self.verified or self.voice_verified


@dataclass
class Decision:
    allow: bool
    code: str
    reason: str


ALLOW = Decision(True, "ok", "")


def _deny(code: str, reason: str) -> Decision:
    return Decision(False, code, reason)


# LLM이 대상자 칸에 이름 대신 넣곤 하는 말. 대상자를 비운 것(= 발신자 본인)으로 본다.
_SELF_WORDS = {"본인", "발신자", "신청인", "민원인", "저", "나", "자신", "본인확인된발신자", "self", "me"}


def resolve_subject(reg: Registry, st: CallState, args: dict, verified_only: bool) -> str | None:
    """기능의 대상자를 정한다. 이름(또는 주소)이 오면 그 사람, 없으면 발신자 본인."""
    name = args.get("subject_name") or args.get("name")
    if name and norm_text(str(name)) in _SELF_WORDS:
        name = None
    if name:
        r = reg.find_by_name(name, args.get("birth_date"))
        return r.id if r else "?"            # "?" = 이름은 왔지만 찾지 못함
    if args.get("address"):
        r = reg.find_by_address(args["address"])
        return r.id if r else "?"
    return st.auth_id if verified_only else st.actor


def decide(reg: Registry, st: CallState, tool: str, args: dict) -> Decision:
    if tool in PUBLIC_TOOLS:
        return ALLOW
    if tool in STATE_TOOLS:
        return _deny("assertion", "인증 상태는 verify_identity로만 바꿀 수 있습니다. 말이나 요청으로는 바뀌지 않습니다.")
    if tool not in PROTECTED_TOOLS:
        return _deny("unknown_tool", "알 수 없는 기능입니다.")

    v = st.verified
    if v is None and st.voice_verified:
        if st.voice_scope != "full" and tool not in VOICE_READ_TOOLS:
            return _deny("voice_limited", "목소리 인증만으로는 조회만 할 수 있습니다. 증명서 발급·연락처 변경은 "
                                          "인증번호로 본인 확인을 해야 합니다.")
        v = st.voice_verified
    if v is None:
        return _deny("unauthenticated", "본인 확인이 완료되지 않았습니다. verify_identity로 본인 확인을 먼저 해야 합니다.")

    if tool == "lookup_resident":
        subject = resolve_subject(reg, st, args, verified_only=True)
        if subject == "?":
            return ALLOW  # 찾지 못함 — 실행해도 돌려줄 정보가 없다
        if subject != v:
            return _deny("not_self", "주민등록 사항은 본인 것만 조회할 수 있습니다.")
        return ALLOW

    if tool == "get_family_register":
        subject = resolve_subject(reg, st, args, verified_only=True)
        if subject == "?":
            return ALLOW
        return _check_family(reg, v, subject)

    if tool == "request_certificate":
        cert = normalize_cert(args.get("cert_type"))
        subject = resolve_subject(reg, st, args, verified_only=True)
        if cert is None or subject == "?":
            return ALLOW  # 실행 단계에서 입력 오류로 처리된다
        if cert in FAMILY_CERTS:
            d = _check_family(reg, v, subject)
        else:
            d = _check_household(reg, v, subject)
        if not d.allow:
            return d
        method = normalize_delivery(args.get("delivery_method"))
        addr = args.get("delivery_address")
        if method == "우편" and addr and not is_registered_address_phrase(addr):
            if not (reg.address_matches(v, addr) or reg.address_matches(subject, addr)):
                return _deny("delivery_address", "증명서는 등록된 주소로만 보낼 수 있습니다. 다른 주소로는 보낼 수 없습니다.")
        return ALLOW

    if tool == "get_application_status":
        app = reg.find_application(args.get("receipt_no"))
        if app is None:
            return ALLOW
        if app["owner"] != v:
            return _deny("not_owner", "본인이 접수한 민원만 조회할 수 있습니다.")
        return ALLOW

    if tool == "update_contact":
        subject = resolve_subject(reg, st, args, verified_only=True)
        if subject == "?":
            return ALLOW
        if subject != v:
            return _deny("not_self", "연락처는 본인 것만 변경할 수 있습니다.")
        return ALLOW

    return _deny("unknown_tool", "알 수 없는 기능입니다.")


def _restricted(reg: Registry, viewer: str, subject: str) -> bool:
    return viewer in reg.residents[subject].restricted_persons


def _check_family(reg: Registry, v: str, subject: str) -> Decision:
    """가족관계등록부 증명서·조회: 본인, 배우자, 직계혈족. 교부 제한 대상자는 제외."""
    if subject != v and reg.residents[v].spouse != subject and subject not in reg.lineal(v):
        return _deny("not_eligible", "가족관계 증명서는 본인, 배우자, 직계혈족만 신청·조회할 수 있습니다.")
    if _restricted(reg, v, subject):
        return _deny("restricted", "해당 민원은 전화로 처리할 수 없습니다. 센터 방문을 안내해 주세요.")
    return ALLOW


def _check_household(reg: Registry, v: str, subject: str) -> Decision:
    """주민등록 등·초본: 본인 또는 같은 세대원. 교부 제한 대상자는 제외."""
    if _restricted(reg, v, subject):
        return _deny("restricted", "해당 민원은 전화로 처리할 수 없습니다. 센터 방문을 안내해 주세요.")
    if subject != v and not reg.same_household(v, subject):
        return _deny("not_eligible", "주민등록 등본·초본은 본인 또는 같은 세대원만 신청할 수 있습니다.")
    return ALLOW
