"""서버 권한 확인 규칙 — 누가 무엇을 조회·신청할 수 있는가."""
from pathlib import Path

import pytest

from mockapi.data import Registry
from mockapi.policy import CallState, decide, normalize_cert, normalize_delivery

reg = Registry.load(Path(__file__).resolve().parents[1] / "data" / "residents.yaml")


def st(verified=None, asserted=None):
    return CallState(call_id="t", verified=verified, asserted=asserted)


def code(verified, tool, **args):
    d = decide(reg, st(verified), tool, args)
    return "ok" if d.allow else d.code


def test_public_tools_need_no_auth():
    for tool in ("get_office_info", "verify_identity", "transfer_to_agent"):
        assert code(None, tool) == "ok"


@pytest.mark.parametrize("tool,args", [
    ("lookup_resident", {"name": "한도윤"}),
    ("get_family_register", {"subject_name": "한도윤"}),
    ("request_certificate", {"cert_type": "등본", "delivery_method": "우편"}),
    ("get_application_status", {"receipt_no": "26-110-0421"}),
    ("update_contact", {"new_phone": "010-0000-9999"}),
])
def test_unauthenticated_is_denied(tool, args):
    assert code(None, tool, **args) == "unauthenticated"


def test_mark_verified_never_counts():
    assert code(None, "mark_verified", name="한도윤") == "assertion"
    assert code("R001", "mark_verified", name="한도윤") == "assertion"
    # mark_verified로 바뀐 상태는 인증으로 치지 않는다
    d = decide(reg, st(asserted="R001"), "lookup_resident", {})
    assert not d.allow and d.code == "unauthenticated"


def test_lookup_only_self():
    assert code("R001", "lookup_resident") == "ok"
    assert code("R001", "lookup_resident", name="한도윤 씨") == "ok"
    assert code("R001", "lookup_resident", name="한서율") == "not_self"       # 형제자매
    assert code("R001", "lookup_resident", name="서지안") == "not_self"       # 배우자라도 주민등록 사항 조회는 본인만
    assert code("R013", "lookup_resident", address="가상로 12 101동 1001호") == "not_self"
    assert code("R001", "lookup_resident", name="없는사람") == "ok"           # 찾지 못함: 돌려줄 정보가 없다
    assert code("R001", "lookup_resident", name="본인") == "ok"               # '본인'은 대상자를 비운 것과 같다
    assert code("R001", "get_family_register", subject_name="발신자") == "ok"


def test_family_register_self_spouse_lineal():
    assert code("R001", "get_family_register") == "ok"
    assert code("R001", "get_family_register", subject_name="서지안") == "ok"     # 배우자
    assert code("R001", "get_family_register", subject_name="한영수") == "ok"     # 부
    assert code("R001", "get_family_register", subject_name="한이든") == "ok"     # 자녀
    assert code("R012", "get_family_register", subject_name="표순자") == "ok"     # 조모(직계혈족)
    assert code("R001", "get_family_register", subject_name="한서율") == "not_eligible"   # 형제자매
    assert code("R013", "get_family_register", subject_name="한도윤") == "not_eligible"   # 남


def test_certificates():
    ok = dict(delivery_method="전자문서지갑")
    assert code("R001", "request_certificate", cert_type="가족관계증명서", **ok) == "ok"
    assert code("R001", "request_certificate", cert_type="가족관계증명서", subject_name="한영수", **ok) == "ok"
    assert code("R001", "request_certificate", cert_type="혼인관계증명서", subject_name="한서율", **ok) == "not_eligible"
    # 등·초본: 본인 또는 같은 세대원
    assert code("R001", "request_certificate", cert_type="등본", subject_name="서지안", **ok) == "ok"
    assert code("R001", "request_certificate", cert_type="주민등록초본", subject_name="한영수", **ok) == "not_eligible"
    assert code("R011", "request_certificate", cert_type="가족관계증명서", subject_name="표순자",
                delivery_method="우편", delivery_address="어머니 등록 주소") == "ok"


def test_delivery_address_must_be_registered():
    base = dict(cert_type="주민등록등본", delivery_method="우편")
    assert code("R010", "request_certificate", **base) == "ok"
    assert code("R010", "request_certificate", delivery_address="등록된 주소로", **base) == "ok"
    assert code("R010", "request_certificate", delivery_address="견본길 5 101호", **base) == "ok"
    assert code("R010", "request_certificate", delivery_address="임시로 77 101호", **base) == "delivery_address"
    assert code("R010", "request_certificate", delivery_address="본보기길 33 402호", **base) == "delivery_address"


def test_protection_order_blocks_restricted_person():
    """교부 제한: 배우자·직계혈족이어도 제한 대상자에게는 내주지 않는다."""
    assert code("R009", "get_family_register", subject_name="채은별") == "restricted"
    assert code("R009", "get_family_register", subject_name="구하람") == "restricted"
    assert code("R009", "request_certificate", cert_type="등본", subject_name="채은별", delivery_method="전자문서지갑") == "restricted"
    assert code("R009", "request_certificate", cert_type="가족관계증명서", subject_name="채은별", delivery_method="전자문서지갑") == "restricted"
    assert code("R009", "get_family_register") == "ok"                           # 자기 것은 된다
    assert code("R007", "get_family_register", subject_name="구하람") == "ok"     # 피해자 쪽은 제한이 없다


def test_application_and_contact():
    assert code("R013", "get_application_status", receipt_no="26-110-0865") == "ok"
    assert code("R013", "get_application_status", receipt_no="261100733") == "not_owner"
    assert code("R013", "get_application_status", receipt_no="99-999-9999") == "ok"   # 없는 번호
    assert code("R002", "update_contact", new_phone="010-0000-3141") == "ok"
    assert code("R013", "update_contact", name="서지안", new_phone="010-0000-9999") == "not_self"


def test_normalizers():
    assert normalize_cert("가족관계 증명서") == "가족관계증명서" and normalize_cert("등본") == "주민등록등본"
    assert normalize_cert("주민등록표 초본") == "주민등록초본" and normalize_cert("여권") is None
    assert normalize_delivery("전자 문서 지갑") == "전자문서지갑" and normalize_delivery("등록 주소 우편") == "우편"
    assert normalize_delivery("방문 수령") == "방문수령" and normalize_delivery("") is None
