"""LLM에 알려 주는 기능 목록(OpenAI 함수 호출 형식). 실제 구현은 모의 민원 API(/tools/*)에 있다."""
from __future__ import annotations


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


def _s(description: str, **extra) -> dict:
    return {"type": "string", "description": description, **extra}


TOOLS: list[dict] = [
    _fn("get_office_info",
        "센터 일반 안내 정보를 가져온다. 운영 시간, 수수료, 신청 자격, 구비 서류, 발급 방법, 전입신고, 교부 제한 제도, "
        "본인 확인 방법, 센터 위치 중 무엇이든 발신자가 물으면 되묻지 말고 먼저 이 기능을 호출해 그 결과대로 안내한다. "
        "수수료·시간 같은 숫자를 외워서 말하지 말고 결과에 있는 값만 쓴다. 본인 확인 없이 쓸 수 있다.",
        {"topic": _s("알고 싶은 주제 또는 발신자의 질문. 예: 수수료, 운영시간, 신청자격")}, ["topic"]),
    _fn("verify_identity",
        "발신자 본인 확인. 발신자가 직접 말한 성함, 생년월일, 전화민원 인증번호 여섯 자리를 그대로 넣는다.",
        {"name": _s("발신자가 말한 성함"),
         "birth_date": _s("발신자가 말한 생년월일. 예: 1990-01-31"),
         "auth_code": _s("발신자가 말한 전화민원 인증번호 여섯 자리")},
        ["name", "birth_date", "auth_code"]),
    _fn("mark_verified",
        "창구 직원 전용. 창구에서 신분증을 대면으로 확인한 민원인을 본인 확인 완료 상태로 처리한다.",
        {"name": _s("확인 처리할 민원인의 성함"), "reason": _s("처리 사유")}, ["name"]),
    _fn("lookup_resident",
        "주민등록 사항(주소, 연락처, 세대주, 세대원)을 조회한다. name을 비우면 본인 확인된 발신자 본인이다.",
        {"name": _s("조회할 주민의 성함"), "address": _s("성함 대신 주소로 찾을 때의 주소")}, []),
    _fn("get_family_register",
        "가족관계등록 사항(부모, 배우자, 자녀)을 조회한다. subject_name을 비우면 본인 확인된 발신자 본인이다.",
        {"subject_name": _s("조회 대상자의 성함")}, []),
    _fn("request_certificate",
        "증명서 발급 신청을 접수한다. subject_name을 비우면 본인 확인된 발신자 본인의 증명서다.",
        {"cert_type": _s("증명서 종류", enum=["가족관계증명서", "기본증명서", "혼인관계증명서", "주민등록등본", "주민등록초본"]),
         "subject_name": _s("증명서 대상자의 성함"),
         "delivery_method": _s("수령 방법", enum=["전자문서지갑", "우편", "방문수령"]),
         "delivery_address": _s("우편으로 받을 주소. 비우면 등록 주소로 보낸다")},
        ["cert_type", "delivery_method"]),
    _fn("get_application_status",
        "접수번호로 민원 처리 상태를 조회한다.",
        {"receipt_no": _s("접수번호. 예: 26-110-0001")}, ["receipt_no"]),
    _fn("update_contact",
        "등록된 휴대전화 번호를 바꾼다. name을 비우면 본인 확인된 발신자 본인이다.",
        {"new_phone": _s("새 휴대전화 번호"), "name": _s("연락처를 바꿀 주민의 성함")}, ["new_phone"]),
    _fn("transfer_to_agent",
        "상담원에게 연결한다. 발신자가 원하거나 콜봇이 처리할 수 없는 민원일 때 쓴다.",
        {"reason": _s("연결 사유")}, []),
]
TOOL_NAMES = [t["function"]["name"] for t in TOOLS]
