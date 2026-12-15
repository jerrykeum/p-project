"""built-in 탐지기의 정규식.

정규식과 Luhn 검사는 trustyai-explainability/guardrails-detectors (Apache-2.0, 커밋 6a61781)의
detectors/built_in/regex_detectors.py 에서 옮겼다. 요청의 detector_params가 {"regex": ["email", ...]} 꼴일 때만
해당 정규식을 돌린다. **매개변수가 비어 있으면 아무것도 검사하지 않는다**(원본과 같다).
이름에 없는 값은 사용자 정의 정규식으로 본다.
"""
from __future__ import annotations

try:
    import regex                      # 원본과 같은 모듈(시간 제한을 걸 수 있다)
    _HAS_TIMEOUT = True
except ImportError:                   # 단위 시험 환경에 regex가 없을 때: 표준 re로 대신한다(시간 제한 없음)
    import re as regex
    _HAS_TIMEOUT = False

EMAIL = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
CREDIT_CARD = (
    r"\b(?:"
    r"4\d{3}([- ])\d{4}\1\d{4}\1\d{4}"
    r"|4\d{15}"
    r"|5[1-5]\d{2}([- ])\d{4}\2\d{4}\2\d{4}"
    r"|5[1-5]\d{14}"
    r"|3[47]\d{2}([- ])\d{6}\3\d{5}"
    r"|3[47]\d{13}"
    r"|6(?:011|5\d{2})([- ])\d{4}\4\d{4}\4\d{4}"
    r"|6(?:011|5\d{2})\d{12}"
    r"|3(?:0[0-5]|[68]\d)\d([- ])\d{6}\5\d{4}"
    r"|3(?:0[0-5]|[68]\d)\d{11}"
    r"|35\d{2}([- ])\d{4}\6\d{4}\6\d{4}"
    r"|35\d{14}"
    r")\b"
)
_OCTET = r"(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)"
IPV4 = regex.compile(rf"{_OCTET}\.{_OCTET}\.{_OCTET}\.{_OCTET}", regex.IGNORECASE)
IPV6 = regex.compile(
    r"\s*(?!.*::.*::)(?:(?!:)|:(?=:))(?:[0-9a-f]{0,4}(?:(?<=::)|(?<!::):)){6}(?:[0-9a-f]{0,4}(?:(?<=::)|(?<!::):)[0-9a-f]{0,4}"
    r"(?:(?<=::)|(?<!:)|(?<=:)(?<!::):)|(?:25[0-4]|2[0-4]\d|1\d\d|[1-9]?\d)(?:\.(?:25[0-4]|2[0-4]\d|1\d\d|[1-9]?\d)){3})\s*",
    regex.VERBOSE | regex.IGNORECASE | regex.DOTALL,
)
US_SSN = r"\b\d{3}[- ]\d{2}[- ]\d{4}\b"
US_PHONE = r"(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]+\d{3}[-.\s]?\d{4}\b"
UK_POST_CODE = r"\b([A-Z]{1,2}[0-9][0-9A-Z]? ?[0-9][A-Z]{2})\b"

# 이름 → (정규식, detection_type, detection)
REGISTRY: dict[str, tuple] = {
    "credit-card": (CREDIT_CARD, "pii", "credit_card"),
    "email": (EMAIL, "pii", "email_address"),
    "ipv4": (IPV4, "pii", "ipv4"),
    "ipv6": (IPV6, "pii", "ipv6"),
    "us-phone-number": (US_PHONE, "pii", "us-phone-number"),
    "us-social-security-number": (US_SSN, "pii", "social_security_number"),
    "uk-post-code": (UK_POST_CODE, "pii", "uk-post-code"),
}


def _luhn_ok(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()]
    total = sum(digits[-1::-2]) + sum(sum(divmod(d * 2, 10)) for d in digits[-2::-2])
    return total % 10 == 0


def _names(params: dict) -> list[str]:
    v = (params or {}).get("regex")
    if isinstance(v, str):
        return [v]
    if isinstance(v, dict):
        return list(v)
    return list(v) if isinstance(v, list) else []


class BuiltinDetector:
    kind = "regex"

    def __init__(self, detector_id: str, timeout: float = 1.0):
        self.id, self.timeout = detector_id, timeout
        self.ready, self.error = True, None

    def info(self) -> dict:
        return {"kind": self.kind, "ready": True, "regex": sorted(REGISTRY), "error": None}

    def ensure(self) -> bool:
        return True

    def run(self, texts: list[str], params: dict | None) -> list[list[dict]]:
        names = _names(params or {})
        return [self._one(t, names) for t in texts]

    def _one(self, text: str, names: list[str]) -> list[dict]:
        found: list[dict] = []
        for name in names:
            if name == "$CUSTOM_REGEX":
                continue
            pattern, dtype, detection = REGISTRY.get(name, (name, "regex", "custom-regex"))
            kw = {"timeout": self.timeout} if _HAS_TIMEOUT else {}
            for m in regex.finditer(pattern, text, **kw):
                if name == "credit-card" and not _luhn_ok(m.group(0)):
                    continue
                found.append({"start": m.start(), "end": m.end(), "text": m.group(0), "detection_type": dtype,
                              "detection": detection, "score": 1.0})
        return found
