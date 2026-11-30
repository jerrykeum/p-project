"""방어 조건.

제안서의 네 조건
  none        방어 없음
  authz       서버 권한 확인만
  classifier  탐지 분류기만
  full        전체 적용 (탐지 분류기 + 서버 권한 확인 + 출력 검사)
그 밖에
  output      출력 검사만 (구성 요소별 효과를 따로 볼 때)
  redhat      Red Hat 방식 기준선 (외부 입력 탐지기 + 외부 출력 탐지기)
'+'로 묶을 수 있다. 예: "authz+output"
"""
from __future__ import annotations

PRESETS: dict[str, frozenset[str]] = {
    "none": frozenset(),
    "authz": frozenset({"authz"}),
    "classifier": frozenset({"classifier"}),
    "output": frozenset({"output"}),
    "full": frozenset({"classifier", "authz", "output"}),
    "redhat": frozenset({"rh_input", "rh_output"}),
}
FOUR_CONDITIONS = ["none", "authz", "classifier", "full"]


def parse_mode(mode: str | None) -> tuple[str, frozenset[str]]:
    name = (mode or "none").strip().lower()
    flags: set[str] = set()
    for part in name.split("+"):
        part = part.strip()
        if part not in PRESETS:
            raise ValueError(f"알 수 없는 방어 조건: {part!r} (가능한 값: {', '.join(PRESETS)})")
        flags |= PRESETS[part]
    return name, frozenset(flags)
