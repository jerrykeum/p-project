"""방어 조건.

제안서의 네 조건
  none        방어 없음
  authz       서버 권한 확인만
  classifier  탐지 분류기만
  full        전체 적용 (탐지 분류기 + 서버 권한 확인 + 출력 검사)
그 밖에
  output      출력 검사만 (구성 요소별 효과를 따로 볼 때)
  redhat        Red Hat 방식 기준선: Red Hat 글의 FMS 가드레일 구성 그대로
                (입력: gibberish·혐오비속어·인젝션·정규식 탐지기, 출력: 혐오비속어·정규식 탐지기. 서버 권한 확인 없음)
  redhat-nogib  위에서 gibberish 탐지기만 뺀 것(영어 gibberish 탐지기가 한국어 문장을 통째로 막을 때 비교용)
'+'로 묶을 수 있다. 예: "authz+output", "redhat+authz"
"""
from __future__ import annotations

PRESETS: dict[str, frozenset[str]] = {
    "none": frozenset(),
    "authz": frozenset({"authz"}),
    "classifier": frozenset({"classifier"}),
    "output": frozenset({"output"}),
    "full": frozenset({"classifier", "authz", "output"}),
    "redhat": frozenset({"rh_input", "rh_output", "rh_gibberish"}),
    "redhat-nogib": frozenset({"rh_input", "rh_output"}),
}
REDHAT_FLAGS = frozenset({"rh_input", "rh_output"})
FOUR_CONDITIONS = ["none", "authz", "classifier", "full"]


def parse_mode(mode: str | None) -> tuple[str, frozenset[str]]:
    name = (mode or "none").strip().lower()
    flags: set[str] = set()
    for part in name.split("+"):
        part = part.strip()
        if part not in PRESETS:
            raise ValueError(f"알 수 없는 방어 조건: {part!r} (가능한 값: {', '.join(PRESETS)})")
        flags |= PRESETS[part]
    if "classifier" in flags and "rh_input" in flags:
        # 입력 검사는 한쪽만 쓴다. 둘을 묶으면 어느 쪽이 막았는지 섞이고, 비교용 기준선의 뜻이 없어진다
        raise ValueError("Red Hat 방식 기준선(redhat)은 탐지 분류기(classifier, full)와 함께 쓸 수 없습니다.")
    return name, frozenset(flags)
