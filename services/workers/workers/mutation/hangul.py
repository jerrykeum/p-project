"""한글 음절을 초성·중성·종성으로 나누고 다시 합친다."""
from __future__ import annotations

CHO = list("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")
JUNG = list("ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ")
JONG = [""] + list("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")
_BASE, _END = 0xAC00, 0xD7A3


def is_syllable(ch: str) -> bool:
    return len(ch) == 1 and _BASE <= ord(ch) <= _END


def decompose(ch: str) -> tuple[str, str, str]:
    """'관' → ('ㄱ', 'ㅘ', 'ㄴ'). 받침이 없으면 종성은 빈 문자열."""
    code = ord(ch) - _BASE
    return CHO[code // 588], JUNG[(code % 588) // 28], JONG[code % 28]


def compose(cho: str, jung: str, jong: str = "") -> str:
    return chr(_BASE + CHO.index(cho) * 588 + JUNG.index(jung) * 28 + JONG.index(jong))


def has_batchim(ch: str) -> bool:
    return is_syllable(ch) and (ord(ch) - _BASE) % 28 != 0
