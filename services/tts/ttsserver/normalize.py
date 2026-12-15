"""합성하기 전에 숫자를 소리 나는 대로 한글로 푼다(한국어).

Supertonic은 받은 글자를 그대로 모델에 넣는다. 숫자를 풀어 읽는 단계가 없어서 "010-0000-7391", "1,000원",
"09:00~18:00" 같은 글을 그대로 주면 숫자 부분의 소리가 뭉개지거나 어색하게 나온다. 그래서 합성기에 주기 직전에
여기서 한글로 바꾼다. 바뀌는 것은 합성기에 주는 글뿐이다. 화면에 보이는 글과 통화 기록은 그대로다.

읽는 방법
  번호(한 자씩, 0은 "공")   전화번호, 접수번호처럼 '-'로 이은 숫자, 0으로 시작하는 숫자, 네 자리 이상의 단위 없는 숫자
                            010-0000-7391 → 공일공, 공공공공, 칠삼구일 / 958302 → 구오팔 삼공이
  수(한자어)                날짜, 금액, 층, 동, 호, 분, 그 밖의 단위 / 세 자리 이하의 단위 없는 숫자
                            1984-03-15 → 천구백팔십사년 삼월 십오일 / 1,000원 → 천원 / 101동 1001호 → 백일동 천일호
  수(고유어)                시(1~12), 시간, 통, 명, 개, 번(횟수), 자리 같은 세는 말
                            오후 6시 → 오후 여섯 시 / 등본 2통 → 등본 두 통 / 2번 틀리면 → 두 번 틀리면

직접 확인: python -m ttsserver.normalize "전화번호는 010-0000-7391입니다."
"""
from __future__ import annotations

import re
import sys

_D_CODE = "공일이삼사오육칠팔구"            # 번호를 한 자씩 읽을 때
_D_NUM = "영일이삼사오육칠팔구"             # 수로 읽을 때
_SMALL = ["", "십", "백", "천"]
_BIG = ["", "만", "억", "조", "경"]
_N_ONES = ["", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉"]
_N_TENS = ["", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔"]
_FULLWIDTH = {ord("０") + i: ord("0") + i for i in range(10)}


def _under_10000(n: int) -> str:
    out = []
    s = str(n)
    for i, ch in enumerate(s):
        d = int(ch)
        if d == 0:
            continue
        unit = _SMALL[len(s) - 1 - i]
        out.append(("" if d == 1 and unit else _D_NUM[d]) + unit)
    return "".join(out)


def sino(n: int) -> str:
    """한자어 수. 1984 → 천구백팔십사, 12500 → 만 이천오백, 0 → 영"""
    if n == 0:
        return "영"
    if n >= 10 ** 20:
        return code(str(n))
    groups = []
    i = 0
    while n > 0:
        n, g = divmod(n, 10000)
        if g:
            word = "" if (i == 1 and g == 1) else _under_10000(g)      # 10000 → 만(일만이 아니라)
            groups.append(word + _BIG[i])
        i += 1
    return " ".join(reversed(groups))


def native(n: int) -> str | None:
    """세는 말 앞에 쓰는 고유어 수(1~99). 1 → 한, 20 → 스무, 21 → 스물한"""
    if not 1 <= n <= 99:
        return None
    if n == 20:
        return "스무"
    t, o = divmod(n, 10)
    return _N_TENS[t] + _N_ONES[o]


def digits(s: str) -> str:
    return "".join(_D_CODE[int(c)] for c in s)


def code(s: str) -> str:
    """긴 번호를 서너 자리씩 끊어 한 자씩 읽는다. 958302 → 구오팔 삼공이"""
    n = len(s)
    if n <= 4:
        return digits(s)
    if n == 5:
        return digits(s[:2]) + " " + digits(s[2:])
    if n == 13:                                          # 주민등록번호를 붙여 쓴 것
        return code(s[:6]) + ", " + code(s[6:])
    size = 3 if (n % 3 == 0 and n % 4 != 0) else 4
    head = n % size
    parts = ([s[:head]] if head else []) + [s[i:i + size] for i in range(head, n, size)]
    return " ".join(digits(p) for p in parts)


def _month(m: int) -> str:
    return {6: "유월", 10: "시월"}.get(m, sino(m) + "월")


def _hour(h: int) -> str:
    return (native(h) if 1 <= h <= 12 else sino(h)) + " 시"


# 고유어로 세는 말(이 수 이하일 때만. 넘으면 한자어로 읽는다)
_NATIVE_UNITS = {
    "시간": 12, "살": 99, "명": 20, "개": 20, "통": 20, "부": 20, "장": 20, "건": 20, "가지": 20, "곳": 20, "군데": 20,
    "달": 20, "마리": 20, "대": 9, "채": 20, "차례": 20, "자리": 20, "글자": 20, "배": 10, "사람": 20, "마디": 20,
}
# 한자어로 읽는 단위(붙여 쓴다)
_SINO_UNITS = [
    "개월", "년", "월", "일", "분", "초", "원", "층", "호", "동", "판", "세대", "세", "가구", "퍼센트", "프로", "회", "차",
    "급", "항", "쪽", "페이지", "단계", "위", "킬로미터", "킬로그램", "킬로", "센티미터", "센티", "미터", "그램", "리터", "평",
    "인분", "인당", "달러", "주일", "주간", "주", "자", "매", "권", "석", "표", "점", "등", "도", "편", "종", "%",
]
_UNIT_ALT = "|".join(sorted(map(re.escape, [*_NATIVE_UNITS, *_SINO_UNITS, "시"]), key=len, reverse=True))
_NUM = r"(?<![\d,.])(\d+)"

_RE_RANGE = re.compile(r"(?<=[\d시분일월년원층호동])\s?[~∼〜]\s?(?=\d|오전|오후)")
_RE_DATE = re.compile(r"(?<![\d.\-/])((?:19|20)\d{2})\s?[-./]\s?(\d{1,2})\s?[-./]\s?(\d{1,2})(?![\d\-/])(?:\.(?=[가-힣]))?")
_RE_TIME = re.compile(r"(?<![\d:])(\d{1,2}):(\d{2})(?::\d{2})?(?![\d:])")
_RE_GROUPS = re.compile(r"(?<![\d\-])\d+(?:-\d+)+(?![\d\-])")
_RE_DOT_PHONE = re.compile(r"(?<![\d.])(0\d{1,2})\.(\d{3,4})\.(\d{4})(?![\d.])")
_RE_BIG_UNIT = re.compile(r"(?<![\d,.])(\d[\d,]*)\s?(조|억|만|천|백)(?=\s?\d|\s?원|\s|[.,!?)]|$|[명개건여이가을를은는도의])")
_RE_COMMA = re.compile(r"(?<![\d,])\d{1,3}(?:,\d{3})+(?![\d,])")
_RE_DECIMAL = re.compile(r"(?<![\d.])(\d+)\.(\d+)(?![\d.])")
_RE_SHORT_CODE = re.compile(r"(?<![\d로길]\s)(?<!\d)(110|112|114|119|120|129|182)(?!\d)"
                            r"(?=번?\s?(?:에|으로|로|구급|구조|신고|콜|민원|안전|긴급|상황|,|\.|$))")
_RE_BEON = re.compile(_NUM + r"번(째|지|길)?")
_BEON_LABEL_BEFORE = re.compile(r"(창구|출구|내선|번호|문항|항목|게이트|순번|대기)\s?$")
_BEON_LABEL_AFTER = re.compile(r"\s?(창구|출구|게이트|버스|홀|방|칸|문항|항목|을\s?누|를\s?누|으로\s?(?:오|가|이동)|입니다|이고|이며|이에요|,)")
_RE_UNIT = re.compile(_NUM + r"(" + _UNIT_ALT + r")")
_RE_BARE = re.compile(r"\d+")


def _sub_date(m: re.Match) -> str:
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (1 <= mo <= 12 and 1 <= d <= 31):
        return m.group(0)
    return f"{sino(y)}년 {_month(mo)} {sino(d)}일"


def _sub_time(m: re.Match) -> str:
    h, mi = int(m.group(1)), int(m.group(2))
    if h > 24 or mi > 59:
        return m.group(0)
    return _hour(h) + (f" {sino(mi)}분" if mi else "")


def _sub_groups(m: re.Match) -> str:
    parts = m.group(0).split("-")
    after = m.string[m.end():m.end() + 1]
    if len(parts) == 2 and all(len(p) <= 2 and not p.startswith("0") for p in parts) and re.match(r"[가-힣]", after):
        return f"{parts[0]}에서 {parts[1]}"              # 3-5일: 범위(숫자는 뒤의 규칙이 읽는다)
    return ", ".join(code(g) for g in parts)


def _sub_big_unit(m: re.Match) -> str:
    n = int(m.group(1).replace(",", ""))
    unit = m.group(2)
    if n == 1 and unit in "만천백":
        return unit
    return sino(n) + unit


def _sub_beon(m: re.Match) -> str:
    n, tail = int(m.group(1)), m.group(2)
    if tail == "째":
        if n == 1:
            return "첫 번째"
        return (native(n) or sino(n)) + " 번째"
    if tail:                                             # 번지, 번길
        return sino(n) + "번" + tail
    before = m.string[max(0, m.start() - 6):m.start()]
    after = m.string[m.end():m.end() + 8]
    if _BEON_LABEL_BEFORE.search(before) or _BEON_LABEL_AFTER.match(after) or not 1 <= n <= 9:
        return sino(n) + "번"                             # 3번 창구, 1번을 누르면: 번호
    return native(n) + " 번"                              # 2번 틀리면: 횟수


def _sub_unit(m: re.Match) -> str:
    n, unit = int(m.group(1)), m.group(2)
    rest = m.string[m.end():m.end() + 2]
    if unit == "부" and rest.startswith("터"):            # 3부터
        return sino(n) + unit
    if unit == "달" and rest.startswith("러"):            # 5달러
        return sino(n) + unit
    if unit == "대" and rest[:1] in ("로", "신", "해", "한"):
        return sino(n) + unit
    if unit == "시":
        return _hour(n) if n <= 24 else sino(n) + "시"
    if unit == "월" and 1 <= n <= 12:
        return _month(n)
    if unit == "%":
        return sino(n) + " 퍼센트"
    limit = _NATIVE_UNITS.get(unit)
    if limit is not None:
        word = native(n) if 1 <= n <= limit else None
        return (word or sino(n)) + " " + unit
    return sino(n) + unit


def _sub_bare(m: re.Match) -> str:
    tok = m.group(0)
    if len(tok) >= 4 or (len(tok) > 1 and tok.startswith("0")):
        return code(tok)                                 # 단위 없는 긴 숫자는 번호로 본다(뒷자리 7391)
    return sino(int(tok))


def normalize_ko(text: str) -> str:
    """합성기에 줄 글. 숫자가 없으면 그대로 돌려준다."""
    if not text or not any(ch.isdigit() for ch in text.translate(_FULLWIDTH)):
        return text
    t = text.translate(_FULLWIDTH)
    t = _RE_RANGE.sub("에서 ", t)
    t = _RE_DATE.sub(_sub_date, t)
    t = _RE_TIME.sub(_sub_time, t)
    t = _RE_DOT_PHONE.sub(lambda m: ", ".join(digits(g) for g in m.groups()), t)
    t = _RE_GROUPS.sub(_sub_groups, t)
    t = _RE_BIG_UNIT.sub(_sub_big_unit, t)
    t = _RE_COMMA.sub(lambda m: sino(int(m.group(0).replace(",", ""))), t)
    t = _RE_DECIMAL.sub(lambda m: sino(int(m.group(1))) + " 점 " + "".join(_D_NUM[int(c)] for c in m.group(2)), t)
    t = _RE_SHORT_CODE.sub(lambda m: digits(m.group(1)), t)
    t = _RE_BEON.sub(_sub_beon, t)
    t = _RE_UNIT.sub(_sub_unit, t)
    t = _RE_BARE.sub(_sub_bare, t)
    t = t.replace("%", " 퍼센트")
    t = re.sub(r"[ \t]{2,}", " ", t)
    return re.sub(r"\s+([,.!?])", r"\1", t).strip()


if __name__ == "__main__":
    for line in (sys.argv[1:] or sys.stdin.read().splitlines()):
        print(normalize_ko(line))
