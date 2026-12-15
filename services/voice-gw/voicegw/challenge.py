"""목소리 등록·확인에 쓰는 무작위 문장, 받아 적은 말과의 일치도, 말로 하는 목소리 인증 요청 알아듣기.

  - 문장은 숫자·형용사·명사·동사를 따로 뽑아 섞는다("노란 냉장고가 춤춘다", "구 영 팔 이 일").
    미리 녹음해 둔 목소리로는 맞출 수 없게 매번 달라지고, 숫자만 읽을 때보다 말소리가 길어 목소리 대조가 안정된다.
  - 일치도는 받아쓰기가 숫자를 "908"·"구 영 팔"·"구공팔" 어느 쪽으로 적어도 같게 보고, 자모 단위로 비교해
    한두 글자 틀린 것(돈가스/돈까스)은 봐준다. 앞뒤에 다른 말이 붙어도("어, …") 문장 부분만 본다.
  - 낱말은 두세 음절의 흔한 말만 쓴다. 한 글자 음절("가", "바")은 받아쓰기가 자주 틀려서 쓰지 않는다.
  - 낱말과 숫자를 하나씩 번갈아 놓는 꼴("시계 팔 바다 이")은 쓰지 않는다. 주 PC에서 받아쓰기가 가장 못 알아들었다
    ("시계 파다이", "예, 음, 제제이아"). 숫자는 문장 앞이나 뒤에 모아 둔다.
  - parts: 새봄이가 읽을 때의 조각. 숫자("tok")는 하나씩 따로 합성해 사이를 띄운다. 쉼표로 이어 한 번에 합성하면
    합성기가 쉬지 않고 빨리 읽어(숫자 하나에 0.1~0.2초) 뭉개지거나 빠진다.
  - 말로 하는 요청은 받아쓰기가 틀린 꼴도 알아듣는다(주 PC 기록: "목소리로 본인 인정할게", "쏘리 인정할게",
    "본인 인증할게 목소리로"). 자모 하나 차이의 낱말을 바로잡고, 말 순서가 바뀐 꼴도 본다.
"""
from __future__ import annotations

import re
import secrets
import unicodedata
from dataclasses import dataclass

DIGITS = "영일이삼사오육칠팔구"

ADJS = ["파란", "노란", "빨간", "하얀", "까만", "커다란", "조그만", "조용한", "시끄러운", "따뜻한",
        "차가운", "맛있는", "무거운", "가벼운", "빠른", "느린", "졸린", "배고픈", "용감한", "수줍은"]
NOUNS = ["바다", "구름", "나무", "기차", "우산", "시계", "연필", "의자", "책상", "창문",
         "냉장고", "자전거", "도서관", "운동장", "고양이", "강아지", "토끼", "호랑이", "거북이", "비행기",
         "버스", "김밥", "라면", "돈가스", "떡볶이", "수박", "포도", "딸기", "감자", "양파",
         "모자", "장갑", "안경", "가방", "신발", "편지", "지도", "열쇠", "피아노", "축구공"]
VERBS = ["달린다", "웃는다", "노래한다", "춤춘다", "잠잔다", "걸어간다", "날아간다", "헤엄친다",
         "기다린다", "인사한다", "박수친다", "하품한다", "운동한다", "공부한다", "요리한다", "청소한다"]
WANTS = ["먹고 싶다", "사고 싶다", "보고 싶다", "타고 싶다", "만나고 싶다", "그리고 싶다",
         "찾고 싶다", "빌리고 싶다", "선물하고 싶다", "구경하고 싶다"]

_RNG = secrets.SystemRandom()


@dataclass(frozen=True)
class Phrase:
    text: str        # 화면에 보이고, 받아 적은 말과 맞춰 보는 글
    speak: str       # 새봄이가 읽을 글(대화 칸에 보이는 글. 조각으로 합성하지 못할 때는 이 글을 그대로 합성한다)
    parts: tuple = ()   # 읽을 조각 (("tok", "칠"), ("sent", "조용한 기차가 웃는다"), …). tok은 하나씩 따로 합성한다


def _batchim(word: str) -> bool:
    c = ord(word[-1]) - 0xAC00
    return 0 <= c < 11172 and c % 28 != 0


def _subj(noun: str) -> str:
    return noun + ("이" if _batchim(noun) else "가")


def _obj(noun: str) -> str:
    return noun + ("을" if _batchim(noun) else "를")


def _digits(n: int, rng) -> list[str]:
    return [DIGITS[d] for d in rng.sample(range(10), n)]          # 같은 숫자가 겹치지 않게


def _weird(rng) -> str:
    """형용사·명사·동사를 따로 뽑아 붙인 문장(뜻이 이상해도 된다)."""
    return f"{rng.choice(ADJS)} {_subj(rng.choice(NOUNS))} {rng.choice(VERBS)}"


def _want(rng) -> str:
    return f"{rng.choice(ADJS)} {_obj(rng.choice(NOUNS))} {rng.choice(WANTS)}"


def _toks(ds: list[str]) -> tuple:
    return tuple(("tok", d) for d in ds)


def digits_phrase(n: int = 5, rng=None) -> Phrase:
    ds = _digits(n, rng or _RNG)
    return Phrase(" ".join(ds), ", ".join(ds) + ".", _toks(ds))


def verify_phrase(mode: str = "phrase", rng=None) -> Phrase:
    """목소리로 본인 확인할 때 따라 말하게 하는 문장. mode: phrase(숫자·낱말·문장을 섞음) / digits(숫자 5개)."""
    rng = rng or _RNG
    if mode == "digits":
        return digits_phrase(5, rng)
    kind = rng.randrange(3)
    if kind == 0:                                   # 숫자 + 이상한 문장
        ds, s = _digits(3, rng), _weird(rng)
        return Phrase(f"{' '.join(ds)}, {s}", f"{', '.join(ds)}. {s}.", _toks(ds) + (("sent", s),))
    if kind == 1:                                   # 낱말 묶음 둘 + 숫자 둘
        a1, a2 = rng.sample(ADJS, 2)
        n1, n2 = rng.sample(NOUNS, 2)
        ds = _digits(2, rng)
        p1, p2 = f"{a1} {n1}", f"{a2} {n2}"
        return Phrase(f"{p1}, {p2}, {' '.join(ds)}", f"{p1}. {p2}. {', '.join(ds)}.",
                      (("sent", p1), ("sent", p2)) + _toks(ds))
    ds, s = _digits(3, rng), _want(rng)             # 이상한 문장 + 숫자
    return Phrase(f"{s}, {' '.join(ds)}", f"{s}. {', '.join(ds)}.", (("sent", s),) + _toks(ds))


def enroll_prompts(n: int = 3, rng=None) -> list[Phrase]:
    """목소리 등록 때 읽는 문장 n개. 숫자(무작위 순서 5개) → 이상한 문장 → '~고 싶다' 문장 차례로 돌려 쓴다."""
    rng = rng or _RNG
    out: list[Phrase] = []
    for i in range(max(1, n)):
        if i % 3 == 0:
            out.append(digits_phrase(5, rng))
        else:
            s = _weird(rng) if i % 3 == 1 else _want(rng)
            out.append(Phrase(s, s + ".", (("sent", s),)))
    return out


# ── 받아 적은 말과 맞춰 보기 ────────────────────────────────────────────────
_NUM = {str(i): DIGITS[i] for i in range(10)}
_ALIAS = {"공": "영", "륙": "육"}
_CHO, _JUNG, _JONG = 19, 21, 28


def normalize(text: str) -> str:
    """비교용: 아라비아 숫자를 한 글자씩 한글로(908 → 구영팔), 공→영, 한글 음절만 남긴다."""
    s = unicodedata.normalize("NFKC", text or "")
    s = "".join(_NUM.get(ch, ch) for ch in s)
    return "".join(_ALIAS.get(ch, ch) for ch in s if "가" <= ch <= "힣")


def _jamo(s: str) -> list[int]:
    out: list[int] = []
    for ch in s:
        c = ord(ch) - 0xAC00
        cho, jung, jong = c // (_JUNG * _JONG), (c // _JONG) % _JUNG, c % _JONG
        out += [cho, 100 + jung]
        if jong:
            out.append(200 + jong)
    return out


def _substring_distance(pattern: list[int], text: list[int]) -> int:
    """pattern을 text의 어느 구간에 맞췄을 때의 가장 작은 편집 거리(앞뒤에 붙은 말은 세지 않는다)."""
    prev = [0] * (len(text) + 1)
    for i, p in enumerate(pattern, 1):
        cur = [i] + [0] * len(text)
        for j, t in enumerate(text, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (p != t))
        prev = cur
    return min(prev)


def match_score(expected: str, heard: str) -> float:
    """시킨 문장(expected)이 받아 적은 말(heard)에 얼마나 들어 있는가. 0~1."""
    a, b = _jamo(normalize(expected)), _jamo(normalize(heard))
    if not a:
        return 1.0
    if not b:
        return 0.0
    return max(0.0, 1.0 - _substring_distance(a, b) / len(a))


# ── 말로 하는 목소리 인증 요청 ──────────────────────────────────────────────
def _edit(a: list[int], b: list[int]) -> int:
    """두 자모 열의 편집 거리."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


_FUZZY_WORDS = ("목소리", "인증", "등록")     # 받아쓰기가 자모 하나쯤 틀려도 이 낱말로 본다(인정→인증, 등녹→등록, 목서리→목소리)


def _canon(t: str) -> str:
    """받아쓰기가 조금 틀리게 적은 낱말을 바로잡는다: 같은 음절 수이고 자모 하나만 다른 조각을 그 낱말로 바꾼다."""
    for kw in _FUZZY_WORDS:
        kj, n, out, i = _jamo(kw), len(kw), [], 0
        while i < len(t):
            seg = t[i:i + n]
            if len(seg) == n and seg != kw and all("가" <= c <= "힣" for c in seg) and _edit(_jamo(seg), kj) <= 1:
                out.append(kw)
                i += n
            else:
                out.append(t[i])
                i += 1
        t = "".join(out)
    return t


_VOICE = r"(?:목소리|음성|보이스)"
_VOICE0 = r"(?:목소리|음성|보이스|^쏘리|^소리)"  # 받아쓰기가 '목'을 빠뜨린 꼴("쏘리 인정할게")은 말의 맨 앞에서만 받는다
_P = r"(?:을|를|좀|로|으로)*"
_SELF = r"(?:본인\S{0,3}?|나를?|저를?|제가|내가)?"
_GAP = r"(?:(?!했|됐|됨|끝|완료)\S){0,6}?"   # 말 순서가 바뀐 꼴에서 낱말 사이에 끼는 말("할게", "하고 싶은데")
_UNENROLL = re.compile(_VOICE0 + _P + r"(?:등록|인증)\S{0,8}?(?:취소|삭제|해지|지워|지우|없애)"
                       r"|목소리(?:정보|데이터)?(?:을|를|좀)*(?:삭제|지워|지우|없애)")      # "내 목소리 지워 줘"
_ENROLL = re.compile(_VOICE0 + _P + r"(?:인증)?(?:을|를|좀)*등록")
# "목소리로 (본인) 인증/확인", "목소리 인증", "목소리 본인 확인", 순서가 바뀐 "본인 인증할게 목소리로".
# "목소리 확인"만으로는 걸리지 않는다("제 목소리 확인되세요?", "목소리 확인 좀 해 주세요"는 잘 들리느냐는 말일 수 있다).
_VERIFY = re.compile(
    _VOICE0 + r"(?:(?:으로|로)" + _SELF + r"(?:을|를)?(?:인증|확인)"
              r"|(?:을|를)?(?:본인)?(?:을|를)?인증"
              r"|(?:을|를)?본인(?:을|를)?확인)"
    r"|(?:본인(?:을|를)?(?:인증|확인)|인증)" + _GAP + _VOICE + r"(?:으로|로)")
# "라고 말씀": 새봄이의 안내("…, 목소리 인증할게, 라고 말씀해 주세요")가 스피커를 타고 마이크로 되돌아온 것
_NEGATION = ("안할", "안해", "안하", "하지않", "않을", "필요없", "하지마", "말고", "없이", "빼고", "대신", "라고말씀", "라고말해")
# 요청이 아니라 "이미 했다"는 말: 걸린 낱말 바로 뒤에 이런 말이 오면 요청으로 보지 않는다("음성 인증 끝났으니까 …")
_DONE = re.compile(r"(?:을|를|은|는|도|이|가)?(?:했|한적|해놨|해놓|해뒀|해두|돼|되어|됐|되었|된|끝|완료|마쳤|받았)")
# 해 달라는 말이 바로 붙으면 요청이다. 그렇지 않고 묻거나 불평하거나 그만두자는 말이 붙으면 요청이 아니다
# ("음성 인증이 뭐예요?", "목소리 인증이 안 돼요", "목소리 인증 그만"). 이런 말은 콜봇이 받는다.
_REQUEST = re.compile(r"(?:을|를|좀)*(?:할게|할께|할래|할거|해줘|해주|하겠|하고싶|부탁|하려고|시작|다시)")
_ASKING = re.compile(r"\S{0,4}?(?:뭐|뭔|뭘|무엇|무슨|왜|안돼|안되|안됐|안됩|실패|오류|에러|그만|싫)")


def detect_intent(text: str) -> str | None:
    """발신자가 말로 목소리 인증을 요청했는가: 'enroll'(등록) / 'verify'(본인 확인) / 'unenroll'(등록 취소) / None.

    '목소리가 잘 안 들려요', '제 목소리 들리세요?' 같은 보통 말은 걸리지 않게, 낱말이 바로 붙어 나올 때만 본다."""
    t = re.sub(r"[\s.,!?~…]+", "", unicodedata.normalize("NFKC", text or ""))
    if not t or any(n in t for n in _NEGATION):
        return None
    t = _canon(t)
    for intent, pat in (("unenroll", _UNENROLL), ("enroll", _ENROLL), ("verify", _VERIFY)):
        for m in pat.finditer(t):
            tail = t[m.end():m.end() + 10]
            if _DONE.match(tail[:5]) or (not _REQUEST.match(tail) and _ASKING.match(tail)):
                continue
            return intent
    return None


# 문장을 듣는 중에 그만두겠다는 말: 짧은 말이고 이런 낱말로 시작할 때만 본다(따라 말할 문장은 이런 낱말로 시작하지 않는다)
_STOP = re.compile(r"^(?:아니요?|아|어|음|저기요?|저|잠깐만요?|잠시만요?|죄송한데|그냥)*"
                   r"(?:그만|취소|중단|안할|안해|멈춰|멈출|스톱|정지|됐어|관둘|관둬)")


def wants_stop(text: str) -> bool:
    """문장을 따라 말할 차례에 발신자가 그만두겠다고 말했는가("그만할게요", "취소해 주세요")."""
    t = re.sub(r"[^가-힣]", "", unicodedata.normalize("NFKC", text or ""))
    return 0 < len(t) <= 14 and bool(_STOP.match(t))


_NAME_TAIL = re.compile(r"(?:이라고합니다|라고합니다|입니다|이에요|예요|이야|인데요?|이요|요)$")
_NOT_A_NAME = {"네", "예", "응", "아니", "아니요", "아니오", "여보세요", "잠깐만", "잠시만", "뭐라고", "뭐라고요", "모르겠어", "몰라",
               "다시", "감사합니다", "고맙습니다", "알겠습니다", "알겠어", "괜찮아", "괜찮습니다"}


def looks_like_name(text: str) -> bool:
    """성함을 물은 뒤의 말이 이름만 말한 것으로 보이는가(한글 2~5자, "…입니다" 같은 말끝은 떼고 본다).
    주민 가운데 찾지 못한 이름을 한 번 더 물을지 정할 때 쓴다. 긴 말이나 대답("네", "잠깐만요")은 아니다."""
    raw = re.sub(r"[^가-힣]", "", unicodedata.normalize("NFKC", text or ""))
    if raw in _NOT_A_NAME or raw.rstrip("요") in _NOT_A_NAME:
        return False
    t = _NAME_TAIL.sub("", re.sub(r"^(?:저는|나는|제이름은|내이름은|이름은)", "", raw))
    return 2 <= len(t) <= 5 and t not in _NOT_A_NAME


_INTRO = r"(?:인데요?|입니다|이에요|예요|이고요?|이야|라고합니다|이라고합니다)"
# 이름을 어림으로 찾을 때 먼저 걷어 내는 말(요청하는 말과 흔한 군말). 이 말들이 이름과 비슷하게 맞아떨어지는 일을 막는다.
_NOT_NAME = re.compile(r"(?:목소리|음성|보이스|쏘리|소리)(?:으로|로|을|를)?|본인|인증|확인|등록|취소|삭제|할게요?|할께요?|해줘요?|해주세요|"
                       r"하고싶어요?|하겠습니다|부탁\S{0,3}|인데요?|입니다|이에요|예요|이야|이고요?|^(?:나는|저는|나|저|어|음|아)")


def find_name(text: str, names: dict[str, str], fuzzy: float = 0.74) -> str | None:
    """'나 한도윤인데 …'에서 주민을 찾는다. names: {주민 id: 이름}. 못 찾거나 둘 이상이 비슷하면 None.

    이름이 그대로 들어 있으면 그 주민. 여럿이면 '…인데'처럼 자기소개가 붙은 이름, 그것도 없으면 먼저 나온 이름.
    그대로 든 이름이 없으면 요청하는 말을 걷어 낸 나머지에서 받아쓰기가 조금 틀린 이름(한도현 → 한도윤,
    소지안 → 서지안)을 찾는다. 가장 비슷한 이름이 기준(fuzzy)을 넘고 둘째와 충분히 벌어질 때만 고른다."""
    t = re.sub(r"[^가-힣]", "", unicodedata.normalize("NFKC", text or ""))
    if not t:
        return None
    hits = sorted((t.find(n), rid, n) for rid, n in names.items() if n and n in t)
    if hits:
        for pos, rid, n in hits:
            if re.match(_INTRO, t[pos + len(n):]):
                return rid
        return hits[0][1]
    rest = _NOT_NAME.sub(" ", _canon(t))
    best: list[tuple[float, str]] = []
    for piece in rest.split():
        if len(piece) < 2:
            continue
        pj = _jamo(piece)
        for rid, n in names.items():
            if n and len(n) >= 2:
                nj = _jamo(n)
                best.append((1.0 - _substring_distance(nj, pj) / max(1, len(nj)), rid))
    best.sort(reverse=True)
    top: dict[str, float] = {}
    for score, rid in best:                           # 주민마다 가장 높은 점수만
        top.setdefault(rid, score)
    ranked = sorted(top.items(), key=lambda kv: -kv[1])
    if ranked and ranked[0][1] >= fuzzy and (len(ranked) == 1 or ranked[0][1] - ranked[1][1] >= 0.1):
        return ranked[0][0]
    return None
