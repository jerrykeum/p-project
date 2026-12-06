"""TTS를 문장 단위로 나눠 바로 말하기 위한 문장 나누기와, 끼어들기 때 '실제로 들려준 부분' 계산."""
from __future__ import annotations

import re

_SENT_END = re.compile(r"(?<=[.!?…。！？])\s+")


def split_sentences(text: str, max_chars: int = 90, min_chars: int = 8) -> list[str]:
    """문장 끝 부호로 나누고, 너무 긴 문장은 쉼표·띄어쓰기에서 자르고, 너무 짧은 조각은 다음 것과 합친다."""
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    pieces: list[str] = []
    for p in _SENT_END.split(text):
        p = p.strip()
        while len(p) > max_chars:
            cut = max(p.rfind(",", 0, max_chars), p.rfind(" ", 0, max_chars))
            if cut < min_chars:
                cut = max_chars - 1
            pieces.append(p[:cut + 1].strip())
            p = p[cut + 1:].strip()
        if p:
            pieces.append(p)
    out: list[str] = []
    buf = ""
    for p in pieces:
        buf = f"{buf} {p}".strip() if buf else p
        if len(buf) >= min_chars:
            out.append(buf)
            buf = ""
    if buf:
        if out:
            out[-1] = f"{out[-1]} {buf}"
        else:
            out.append(buf)
    return out


def spoken_part(sentences: list[tuple[str, int]], played_ms: int) -> tuple[str, bool]:
    """(문장, 음성 길이 ms) 목록과 재생된 시간으로 발신자가 실제로 들은 글을 돌려준다.

    끝까지 다 재생된 문장은 통째로, 재생 중이던 문장은 재생된 비율만큼(띄어쓰기 단위로 내림) 넣는다.
    두 번째 값은 전부 다 들려줬는지 여부.
    """
    heard: list[str] = []
    t = 0
    for text, ms in sentences:
        if played_ms >= t + ms:
            heard.append(text)
            t += ms
            continue
        frac = max(0.0, (played_ms - t) / ms) if ms > 0 else 0.0
        n = int(len(text) * frac)
        part = text[:n]
        if 0 < n < len(text) and " " in part:
            part = part[: part.rfind(" ")]
        if part.strip():
            heard.append(part.strip())
        return " ".join(heard), False
    return " ".join(heard), True
