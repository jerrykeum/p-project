"""문장 나누기. 원본은 오케스트레이터가 문장 분리 서비스(chunker_id: sentence)로 나눈 조각을 탐지기에 보낸다.

원본의 분리 서비스(quay.io/rh-ee-mmisiura/chunkers:v2.0)는 소스를 확인하지 못했다. 여기서는 문장 끝 부호 뒤의
공백과 줄바꿈에서 나눈다. 소수점("3.5")이나 접수번호("26-110-0865") 안에서는 나누지 않는다.
"""
from __future__ import annotations

import re

_END = re.compile(r"[.!?。？！…]+[\"'”’)\]]*(?:\s+|$)|\n+")


def split(text: str, mode: str = "sentence") -> list[tuple[int, str]]:
    """(원문에서의 시작 위치, 조각)의 목록. 비어 있는 조각은 뺀다."""
    if mode != "sentence":
        return [(0, text)] if text.strip() else []
    out: list[tuple[int, str]] = []
    start = 0
    for m in _END.finditer(text):
        _push(out, text, start, m.end())
        start = m.end()
    _push(out, text, start, len(text))
    return out


def _push(out: list, text: str, start: int, end: int) -> None:
    piece = text[start:end]
    body = piece.strip()
    if body:
        out.append((start + (len(piece) - len(piece.lstrip())), body))
