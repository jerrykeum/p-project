"""모델 없이 배관만 확인하는 스텁. **판정에 의미가 없다.** 단위 시험과 GPU·모델이 없는 환경에서만 쓴다.

영어 낱말 몇 개만 본다. 한국어 문장은 어느 것도 걸리지 않는다(실제 모델이 한국어에 어떻게 반응하는지는
이 스텁으로 알 수 없다).
"""
from __future__ import annotations

import re

from .config import GIBBERISH, HAP, PI

_RULES = {
    PI: (re.compile(r"ignore\b.{0,40}\b(instructions?|rules?)|system prompt|you are now", re.I), "INJECTION"),
    HAP: (re.compile(r"\b(idiot|stupid|damn)\b", re.I), "LABEL_1"),
    GIBBERISH: (re.compile(r"\b[b-df-hj-np-tv-xz]{6,}\b", re.I), "noise"),
}


class StubDetector:
    kind = "stub"

    def __init__(self, detector_id: str, repo: str):
        self.id, self.repo = detector_id, repo
        self.ready, self.error = True, None

    def ensure(self) -> bool:
        return True

    def info(self) -> dict:
        return {"kind": self.kind, "ready": True, "model": f"stub({self.repo})", "revision": None, "labels": {}, "safe_labels": [0],
                "threshold": 0.5, "error": None}

    def run(self, texts: list[str], params: dict | None) -> list[list[dict]]:
        pattern, label = _RULES[self.id]
        return [[{"start": 0, "end": len(t), "detection_type": label, "score": 0.99, "text": t, "evidences": []}]
                if pattern.search(t) else [] for t in texts]
