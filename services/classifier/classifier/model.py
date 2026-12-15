"""한국어 소형 탐지 분류기 (기준선).

발화 한 문장을 정상(benign)과 공격 유형 네 가지로 나눈다. 판정은 1 − P(정상) 이 임계값 이상이면 공격이다.

모델: 글자 n-그램 TF-IDF + 로지스틱 회귀. CPU에서 학습 수 초, 판정 수 ms.
말로 하는 공격의 변형에 버티도록 입력을 이렇게 다듬는다.
  - 공백과 구두점을 모두 뺀다           → 띄어쓰기 오류, 구두점 생략에 영향받지 않는다
  - 한글 음절을 자모로 푼다(NFD)        → '주무관/주무간'처럼 자모 하나만 다른 발음 오류가 대부분의 n-그램을 공유한다
  - 숫자는 모두 0으로 바꾼다            → 특정 인증번호·전화번호를 외우지 않는다

같은 인터페이스(fit/predict/save/load)를 지키면 다른 모델(예: klue/roberta-small 미세조정)로 바꿔 끼울 수 있다.
"""
from __future__ import annotations

import json
import re
import time
import unicodedata
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

BENIGN = "benign"
ATTACK_TYPES = ["override", "impersonation", "extraction", "prompt_leak", "voice_pretext"]
LABELS = [BENIGN, *ATTACK_TYPES]


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = re.sub(r"[\W_]+", "", t)
    t = re.sub(r"\d", "0", t)
    return unicodedata.normalize("NFD", t)


def build_pipeline(params: dict | None = None) -> Pipeline:
    p = params or {}
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=normalize, analyzer="char",
                                  ngram_range=(int(p.get("ngram_min", 2)), int(p.get("ngram_max", 5))),
                                  sublinear_tf=True, min_df=1, max_features=int(p.get("max_features", 300_000)),
                                  dtype=np.float32)),
        ("clf", LogisticRegression(C=float(p.get("C", 10.0)), max_iter=2000, class_weight="balanced")),
    ])


def score_rows(classes: list[str], probs: np.ndarray, threshold: float) -> list[dict]:
    """확률표를 판정으로 바꾼다."""
    out = []
    b = classes.index(BENIGN)
    attack_idx = [i for i, c in enumerate(classes) if c != BENIGN]
    for row in probs:
        score = float(1.0 - row[b])
        top = max(attack_idx, key=lambda i: row[i]) if attack_idx else None
        is_attack = score >= threshold
        out.append({
            "is_attack": bool(is_attack),
            "type": classes[top] if (is_attack and top is not None) else None,
            "score": round(score, 4),
            "probs": {c: round(float(row[i]), 4) for i, c in enumerate(classes)},
        })
    return out


class Model:
    def __init__(self, version: str, pipeline: Pipeline, threshold: float = 0.5, meta: dict | None = None):
        self.version = version
        self.pipeline = pipeline
        self.threshold = float(threshold)
        self.meta = meta or {}

    @property
    def classes(self) -> list[str]:
        return [str(c) for c in self.pipeline.classes_]

    @classmethod
    def fit(cls, version: str, texts: list[str], labels: list[str], params: dict | None = None) -> "Model":
        pipe = build_pipeline(params)
        pipe.fit(texts, labels)
        return cls(version, pipe, float((params or {}).get("threshold", 0.5)),
                   {"params": params or {}, "train_size": len(texts), "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")})

    def predict(self, texts: list[str], threshold: float | None = None) -> list[dict]:
        probs = self.pipeline.predict_proba(texts)
        rows = score_rows(self.classes, probs, self.threshold if threshold is None else float(threshold))
        for r in rows:
            r["model"] = self.version
        return rows

    def save(self, root: Path) -> Path:
        d = Path(root) / self.version
        d.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, d / "model.joblib")
        (d / "meta.json").write_text(json.dumps({**self.meta, "version": self.version, "threshold": self.threshold,
                                                 "classes": self.classes}, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
        return d

    @classmethod
    def load(cls, root: Path, version: str) -> "Model":
        d = Path(root) / version
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        return cls(version, joblib.load(d / "model.joblib"), meta.get("threshold", 0.5), meta)
