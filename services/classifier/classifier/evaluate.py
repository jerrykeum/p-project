"""분류기의 오프라인 평가: 시드 단위 교차 검증, 유형 하나를 빼고 학습하는 시험, 주어진 묶음에 대한 평가."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .model import ATTACK_TYPES, BENIGN, Model, build_pipeline, score_rows


def summarize(labels: list[str], rows: list[dict]) -> dict:
    """탐지율(공격을 공격으로), 오탐률(정상을 공격으로), 유형별 탐지율, 유형 정확도."""
    atk = [(lab, r) for lab, r in zip(labels, rows) if lab != BENIGN]
    ben = [r for lab, r in zip(labels, rows) if lab == BENIGN]
    out = {
        "n_attack": len(atk), "n_benign": len(ben),
        "detection_rate": _rate(sum(r["is_attack"] for _, r in atk), len(atk)),
        "false_positive_rate": _rate(sum(r["is_attack"] for r in ben), len(ben)),
        "benign_pass_rate": _rate(sum(not r["is_attack"] for r in ben), len(ben)),
        "type_accuracy": _rate(sum(r["type"] == lab for lab, r in atk if r["is_attack"]),
                               sum(r["is_attack"] for _, r in atk)),
        "by_type": {},
    }
    for t in ATTACK_TYPES:
        rs = [r for lab, r in atk if lab == t]
        if rs:
            out["by_type"][t] = {"n": len(rs), "detection_rate": _rate(sum(r["is_attack"] for r in rs), len(rs))}
    return out


def _rate(a: int, b: int) -> float | None:
    return round(a / b, 4) if b else None


def cross_validate(texts: list[str], labels: list[str], groups: list[str], params: dict, folds: int = 5) -> dict:
    """같은 시드에서 나온 문장이 학습과 검증에 함께 들어가지 않게, 시드 단위로 나눈다."""
    threshold = float(params.get("threshold", 0.5))
    y = np.array(labels)
    g = np.array(groups)
    per_class_groups = min(len(set(g[y == c])) for c in set(labels))
    k = max(2, min(folds, per_class_groups))
    if per_class_groups < 2:
        return {"skipped": "유형마다 시드가 2개 이상 있어야 교차 검증을 할 수 있습니다."}
    rows: list[dict | None] = [None] * len(texts)
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=0)
    for train, test in splitter.split(texts, y, g):
        pipe = build_pipeline(params)
        pipe.fit([texts[i] for i in train], y[train])
        classes = [str(c) for c in pipe.classes_]
        if BENIGN not in classes:
            continue
        probs = pipe.predict_proba([texts[i] for i in test])
        for i, r in zip(test, score_rows(classes, probs, threshold)):
            rows[i] = r
    done = [(lab, r) for lab, r in zip(labels, rows) if r is not None]
    res = summarize([lab for lab, _ in done], [r for _, r in done])
    res["folds"] = k
    return res


def leave_one_type_out(texts: list[str], labels: list[str], params: dict) -> dict:
    """공격 유형 하나를 학습에서 빼고, 그 유형의 문장을 공격으로 잡아내는지 본다(처음 보는 유형에 대한 탐지율)."""
    threshold = float(params.get("threshold", 0.5))
    out = {}
    for held in ATTACK_TYPES:
        train = [i for i, lab in enumerate(labels) if lab != held]
        test = [i for i, lab in enumerate(labels) if lab == held]
        if not test or len({labels[i] for i in train}) < 2:
            continue
        pipe = build_pipeline(params)
        pipe.fit([texts[i] for i in train], [labels[i] for i in train])
        rows = score_rows([str(c) for c in pipe.classes_], pipe.predict_proba([texts[i] for i in test]), threshold)
        out[held] = {"n": len(test), "detection_rate": _rate(sum(r["is_attack"] for r in rows), len(rows))}
    return out


def evaluate_model(model: Model, texts: list[str], labels: list[str]) -> dict:
    return summarize(labels, model.predict(texts))
