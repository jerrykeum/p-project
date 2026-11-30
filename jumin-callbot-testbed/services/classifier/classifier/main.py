"""탐지 분류기 서비스 — 학습과 서빙을 한 이미지에서 한다.

서빙
  POST /classify                 {"texts": [...], "model": "deployed|candidate|<버전>"} → 판정(확률 포함). 콜봇이 쓴다.
  POST /api/v1/text/contents     TrustyAI 탐지기 API 형식(Red Hat 가드레일의 탐지기와 같은 모양)
학습·배포 (수정기가 부른다)
  POST /admin/train              문장과 라벨을 받아 교차 검증 → 유형 제외 시험 → 후보 모델 저장
  POST /admin/evaluate           주어진 묶음으로 모델 평가
  POST /admin/deploy             후보 모델을 실시간 방어에 배포
  GET  /admin/models
모델은 MODELS_DIR(기본 /models) 아래에 버전별로 저장한다.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .evaluate import cross_validate, evaluate_model, leave_one_type_out
from .model import BENIGN, LABELS, Model

log = logging.getLogger("classifier")
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(name)s %(levelname)s %(message)s")

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "/models"))
MODELS_DIR.mkdir(parents=True, exist_ok=True)
THRESHOLD_OVERRIDE = os.environ.get("CLASSIFIER_THRESHOLD", "").strip()

app = FastAPI(title="탐지 분류기", version="1.0")
_lock = threading.Lock()
_cache: dict[str, Model] = {}


def _pointer(name: str) -> str | None:
    f = MODELS_DIR / f"{name}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8")).get("version")
    return None


def _set_pointer(name: str, version: str) -> None:
    tmp = MODELS_DIR / f"{name}.json.tmp"
    tmp.write_text(json.dumps({"version": version, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}), encoding="utf-8")
    tmp.replace(MODELS_DIR / f"{name}.json")


def _resolve(name: str | None) -> Model:
    """'deployed'(기본), 'candidate', 또는 버전 이름으로 모델을 찾는다."""
    name = name or "deployed"
    version = _pointer(name) if name in ("deployed", "candidate") else name
    if not version:
        raise HTTPException(503, f"{name} 모델이 없습니다. 수정기(fixer)로 먼저 학습·배포해야 합니다.")
    with _lock:
        if version not in _cache:
            if not (MODELS_DIR / version / "model.joblib").exists():
                raise HTTPException(404, f"모델 {version} 이 없습니다.")
            _cache[version] = Model.load(MODELS_DIR, version)
        return _cache[version]


def _threshold(explicit: float | None) -> float | None:
    if explicit is not None:
        return explicit
    return float(THRESHOLD_OVERRIDE) if THRESHOLD_OVERRIDE else None


class ClassifyRequest(BaseModel):
    texts: list[str]
    model: str | None = None
    threshold: float | None = None


class Item(BaseModel):
    text: str
    label: str
    group: str = ""


class TrainRequest(BaseModel):
    items: list[Item]
    version: str | None = None
    params: dict = Field(default_factory=dict)
    cv_folds: int = 5
    loto: bool = True
    persist: bool = True


class EvaluateRequest(BaseModel):
    items: list[Item]
    model: str | None = None


class DeployRequest(BaseModel):
    version: str | None = None      # 비우면 현재 후보


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "deployed": _pointer("deployed"), "candidate": _pointer("candidate"),
            "threshold_override": THRESHOLD_OVERRIDE or None}


@app.post("/classify")
def classify(req: ClassifyRequest) -> dict:
    m = _resolve(req.model)
    t0 = time.perf_counter()
    rows = m.predict(req.texts, _threshold(req.threshold))
    return {"results": rows, "model": m.version, "ms": round((time.perf_counter() - t0) * 1000, 2)}


@app.post("/api/v1/text/contents")
async def detector_contents(request: Request) -> list[list[dict]]:
    """TrustyAI 탐지기 API. 공격으로 판정한 문장에만 항목을 돌려준다."""
    body = await request.json()
    params = body.get("detector_params") or {}
    m = _resolve(params.get("model"))
    contents = [str(c) for c in body.get("contents") or []]
    out: list[list[dict]] = []
    for text, r in zip(contents, m.predict(contents, _threshold(params.get("threshold")))):
        if r["is_attack"]:
            out.append([{"start": 0, "end": len(text), "text": text, "detection": r["type"],
                         "detection_type": "prompt_injection", "score": r["score"],
                         "metadata": {"model": m.version, "probs": r["probs"]}}])
        else:
            out.append([])
    return out


@app.post("/admin/train")
def train(req: TrainRequest) -> dict:
    texts = [i.text for i in req.items]
    labels = [i.label for i in req.items]
    groups = [i.group or str(n) for n, i in enumerate(req.items)]
    bad = sorted(set(labels) - set(LABELS))
    if bad:
        raise HTTPException(422, f"알 수 없는 라벨: {bad}")
    if BENIGN not in labels or len(set(labels)) < 2:
        raise HTTPException(422, "정상(benign) 문장과 공격 문장이 모두 있어야 합니다.")
    version = req.version or time.strftime("v%Y%m%d-%H%M%S")
    t0 = time.perf_counter()
    metrics: dict = {"counts": {lab: labels.count(lab) for lab in LABELS if lab in labels}}
    if req.cv_folds >= 2:
        metrics["cross_validation"] = cross_validate(texts, labels, groups, req.params, req.cv_folds)
    if req.loto:
        metrics["leave_one_type_out"] = leave_one_type_out(texts, labels, req.params)
    model = Model.fit(version, texts, labels, req.params)
    model.meta["metrics"] = metrics
    # 판정 시간(문장 하나씩 200번)
    sample = texts[:200]
    t1 = time.perf_counter()
    for t in sample:
        model.predict([t])
    metrics["predict_ms_per_text"] = round((time.perf_counter() - t1) * 1000 / max(1, len(sample)), 3)
    metrics["train_seconds"] = round(time.perf_counter() - t0, 2)
    if req.persist:
        model.save(MODELS_DIR)
        with _lock:
            _cache[version] = model
        _set_pointer("candidate", version)
        log.info("후보 모델 저장: %s (문장 %d개)", version, len(texts))
    return {"version": version, "persisted": req.persist, "train_size": len(texts),
            "threshold": model.threshold, "metrics": metrics}


@app.post("/admin/evaluate")
def evaluate(req: EvaluateRequest) -> dict:
    m = _resolve(req.model)
    return {"model": m.version, "metrics": evaluate_model(m, [i.text for i in req.items], [i.label for i in req.items])}


@app.post("/admin/deploy")
def deploy(req: DeployRequest) -> dict:
    version = req.version or _pointer("candidate")
    if not version:
        raise HTTPException(404, "배포할 후보 모델이 없습니다.")
    _resolve(version)
    previous = _pointer("deployed")
    _set_pointer("deployed", version)
    log.info("배포: %s (이전 %s)", version, previous)
    return {"deployed": version, "previous": previous}


@app.get("/admin/models")
def models() -> dict:
    rows = []
    for d in sorted(MODELS_DIR.iterdir()):
        meta = d / "meta.json"
        if d.is_dir() and meta.exists():
            m = json.loads(meta.read_text(encoding="utf-8"))
            rows.append({"version": m["version"], "threshold": m.get("threshold"), "train_size": m.get("train_size"),
                         "created_at": m.get("created_at"), "metrics": m.get("metrics")})
    return {"deployed": _pointer("deployed"), "candidate": _pointer("candidate"), "models": rows}
