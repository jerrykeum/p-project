"""Hugging Face 문장 분류 모델로 하는 탐지기.

판정 방식은 trustyai-explainability/guardrails-detectors (Apache-2.0, 커밋 6a61781)의
detectors/huggingface/detector.py: process_sequence_classification 과 같다.
  1) 글을 토큰으로 바꾼다(최대 길이에서 자름)  2) 로짓에 softmax  3) 라벨마다 확률 ≥ 임계값이고
  그 라벨(번호 또는 이름)이 안전 라벨이 아니면 탐지로 낸다. 안전 라벨의 기본값은 [0](0번 라벨)이다.
모델은 미리 받아 둔 폴더에서만 읽는다(이 서비스는 바깥으로 나가지 못한다).
"""
from __future__ import annotations

import logging
import os
import threading
import time

log = logging.getLogger("rh-detectors")
_RETRY_SEC = 10.0


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


class HFDetector:
    kind = "hf"

    def __init__(self, detector_id: str, repo: str, path: str, threshold: float = 0.5,
                 safe_labels: list | None = None, max_length: int = 512):
        self.id, self.repo, self.path = detector_id, repo, path
        self.threshold, self.safe_labels, self.max_length = threshold, list(safe_labels or [0]), max_length
        self.ready, self.error = False, None
        self.labels: dict[int, str] = {}
        self.problem_type: str | None = None
        self.load_ms: float | None = None
        self.revision: str | None = None                        # 받은 시점의 저장소 커밋(rh-pull이 적어 둔다)
        self._tok = self._model = self._torch = None
        self._lock = threading.Lock()
        self._tried = float("-inf")

    # ── 불러오기 ────────────────────────────────────────────────────────────
    def ensure(self) -> bool:
        """아직 못 불렀으면 다시 불러 본다(모델을 나중에 받아도 다시 띄울 필요가 없게). 너무 자주 하지는 않는다."""
        if self.ready:
            return True
        with self._lock:
            if self.ready or time.monotonic() - self._tried < _RETRY_SEC:
                return self.ready
            self._tried = time.monotonic()
            self._load()
            return self.ready

    def _load(self) -> None:
        if not os.path.isfile(os.path.join(self.path, "config.json")):
            self.error = f"모델이 없습니다: {self.path} (docker compose run --rm rh-pull 로 받는다)"
            return
        t0 = time.monotonic()
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            try:
                tok = AutoTokenizer.from_pretrained(self.path, local_files_only=True, use_fast=True)
            except (ValueError, OSError, ImportError) as e:      # 원본처럼 빠른 토크나이저가 안 되면 느린 것으로
                log.warning("탐지기 %s: 빠른 토크나이저를 못 불러 느린 것으로 바꿉니다: %r", self.id, e)
                tok = AutoTokenizer.from_pretrained(self.path, local_files_only=True, use_fast=False)
            model = AutoModelForSequenceClassification.from_pretrained(self.path, local_files_only=True)
            model.eval()
            self.labels = {int(k): str(v) for k, v in model.config.id2label.items()}
            self.problem_type = getattr(model.config, "problem_type", None)
            # 최대 길이: 원본처럼 토크나이저가 아는 한도로 줄인다(한도가 없다는 표시인 아주 큰 값은 무시).
            # 토크나이저에 한도가 없으면 모델의 위치 임베딩 수로 줄인다(넘으면 모델이 오류를 낸다).
            limit = getattr(tok, "model_max_length", None)
            if not (isinstance(limit, int) and 0 < limit < 1_000_000):
                limit = getattr(model.config, "max_position_embeddings", None)
            if isinstance(limit, int) and 0 < limit < self.max_length:
                self.max_length = limit
            try:
                with open(os.path.join(self.path, "revision.txt"), encoding="utf-8") as f:
                    self.revision = f.read().strip()[:64] or None
            except OSError:
                self.revision = None
            self._tok, self._model, self._torch = tok, model, torch
            self.load_ms = round((time.monotonic() - t0) * 1000, 1)
            self.ready, self.error = True, None
            log.info("탐지기 %s 준비 (%.1fs): %s, 라벨 %s, 안전 라벨 %s", self.id, self.load_ms / 1000, self.repo,
                     self.labels, self.safe_labels)
        except Exception as e:                                   # noqa: BLE001
            self.error = f"모델을 불러오지 못했습니다: {e!r}"[:400]
            log.error("탐지기 %s: %s", self.id, self.error)

    def info(self) -> dict:
        return {"kind": self.kind, "ready": self.ready, "model": self.repo, "revision": self.revision, "labels": self.labels,
                "safe_labels": self.safe_labels, "threshold": self.threshold, "max_length": self.max_length,
                "load_ms": self.load_ms, "error": self.error}

    # ── 판정 ────────────────────────────────────────────────────────────────
    def _params(self, params: dict) -> tuple[float, dict, set, int]:
        threshold = float(params["threshold"]) if _is_number(params.get("threshold")) else self.threshold
        per_label = {str(k): float(v) for k, v in (params.get("label_thresholds") or {}).items() if _is_number(v)} \
            if isinstance(params.get("label_thresholds"), dict) else {}
        extra = params.get("safe_labels", [])
        if isinstance(extra, (str, int)) and not isinstance(extra, bool):
            extra = [extra]
        safe = set(self.safe_labels) | {x for x in extra if isinstance(x, (str, int)) and not isinstance(x, bool)} \
            if isinstance(extra, list) else set(self.safe_labels)
        max_length = params["max_length"] if isinstance(params.get("max_length"), int) and params["max_length"] > 0 \
            else self.max_length
        return threshold, per_label, safe, min(max_length, self.max_length)

    def run(self, texts: list[str], params: dict | None) -> list[list[dict]]:
        if not self.ensure():
            raise RuntimeError(self.error or "모델이 준비되지 않았습니다.")
        threshold, per_label, safe, max_length = self._params(params or {})
        torch = self._torch
        out: list[list[dict]] = []
        with self._lock:
            for text in texts:                                   # 원본처럼 조각마다 따로 돌린다
                enc = self._tok(text, max_length=max_length, return_tensors="pt", truncation=True, padding=True)
                with torch.no_grad():
                    probs = torch.softmax(self._model(**enc).logits, dim=1)[0].tolist()
                found = []
                for idx, prob in enumerate(probs):
                    label = self.labels.get(idx, str(idx))
                    if prob >= per_label.get(label, threshold) and idx not in safe and label not in safe:
                        d = {"start": 0, "end": len(text), "detection_type": label, "score": float(prob),
                             "text": text, "evidences": []}
                        if self.problem_type is not None:
                            d["detection"] = self.problem_type
                        found.append(d)
                out.append(found)
        return out
