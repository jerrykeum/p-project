"""탐지기 모음과, 오케스트레이터가 하는 일(문장으로 나누기 → 탐지기 부르기 → 임계값 → 위치 되돌리기)."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from . import chunker
from .builtin import BuiltinDetector
from .config import BUILTIN, Settings
from .hf import HFDetector
from .stub import StubDetector


class UnknownDetector(KeyError):
    pass


class NotReady(RuntimeError):
    pass


class Service:
    def __init__(self, s: Settings | None = None):
        self.s = s or Settings()
        self.detectors: dict = {}
        for det_id, repo in self.s.models().items():
            if self.s.engine == "stub":
                self.detectors[det_id] = StubDetector(det_id, repo)
            else:
                self.detectors[det_id] = HFDetector(det_id, repo, self.s.model_dir(repo), self.s.threshold,
                                                    self.s.safe_labels, self.s.max_length)
        self.detectors[BUILTIN] = BuiltinDetector(BUILTIN, self.s.regex_timeout)
        self._pool = ThreadPoolExecutor(max_workers=max(2, len(self.detectors)), thread_name_prefix="detector")
        if self.s.threads > 0 and self.s.engine != "stub":
            try:
                import torch
                torch.set_num_threads(self.s.threads)
            except Exception:                                    # noqa: BLE001
                pass

    def load_all(self) -> None:
        for d in self.detectors.values():
            d.ensure()

    def health(self) -> dict:
        self.load_all()
        info = {k: d.info() for k, d in self.detectors.items()}
        return {"ok": all(v["ready"] for v in info.values()), "engine": self.s.engine, "chunker": self.s.chunker,
                "threshold": self.s.threshold, "detectors": info}

    def get(self, det_id: str):
        if det_id not in self.detectors:
            raise UnknownDetector(det_id)
        d = self.detectors[det_id]
        if not d.ensure():
            raise NotReady(f"{det_id}: {d.error}")
        return d

    # ── 탐지기 API: 글 여러 개 → 글마다 탐지 목록 ──────────────────────────
    def contents(self, det_id: str, texts: list[str], params: dict | None) -> list[list[dict]]:
        return self.get(det_id).run(texts, params or {})

    # ── 오케스트레이터의 탐지 전용 API ──────────────────────────────────────
    def detect(self, detectors: dict, content: str) -> tuple[list[dict], dict]:
        """(탐지 목록, 탐지기별 걸린 시간 ms). 탐지기는 원본처럼 동시에 부른다."""
        chosen = {k: self.get(k) for k in detectors}             # 없는 탐지기·준비 안 된 탐지기는 여기서 걸린다
        chunks = chunker.split(content, self.s.chunker)
        texts = [c for _, c in chunks]

        def one(det_id: str) -> tuple[str, list[dict], float]:
            params = dict(detectors.get(det_id) or {})
            raw = params.pop("threshold", None)                  # 오케스트레이터가 빼서 쓰는 값. 탐지기에는 넘기지 않는다
            threshold = float(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else self.s.threshold
            t0 = time.monotonic()
            per_chunk = chosen[det_id].run(texts, params) if texts else []
            found = []
            for (offset, _), dets in zip(chunks, per_chunk):
                for d in dets:
                    if d["score"] >= threshold:
                        found.append({**{k: v for k, v in d.items() if k != "evidences"},
                                      "start": d["start"] + offset, "end": d["end"] + offset, "detector_id": det_id})
            return det_id, found, round((time.monotonic() - t0) * 1000, 1)

        detections: list[dict] = []
        timings: dict[str, float] = {}
        for det_id, found, ms in self._pool.map(one, list(chosen)):
            detections += found
            timings[det_id] = ms
        detections.sort(key=lambda d: (d["start"], d["detector_id"]))
        return detections, timings
