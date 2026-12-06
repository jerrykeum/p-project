"""말소리 감지(VAD). 32ms(16kHz 512샘플) 창마다 '말소리일 확률'을 낸다.

- SileroVAD: Silero VAD v6 ONNX(MIT). torch 없이 onnxruntime만으로 돌린다.
  입력은 앞 창의 끝 64샘플을 붙인 576샘플, 상태(2×1×128)를 창마다 넘긴다(silero_vad.utils_vad.OnnxWrapper와 같다).
- EnergyVAD: 모델 파일이 없을 때 쓰는 소리 크기 기반 대체. 배경 소음 수준을 따라가며 그보다 충분히 크면 말소리로 본다.
"""
from __future__ import annotations

import logging
import os

import numpy as np

from .audio import rms_dbfs

log = logging.getLogger("voice-gw")

WINDOW = 512          # 16kHz에서 32ms
WINDOW_MS = 32


class SileroVAD:
    name = "silero"
    _CONTEXT = 64

    def __init__(self, path: str):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = 1
        self._session = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
        self._sr = np.array(16000, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self._CONTEXT), dtype=np.float32)

    def __call__(self, window: np.ndarray) -> float:
        x = np.concatenate([self._context, np.asarray(window, dtype=np.float32)[None, :WINDOW]], axis=1)
        out, self._state = self._session.run(None, {"input": x, "state": self._state, "sr": self._sr})
        self._context = x[:, -self._CONTEXT:]
        return float(out[0][0])


class EnergyVAD:
    """배경 소음보다 margin_db 이상 크면 말소리. 확률처럼 0~1로 낸다."""
    name = "energy"

    def __init__(self, margin_db: float = 15.0, floor_db: float = -60.0, min_db: float = -50.0):
        self.margin_db, self.min_db, self._init_floor = margin_db, min_db, floor_db
        self.reset()

    def reset(self) -> None:
        self._floor = self._init_floor

    def __call__(self, window: np.ndarray) -> float:
        db = rms_dbfs(np.asarray(window, dtype=np.float32))
        if db < self._floor + 6.0:                       # 조용한 창으로 배경 수준을 천천히 따라간다
            self._floor = 0.9 * self._floor + 0.1 * db
        th = max(self.min_db, self._floor + self.margin_db)
        return float(1.0 / (1.0 + np.exp(-(db - th) / 2.5)))


def load_vad(engine: str, path: str):
    """engine: auto | silero | energy. auto는 모델 파일이 있으면 Silero, 없으면 소리 크기 기반."""
    if engine in ("auto", "silero") and path and os.path.exists(path):
        try:
            return SileroVAD(path)
        except Exception:                                 # noqa: BLE001
            log.exception("Silero VAD를 불러오지 못해 소리 크기 기반으로 대신합니다: %s", path)
    elif engine == "silero":
        log.warning("Silero VAD 모델 파일이 없어 소리 크기 기반으로 대신합니다: %s", path)
    return EnergyVAD()
