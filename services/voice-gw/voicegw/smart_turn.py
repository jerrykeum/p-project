"""발화 끝 판단 모델: Smart Turn v3.2 (pipecat-ai, BSD 2-Clause, 한국어 포함 23개 언어).

침묵 길이만 보면 "음…" 하고 잠깐 멈춘 것도 말이 끝난 것으로 본다. 이 모델은 마지막 8초의 소리(억양 포함)를 듣고
말이 끝났을 확률을 낸다. 입력: 16kHz 모노, 마지막 8초(짧으면 앞을 0으로 채움) → Whisper식 로그 멜 80×800.
"""
from __future__ import annotations

import logging
import os

import numpy as np

from ._whisper_features import compute_whisper_log_mel_features

log = logging.getLogger("voice-gw")

_N = 16000 * 8


class SmartTurn:
    name = "smart-turn-v3"

    def __init__(self, path: str):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])

    def predict(self, audio16k: np.ndarray) -> float:
        """말이 끝났을 확률(0~1)."""
        a = np.asarray(audio16k, dtype=np.float32)
        a = a[-_N:] if len(a) > _N else np.pad(a, (_N - len(a), 0))
        feats = compute_whisper_log_mel_features(a, do_normalize=True)[None]
        return float(self._session.run(None, {"input_features": feats})[0][0].item())


def load_turn_model(enabled: bool, path: str) -> SmartTurn | None:
    if not enabled:
        return None
    if not (path and os.path.exists(path)):
        log.warning("Smart Turn 모델 파일이 없어 침묵 길이만으로 발화 끝을 판단합니다: %s", path)
        return None
    try:
        return SmartTurn(path)
    except Exception:                                     # noqa: BLE001
        log.exception("Smart Turn을 불러오지 못했습니다: %s", path)
        return None
