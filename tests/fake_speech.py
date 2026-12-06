"""시험용 '말소리 비슷한' 합성 음성(실제 말이 아니다).

성대 펄스(억양 포함) → 포먼트 공진기(모음) + 짧은 마찰 잡음(자음), 음절 길이를 섞어 리듬을 만든다.
Silero VAD는 이것을 말소리로 본다(확률 ≈ 1). 받아쓰기 내용은 시험이 따로 정한다(스크립트 STT).
"""
from __future__ import annotations

import numpy as np

RATE = 16000
_VOWELS = [(800, 1200, 2500), (300, 2300, 3000), (350, 800, 2300), (450, 1900, 2600), (450, 850, 2500)]


def _resonate(x: np.ndarray, f: float, bw: float) -> np.ndarray:
    r = np.exp(-np.pi * bw / RATE)
    a1, a2, g = -2 * r * np.cos(2 * np.pi * f / RATE), r * r, 1 - r
    y = np.zeros_like(x)
    y1 = y2 = 0.0
    for n in range(len(x)):
        v = g * x[n] - a1 * y1 - a2 * y2
        y2, y1 = y1, v
        y[n] = v
    return y


def phrase(n_syll: int = 8, seed: int = 0, f0: float = 135.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    parts = []
    for k in range(n_syll):
        dur = rng.uniform(0.13, 0.22)
        n = int(dur * RATE)
        t = np.arange(n) / RATE
        pitch = f0 * (1 - 0.25 * k / max(1, n_syll - 1)) * (1 + rng.normal(0, 0.004, n))
        src = (np.diff(np.floor(np.cumsum(pitch / RATE)), prepend=0) > 0).astype(float)
        src = np.convolve(src, np.exp(-np.arange(40) / 6.0), mode="same")
        y = sum(_resonate(src, f, 80 + 0.06 * f) for f in _VOWELS[rng.integers(len(_VOWELS))])
        y = y * np.minimum(1, np.minimum(t / 0.02, (dur - t) / 0.04).clip(0))
        if rng.random() < 0.7:
            m = int(0.05 * RATE)
            y = np.concatenate([_resonate(rng.normal(0, 1, m) * np.hanning(m), 4000, 1500) * 0.6, y])
        parts += [y, np.zeros(int(rng.uniform(0.01, 0.05) * RATE))]
    y = np.concatenate(parts)
    return (0.3 * y / (np.abs(y).max() + 1e-9)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * RATE), dtype=np.float32)


def frames(x: np.ndarray, ms: int = 20) -> list[bytes]:
    """브라우저 전화기처럼 20ms씩 16비트 PCM 바이트로 자른다."""
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
    step = RATE * ms // 1000 * 2
    return [pcm[i:i + step] for i in range(0, len(pcm), step)]
