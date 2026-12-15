"""화자 임베딩 엔진과 오디오 읽기.

  ecapa  SpeechBrain ECAPA-TDNN(VoxCeleb 1+2로 학습, 192차원). 실제 실험용.
  stub   로그-멜 통계(평균·표준편차, 80차원). 모델 없이 배관만 확인할 때. **수치에 의미가 없다.**

VOICEID_ENGINE=auto(기본)면 ecapa를 먼저 올려 보고, 모델이 없거나 실패하면 stub으로 돈다(/health에 엔진 이름이 나온다).
"""
from __future__ import annotations

import io
import logging
import os
import wave
from pathlib import Path

import numpy as np

log = logging.getLogger("voice-id")
RATE = 16000


# ── 오디오 ──────────────────────────────────────────────────────────────────
def resample(x: np.ndarray, sr: int, target: int = RATE) -> np.ndarray:
    """FFT로 표본화율을 바꾼다(앨리어싱 없이). 짧은 발화(수십 초 이하)용."""
    if sr == target or len(x) == 0:
        return x.astype(np.float32)
    n_out = max(1, int(round(len(x) * target / sr)))
    spec = np.fft.rfft(x)
    k_out = n_out // 2 + 1
    if k_out <= len(spec):
        spec = spec[:k_out]
    else:
        spec = np.concatenate([spec, np.zeros(k_out - len(spec), dtype=spec.dtype)])
    y = np.fft.irfft(spec, n=n_out) * (n_out / len(x))
    return y.astype(np.float32)


def read_audio(blob: bytes) -> np.ndarray:
    """WAV(16비트 PCM 등)·FLAC·OGG를 읽어 16kHz 모노 float32로 돌려준다."""
    try:
        import soundfile as sf                                 # libsndfile: wav/flac/ogg(/mp3)
        x, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
        x = x.mean(axis=1)
    except Exception:                                          # noqa: BLE001  soundfile이 없거나 못 읽으면 wave로
        with wave.open(io.BytesIO(blob)) as w:
            sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
            raw = w.readframes(w.getnframes())
        if width != 2:
            raise ValueError("16비트 PCM WAV만 읽을 수 있습니다(soundfile이 없을 때)")
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if ch > 1:
            x = x.reshape(-1, ch).mean(axis=1)
    return resample(x, int(sr))


def phone_line(x: np.ndarray, rate: int = RATE) -> np.ndarray:
    """전화망 흉내: 300~3400Hz 대역 → 8kHz → G.711 μ-law(8비트) → 다시 16kHz. 실제 전화로 들어온 목소리처럼 만든다."""
    if len(x) == 0:
        return x
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / rate)
    spec[(f < 300) | (f > 3400)] = 0
    y = resample(np.fft.irfft(spec, n=len(x)).astype(np.float32), rate, 8000)
    mu = 255.0
    y = np.clip(y, -1, 1)
    q = np.round((np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu)) * 127) / 127
    y = np.sign(q) * (np.expm1(np.abs(q) * np.log1p(mu)) / mu)
    return resample(y.astype(np.float32), 8000, rate)


def trim_silence(x: np.ndarray, rate: int = RATE, frame_ms: int = 30, rel_db: float = -35.0) -> np.ndarray:
    """앞뒤 무음을 잘라 낸다(목소리가 없는 부분이 임베딩을 흐리지 않게)."""
    n = int(rate * frame_ms / 1000)
    if len(x) < n * 3:
        return x
    frames = len(x) // n
    e = np.array([np.sqrt(np.mean(x[i * n:(i + 1) * n] ** 2) + 1e-12) for i in range(frames)])
    thr = e.max() * (10 ** (rel_db / 20))
    idx = np.where(e >= thr)[0]
    if len(idx) == 0:
        return x
    return x[idx[0] * n:(idx[-1] + 1) * n]


# ── 엔진 ────────────────────────────────────────────────────────────────────
def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 0 else v.astype(np.float32)


class StubEngine:
    """로그-멜 통계 임베딩. 같은 사람·다른 사람을 가르는 힘이 약하다. 배관 확인용."""
    name = "stub"
    dim = 80

    def __init__(self, n_mels: int = 40):
        self.n_mels = n_mels
        n_fft = 512
        f = np.linspace(0, RATE / 2, n_fft // 2 + 1)
        mel = lambda hz: 2595 * np.log10(1 + hz / 700)      # noqa: E731
        pts = np.linspace(mel(80), mel(7600), n_mels + 2)
        hz = 700 * (10 ** (pts / 2595) - 1)
        fb = np.zeros((n_mels, len(f)), dtype=np.float32)
        for i in range(n_mels):
            lo, c, hi = hz[i], hz[i + 1], hz[i + 2]
            fb[i] = np.clip(np.minimum((f - lo) / (c - lo), (hi - f) / (hi - c)), 0, None)
        self.fb, self.n_fft = fb, n_fft

    def embed(self, x: np.ndarray) -> np.ndarray:
        hop, win = 160, 400
        if len(x) < win:
            x = np.pad(x, (0, win - len(x)))
        frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop] * np.hanning(win)
        spec = np.abs(np.fft.rfft(frames, n=self.n_fft)) ** 2
        logmel = np.log(spec @ self.fb.T + 1e-8)
        logmel -= logmel.mean(axis=0, keepdims=True).mean()
        return _norm(np.concatenate([logmel.mean(axis=0), logmel.std(axis=0)]))


class EcapaEngine:
    """SpeechBrain ECAPA-TDNN. source=받아 둔 모델 폴더, savedir=쓰기 가능한 폴더."""
    name = "ecapa"
    dim = 192

    def __init__(self, model_dir: str, cache_dir: str):
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:                                    # speechbrain 0.5 계열
            from speechbrain.pretrained import EncoderClassifier
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        kw = {"source": model_dir, "savedir": cache_dir, "run_opts": {"device": "cpu"}}
        try:   # 모델 카드의 hyperparams.yaml이 허브 주소(pretrained_path)를 가리키므로 받아 둔 폴더로 바꿔 읽는다
            self.model = EncoderClassifier.from_hparams(**kw, overrides={"pretrained_path": model_dir})
        except Exception as e:                                 # noqa: BLE001
            log.info("pretrained_path 바꾸기 없이 다시 읽습니다: %r", e)
            self.model = EncoderClassifier.from_hparams(**kw)
        import torch
        self.torch = torch

    def embed(self, x: np.ndarray) -> np.ndarray:
        with self.torch.no_grad():
            t = self.torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(0)
            e = self.model.encode_batch(t).squeeze().cpu().numpy()
        return _norm(np.asarray(e, dtype=np.float32).reshape(-1))


def load_engine(name: str | None = None):
    name = (name or os.environ.get("VOICEID_ENGINE", "auto")).strip().lower()
    model_dir = os.environ.get("VOICEID_MODEL_DIR", "/models/voiceid/ecapa")
    cache_dir = os.environ.get("VOICEID_CACHE_DIR", "/models/voiceid/cache")
    if name in ("ecapa", "auto"):
        have = (Path(model_dir) / "hyperparams.yaml").exists()
        if have:
            try:
                eng = EcapaEngine(model_dir, cache_dir)
                log.info("목소리 인증 엔진: ECAPA-TDNN (%s)", model_dir)
                return eng
            except Exception:                                  # noqa: BLE001
                if name == "ecapa":
                    raise
                log.exception("ECAPA 모델을 올리지 못해 스텁 엔진으로 돕니다")
        elif name == "ecapa":
            raise RuntimeError(f"ECAPA 모델이 없습니다({model_dir}). `docker compose run --rm voiceid-pull` 로 받으세요.")
        else:
            log.warning("ECAPA 모델이 없어 스텁 엔진으로 돕니다(수치 의미 없음). `docker compose run --rm voiceid-pull`")
    return StubEngine()


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(_norm(np.asarray(a, dtype=np.float32)), _norm(np.asarray(b, dtype=np.float32))))
