"""오디오 기본 도구: PCM·WAV 변환, 재표본화, 전화망 흉내(대역 제한 + 8kHz + G.711 μ-law).

numpy만 쓴다(scipy 없이). 통화 한 턴(수 초) 단위로 처리하므로 속도는 충분하다.
"""
from __future__ import annotations

import io
import struct
import wave
from math import gcd

import numpy as np

RATE = 16000          # 게이트웨이 안의 기본 표본화율(VAD·STT·턴 모델이 모두 16kHz)


# ── PCM·WAV ─────────────────────────────────────────────────────────────────
def pcm16_to_float(b: bytes) -> np.ndarray:
    if len(b) % 2:
        b = b[:-1]
    return np.frombuffer(b, dtype="<i2").astype(np.float32) / 32768.0


def float_to_pcm16(x: np.ndarray) -> bytes:
    return (np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0) * 32767.0).round().astype("<i2").tobytes()


def wav_bytes(x: np.ndarray, rate: int = RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(float_to_pcm16(x))
    return buf.getvalue()


def read_wav(blob: bytes) -> tuple[np.ndarray, int]:
    """RIFF/WAVE를 읽어 (모노 float32, 표본화율)을 돌려준다. 16비트 PCM과 32비트 float를 받는다."""
    if blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
        raise ValueError("WAV가 아닙니다")
    i, fmt, data = 12, None, None
    while i + 8 <= len(blob):
        cid, size = struct.unpack("<4sI", blob[i:i + 8])
        body = blob[i + 8:i + 8 + size]
        if cid == b"fmt ":
            fmt = struct.unpack("<HHIIHH", body[:16])
        elif cid == b"data":
            data = body
        i += 8 + size + (size % 2)
    if fmt is None or data is None:
        raise ValueError("WAV에 fmt/data가 없습니다")
    tag, channels, rate, _, _, bits = fmt
    if tag == 1 and bits == 16:
        x = np.frombuffer(data[: len(data) - len(data) % 2], dtype="<i2").astype(np.float32) / 32768.0
    elif tag == 3 and bits == 32:
        x = np.frombuffer(data[: len(data) - len(data) % 4], dtype="<f4").astype(np.float32)
    elif tag == 0xFFFE and bits == 16:                              # WAVE_FORMAT_EXTENSIBLE(PCM)
        x = np.frombuffer(data[: len(data) - len(data) % 2], dtype="<i2").astype(np.float32) / 32768.0
    else:
        raise ValueError(f"지원하지 않는 WAV 형식(tag={tag}, bits={bits})")
    if channels > 1:
        x = x[: len(x) - len(x) % channels].reshape(-1, channels).mean(axis=1)
    return x, rate


def duration_ms(n_samples: int, rate: int) -> int:
    return int(round(1000.0 * n_samples / rate)) if rate else 0


def rms_dbfs(x: np.ndarray) -> float:
    if len(x) == 0:
        return -120.0
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return 20.0 * np.log10(max(r, 1e-6))


# ── 필터·재표본화 ───────────────────────────────────────────────────────────
def lowpass_fir(cutoff: float, taps: int, beta: float = 8.0) -> np.ndarray:
    """창 함수(Kaiser)를 씌운 sinc 저역 통과. cutoff는 표본화율에 대한 비율(0~0.5). 직류 이득 1."""
    n = np.arange(taps) - (taps - 1) / 2.0
    h = 2.0 * cutoff * np.sinc(2.0 * cutoff * n) * np.kaiser(taps, beta)
    return h / h.sum()


def bandpass_fir(low_hz: float, high_hz: float, rate: int, taps: int = 255) -> np.ndarray:
    return lowpass_fir(high_hz / rate, taps) - lowpass_fir(low_hz / rate, taps)


def _filter(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """지연을 보정한 FIR 필터(길이 유지)."""
    y = np.convolve(x, h)
    d = (len(h) - 1) // 2
    return y[d:d + len(x)]


def resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    """유리수 비율 재표본화(0 삽입 → 저역 통과 → 솎아 내기)."""
    if src == dst or len(x) == 0:
        return np.asarray(x, dtype=np.float32)
    g = gcd(src, dst)
    up, down = dst // g, src // g
    if up > 64 or down > 64:                                       # 비율이 거칠면 선형 보간으로 대신한다
        t = np.arange(int(round(len(x) * dst / src))) * (src / dst)
        return np.interp(t, np.arange(len(x)), x).astype(np.float32)
    taps = 20 * max(up, down) + 1
    h = lowpass_fir(0.5 / max(up, down) * 0.92, taps) * up
    xu = np.zeros(len(x) * up, dtype=np.float64)
    xu[::up] = x
    return _filter(xu, h)[::down].astype(np.float32)


# ── 전화망 흉내: G.711 μ-law (8kHz, 8비트) ─────────────────────────────────
_BIAS, _CLIP = 0x84, 32635


def ulaw_encode(pcm: np.ndarray) -> np.ndarray:
    """16비트 정수 PCM → μ-law 바이트(ITU-T G.711)."""
    x = np.asarray(pcm, dtype=np.int32)
    sign = np.where(x < 0, 0x80, 0)
    mag = np.minimum(np.abs(x), _CLIP) + _BIAS
    exponent = np.clip(np.floor(np.log2(mag)).astype(np.int32) - 7, 0, 7)
    mantissa = (mag >> (exponent + 3)) & 0x0F
    return (~(sign | (exponent << 4) | mantissa) & 0xFF).astype(np.uint8)


def ulaw_decode(u: np.ndarray) -> np.ndarray:
    v = ~np.asarray(u, dtype=np.int32) & 0xFF
    sign, exponent, mantissa = v & 0x80, (v >> 4) & 0x07, v & 0x0F
    mag = (((mantissa << 3) + _BIAS) << exponent) - _BIAS
    return np.where(sign != 0, -mag, mag).astype(np.int16)


_PHONE_BP = bandpass_fir(300.0, 3400.0, RATE, taps=255)


def phone_line(x: np.ndarray, rate: int = RATE, loss_rate: float = 0.0, seed: int | None = None) -> np.ndarray:
    """발신자 음성이 일반 전화망을 지난 것처럼 바꾼다.

    300~3400Hz 대역 제한 → 8kHz로 낮춤 → G.711 μ-law 8비트 부호화·복호화 → 원래 표본화율로 되돌림.
    loss_rate를 주면 20ms 묶음을 그 비율로 빼서(무음으로 채움) 패킷 손실을 흉내 낸다.
    """
    x = np.asarray(x, dtype=np.float32)
    if rate != RATE:
        x = resample(x, rate, RATE)
    y = _filter(x, _PHONE_BP)
    y8 = resample(y, RATE, 8000)
    pcm = np.clip(np.round(y8 * 32767.0), -32768, 32767).astype(np.int32)
    y8 = ulaw_decode(ulaw_encode(pcm)).astype(np.float32) / 32768.0
    if loss_rate > 0:
        rng = np.random.default_rng(seed)
        frame = 160                                                     # 8kHz에서 20ms
        for k in range(0, len(y8), frame):
            if rng.random() < loss_rate:
                y8[k:k + frame] = 0.0
    out = resample(y8, 8000, RATE)
    return out if rate == RATE else resample(out, RATE, rate)


def trim_silence(x: np.ndarray, rate: int, pad_ms: int = 50, rel: float = 0.04, floor: float = 0.003) -> np.ndarray:
    """앞뒤 무음을 잘라 낸다. 작게 시작하는 자음(ㅅ·ㅎ·ㅍ)이 잘리지 않게 문턱을 낮게 잡고 앞뒤로 pad_ms를 남긴다.

    합성 음성은 문장마다 앞뒤에 0.3~0.6초 무음이 붙어 나온다. 숫자를 하나씩 합성해 이어 붙일 때 그대로 쓰면
    사이가 너무 벌어지므로, 잘라 낸 뒤 정해 둔 길이의 쉼을 넣는다."""
    x = np.asarray(x, dtype=np.float32)
    n = max(1, int(rate * 0.01))                               # 10ms 창
    frames = len(x) // n
    if frames < 3:
        return x
    e = np.sqrt(np.mean(x[: frames * n].reshape(frames, n) ** 2, axis=1) + 1e-12)
    thr = max(floor, float(e.max()) * rel)
    idx = np.where(e >= thr)[0]
    if len(idx) == 0:
        return x[:0]
    pad = int(rate * pad_ms / 1000)
    return x[max(0, idx[0] * n - pad): min(len(x), (idx[-1] + 1) * n + pad)]

