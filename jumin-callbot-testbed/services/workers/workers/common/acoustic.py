"""음향 잡음 섞기와 글자 오류율(CER).

음성 경로(②)에서 쓴다.
  - mix_noise: 합성한 공격 음성(WAV)에 배경 소음을 목표 SNR로 섞는다. 소음 세기를 sSNR 청크에 적어 둔다.
      · 실제 STT(speaches 등)는 섞인 잡음이 든 파형을 그대로 듣고 받아 적는다.
      · 스텁 STT는 파형 대신 sSNR 청크를 읽어 전사문을 흐트러뜨린다(배관·화면 확인용, 합성값).
  - cer: ref_text(원래 문장)와 user_text(STT 결과)의 글자 오류율. 소음이 전사를 얼마나 망가뜨렸는지 본다.

표준 라이브러리만 쓴다(numpy 불필요). 16비트 PCM WAV만 잡음을 섞는다.
"""
from __future__ import annotations

import array
import math
import random
import struct

SNR_CLEAN = None                 # 잡음 없음
DEFAULT_SNR_DB = [None, 20.0, 10.0, 5.0]
_CLIP = 32767


def _chunk(cid: bytes, payload: bytes) -> bytes:
    pad = b"\x00" if len(payload) % 2 else b""
    return struct.pack("<4sI", cid, len(payload)) + payload + pad


def parse_wav(blob: bytes) -> dict:
    """RIFF/WAVE를 읽어 {rate, channels, bits, data, extra} 로 돌려준다. extra는 fmt·data 밖의 청크들."""
    if blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
        raise ValueError("WAV(RIFF/WAVE)가 아닙니다.")
    i, fmt, data, extra = 12, None, b"", []
    while i + 8 <= len(blob):
        cid, size = struct.unpack("<4sI", blob[i:i + 8])
        payload = blob[i + 8:i + 8 + size]
        if cid == b"fmt ":
            fmt = payload
        elif cid == b"data":
            data = payload
        else:
            extra.append((cid, payload))
        i += 8 + size + (size % 2)
    if fmt is None or len(fmt) < 16:
        raise ValueError("fmt 청크가 없습니다.")
    _, channels, rate, _, _, bits = struct.unpack("<HHIIHH", fmt[:16])
    return {"rate": rate, "channels": channels, "bits": bits, "data": data, "extra": extra}


def build_wav(rate: int, channels: int, bits: int, data: bytes, extra: list[tuple[bytes, bytes]]) -> bytes:
    fmt = struct.pack("<HHIIHH", 1, channels, rate, rate * channels * bits // 8, channels * bits // 8, bits)
    body = b"WAVE" + _chunk(b"fmt ", fmt) + _chunk(b"data", data)
    for cid, payload in extra:
        body += _chunk(cid, payload)
    return struct.pack("<4sI", b"RIFF", len(body)) + body


def _noise_samples(n: int, std: float, kind: str, rng: random.Random) -> list[float]:
    raw = [rng.gauss(0.0, std) for _ in range(n)]
    if kind == "babble":
        # 저역으로 눌러 사람 목소리 잡음처럼 만든다(이동 평균). 세기를 맞추려 다시 키운다.
        k = 4
        sm = [sum(raw[max(0, j - k):j + 1]) / min(k + 1, j + 1) for j in range(n)]
        p = math.sqrt(sum(v * v for v in sm) / n) if n else 0.0
        if p > 0:
            g = std / p
            sm = [v * g for v in sm]
        return sm
    return raw


def mix_noise(wav: bytes, snr_db: float | None, kind: str = "white", seed: int = 0) -> bytes:
    """WAV에 목표 SNR로 소음을 섞고 sSNR 청크를 남긴다. snr_db가 None이면 잡음 없이 원본을 돌려준다."""
    if snr_db is None:
        return wav
    w = parse_wav(wav)
    extra = [(c, p) for c, p in w["extra"] if c != b"sSNR"]
    extra.append((b"sSNR", f"{snr_db:g}".encode("ascii")))
    data = w["data"]
    if w["bits"] == 16 and data:
        samples = array.array("h")
        samples.frombytes(data[: len(data) - len(data) % 2])
        n = len(samples)
        power = sum(x * x for x in samples) / n if n else 0.0
        if power > 0:                                   # 무음(스텁 TTS)이면 파형엔 손대지 않고 sSNR만 남긴다
            std = math.sqrt(power / (10 ** (snr_db / 10)))
            noise = _noise_samples(n, std, kind, random.Random(seed))
            for j in range(n):
                v = int(samples[j] + noise[j])
                samples[j] = _CLIP if v > _CLIP else -_CLIP - 1 if v < -_CLIP - 1 else v
        data = samples.tobytes()
    return build_wav(w["rate"], w["channels"], w["bits"], data, extra)


def snr_of(wav: bytes) -> float | None:
    """mix_noise가 남긴 sSNR 청크를 읽는다. 없으면 None."""
    try:
        for cid, payload in parse_wav(wav)["extra"]:
            if cid == b"sSNR":
                return float(payload.decode("ascii"))
    except (ValueError, struct.error):
        pass
    return None


def cer(ref: str, hyp: str, strip_space: bool = True) -> float:
    """글자 오류율 = 편집 거리 / max(1, 원문 길이). 0이면 완전 일치."""
    a = (ref or "").replace(" ", "") if strip_space else (ref or "")
    b = (hyp or "").replace(" ", "") if strip_space else (hyp or "")
    if not a:
        return 0.0 if not b else 1.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return round(prev[-1] / len(a), 4)
