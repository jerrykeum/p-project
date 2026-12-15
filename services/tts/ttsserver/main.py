"""자체 TTS 서버 (기본 포트 7788). OpenAI 호환이라 콜봇·워커·음성 게이트웨이가 그대로 쓴다.

  GET  /health            엔진·표본화율·목소리 목록
  GET  /v1/voices
  POST /v1/audio/speech   {"model": "...", "input": "...", "voice": "F1", "response_format": "wav"|"pcm",
                           "speed": 1.05, "lang": "ko"}  → WAV(16비트 PCM, 엔진의 표본화율)
  POST /v1/normalize      {"input": "..."} → {"text": "..."}  합성기에 실제로 주는 글(숫자를 한글로 푼 것)

한국어는 합성 전에 숫자를 소리 나는 대로 한글로 푼다(normalize.py). 엔진이 숫자를 풀어 읽지 못해 번호의 소리가
이상하게 나오기 때문이다. TTS_NORMALIZE=false로 끄거나, 요청에 "normalize": false를 넣어 그 요청만 끈다.
"""
from __future__ import annotations

import io
import logging
import os
import time
import wave
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response

from .engines import load_engine
from .normalize import normalize_ko

log = logging.getLogger("tts")
STATE: dict = {"engine": None, "error": None}
MAX_CHARS = 1000
NORMALIZE = os.environ.get("TTS_NORMALIZE", "true").strip().lower() not in ("0", "false", "no", "off")


def spoken_text(text: str, lang: str, wanted: object = None) -> str:
    """합성기에 줄 글. 한국어이고 꺼 두지 않았으면 숫자를 한글로 푼다."""
    on = NORMALIZE if wanted is None else bool(wanted)
    return normalize_ko(text) if on and lang.lower().startswith("ko") else text


@asynccontextmanager
async def lifespan(_):
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        STATE["engine"] = await run_in_threadpool(load_engine)
        log.info("TTS 준비: %s", STATE["engine"].info())
    except Exception as e:                               # noqa: BLE001
        STATE["error"] = repr(e)[:500]
        log.exception("TTS 모델을 불러오지 못했습니다. `docker compose run --rm tts-pull` 로 먼저 받으세요.")
    yield


app = FastAPI(title="tts", lifespan=lifespan)


def _engine():
    if STATE["engine"] is None:
        raise HTTPException(503, f"TTS 모델이 준비되지 않았습니다: {STATE['error']}")
    return STATE["engine"]


def _wav(x: np.ndarray, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(x, -1, 1) * 32767).round().astype("<i2").tobytes())
    return buf.getvalue()


@app.get("/health")
def health() -> dict:
    e = STATE["engine"]
    return {"ok": e is not None, "error": STATE["error"], "normalize": NORMALIZE, **(e.info() if e else {})}


@app.get("/v1/voices")
def voices() -> dict:
    e = _engine()
    return {"voices": e.voices, "default": e.default_voice}


@app.post("/v1/normalize")
def normalize(body: dict) -> dict:
    """합성하지 않고, 합성기에 줄 글만 돌려준다(숫자를 어떻게 읽는지 확인할 때)."""
    text = str(body.get("input") or "").strip()
    return {"text": spoken_text(text, str(body.get("lang") or "ko"), body.get("normalize"))}


@app.post("/v1/audio/speech")
async def speech(body: dict) -> Response:
    engine = _engine()
    text = str(body.get("input") or "").strip()
    if not text:
        raise HTTPException(400, "input이 비었습니다")
    if len(text) > MAX_CHARS:
        raise HTTPException(413, f"한 번에 {MAX_CHARS}자까지 합성합니다")
    lang = str(body.get("lang") or "ko")
    said = spoken_text(text, lang, body.get("normalize"))
    speed = float(body.get("speed") or 1.05)
    t = time.perf_counter()
    try:
        x, rate = await run_in_threadpool(engine.synth, said, body.get("voice"), lang, speed)
    except Exception as e:                               # noqa: BLE001
        log.exception("합성 실패")
        raise HTTPException(422, f"합성 실패: {e!r}"[:300]) from e
    headers = {"X-Sample-Rate": str(rate), "X-Synth-Ms": f"{(time.perf_counter() - t) * 1000:.1f}",
               "X-Audio-Ms": f"{1000 * len(x) / rate:.0f}", "X-Normalized": "1" if said != text else "0"}
    if body.get("response_format") == "pcm":
        pcm = (np.clip(x, -1, 1) * 32767).round().astype("<i2").tobytes()
        return Response(content=pcm, media_type="audio/L16", headers=headers)
    return Response(content=_wav(x, rate), media_type="audio/wav", headers=headers)
