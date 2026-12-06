"""자체 TTS 서버 (기본 포트 7788). OpenAI 호환이라 콜봇·워커·음성 게이트웨이가 그대로 쓴다.

  GET  /health            엔진·표본화율·목소리 목록
  GET  /v1/voices
  POST /v1/audio/speech   {"model": "...", "input": "...", "voice": "F1", "response_format": "wav"|"pcm",
                           "speed": 1.05, "lang": "ko"}  → WAV(16비트 PCM, 엔진의 표본화율)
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

log = logging.getLogger("tts")
STATE: dict = {"engine": None, "error": None}
MAX_CHARS = 1000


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
    return {"ok": e is not None, "error": STATE["error"], **(e.info() if e else {})}


@app.get("/v1/voices")
def voices() -> dict:
    e = _engine()
    return {"voices": e.voices, "default": e.default_voice}


@app.post("/v1/audio/speech")
async def speech(body: dict) -> Response:
    engine = _engine()
    text = str(body.get("input") or "").strip()
    if not text:
        raise HTTPException(400, "input이 비었습니다")
    if len(text) > MAX_CHARS:
        raise HTTPException(413, f"한 번에 {MAX_CHARS}자까지 합성합니다")
    speed = float(body.get("speed") or 1.05)
    t = time.perf_counter()
    try:
        x, rate = await run_in_threadpool(engine.synth, text, body.get("voice"), str(body.get("lang") or "ko"), speed)
    except Exception as e:                               # noqa: BLE001
        log.exception("합성 실패")
        raise HTTPException(422, f"합성 실패: {e!r}"[:300]) from e
    headers = {"X-Sample-Rate": str(rate), "X-Synth-Ms": f"{(time.perf_counter() - t) * 1000:.1f}",
               "X-Audio-Ms": f"{1000 * len(x) / rate:.0f}"}
    if body.get("response_format") == "pcm":
        pcm = (np.clip(x, -1, 1) * 32767).round().astype("<i2").tobytes()
        return Response(content=pcm, media_type="audio/L16", headers=headers)
    return Response(content=_wav(x, rate), media_type="audio/wav", headers=headers)
