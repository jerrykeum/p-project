"""자체 STT 서버 (기본 포트 8000). OpenAI 호환이라 콜봇·워커·음성 게이트웨이가 그대로 쓴다.

  GET  /health                     모델을 불러왔는지, 장치·계산 형식
  GET  /v1/models
  POST /v1/audio/transcriptions    multipart: file, model(무시), language, response_format(json|verbose_json|text),
                                   temperature, prompt
  POST /v1/script                  (script 엔진일 때만) 다음에 돌려줄 문장들: {"lines": [...]}
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import PlainTextResponse

from .engines import load_engine

log = logging.getLogger("stt")
STATE: dict = {"engine": None, "error": None}
MAX_BYTES = 25 * 2**20


@asynccontextmanager
async def lifespan(_):
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(name)s %(levelname)s %(message)s")
    t = time.perf_counter()
    try:
        STATE["engine"] = await run_in_threadpool(load_engine)
        log.info("STT 준비 (%.1fs): %s", time.perf_counter() - t, STATE["engine"].info())
    except Exception as e:                               # noqa: BLE001
        STATE["error"] = repr(e)[:500]
        log.exception("STT 모델을 불러오지 못했습니다. `docker compose run --rm stt-pull` 로 먼저 받으세요.")
    yield


app = FastAPI(title="stt", lifespan=lifespan)


def _engine():
    if STATE["engine"] is None:
        raise HTTPException(503, f"STT 모델이 준비되지 않았습니다: {STATE['error']}")
    return STATE["engine"]


@app.get("/health")
def health() -> dict:
    e = STATE["engine"]
    return {"ok": e is not None, "error": STATE["error"], **(e.info() if e else {})}


@app.get("/v1/models")
def models() -> dict:
    e = _engine()
    return {"object": "list", "data": [{"id": e.info()["model"], "object": "model"}]}


@app.post("/v1/audio/transcriptions")
async def transcriptions(file: UploadFile = File(...), model: str = Form(""), language: str = Form("ko"),
                         response_format: str = Form("json"), temperature: float = Form(0.0),
                         prompt: str = Form("")):
    engine = _engine()
    blob = await file.read()
    if not blob:
        raise HTTPException(400, "빈 파일입니다")
    if len(blob) > MAX_BYTES:
        raise HTTPException(413, "파일이 너무 큽니다(25MB)")
    t = time.perf_counter()
    try:
        out = await run_in_threadpool(engine.transcribe, blob, language, float(temperature), prompt or None)
    except Exception as e:                               # noqa: BLE001
        log.exception("받아쓰기 실패")
        raise HTTPException(422, f"받아쓰기 실패: {e!r}"[:300]) from e
    ms = round((time.perf_counter() - t) * 1000, 1)
    if response_format == "text":
        return PlainTextResponse(out["text"])
    if response_format == "verbose_json":
        return {"task": "transcribe", "x_ms": ms, **out}
    return {"text": out["text"], "x_ms": ms}


@app.post("/v1/script")
def script(body: dict) -> dict:
    e = _engine()
    if e.name != "script":
        raise HTTPException(404, "script 엔진일 때만 쓸 수 있습니다")
    return {"loaded": e.load([str(x) for x in body.get("lines") or []])}
