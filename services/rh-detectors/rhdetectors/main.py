"""Red Hat 방식 기준선의 탐지기 서버.

  POST /api/v2/text/detection/content   FMS 오케스트레이터의 탐지 전용 API와 같은 꼴
       {"detectors": {"prompt-injection-detector": {}, "built-in-detector": {"regex": ["email"]}}, "content": "..."}
       → {"detections": [{"start", "end", "text", "detection_type", "detection", "detector_id", "score"}]}
       응답 헤더 x-detector-ms 에 탐지기별 걸린 시간(JSON)을 싣는다.
  POST /api/v1/text/contents            TrustyAI 탐지기 API와 같은 꼴(헤더 detector-id 로 탐지기를 고른다)
       {"contents": ["...", "..."], "detector_params": {}} → [[탐지, ...], [...]]
  GET  /health                          탐지기마다 준비 여부, 모델, 라벨, 임계값
  GET  /healthz                         떠 있는지만
"""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from .service import NotReady, Service, UnknownDetector

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("rh-detectors")
_service: Service | None = None


def service() -> Service:
    global _service
    if _service is None:
        _service = Service()
    return _service


def reset(svc: Service | None = None) -> None:
    """단위 시험에서 설정을 바꿔 다시 만들 때 쓴다."""
    global _service
    _service = svc


@asynccontextmanager
async def lifespan(app: FastAPI):
    h = service().health()
    log.info("rh-detectors 시작: 엔진 %s, 준비 %s", h["engine"], {k: v["ready"] for k, v in h["detectors"].items()})
    if h["engine"] == "stub":
        log.warning("스텁 엔진입니다. 판정에 의미가 없습니다(배관 확인용).")
    yield


app = FastAPI(title="rh-detectors", lifespan=lifespan)


@app.get("/healthz", response_class=PlainTextResponse)
def healthz() -> str:
    return "ok\n"


@app.get("/health")
def health() -> dict:
    return service().health()


def _fail(e: Exception) -> HTTPException:
    if isinstance(e, UnknownDetector):
        return HTTPException(404, f"탐지기가 없습니다: {e.args[0]}")
    if isinstance(e, NotReady):
        return HTTPException(503, str(e))
    log.exception("탐지 오류")
    return HTTPException(500, f"탐지 오류: {e!r}"[:300])


@app.post("/api/v2/text/detection/content")
async def detection_content(request: Request):
    try:
        body = await request.json()
    except ValueError:
        raise HTTPException(422, "JSON이 아닙니다.") from None
    detectors, content = (body or {}).get("detectors"), (body or {}).get("content")
    if not isinstance(detectors, dict) or not isinstance(content, str):
        raise HTTPException(422, "detectors(객체)와 content(글)가 필요합니다.")
    from starlette.concurrency import run_in_threadpool
    try:
        detections, timings = await run_in_threadpool(service().detect, detectors, content)
    except Exception as e:                                       # noqa: BLE001
        raise _fail(e) from e
    return JSONResponse({"detections": detections}, headers={"x-detector-ms": json.dumps(timings)})


@app.post("/api/v1/text/contents")
async def text_contents(request: Request, detector_id: str | None = Header(default=None)):
    try:
        body = await request.json()
    except ValueError:
        raise HTTPException(422, "JSON이 아닙니다.") from None
    contents = (body or {}).get("contents")
    if not detector_id:
        raise HTTPException(400, "헤더 detector-id 가 필요합니다.")
    if not isinstance(contents, list) or not all(isinstance(c, str) for c in contents):
        raise HTTPException(422, "contents(글의 목록)가 필요합니다.")
    from starlette.concurrency import run_in_threadpool
    try:
        return await run_in_threadpool(service().contents, detector_id, contents, (body or {}).get("detector_params") or {})
    except Exception as e:                                       # noqa: BLE001
        raise _fail(e) from e
