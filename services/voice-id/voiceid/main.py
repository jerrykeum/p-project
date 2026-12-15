"""목소리 인증 서비스 (lab 망 안에서만, 기본 포트 8000).

  GET    /health              엔진(ecapa / stub), 등록 수, 기준값
  POST   /embed               {"audio": base64 WAV} → 임베딩(시험 도구가 점수를 직접 계산할 때)
  POST   /enroll              {"resident", "audio": [base64 WAV, ...], "replace": true, "call_id"} → 등록(임베딩 평균만 저장)
  POST   /verify              {"resident", "audio", "call_id", "method", "challenge_ok", "source", "detail"} → 점수·통과 여부
  GET    /prints              등록한 주민 목록(임베딩은 내보내지 않는다)
  DELETE /prints/{resident}   등록 지우기(?call_id=… 를 주면 기록에 남긴다)

판정은 코사인 유사도 ≥ 기준값(VOICEID_THRESHOLD, 기본 0.50)이다. 점수는 목소리의 음색·높낮이·말버릇과 함께
마이크·방·전화망 같은 녹음 조건에도 끌려가므로, 짧은 말이나 같은 마이크로 말한 비슷한 목소리는 점수가 높게 나온다.
기준값은 팀원 녹음으로 `tools voiceauth`를 돌려 같은 사람·다른 사람 점수가 갈리는 곳(EER 지점)을 보고 정한다.
목소리 원본은 저장하지 않는다. 통화에서 일어난 등록·대조·등록 취소는 voice_auth_events 에 남긴다.
"""
from __future__ import annotations

import base64
import binascii
import logging
import os
import threading

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .engines import RATE, cosine, load_engine, phone_line, read_audio, trim_silence
from .store import MemoryStore, PgStore

log = logging.getLogger("voice-id")
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(name)s %(levelname)s %(message)s")

THRESHOLD = float(os.environ.get("VOICEID_THRESHOLD", "0.50"))
MIN_SPEECH_SEC = float(os.environ.get("VOICEID_MIN_SPEECH_SEC", "1.0"))

app = FastAPI(title="voice-id")
_state: dict = {"engine": None, "store": None}
_lock = threading.Lock()


def engine():
    with _lock:
        if _state["engine"] is None:
            _state["engine"] = load_engine()
        return _state["engine"]


def store():
    with _lock:
        if _state["store"] is None:
            url = os.environ.get("DATABASE_URL", "").strip()
            _state["store"] = PgStore(url) if url else MemoryStore()
        return _state["store"]


def _decode(b64: str, phone: bool = False) -> np.ndarray:
    try:
        blob = base64.b64decode(b64, validate=False)
    except (binascii.Error, ValueError) as e:
        raise HTTPException(400, f"base64가 아닙니다: {e}")
    try:
        x = trim_silence(read_audio(blob))
        if phone:                                              # 시험 도구가 전화망 조건을 흉내 낼 때
            x = phone_line(x)
    except Exception as e:                                     # noqa: BLE001
        raise HTTPException(400, f"오디오를 읽지 못했습니다(16비트 WAV 권장): {e}")
    if len(x) < RATE * MIN_SPEECH_SEC:
        raise HTTPException(422, f"말소리가 너무 짧습니다({len(x) / RATE:.1f}초). {MIN_SPEECH_SEC:g}초 이상 말해 주세요.")
    return x


def _embed(b64: str, phone: bool = False) -> np.ndarray:
    return engine().embed(_decode(b64, phone))


def _event(call_id: str | None, resident: str, method: str, source: str, *, accepted: bool, score: float | None = None,
           threshold: float | None = None, challenge_ok: bool | None = None, detail: dict | None = None) -> dict:
    """voice_auth_events 한 줄. method: voice_phrase·voice_digits·voice(대조) / enroll(등록) / unenroll(등록 취소)."""
    return {"call_id": call_id or None, "resident": resident, "score": score, "threshold": threshold, "accepted": accepted,
            "method": method, "challenge_ok": challenge_ok, "engine": engine().name, "source": source,
            "detail": detail or {}}


class EmbedRequest(BaseModel):
    audio: str
    phone_line: bool = False


class EnrollRequest(BaseModel):
    resident: str
    audio: list[str] = Field(min_length=1)
    replace: bool = True
    call_id: str | None = None        # 통화에서 한 등록이면 기록에 남긴다
    source: str = "api"


class VerifyRequest(BaseModel):
    resident: str
    audio: str
    call_id: str | None = None
    method: str = "voice"
    challenge_ok: bool | None = None
    source: str = "api"
    detail: dict = Field(default_factory=dict)   # 따라 말하게 한 문장, 받아 적은 말, 일치도 등(기록용)
    threshold: float | None = None
    log: bool = True
    phone_line: bool = False          # 시험 도구용: 대조 전에 전화망 흉내를 적용한다(실시간 통화는 게이트웨이가 이미 적용)


@app.get("/health")
def health() -> dict:
    e = engine()
    return {"ok": True, "engine": e.name, "dim": e.dim, "threshold": THRESHOLD, "store": store().kind,
            "prints": len(store().list())}


@app.post("/embed")
def embed(req: EmbedRequest) -> dict:
    v = _embed(req.audio, req.phone_line)
    return {"engine": engine().name, "embedding": [round(float(x), 6) for x in v]}


@app.post("/enroll")
def enroll(req: EnrollRequest) -> dict:
    rid = req.resident.strip()
    if not rid:
        raise HTTPException(400, "resident가 비었습니다.")
    embs = [_embed(a) for a in req.audio]
    mean = np.mean(np.stack(embs), axis=0)
    n = len(embs)
    old = None if req.replace else store().get(rid)
    if old is not None and old.get("engine") == engine().name and len(old["embedding"]) == len(mean):
        mean = (np.asarray(old["embedding"]) * old["samples"] + mean * n) / (old["samples"] + n)
        n += old["samples"]
    mean = mean / (np.linalg.norm(mean) or 1.0)
    store().put(rid, mean, n, engine().name)
    # 등록 발화끼리의 일관성(참고값): 서로 너무 다르면 녹음 환경을 의심한다
    self_scores = [cosine(e, mean) for e in embs]
    consistency = round(float(np.mean(self_scores)), 4)
    log.info("목소리 등록: %s (발화 %d개, 엔진 %s)", rid, len(embs), engine().name)
    if req.call_id:
        store().log(_event(req.call_id, rid, "enroll", req.source, score=consistency, accepted=True,
                           detail={"samples": n}))
    return {"ok": True, "resident": rid, "samples": n, "engine": engine().name, "consistency": consistency}


@app.post("/verify")
def verify(req: VerifyRequest) -> dict:
    rid = req.resident.strip()
    p = store().get(rid)
    thr = THRESHOLD if req.threshold is None else float(req.threshold)
    if p is None:
        return {"resident": rid, "enrolled": False, "accepted": False, "score": None, "threshold": thr,
                "engine": engine().name, "message": "등록된 목소리가 없습니다."}
    if p.get("engine") != engine().name:
        raise HTTPException(409, f"등록할 때 엔진({p.get('engine')})과 지금 엔진({engine().name})이 다릅니다. 다시 등록하세요.")
    score = cosine(_embed(req.audio, req.phone_line), p["embedding"])
    accepted = score >= thr
    if req.log:
        store().log(_event(req.call_id, rid, req.method, req.source, score=score, threshold=thr,
                           accepted=accepted and req.challenge_ok is not False, challenge_ok=req.challenge_ok,
                           detail=req.detail))
    return {"resident": rid, "enrolled": True, "accepted": accepted, "score": round(score, 4), "threshold": thr,
            "engine": engine().name}


@app.get("/prints")
def prints() -> dict:
    return {"prints": store().list(), "engine": engine().name}


@app.delete("/prints/{resident}")
def delete_print(resident: str, call_id: str = "", source: str = "api") -> dict:
    ok = store().delete(resident)
    if ok:
        log.info("목소리 등록 취소: %s", resident)
        if call_id:
            store().log(_event(call_id, resident, "unenroll", source, accepted=True))
    return {"ok": ok}
