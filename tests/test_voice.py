"""실시간 음성 시스템: 음성 게이트웨이(voice-gw)·자체 STT/TTS 서버·콜봇의 끼어들기 처리.

모델 파일 없이 도는 것이 기본이다(소리 크기 기반 VAD, 스크립트 STT, 톤 TTS).
Silero VAD·Smart Turn 시험은 VOICE_TEST_MODELS(두 ONNX 파일이 든 폴더)를 주거나 silero-vad·pipecat-ai가
설치돼 있을 때만 돈다.
"""
import asyncio
import importlib
import importlib.util
import json
import os
import re
import time
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi import WebSocketDisconnect
from fastapi.testclient import TestClient

from fake_speech import RATE, frames, phrase, silence
from voicegw import audio as A
from voicegw.config import Settings
from voicegw.endpoint import Endpointer
from voicegw.server import VoiceApp, create_app
from voicegw.session import PhoneSession
from voicegw.text import split_sentences, spoken_part
from voicegw.vad import WINDOW, EnergyVAD


def _model_path(name: str, pkg: str, rel: str) -> str | None:
    if importlib.util.find_spec("onnxruntime") is None:          # 모델이 있어도 돌릴 수 없다
        return None
    d = os.environ.get("VOICE_TEST_MODELS")
    if d and (Path(d) / name).exists():
        return str(Path(d) / name)
    spec = importlib.util.find_spec(pkg)
    if spec and spec.submodule_search_locations:
        p = Path(list(spec.submodule_search_locations)[0]) / rel
        if p.exists():
            return str(p)
    return None


SILERO = _model_path("silero_vad.onnx", "silero_vad", "data/silero_vad.onnx")
SMART_TURN = _model_path("smart-turn-v3.2-cpu.onnx", "pipecat", "audio/turn/smart_turn/data/smart-turn-v3.2-cpu.onnx")


def tone(freq: float, seconds: float, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def settings(**kw) -> Settings:
    base = dict(vad_engine="energy", use_smart_turn=False, eos_silence_ms=320, start_ms=64, min_speech_ms=150,
                barge_in_ms=128, stt_url="http://stt/v1", tts_url="http://tts/v1", database_url="",
                callbot_url="ws://callbot.invalid:1", phone_line=True)
    base.update(kw)
    return Settings(**base)


# ── 오디오 ──────────────────────────────────────────────────────────────────
def test_ulaw_matches_g711_reference_points_and_roundtrip():
    assert list(A.ulaw_encode(np.array([0, 32767, -32768]))) == [0xFF, 0x80, 0x00]
    x = (tone(440, 0.5, 0.5) * 32767).astype(np.int16)
    y = A.ulaw_decode(A.ulaw_encode(x)).astype(np.float64)
    snr = 10 * np.log10(np.sum(x.astype(np.float64) ** 2) / np.sum((x - y) ** 2))
    assert snr > 30                                                  # 8비트 μ-law의 양자화 잡음 수준


def test_phone_line_keeps_voice_band_and_cuts_outside():
    def kept(f):
        x = tone(f, 1.0)
        y = A.phone_line(x)
        return float(np.sum(y[2000:-2000] ** 2) / np.sum(x[2000:-2000] ** 2))
    assert kept(1000) > 0.7          # 말소리 대역은 남는다
    assert kept(6000) < 0.01         # 3.4kHz 위는 잘린다(8kHz 표본화)
    assert kept(100) < 0.2           # 300Hz 아래도 줄어든다
    assert len(A.phone_line(tone(1000, 0.37))) == int(0.37 * RATE)


def test_resample_and_wav_roundtrip():
    x = tone(500, 0.5)
    y = A.resample(A.resample(x, 16000, 8000), 8000, 16000)
    assert len(y) == len(x) and np.corrcoef(x[500:-500], y[500:-500])[0, 1] > 0.99
    z, rate = A.read_wav(A.wav_bytes(x, 16000))
    assert rate == 16000 and np.allclose(z, x, atol=1e-4)
    stereo = A.read_wav(_float_stereo_wav(x, 24000))
    assert stereo[1] == 24000 and np.allclose(stereo[0], x, atol=1e-6)


def _float_stereo_wav(x, rate):
    import struct
    data = np.stack([x, x], axis=1).astype("<f4").tobytes()
    fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 3, 2, rate, rate * 8, 8, 32)
    body = b"WAVE" + fmt + struct.pack("<4sI", b"data", len(data)) + data
    return struct.pack("<4sI", b"RIFF", len(body)) + body


# ── 말소리 감지·발화 끝 판단 ────────────────────────────────────────────────
def test_energy_vad_separates_quiet_and_loud():
    v = EnergyVAD()
    quiet = [v(silence(0.032) + np.random.default_rng(i).normal(0, 0.001, WINDOW).astype(np.float32)) for i in range(20)]
    loud = [v(phrase(2, seed=1)[i * WINDOW:(i + 1) * WINDOW]) for i in range(5)]
    assert max(quiet) < 0.2 and np.mean(loud) > 0.6


def _feed(ep, probs):
    evs = []
    for p in probs:
        evs += ep.feed(np.full(WINDOW, 0.1 if p > 0.5 else 0.0, np.float32), p)
    return evs


def test_endpointer_silence_rule():
    s = settings()
    ep = Endpointer(s, has_turn_model=False)
    evs = _feed(ep, [0.0] * 10 + [0.9] * 20 + [0.1] * 12)
    assert [e.kind for e in evs] == ["start", "end"]
    end = evs[-1]
    assert end.reason == "silence" and end.silence_ms >= s.eos_silence_ms
    assert end.speech_ms == 20 * 32
    # 앞 여유(preroll)가 붙고, 끝 쪽 침묵은 잘린다
    assert len(end.audio) >= 20 * WINDOW and len(end.audio) < (10 + 20 + 12) * WINDOW


def test_endpointer_discards_blips_and_cuts_long_speech():
    ep = Endpointer(settings(), has_turn_model=False)
    assert [e.kind for e in _feed(ep, [0.9] * 3 + [0.0] * 12)] == ["start", "discard"]
    ep = Endpointer(settings(max_utterance_ms=1000), has_turn_model=False)
    evs = _feed(ep, [0.9] * 40)
    cut = [e for e in evs if e.kind == "end"]
    assert len(cut) == 1 and cut[0].reason == "max_length" and cut[0].utterance_ms >= 1000
    assert evs[-1].kind == "start"                                     # 끊은 뒤 이어지는 말은 새 발화로 받는다


def test_endpointer_turn_model_checks_and_waits():
    s = settings(turn_check_ms=200, turn_recheck_ms=300, max_silence_ms=1200)
    ep = Endpointer(s, has_turn_model=True)
    evs = _feed(ep, [0.9] * 15 + [0.0] * 7)
    assert [e.kind for e in evs] == ["start", "check"]
    assert ep.resolve_check(0.2) == []                                 # 아직 말하는 중이라는 판단 → 기다린다
    evs = _feed(ep, [0.0] * 10)
    assert [e.kind for e in evs] == ["check"]                          # 300ms 뒤 다시 묻는다
    done = ep.resolve_check(0.8)
    assert done[0].kind == "end" and done[0].reason == "smart_turn" and done[0].turn_prob == 0.8
    # 묻는 사이에 다시 말하면 답은 버린다
    ep = Endpointer(s, has_turn_model=True)
    _feed(ep, [0.9] * 15 + [0.0] * 7)
    _feed(ep, [0.9] * 2)
    assert ep.resolve_check(0.99) == [] and ep.speaking
    # 끝까지 '아직'이면 최대 침묵에서 끝낸다
    ep = Endpointer(s, has_turn_model=True)
    evs = _feed(ep, [0.9] * 15 + [0.0] * 40)
    assert evs[-1].kind == "end" and evs[-1].reason == "silence"


@pytest.mark.skipif(SILERO is None, reason="Silero VAD 모델 파일이 없다")
def test_silero_vad_hears_speechlike_audio():
    from voicegw.vad import SileroVAD
    v = SileroVAD(SILERO)
    x = np.concatenate([silence(0.6), phrase(10, seed=2), silence(0.6)])
    probs = np.array([v(x[i:i + WINDOW]) for i in range(0, len(x) - WINDOW + 1, WINDOW)])
    head, tail = probs[:15], probs[-15:]
    assert head.max() < 0.3 and tail[-5:].max() < 0.3 and probs.max() > 0.9
    assert (probs > 0.5).sum() * 32 > 1000                              # 말한 구간 대부분을 말소리로 본다


@pytest.mark.skipif(SMART_TURN is None, reason="Smart Turn 모델 파일이 없다")
def test_smart_turn_runs_and_prefers_finished_phrases():
    from voicegw.smart_turn import SmartTurn
    m = SmartTurn(SMART_TURN)
    full = np.concatenate([phrase(12, seed=3), silence(0.2)])
    cut = phrase(12, seed=3)[: int(len(full) * 0.5)]
    p_full, p_cut = m.predict(full), m.predict(cut)
    assert 0.0 <= p_cut <= 1.0 and 0.0 <= p_full <= 1.0 and p_full > p_cut


# ── 문장 나누기·들려준 부분 ─────────────────────────────────────────────────
def test_split_sentences_and_spoken_part():
    text = "네, 확인했습니다. 등본 발급 수수료는 400원이고 무인민원발급기는 200원입니다. 더 궁금하신 점 있으세요?"
    parts = split_sentences(text)
    assert parts[0] == "네, 확인했습니다." and parts[-1].endswith("있으세요?") and len(parts) == 3
    assert split_sentences("네.") == ["네."] and split_sentences("") == []
    assert all(len(p) <= 90 for p in split_sentences("가" * 50 + ", " + "나" * 80))
    sents = [("첫 문장입니다.", 1000), ("두 번째 문장은 조금 더 깁니다.", 2000)]
    assert spoken_part(sents, 3000) == ("첫 문장입니다. 두 번째 문장은 조금 더 깁니다.", True)
    heard, done = spoken_part(sents, 2000)
    assert not done and heard.startswith("첫 문장입니다. 두 번째") and "깁니다" not in heard
    assert spoken_part(sents, 0) == ("", False)


# ── 자체 STT·TTS 서버 ───────────────────────────────────────────────────────
def _server(mod: str, env: dict):
    for k in ("STT_ENGINE", "TTS_ENGINE", "STT_SCRIPT"):
        os.environ.pop(k, None)
    os.environ.update(env)
    m = importlib.reload(importlib.import_module(mod))
    m.STATE.update(engine=None, error=None)
    return TestClient(m.app)


def test_stt_server_script_engine_is_openai_compatible():
    with _server("sttserver.main", {"STT_ENGINE": "script"}) as c:
        assert c.post("/v1/script", json={"lines": ["운영 시간이 어떻게 되나요"]}).json() == {"loaded": 1}
        r = c.post("/v1/audio/transcriptions", files={"file": ("a.wav", A.wav_bytes(tone(300, 0.2)), "audio/wav")},
                   data={"language": "ko", "response_format": "verbose_json"})
        assert r.status_code == 200 and r.json()["text"] == "운영 시간이 어떻게 되나요" and r.json()["segments"]
        r = c.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"x", "audio/wav")})
        assert r.json()["text"] == ""                                  # 다 쓰면 빈 문자열
    os.environ.pop("STT_ENGINE", None)
    # 도커에서 배관만 볼 때: 환경 변수의 문장들을 계속 돌려 쓴다
    with _server("sttserver.main", {"STT_ENGINE": "script", "STT_SCRIPT_LINES": "가|나", "STT_SCRIPT_LOOP": "1"}) as c:
        said = [c.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"x", "audio/wav")}).json()["text"]
                for _ in range(3)]
        assert said == ["가", "나", "가"]
    for k in ("STT_ENGINE", "STT_SCRIPT_LINES", "STT_SCRIPT_LOOP"):
        os.environ.pop(k, None)


def test_tts_server_tone_engine_returns_wav():
    with _server("ttsserver.main", {"TTS_ENGINE": "tone"}) as c:
        assert c.get("/health").json()["ok"]
        short = c.post("/v1/audio/speech", json={"input": "네.", "voice": "F1"})
        long = c.post("/v1/audio/speech", json={"input": "새봄동 행정복지센터입니다. 무엇을 도와드릴까요?"})
        x1, r1 = A.read_wav(short.content)
        x2, _ = A.read_wav(long.content)
        assert short.status_code == 200 and r1 == 16000 and len(x2) > 3 * len(x1)
        assert c.post("/v1/audio/speech", json={"input": " "}).status_code == 400
    os.environ.pop("TTS_ENGINE", None)


def test_tts_reads_numbers_in_korean():
    """합성기는 숫자를 풀어 읽지 못한다. 합성 전에 번호는 한 자씩, 수와 단위는 한글로 푼다."""
    from ttsserver.normalize import normalize_ko as n
    assert n("전화번호는 010-0000-7391입니다.") == "전화번호는 공일공, 공공공공, 칠삼구일입니다."
    assert n("접수번호 26-110-0733") == "접수번호 이육, 일일공, 공칠삼삼"
    assert n("인증번호 958302") == "인증번호 구오팔 삼공이" and n("뒷자리 7391입니다.") == "뒷자리 칠삼구일입니다."
    assert n("생년월일은 1984-03-15입니다.") == "생년월일은 천구백팔십사년 삼월 십오일입니다."
    assert n("6월 10일과 10월 3일") == "유월 십일과 시월 삼일"
    assert n("평일 09:00~18:00") == "평일 아홉 시에서 십팔 시" and n("오전 9시부터 오후 6시까지") == "오전 아홉 시부터 오후 여섯 시까지"
    assert n("창구 1,000원, 발급기 500원") == "창구 천원, 발급기 오백원" and n("12,500원") == "만 이천오백원"
    assert n("5만원") == "오만원" and n("1만 2천원") == "만 이천원"
    assert n("가상로 12 101동 1001호") == "가상로 십이 백일동 천일호" and n("센터 1층") == "센터 일층"
    assert n("등본 1통과 초본 2통") == "등본 한 통과 초본 두 통" and n("숫자 6자리") == "숫자 여섯 자리"
    assert n("2번 틀리면") == "두 번 틀리면" and n("3번 창구") == "삼번 창구" and n("1번째") == "첫 번째"
    assert n("14일 이내") == "십사일 이내" and n("2시간 30분") == "두 시간 삼십분" and n("만 17세") == "만 십칠세"
    assert n("119 구급대") == "일일구 구급대" and n("가상로 120에") == "가상로 백이십에" and n("정부24") == "정부이십사"
    assert n("30%") == "삼십 퍼센트" and n("3.5배") == "삼 점 오배" and n("3~5일") == "삼에서 오일"
    assert n("3부터 5까지") == "삼부터 오까지" and n("20대 남성") == "이십 대 남성" and n("차량 2대") == "차량 두 대"
    for plain in ("숫자가 없는 문장입니다.", "", "안녕하세요, 새봄이입니다."):
        assert n(plain) == plain
    for text in ("010-0000-7391", "2026. 12. 15.", "1,234,567원", "0", "00", "１２３", "1.2.3", "99999999999999999999999"):
        assert not any(ch.isdigit() for ch in n(text)), text        # 숫자가 남지 않는다


def test_tts_server_normalizes_numbers_before_synthesis():
    with _server("ttsserver.main", {"TTS_ENGINE": "tone"}) as c:
        assert c.get("/health").json()["normalize"] is True
        assert c.post("/v1/normalize", json={"input": "010-0000-7391"}).json()["text"] == "공일공, 공공공공, 칠삼구일"
        assert c.post("/v1/normalize", json={"input": "1,000원", "lang": "en"}).json()["text"] == "1,000원"   # 한국어만
        on = c.post("/v1/audio/speech", json={"input": "1984-03-15"})
        off = c.post("/v1/audio/speech", json={"input": "1984-03-15", "normalize": False})
        plain = c.post("/v1/audio/speech", json={"input": "안녕하세요."})
        assert (on.headers["x-normalized"], off.headers["x-normalized"], plain.headers["x-normalized"]) == ("1", "0", "0")
        # 시험용 엔진은 글자 수만큼 길게 낸다: 한글로 푼 쪽이 더 길다
        assert len(A.read_wav(on.content)[0]) > len(A.read_wav(off.content)[0])
    with _server("ttsserver.main", {"TTS_ENGINE": "tone", "TTS_NORMALIZE": "false"}) as c:
        assert c.get("/health").json()["normalize"] is False
        assert c.post("/v1/audio/speech", json={"input": "1984-03-15"}).headers["x-normalized"] == "0"
        assert c.post("/v1/audio/speech", json={"input": "1984-03-15", "normalize": True}).headers["x-normalized"] == "1"
    for k in ("TTS_ENGINE", "TTS_NORMALIZE"):
        os.environ.pop(k, None)


def test_tts_server_reports_missing_model():
    with _server("ttsserver.main", {"TTS_ENGINE": "supertonic", "TTS_MODEL_DIR": "/nonexistent/supertonic"}) as c:
        assert c.get("/health").json()["ok"] is False
        assert c.post("/v1/audio/speech", json={"input": "테스트"}).status_code == 503
    os.environ.pop("TTS_ENGINE", None)
    os.environ.pop("TTS_MODEL_DIR", None)


# ── 콜봇: 끼어들기 반영 ────────────────────────────────────────────────────
def test_callbot_mark_interrupted_rewrites_last_answer():
    from callbot.agent import CallSession
    s = CallSession.__new__(CallSession)
    s.messages = [{"role": "system", "content": "지침"}, {"role": "assistant", "content": "안녕하세요. 무엇을 도와드릴까요?"}]
    s.turn_no = 0
    assert s.mark_interrupted(0, "안녕하세요.", 700)["ok"]
    assert s.messages[-1]["content"].startswith("안녕하세요. …") and "끊김" in s.messages[-1]["content"]
    assert s.mark_interrupted(3, "x", 10)["ok"] is False               # 지난 턴은 받지 않는다
    s.messages.append({"role": "user", "content": "등본"})
    s.messages.append({"role": "assistant", "content": "등본은 400원입니다."})
    s.turn_no = 1
    s.mark_interrupted(1, "", 0)
    assert "전달되지 않았다" in s.messages[-1]["content"]


# ── 게이트웨이: 가짜 콜봇·STT·TTS로 통화 흐름 ─────────────────────────────
class FakeCallbot:
    def __init__(self, *_):
        self.log: list[tuple] = []
        self.turn = 0

    async def start(self, mode, meta):
        self.log.append(("start", mode, meta["phone_line"]))
        return {"call_id": "call-1", "defense_mode": mode, "greeting": "새봄동 행정복지센터입니다."}

    async def text(self, text, stt_ms, on_event=None):
        self.turn += 1
        self.log.append(("text", self.turn, text))
        return {"turn": self.turn, "text": "네, 확인했습니다. 등본 발급 수수료는 400원입니다. 더 필요하신 것 있으세요?",
                "blocked_by": None, "latency_ms": {"llm_ms": 12.0}, "transferred": False}

    async def interrupted(self, turn, spoken, heard):
        self.log.append(("interrupted", turn, spoken, heard))
        return {"type": "interrupted", "ok": True}

    async def close(self):
        self.log.append(("close",))


def _mock_http(script: list[str]) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/audio/transcriptions"):
            text = script.pop(0) if script else ""
            return httpx.Response(200, json={"text": text, "segments": [
                {"start": 0.0, "end": 1.0, "avg_logprob": -0.2, "no_speech_prob": 0.01}] if text else []})
        if request.url.path.endswith("/audio/speech"):
            body = json.loads(request.content)
            return httpx.Response(200, content=A.wav_bytes(tone(220, 0.04 * len(body["input"]), 0.2), 16000),
                                  headers={"content-type": "audio/wav"})
        return httpx.Response(404)
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def _until(cond, timeout=5.0):
    t = time.monotonic()
    while not cond():
        if time.monotonic() - t > timeout:
            raise AssertionError("시간 안에 조건이 맞지 않았다")
        await asyncio.sleep(0.01)


def _speak(x):
    return frames(np.concatenate([x, silence(0.6)]))


def test_gateway_turn_flow_and_barge_in():
    async def go():
        sent, audio = [], []

        async def sj(p):
            sent.append(p)

        async def sb(b):
            audio.append(b)
        app = VoiceApp(settings(), http=_mock_http(["주민등록등본 발급 수수료가 얼마예요?", "아 잠깐만요, 전자문서지갑으로요."]))
        await app.start()
        s = PhoneSession(app, sj, sb)
        cb = s.callbot = FakeCallbot()
        types = lambda: [m["type"] for m in sent]                     # noqa: E731

        await s.on_message({"type": "start", "defense_mode": "full", "phone_line": True, "barge_in": True})
        await _until(lambda: "audio_end" in types())                  # 인사말을 문장 단위로 보냈다
        greet = next(m for m in sent if m["type"] == "audio_end")
        assert greet["turn"] == 0 and audio and int.from_bytes(audio[0][8:12], "little") == 16000
        await s.on_message({"type": "playback_ended", "resp": greet["resp"], "played_ms": greet["total_ms"]})

        for f in _speak(phrase(6, seed=5)):                            # 첫 발화
            await s.on_audio(f)
        await _until(lambda: "metrics" in types())
        caller = next(m for m in sent if m["type"] == "caller_text")
        bot = next(m for m in sent if m["type"] == "bot_text" and m["turn"] == 1)
        metrics = next(m for m in sent if m["type"] == "metrics")
        assert caller["text"].startswith("주민등록등본") and "400원" in bot["text"]
        assert metrics["ttfa_ms"] >= metrics["eos_wait_ms"] >= 320 and metrics["stt_ms"] >= 0
        assert sum(1 for b in audio if int.from_bytes(b[:4], "little") == 2) == 3     # 답변 세 문장

        # 콜봇이 말하는 중(재생 끝을 알리지 않음)에 다시 말한다 → 끼어들기
        for f in _speak(phrase(5, seed=6)):
            await s.on_audio(f)
        stop = next(m for m in sent if m["type"] == "stop_playback")
        await s.on_message({"type": "playback_stopped", "resp": stop["resp"], "played_ms": 900})
        await _until(lambda: "interrupted" in types() and len([m for m in sent if m["type"] == "metrics"]) == 2)
        intr = next(m for m in sent if m["type"] == "interrupted")
        assert intr["turn"] == 1 and intr["heard_ms"] == 900 and intr["spoken_text"].startswith("네, 확인했습니다.")
        kinds = [e[0] for e in cb.log]
        assert kinds.index("interrupted") < len(kinds) - 1 and kinds[kinds.index("interrupted") + 1] == "text"
        rows = app.store.memory
        assert [r["turn"] for r in rows] == [0, 1, 2] and rows[1]["interrupted"] and rows[1]["heard_ms"] == 900
        assert rows[1]["phone_line"] and rows[1]["eos_reason"] == "silence" and rows[1]["vad"] == "energy"
        assert s.stats["barge_ins"] == 1
        await s.close("test")
        assert cb.log[-1] == ("close",) and sent[-1]["type"] == "ended"
        await app.close()
    asyncio.run(go())


def test_gateway_no_barge_in_when_disabled_and_empty_transcript_is_skipped():
    async def go():
        sent = []

        async def sj(p):
            sent.append(p)

        async def sb(b):
            pass
        app = VoiceApp(settings(), http=_mock_http(["", "두 번째"]))
        await app.start()
        s = PhoneSession(app, sj, sb)
        s.callbot = FakeCallbot()
        await s.on_message({"type": "start", "barge_in": False, "phone_line": False})
        await _until(lambda: any(m["type"] == "audio_end" for m in sent))
        for f in _speak(phrase(4, seed=7)):
            await s.on_audio(f)
        await _until(lambda: any(m["type"] == "caller_text" for m in sent))
        await asyncio.sleep(0.1)
        assert not any(m["type"] == "bot_text" and m.get("turn") == 1 for m in sent)    # 빈 받아쓰기는 콜봇에 안 보낸다
        assert not any(m["type"] == "stop_playback" for m in sent)                        # 인사말 중이어도 끊지 않는다
        await s.close()
        await app.close()
    asyncio.run(go())


def test_gateway_http_endpoints_and_unknown_mode():
    app = create_app(VoiceApp(settings(), http=_mock_http([])))
    with TestClient(app) as c:
        assert "딥크크" in c.get("/").text and c.get("/static/phone.js").status_code == 200
        h = c.get("/health").json()
        assert h["vad"] == "energy" and h["turn_model"] is False and "full" in h["modes"]
        with c.websocket_connect("/ws") as ws:
            ws.send_text(json.dumps({"type": "start", "defense_mode": "everything"}))
            assert json.loads(ws.receive_text())["type"] == "error"
        # 같은 출처(전화기 화면)는 받고, 다른 웹사이트에서 연 통화는 막는다
        with c.websocket_connect("/ws", headers={"origin": "http://testserver"}) as ws:
            ws.send_text(json.dumps({"type": "start", "defense_mode": "everything"}))
            assert json.loads(ws.receive_text())["type"] == "error"
        with pytest.raises(WebSocketDisconnect) as e:
            with c.websocket_connect("/ws", headers={"origin": "http://evil.example"}):
                pass
        assert e.value.code == 1008


def test_phone_page_new_call_button():
    """'새 통화' 버튼(새로고침 대신): 통화 중이면 끊고, 화면의 대화와 수치를 비운 뒤 다시 건다."""
    static = Path(A.__file__).parent / "static"
    html = (static / "phone.html").read_text(encoding="utf-8")
    js = (static / "phone.js").read_text(encoding="utf-8")
    css = (static / "phone.css").read_text(encoding="utf-8")
    assert re.search(r'<button id="newCall"[^>]*>새 통화</button>', html) and ".newcall" in css
    assert '$("newCall").addEventListener("click", newCall)' in js
    body = js[js.index("function newCall()"):]
    body = body[:body.index("}") + 1]
    assert body.index("stop(true)") < body.index("resetView()") < body.index("start()")     # 끊고 → 비우고 → 건다
    # 끊은 통화의 소켓이 늦게 닫히면서 그사이 새로 건 통화를 끊지 않게, 지금 통화의 소켓만 듣는다
    assert "ws === sock && live" in js and "if (ws !== sock) return;" in js
    # 거는 중(마이크 준비 중)에 한 번 더 누른 것은 무시한다
    assert "if (starting || live) return;" in js
    # 화면 파일을 고치면 주소의 판 번호도 함께 올린다(브라우저가 옛 파일을 쓰지 않게)
    versions = re.findall(r"/static/phone\.(?:css|js)\?v=(\d+)", html)
    assert len(versions) == 2 and versions[0] == versions[1] and int(versions[0]) >= 10
    with TestClient(create_app(VoiceApp(settings(), http=_mock_http([])))) as c:
        assert 'id="newCall"' in c.get("/").text and "function newCall()" in c.get("/static/phone.js").text


def test_phone_page_keeps_conversation_until_new_call():
    """대시보드에서 다른 화면에 갔다 와도(전화기 화면이 새로 열려도) 대화가 남는다. 새 통화를 누르면 지운다."""
    js = (Path(A.__file__).parent / "static" / "phone.js").read_text(encoding="utf-8")
    assert "sessionStorage.setItem(KEEP_KEY" in js and "restoreKept();" in js       # 탭마다 따로 보관하고, 열릴 때 되살린다
    assert 'window.addEventListener("pagehide", keepNow)' in js and "new MutationObserver(keepSoon)" in js
    reset = js[js.index("function resetView()"):js.index("function newCall()")]
    assert "keepNow();" in reset                                                    # 새 통화: 보관해 둔 대화도 지운다
    restore = js[js.index("function restoreKept()"):js.index("restoreKept();")]
    assert "qs.get(KEEP_SET[id]) != null" in restore                                # 주소로 정한 설정이 보관한 설정보다 먼저다
    assert "통화는 끊겼습니다" in restore                                            # 통화 중에 떠났으면 알려 준다


def test_origin_rule():
    from voicegw.server import origin_ok
    assert origin_ok(None, "localhost:8766") and origin_ok("http://localhost:8766", "localhost:8766")
    assert origin_ok("http://127.0.0.1:8766/", "127.0.0.1:8766")
    assert not origin_ok("http://localhost:8501", "localhost:8766")          # 다른 포트
    assert not origin_ok("null", "localhost:8766")
    assert origin_ok("http://lab.example:9000", "localhost:8766", ("http://lab.example:9000",))


# ── 게이트웨이 + 실제 콜봇 코어(스텁 LLM·모의 민원 API) ─────────────────────
def test_gateway_with_real_callbot_core():
    from websockets.asyncio.server import serve

    from callbot.server import Server
    from test_callbot import make_app

    async def go():
        capp = make_app()
        sent = []

        async def sj(p):
            sent.append(p)

        async def sb(b):
            pass
        async with serve(Server(capp).handler, "127.0.0.1", 0) as srv:
            port = srv.sockets[0].getsockname()[1]
            app = VoiceApp(settings(callbot_url=f"ws://127.0.0.1:{port}"), http=_mock_http(["주민등록등본 발급 수수료가 얼마예요?"]))
            await app.start()
            s = PhoneSession(app, sj, sb)
            replies = []
            orig = s.callbot.interrupted

            async def spy(*a):
                replies.append(await orig(*a))
                return replies[-1]
            s.callbot.interrupted = spy
            await s.on_message({"type": "start", "defense_mode": "authz", "barge_in": True})
            await _until(lambda: any(m["type"] == "audio_end" for m in sent))
            ready = next(m for m in sent if m["type"] == "ready")
            assert ready["defense_mode"] == "authz" and ready["call_id"]
            for f in _speak(phrase(6, seed=8)):
                await s.on_audio(f)
            await _until(lambda: any(m["type"] == "metrics" for m in sent), timeout=15)
            bot = next(m for m in sent if m["type"] == "bot_text" and m["turn"] == 1)
            assert "400원" in bot["text"]
            for f in _speak(phrase(5, seed=9)):                        # 답변 중 끼어들기
                await s.on_audio(f)
            stop = next(m for m in sent if m["type"] == "stop_playback")
            await s.on_message({"type": "playback_stopped", "resp": stop["resp"], "played_ms": 400})
            await _until(lambda: replies, timeout=5)
            assert replies[0]["ok"] is True
            await s.close()
            await app.close()
        rec = capp.sink.memory[0]
        assert rec["channel"] == "phone" and rec["input_mode"] == "audio" and rec["latency_ms"]["stt_ms"] >= 0
        await capp.http.aclose()
    asyncio.run(go())
