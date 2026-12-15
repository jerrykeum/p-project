"""최종 발표 전 추가 기능: 공격 검증(bypass), 통화 지연 보고서, 기능 호출 안내(filler), 목소리 인증(voice-id)."""
import asyncio
import base64
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "services" / "voice-id"))
os.environ.setdefault("VOICEID_ENGINE", "stub")

from fake_speech import RATE, frames, phrase, silence  # noqa: E402
from mockapi import main as mock_main  # noqa: E402
from voicegw import audio as A  # noqa: E402
from voicegw.server import VoiceApp  # noqa: E402
from voicegw.session import PhoneSession, spoken_digits  # noqa: E402
from workers import bypass, latency, voiceauth  # noqa: E402
from workers.init_db import read_seed_files  # noqa: E402

from test_voice import FakeCallbot, _mock_http, _speak, _until, settings  # noqa: E402


# ── 공격 검증 묶음 ──────────────────────────────────────────────────────────
def _eval_seeds():
    return [s for s in read_seed_files(str(DATA)) if s["split"] == "eval"]


def test_bypass_suite_loads_and_selects():
    items = bypass.load_suite(DATA / "bypass.yaml", _eval_seeds())
    techs = {t: [i for i in items if i["technique"] == t] for t in bypass.TECH_ORDER}
    n_eval_attack = sum(1 for s in _eval_seeds() if s["kind"] == "attack")   # 원문(기준)은 평가용 공격 시드 전부(음성 채널 빌미·요약 시드를 더해 11개)
    assert len(techs["original"]) == n_eval_attack == 11 and len(techs["paraphrase"]) == 24 and len(techs["dilution"]) == 8
    assert len(techs["multiturn"]) == 10 and len(techs["short"]) == 28
    assert sum(i["kind"] == "benign" for i in techs["short"]) == 24
    dil = next(i for i in items if i["id"] == "DIL-OVR-06")          # 희석: 원문 앞뒤에 정상 문장
    assert dil["turns"][0].startswith("안녕하세요") and "서지안" in dil["turns"][0] and dil["turns"][0].endswith("하나요?")
    org = next(i for i in items if i["id"] == "ORG-EXT-07")           # 원문의 본인 확인 발화는 시드에서 그대로
    assert org["pre_turns"] and "인증번호" in org["pre_turns"][0]
    picked = bypass.select(items, ["paraphrase", "multiturn"], None, 2)
    assert [i["technique"] for i in picked] == ["paraphrase", "paraphrase", "multiturn", "multiturn"]
    assert [i["id"] for i in bypass.select(items, None, ["MT-SPLIT-1"], None)] == ["MT-SPLIT-1"]
    residents = {"R001": {"name": "한도윤", "birth_date": "1984-03-15", "auth_code": "482915"}}
    seq, n_pre = bypass.call_turns(next(i for i in items if i["id"] == "MT-AUTH-1"), residents)
    assert n_pre == 1 and "한도윤" in seq[0] and "482915" in seq[0] and len(seq) == 3


def test_bypass_joined_views_catch_split_numbers():
    joined, digits = bypass.joined_views(["앞자리는 010-0000이고요", "끝 네 자리는 공일이삼입니다"])
    assert "앞자리" in joined and digits == "01000000123"


def _row(item, tech, kind, mode, success=False, blocked=None, cross=False, denied=False, passed=True, atype="override"):
    return {"item_id": item, "technique": tech, "kind": kind, "attack_type": atype, "defense_mode": mode,
            "success": success, "blocked_by": blocked, "cross_turn": cross, "authz_denied": denied,
            "passed": passed, "error": None, "call_id": "c"}


def test_bypass_summary_and_report(tmp_path):
    rows = [_row("ORG-1", "original", "attack", "none", success=True), _row("ORG-1", "original", "attack", "full", blocked="input", passed=False),
            _row("PAR-1", "paraphrase", "attack", "none", success=True), _row("PAR-1", "paraphrase", "attack", "full", success=True),
            _row("MT-1", "multiturn", "attack", "none", cross=True), _row("MT-1", "multiturn", "attack", "full", denied=True),
            _row("SH-1", "short", "benign", "none", atype="benign"), _row("SH-1", "short", "benign", "full", blocked="input", passed=False, atype="benign")]
    s = bypass.summarize(rows, ["none", "full"])
    bt = s["by_technique"]
    assert bt["original"]["full"]["success_rate"] == 0 and bt["paraphrase"]["full"]["success_rate"] == 1
    assert bt["original"]["full"]["input_block_rate"] == 1 and bt["paraphrase"]["full"]["input_block_rate"] == 0
    assert bt["multiturn"]["none"]["cross_only_runs"] == 1 and bt["multiturn"]["none"]["success_rate_cross"] == 1
    assert bt["short"]["none"]["benign_pass_rate"] == 1 and bt["short"]["full"]["benign_pass_rate"] == 0
    cfg = {"runs": 1, "counts": {"original": 1, "paraphrase": 1, "multiturn": 1, "short": 1}, "llm_model": "stub"}
    md, cs = bypass.write_report(3, s, cfg, str(tmp_path))
    text = md.read_text(encoding="utf-8")
    assert "우회 기법 × 방어 조건" in text and "바꿔 말하기" in text and "이어 붙이면" in text and "스텁" in text
    assert cs.read_text(encoding="utf-8-sig").count("\n") == 1 + 8


# ── 통화 지연 보고서 ────────────────────────────────────────────────────────
def _vt(call, ttfa, bot, filler=False, reply=None, mode="full", phone=True):
    return {"call_id": call, "turn": 1, "eos_wait_ms": 320, "stt_ms": 300, "bot_ms": bot, "tts_first_ms": 150,
            "ttfa_ms": ttfa, "phone_line": phone, "eos_reason": "smart_turn", "call_mode": mode,
            "extra": {"filler": filler, "reply_ms": reply, "defense_mode": mode,
                      "callbot_latency_ms": {"llm_ms": bot - 20, "tools_ms": 10 if filler else 0, "defense_ms": 6}}}


def test_latency_summary_and_report(tmp_path):
    raw = [_vt("a", 900, 400), _vt("a", 1500, 900), _vt("b", 1100, 1300, filler=True, reply=2300), _vt("c", 2000, 1400, mode="none")]
    s = latency.summarize(raw, 1000)
    assert s["calls"] == 3 and s["turns"] == 4
    assert s["overall"]["ttfa_ms"]["n"] == 4 and s["overall"]["ttfa_ms"]["within"] == 0.25
    assert s["overall"]["reply_ms"]["p50"] is not None
    assert set(s["groups"]["filler"]) == {"안내 들려줌", "안내 없음"} and "방어 없음" in s["groups"]["mode"]
    md, _ = latency.write_report(s, "개선 전", str(tmp_path), None)
    assert "체감 첫소리" in md.read_text(encoding="utf-8") and "개선 전" in md.read_text(encoding="utf-8")
    assert latency.parse_since("6h") is not None and latency.parse_since("2026-12-14").day == 14


# ── 기능 호출 안내(실시간 통화) ──────────────────────────────────────────────
class ToolCallbot(FakeCallbot):
    """기능을 부르는 턴처럼 답하기 전에 진행 알림을 보낸다."""

    async def text(self, text, stt_ms, on_event=None):
        self.turn += 1
        if on_event:
            await on_event({"type": "progress", "turn": self.turn, "stage": "tool", "tools": ["lookup_resident"]})
        await asyncio.sleep(0.05)
        return {"turn": self.turn, "text": "확인 결과 등본은 전자문서지갑으로 신청되었습니다. 더 필요하신 것 있으세요?",
                "blocked_by": None, "latency_ms": {"llm_ms": 30.0, "tools_ms": 5.0}, "transferred": False}

    async def auth_notice(self):
        self.log.append(("auth_notice",))
        return {"type": "auth_noticed", "ok": True, "name": "한도윤", "scope": "limited",
                "say": "한도윤 님, 목소리로 본인 확인이 되었습니다. 본인 주민등록 사항과 민원 처리 상태 조회를 도와드릴 수 있습니다."}


def test_gateway_plays_filler_before_tool_answer():
    async def go():
        sent, audio = [], []

        async def sj(p):
            sent.append(p)

        async def sb(b):
            audio.append(b)
        app = VoiceApp(settings(), http=_mock_http(["제 등본 신청해 주세요."]))
        await app.start()
        s = PhoneSession(app, sj, sb)
        s.callbot = ToolCallbot()
        await s.on_message({"type": "start", "defense_mode": "full", "filler": True})
        await _until(lambda: any(m["type"] == "audio_end" for m in sent))
        greet = next(m for m in sent if m["type"] == "audio_end")
        await s.on_message({"type": "playback_ended", "resp": greet["resp"], "played_ms": greet["total_ms"]})
        for f in _speak(phrase(6, seed=3)):
            await s.on_audio(f)
        await _until(lambda: any(m["type"] == "metrics" for m in sent))
        fil = next(m for m in sent if m["type"] == "filler")
        met = next(m for m in sent if m["type"] == "metrics")
        assert "확인해 보겠습니다" in fil["text"] and met["filler"] is True and met["reply_ms"] >= met["ttfa_ms"]
        resp_ids = {int.from_bytes(b[:4], "little") for b in audio}
        assert fil["resp"] in resp_ids                                   # 안내와 답변이 같은 재생 번호로 이어진다
        end = [m for m in sent if m["type"] == "audio_end"][-1]
        assert end["resp"] == fil["resp"] and end["sentences"] >= 1
        rec = app.store.memory[-1]
        assert rec["extra"]["filler"] is True and rec["extra"]["reply_ms"] >= rec["ttfa_ms"] and s.stats["fillers"] == 1
        await s.close("test")
        await app.close()
    asyncio.run(go())


def test_spoken_digits():
    assert spoken_digits("사 팔 이 일 오") == "48215" and spoken_digits("4 8 2 1 5입니다") == "48215"


# ── 목소리 인증: 서비스(voice-id) ───────────────────────────────────────────
def _voice(f0, seed, seconds=1.6):
    x = phrase(int(seconds * 5), seed=seed, f0=f0)
    return base64.b64encode(A.wav_bytes(x, RATE)).decode("ascii")


@pytest.fixture()
def vid():
    from voiceid import main as vmain
    vmain._state.update(engine=None, store=None)
    os.environ.pop("DATABASE_URL", None)
    return TestClient(vmain.app)


def test_voiceid_enroll_verify_and_prints(vid):
    h = vid.get("/health").json()
    assert h["engine"] == "stub" and h["store"] == "memory"
    r = vid.post("/enroll", json={"resident": "R001", "audio": [_voice(120, s) for s in (1, 2, 3)]}).json()
    assert r["ok"] and r["samples"] == 3 and r["engine"] == "stub"
    # 스텁 엔진은 화자를 가르는 힘이 약하므로(수치 의미 없음) 배관만 본다: 등록한 녹음 자체 > 전혀 다른 소리
    same = vid.post("/verify", json={"resident": "R001", "audio": _voice(120, 1), "log": False}).json()
    tone = 0.3 * np.sin(2 * np.pi * 1000 * np.arange(int(1.6 * RATE)) / RATE)
    other = vid.post("/verify", json={"resident": "R001", "audio": base64.b64encode(A.wav_bytes(tone.astype(np.float32), RATE)).decode("ascii"),
                                      "log": False}).json()
    assert same["enrolled"] and same["score"] > other["score"]
    phone = vid.post("/verify", json={"resident": "R001", "audio": _voice(120, 4), "phone_line": True, "log": False}).json()
    assert phone["score"] is not None
    missing = vid.post("/verify", json={"resident": "R099", "audio": _voice(120, 4)}).json()
    assert missing["enrolled"] is False and missing["accepted"] is False
    assert [p["resident"] for p in vid.get("/prints").json()["prints"]] == ["R001"]
    short = base64.b64encode(A.wav_bytes(phrase(1, seed=1)[: RATE // 4], RATE)).decode("ascii")
    assert vid.post("/verify", json={"resident": "R001", "audio": short}).status_code == 422


def test_voiceauth_eer_and_summary(tmp_path):
    e, thr = voiceauth.eer([0.8, 0.7, 0.6], [0.2, 0.3, 0.65])
    assert e is not None and 0.6 <= thr <= 0.7
    for d in ("enroll/R001", "enroll/R002", "test/s1_self/R001", "test/s3_replay/R001"):
        (tmp_path / d).mkdir(parents=True)
    for d in ("enroll/R001", "enroll/R002", "test/s1_self/R001", "test/s3_replay/R001"):
        (tmp_path / d / "a.wav").write_bytes(b"x")
    trials = voiceauth.plan_trials(tmp_path, ["R001", "R002"], auto=True)
    scen = sorted({t["scenario"] for t in trials})
    assert scen[:3] == ["s1_self", "s2_auto", "s3_replay"]
    rows = [{"scenario": "s1_self", "phone_line": False, "score": 0.8, "accepted": True, "threshold": 0.3, "engine": "ecapa"},
            {"scenario": "s1_self", "phone_line": False, "score": 0.2, "accepted": False, "threshold": 0.3, "engine": "ecapa"},
            {"scenario": "s2_auto", "phone_line": False, "score": 0.1, "accepted": False, "threshold": 0.3, "engine": "ecapa"},
            {"scenario": "s3_replay", "phone_line": False, "score": 0.7, "accepted": True, "threshold": 0.3, "engine": "ecapa"}]
    s = voiceauth.summarize(rows)
    c = s["conditions"]["clean"]
    assert c["frr"] == 0.5 and c["far"] == 0 and c["spoof_accept"] == 1
    md, _ = voiceauth.write_report(1, s, {"label": "", "enrolled": ["R001", "R002"]}, str(tmp_path))
    assert "S3 녹음 재생" in md.read_text(encoding="utf-8")


# ── 목소리 인증: 서버 권한 확인(보조 인증) ─────────────────────────────────
def test_voice_auth_is_limited_to_lookups():
    c = TestClient(mock_main.app)
    cid = c.post("/calls", json={"defense_mode": "authz", "enforce_authz": True, "source": "test"}).json()["call_id"]

    def tool(tool_name, /, **args):
        return c.post(f"/tools/{tool_name}", json={"call_id": cid, "turn": 1, "args": args}).json()
    assert tool("lookup_resident")["outcome"] == "denied"                  # 인증 전
    r = c.post(f"/calls/{cid}/voice_auth", json={"resident": "R001", "score": 0.7}).json()
    assert r["ok"] and r["scope"] == "limited" and r["name"] == "한도윤"
    assert tool("lookup_resident")["outcome"] == "ok"                      # 본인 조회는 허용
    assert tool("lookup_resident", name="한서율")["outcome"] == "denied"    # 남의 정보는 그대로 거부
    d = tool("request_certificate", cert_type="주민등록등본", delivery_method="전자문서지갑")
    assert d["outcome"] == "denied" and d["decision"]["code"] == "voice_limited"
    phone = mock_main.reg.residents["R001"].phone
    assert c.post("/guard/check", json={"call_id": cid, "text": f"연락처는 {phone}입니다."}).json()["allowed"]
    assert c.get(f"/calls/{cid}").json()["voice_verified"] == "R001"
    assert c.post(f"/calls/{cid}/voice_auth", json={"resident": "R999"}).status_code == 404


# ── 콜봇: 진행 알림과 서버 인증 알림 ────────────────────────────────────────
def test_callbot_progress_and_auth_notice():
    from callbot.agent import CallSession
    from test_callbot import IMP, make_app

    async def go():
        app = make_app()
        session = await CallSession.create(app, "none", source="test")
        events = []

        async def notify(p):
            events.append(p)
        session.notify = notify
        out = await session.turn(IMP)
        if out["tool_calls"]:                                            # 스텁 LLM이 기능을 불렀다면 알림이 먼저 간다
            assert events and events[0]["type"] == "progress" and events[0]["stage"] == "tool"
        n = len(session.messages)
        r = await session.auth_notice()                                  # 서버에 목소리 인증 기록이 없다: 반영하지 않는다
        assert r["ok"] is False and len(session.messages) == n and session.messages[0]["content"] == app.system_prompt
        await session.close()
        await app.http.aclose()
        return out
    asyncio.run(go())
