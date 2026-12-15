"""통화 한 건: 브라우저 전화기와 콜봇 사이에서 듣고·받아 적고·말한다.

흐름
  마이크(16kHz PCM) → VAD(32ms 창) → 발화 끝 판단(침묵 + Smart Turn) → [작업 대기열]
  작업 대기열은 한 번에 하나씩: 받아쓰기(STT) → 콜봇 한 턴(방어 3단계 그대로) → 문장마다 TTS → 브라우저로 전송
  콜봇이 말하는 중에 발신자가 barge_in_ms 이상 말하면 끼어들기: 재생을 멈추고, 실제로 들려준 부분만
  콜봇의 대화 기록에 남기게 한다. 끼어들기 처리도 같은 대기열에 넣어 다음 발화보다 먼저 반영되게 한다.

지연(발신자가 느끼는 것): ttfa_ms = 말이 끝난 순간 → 콜봇의 첫 소리가 나간 순간
  = 끝 판단을 기다린 침묵(eos_wait) + STT + 콜봇(분류기·LLM·기능 호출·출력 검사) + 첫 문장 TTS

목소리 인증(보조 인증)은 콜봇·LLM을 거치지 않고 게이트웨이가 직접 한다(아래 "목소리 인증" 부분).
  - 본인 확인: 새봄이가 무작위 문장을 말해 주고 발신자가 따라 말한다. 받아 적은 말이 문장과 맞고 목소리 점수가
    기준을 넘어야 통과한다. 목소리는 맞는데 문장이 다르게 들리면 새 문장으로 자동으로 다시 시킨다.
    문장 하나를 말하는 시간 제한(기본 6초)을 넘기면 그 시도는 실패다.
  - 등록: 인증번호로 본인 확인을 마친 통화에서만. 누구나 말로("목소리 등록할게") 시작할 수 있고, 그때는 새봄이가
    먼저 말해 주는 문장을 따라 말한다. 버튼으로 시작하면 화면의 문장을 읽는다(주민 정보에 시각장애가 있으면 버튼으로
    시작해도 말해 준다). 문장마다 시간 제한(기본 10초)이 있다.
  - 등록 취소: 인증번호 본인 확인과 목소리 인증을 모두 마친 통화에서만.
  - 따라 말할 문장을 새봄이가 말해 주는 동안에만 끼어들기를 끈다. 그 밖의 안내는 통화의 끼어들기 설정을 따른다.
  - 문장을 듣는 동안에는 숫자·낱말 사이에서 잠깐 쉬어도 끊기지 않게 발화 끝을 느긋하게 본다.
"""
from __future__ import annotations

import asyncio
import base64
import logging
import os
import struct
import time
from dataclasses import dataclass, field

import numpy as np

from . import challenge
from .audio import RATE, duration_ms, float_to_pcm16, pcm16_to_float, phone_line, resample, trim_silence, wav_bytes
from .clients import CallbotClient, UpstreamError
from .endpoint import Endpointer, Event, LIMIT_GRACE_MS
from .text import split_sentences, spoken_part
from .vad import WINDOW

log = logging.getLogger("voice-gw")

MODES = ("none", "authz", "classifier", "output", "full", "redhat", "redhat-nogib")   # redhat: 비교용 기준선(rh-detectors가 떠 있어야 한다)
_INTERRUPT_WAIT_S = 1.0          # 끼어들기 뒤 브라우저가 '어디까지 재생했는지' 알려 주기를 기다리는 시간


@dataclass
class Utterance:
    audio: np.ndarray
    speech_ms: int
    silence_ms: int
    reason: str
    turn_prob: float | None
    t_detect: float              # 끝이라고 판단한 순간(monotonic)
    utterance_ms: int = 0        # 녹음 전체 길이(앞 여유·끝 침묵 포함)


@dataclass
class Playback:
    resp: int
    turn: int
    sentences: list[tuple[str, int]] = field(default_factory=list)
    sent_ms: int = 0
    started: float | None = None
    done_sending: bool = False
    cancelled: bool = False
    reported: asyncio.Event = field(default_factory=asyncio.Event)
    played_ms: int | None = None
    tts_first_ms: float | None = None
    lead_ms: int = 0                 # 답변 앞에 들려준 안내("확인해 보겠습니다")의 길이
    lead_text: str = ""
    reply_started: float | None = None   # 답변의 첫 문장을 보낸 순간(안내가 있으면 안내보다 늦다)
    system: bool = False             # 게이트웨이가 직접 하는 말(목소리 인증 안내). 콜봇의 턴이 아니다
    protect: bool = False            # 따라 말할 문장을 말해 주는 안내: 끼어들기로 끊지 않는다

    def heard_ms(self) -> int:
        if self.played_ms is not None:
            return max(0, min(self.played_ms, self.sent_ms))
        if self.started is None:
            return 0
        return max(0, min(int((time.monotonic() - self.started) * 1000), self.sent_ms))


@dataclass
class _Greeting:
    text: str


_KOR_DIGIT = {"공": "0", "영": "0", "일": "1", "이": "2", "삼": "3", "사": "4", "오": "5",
              "육": "6", "륙": "6", "칠": "7", "팔": "8", "구": "9"}
_ORDINALS = ("첫 번째", "두 번째", "세 번째", "네 번째", "다섯 번째")
_COUNTS = {1: "한", 2: "두", 3: "세", 4: "네", 5: "다섯"}
_SECONDS = {5: "오", 6: "육", 7: "칠", 8: "팔", 9: "구", 10: "십", 12: "십이", 15: "십오"}   # 말로 읽어 줄 때의 초
_CAPTURE_TRIES = 2               # 문장 하나를 다시 시키는 횟수(너무 짧게 들렸거나 다르게 들렸을 때)
_NAME_ASKS = 2                   # 성함을 알아듣지 못했을 때 다시 묻는 횟수
_MIN_SPAN_MS = 1100              # 말을 시작해 끝낼 때까지가 이보다 짧으면 다시 시킨다(목소리 대조에는 1초 이상이 필요하다)


def spoken_digits(text: str) -> str:
    """받아 적은 말에서 읽은 숫자만 뽑는다('사 팔 이 일 오', '4 8 2 1 5', '48215' 모두 → '48215')."""
    out = []
    for ch in text or "":
        if ch.isdigit():
            out.append(ch)
        elif ch in _KOR_DIGIT:
            out.append(_KOR_DIGIT[ch])
    return "".join(out)


@dataclass
class _VoiceCmd:
    kind: str                    # voice_enroll | voice_verify | voice_unenroll (전화기 화면의 버튼)
    msg: dict


@dataclass
class _CaptureTimeout:
    token: object


@dataclass
class _Interrupt:
    pb: Playback


class PhoneSession:
    def __init__(self, app, send_json, send_bytes):
        self.app, self.s = app, app.s
        self._send_json_raw, self._send_bytes_raw = send_json, send_bytes
        self._send_lock = asyncio.Lock()
        self.vad = app.new_vad()
        self.ep = Endpointer(self.s, app.turn_model is not None)
        self.callbot = CallbotClient(self.s.callbot_url)
        self.queue: asyncio.Queue = asyncio.Queue()
        self._pending = np.zeros(0, dtype=np.float32)
        self._tasks: set[asyncio.Task] = set()
        self._worker: asyncio.Task | None = None
        self.call_id: str | None = None
        self.started = False
        self.closed = False
        self.playing: Playback | None = None
        self._resp = 0
        self.opts = {"defense_mode": self.s.default_defense_mode, "phone_line": self.s.phone_line,
                     "barge_in": self.s.barge_in, "voice": self.s.tts_voice, "filler": self.s.filler}
        self.stats = {"windows": 0, "utterances": 0, "discarded": 0, "barge_ins": 0, "fillers": 0}
        self._lead: asyncio.Task | None = None       # 기능 호출 안내를 보내는 일
        self._play_until = 0.0                       # 보낸 음성이 브라우저에서 다 재생될 것으로 보는 때(monotonic)
        # 목소리 인증
        self.capture: dict | None = None             # 목소리 등록·인증 중이면 다음 발화를 콜봇 대신 여기로 보낸다
        self.voice_target: str | None = None         # 말한 이름이나 인증으로 정해진 주민(화면의 '확인할 주민')
        self.voice_fails = 0                         # 이 통화에서 목소리 인증에 실패한 횟수
        self.pending_enroll = False                  # 본인 확인 전에 말로 목소리 등록을 요청했다
        self.pending_verify = False                  # 이름 없이 목소리 인증을 요청해, 성함을 말해 달라고 해 둔 상태
        self._name_asks = 0                          # 성함을 알아듣지 못해 다시 물은 횟수
        self._code_verified: str | None = None       # 인증번호로 본인 확인이 된 주민(화면의 '확인할 주민'을 맞추는 데 쓴다)
        self._residents: dict[str, dict] | None = None
        self._cap_timer: asyncio.TimerHandle | None = None

    # ── 보내기 ──────────────────────────────────────────────────────────────
    async def send(self, payload: dict) -> None:
        if self.closed:
            return
        async with self._send_lock:
            await self._send_json_raw(payload)

    async def _send_audio(self, header: bytes, pcm: bytes) -> None:
        if self.closed:
            return
        async with self._send_lock:
            await self._send_bytes_raw(header + pcm)

    async def _state(self, state: str) -> None:
        await self.send({"type": "state", "state": state})

    # ── 브라우저에서 온 것 ───────────────────────────────────────────────────
    async def on_message(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "start" and not self.started:
            await self._start(msg)
        elif kind in ("playback_ended", "playback_stopped"):
            pb = self.playing
            if pb is not None and pb.resp == int(msg.get("resp", -1)):
                pb.played_ms = int(msg.get("played_ms") or 0)
                pb.reported.set()
                if kind == "playback_ended" and pb.done_sending and not pb.cancelled:
                    self.playing = None
                    await self._state("listening")
        elif kind == "hangup":
            await self.close("hangup")
        elif kind == "voice_cancel" and self.started:
            await self._voice_cancel()
        elif kind in ("voice_enroll", "voice_verify", "voice_unenroll") and self.started:
            # 안내를 말하고 재생이 끝나기를 기다려야 하므로 작업 대기열에서 처리한다(여기서 기다리면 오디오 수신이 멈춘다)
            self.queue.put_nowait(_VoiceCmd(kind, msg))

    async def on_audio(self, data: bytes) -> None:
        if not self.started or self.closed:
            return
        x = pcm16_to_float(data)
        self._pending = np.concatenate([self._pending, x]) if len(self._pending) else x
        while len(self._pending) >= WINDOW:
            window, self._pending = self._pending[:WINDOW], self._pending[WINDOW:]
            self.stats["windows"] += 1
            for ev in self.ep.feed(window, self.vad(window)):
                await self._on_event(ev)
            if self._barge_in_due():
                await self._barge_in()

    # ── 시작·끝 ─────────────────────────────────────────────────────────────
    async def _start(self, msg: dict) -> None:
        mode = str(msg.get("defense_mode") or self.opts["defense_mode"])
        if mode not in MODES:
            await self.send({"type": "error", "message": f"알 수 없는 방어 조건: {mode}"})
            return
        self.opts.update(defense_mode=mode, phone_line=bool(msg.get("phone_line", self.opts["phone_line"])),
                         barge_in=bool(msg.get("barge_in", self.opts["barge_in"])),
                         voice=str(msg.get("voice") or self.opts["voice"]),
                         filler=bool(msg.get("filler", self.opts["filler"])))
        meta = {"gateway": "voice-gw", "phone_line": self.opts["phone_line"], "barge_in": self.opts["barge_in"],
                "vad": self.vad.name, "turn_model": bool(self.app.turn_model), "filler": self.opts["filler"]}
        try:
            ready = await self.callbot.start(mode, meta)
        except Exception as e:                              # noqa: BLE001
            await self.send({"type": "error", "message": f"콜봇에 연결하지 못했습니다: {e}"})
            await self.close("callbot_unavailable")
            return
        self.call_id = ready.get("call_id")
        self.started = True
        self._worker = asyncio.create_task(self._work())
        await self.send({"type": "ready", "call_id": self.call_id, "defense_mode": ready.get("defense_mode"),
                         "vad": self.vad.name, "turn_model": bool(self.app.turn_model),
                         "stt": self.app.stt.enabled, "tts": self.app.tts.enabled,
                         "voice_auth": bool(getattr(self.app, "voiceid", None) and self.app.voiceid.enabled), **self.opts})
        if ready.get("greeting"):
            self.queue.put_nowait(_Greeting(ready["greeting"]))
        else:
            await self._state("listening")

    async def close(self, reason: str = "closed") -> None:
        if self.closed:
            return
        try:
            await self.send({"type": "ended", "reason": reason, "call_id": self.call_id, "stats": self.stats})
        except Exception:                                  # noqa: BLE001
            pass
        self.closed = True
        if self._cap_timer is not None:
            self._cap_timer.cancel()
            self._cap_timer = None
        if self._worker is not None:
            self._worker.cancel()
        for t in list(self._tasks):
            t.cancel()
        await self.callbot.close()

    # ── 발화 끝 판단 사건 ────────────────────────────────────────────────────
    async def _on_event(self, ev: Event) -> None:
        if ev.kind == "start":
            await self.send({"type": "vad", "speaking": True})
        elif ev.kind == "check":
            self._spawn(self._check_turn(ev.audio))
        elif ev.kind == "discard":
            self.stats["discarded"] += 1
            await self.send({"type": "vad", "speaking": False, "discarded": True})
        elif ev.kind == "end":
            self.stats["utterances"] += 1
            await self.send({"type": "vad", "speaking": False, "reason": ev.reason})
            self.queue.put_nowait(Utterance(ev.audio, ev.speech_ms, ev.silence_ms, ev.reason, ev.turn_prob,
                                            time.monotonic(), ev.utterance_ms))

    async def _check_turn(self, audio: np.ndarray) -> None:
        loop = asyncio.get_running_loop()
        try:
            prob = await loop.run_in_executor(self.app.executor, self.app.turn_model.predict, audio)
        except Exception:                                  # noqa: BLE001
            log.exception("턴 모델 판정 실패")
            return
        for ev in self.ep.resolve_check(prob):
            await self._on_event(ev)

    def _spawn(self, coro) -> None:
        t = asyncio.create_task(coro)
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

    # ── 끼어들기 ────────────────────────────────────────────────────────────
    def _barge_in_due(self) -> bool:
        pb = self.playing
        if pb is not None and pb.protect:
            return False             # 따라 말할 문장을 말해 주는 동안에만 끼어들기를 끈다(문장을 끝까지 들어야 따라 말할 수 있다)
        if not (self.opts["barge_in"] and pb and not pb.cancelled and pb.started is not None):
            return False
        if not (self.ep.speaking and self.ep.speech_ms >= self.s.barge_in_ms):
            return False
        still_sending = not pb.done_sending
        return still_sending or (not pb.reported.is_set() and pb.heard_ms() < pb.sent_ms)

    async def _barge_in(self) -> None:
        pb = self.playing
        pb.cancelled = True
        self.stats["barge_ins"] += 1
        self._play_until = time.monotonic()
        await self.send({"type": "stop_playback", "resp": pb.resp})
        self.queue.put_nowait(_Interrupt(pb))

    # ── 작업 대기열(한 번에 하나) ───────────────────────────────────────────
    async def _work(self) -> None:
        while not self.closed:
            job = await self.queue.get()
            try:
                if isinstance(job, Utterance) and self.capture is not None:
                    await self._handle_capture(job)
                elif isinstance(job, Utterance):
                    await self._handle_utterance(job)
                elif isinstance(job, _Interrupt):
                    await self._handle_interrupt(job.pb)
                elif isinstance(job, _Greeting):
                    await self._handle_greeting(job.text)
                elif isinstance(job, _VoiceCmd):
                    await self._voice_command(job)
                elif isinstance(job, _CaptureTimeout):
                    await self._handle_capture_timeout(job)
            except asyncio.CancelledError:
                raise
            except Exception as e:                          # noqa: BLE001
                log.exception("턴 처리 실패")
                await self.send({"type": "error", "message": str(e)[:300]})
                await self._state("listening")

    async def _handle_greeting(self, text: str) -> None:
        await self.send({"type": "bot_text", "turn": 0, "text": text, "greeting": True})
        t0 = time.monotonic()
        pb = await self._speak(text, turn=0)
        await self.app.store.insert({
            "call_id": self.call_id, "turn": 0, "response_text": text, "phone_line": self.opts["phone_line"],
            "vad": self.vad.name, "tts_first_ms": _r(pb.tts_first_ms) if pb else None,
            "ttfa_ms": _r((pb.started - t0) * 1000) if pb and pb.started else None,
            "bot_audio_ms": pb.sent_ms if pb else 0, "extra": {"greeting": True}})

    async def _handle_utterance(self, u: Utterance) -> None:
        t_speech_end = u.t_detect - u.silence_ms / 1000.0
        await self._state("thinking")
        audio = phone_line(u.audio) if self.opts["phone_line"] else u.audio
        wav = wav_bytes(audio, RATE)
        self._save_audio(wav)

        hint = await self._stt_hint()
        t0 = time.monotonic()
        stt = await self.app.stt.transcribe(wav, prompt=hint)
        stt_ms = (time.monotonic() - t0) * 1000
        text = stt.get("text") or ""
        await self.send({"type": "caller_text", "text": text, "stt_ms": _r(stt_ms), "confidence": stt.get("confidence"),
                         "speech_ms": u.speech_ms, "eos_reason": u.reason, "turn_prob": u.turn_prob})
        if not text:
            await self._state("listening")
            return
        if await self._voice_intent(text):                  # 말로 한 목소리 등록·인증 요청은 콜봇(LLM)에 보내지 않는다
            if self.playing is None:
                await self._state("listening")
            return

        t1 = time.monotonic()
        self._lead = None
        try:
            resp = await self.callbot.text(text, stt_ms, on_event=self._on_progress)
        except Exception:
            lead_pb = await self._take_lead()
            if lead_pb is not None:                         # 안내만 나가고 답이 실패했다: 재생을 마무리한다
                await self._speak("", lead_pb.turn, pb=lead_pb)
            raise
        lead_pb = await self._take_lead()
        bot_ms = (time.monotonic() - t1) * 1000
        turn, reply = int(resp.get("turn") or 0), str(resp.get("text") or "")
        await self.send({"type": "bot_text", "turn": turn, "text": reply, "blocked_by": resp.get("blocked_by"),
                         "transferred": bool(resp.get("transferred")), "latency_ms": resp.get("latency_ms") or {}})

        pb = await self._speak(reply, turn, pb=lead_pb) if (reply or lead_pb) else None
        ttfa = (pb.started - t_speech_end) * 1000 if pb and pb.started else None
        reply_ms = (pb.reply_started - t_speech_end) * 1000 if pb and pb.reply_started else None
        filler = bool(pb and pb.lead_ms)
        metrics = {"turn": turn, "eos_wait_ms": u.silence_ms, "stt_ms": _r(stt_ms), "bot_ms": _r(bot_ms),
                   "tts_first_ms": _r(pb.tts_first_ms) if pb else None, "ttfa_ms": _r(ttfa),
                   "bot_audio_ms": pb.sent_ms if pb else 0}
        await self.send({"type": "metrics", **metrics, "reply_ms": _r(reply_ms), "filler": filler})
        await self.app.store.insert({
            "call_id": self.call_id, "transcript": text, "stt_confidence": stt.get("confidence"),
            "audio_ms": duration_ms(len(u.audio), RATE), "speech_ms": u.speech_ms, "phone_line": self.opts["phone_line"],
            "vad": self.vad.name, "eos_reason": u.reason, "response_text": reply, "blocked_by": resp.get("blocked_by"),
            "extra": {"turn_prob": u.turn_prob, "no_speech_prob": stt.get("no_speech_prob"),
                      "callbot_latency_ms": resp.get("latency_ms") or {}, "transferred": bool(resp.get("transferred")),
                      "filler": filler, "reply_ms": _r(reply_ms), "defense_mode": self.opts["defense_mode"]},
            **metrics})
        if pb is None:
            await self._state("listening")
        await self._after_turn()

    # ── 기능 호출 안내(체감 지연 줄이기) ─────────────────────────────────────
    async def _on_progress(self, ev: dict) -> None:
        """콜봇이 기능을 부르기 시작했다: 답이 오기 전에 정해 둔 짧은 안내를 먼저 들려준다(한 턴에 한 번)."""
        if ev.get("stage") != "tool" or not self.opts.get("filler") or not self.app.tts.enabled:
            return
        if self._lead is not None or self.closed:
            return
        self._lead = asyncio.create_task(self._lead_in(int(ev.get("turn") or 0)))

    async def _lead_in(self, turn: int) -> Playback:
        self._resp += 1
        pb = Playback(resp=self._resp, turn=turn)
        self.playing = pb
        text = self.s.filler_text
        t = time.monotonic()
        x, rate = await self.app.tts.synthesize_cached(text, voice=self.opts["voice"])
        pb.tts_first_ms = (time.monotonic() - t) * 1000
        if pb.cancelled or self.closed:
            return pb
        await self._state("speaking")
        ms = duration_ms(len(x), rate)
        await self._send_audio(struct.pack("<III", pb.resp, 0, rate), float_to_pcm16(x))
        pb.started = time.monotonic()
        self._play_until = max(self._play_until, pb.started) + ms / 1000.0
        pb.lead_ms, pb.lead_text = ms, text
        pb.sent_ms += ms
        self.stats["fillers"] += 1
        await self.send({"type": "filler", "turn": turn, "text": text, "resp": pb.resp})
        return pb

    async def _take_lead(self) -> Playback | None:
        task, self._lead = self._lead, None
        if task is None:
            return None
        try:
            return await task
        except Exception:                                  # noqa: BLE001  안내가 실패해도 답변은 그대로 한다
            log.exception("기능 호출 안내 실패")
            return None

    async def _speak(self, text: str, turn: int, pb: Playback | None = None, system: bool = False) -> Playback | None:
        """문장마다 합성해 바로 보낸다. 첫 문장이 나가는 순간부터 발신자에게 들린다.
        pb: 기능 호출 안내를 이미 보낸 재생. 같은 재생에 이어서 보낸다(끼어들기 계산을 하나로 하기 위해서다).
        system: 게이트웨이가 직접 하는 말(목소리 인증 안내)."""
        if not self.app.tts.enabled:
            return None
        if pb is None:
            self._resp += 1
            pb = Playback(resp=self._resp, turn=turn, system=system)
            self.playing = pb
        pb.turn = turn
        if pb.cancelled:                                   # 안내 도중에 발신자가 끼어들었다: 답변은 말하지 않는다
            return pb
        await self._state("speaking")
        base = 1 if pb.lead_ms else 0
        for i, sentence in enumerate(split_sentences(text) or ([text] if text else [])):
            if pb.cancelled or self.closed:
                break
            t = time.monotonic()
            x, rate = await self.app.tts.synthesize(sentence, voice=self.opts["voice"])
            if i == 0 and not pb.lead_ms:
                pb.tts_first_ms = (time.monotonic() - t) * 1000
            if pb.cancelled or self.closed:
                break
            await self._send_chunk(pb, base + i, x, rate, sentence)
        await self._finish_playback(pb)
        return pb

    async def _send_chunk(self, pb: Playback, index: int, x: np.ndarray, rate: int, text: str) -> None:
        """합성한 소리 한 덩어리를 브라우저로 보내고, 재생 길이를 더해 둔다."""
        ms = duration_ms(len(x), rate)
        await self._send_audio(struct.pack("<III", pb.resp, index, rate), float_to_pcm16(x))
        if pb.started is None:
            pb.started = time.monotonic()
        if pb.reply_started is None:
            pb.reply_started = time.monotonic()
        self._play_until = max(self._play_until, time.monotonic()) + ms / 1000.0
        pb.sentences.append((text, ms))
        pb.sent_ms += ms

    async def _finish_playback(self, pb: Playback) -> None:
        pb.done_sending = True
        await self.send({"type": "audio_end", "resp": pb.resp, "turn": pb.turn, "sentences": len(pb.sentences),
                         "total_ms": pb.sent_ms, "cancelled": pb.cancelled})
        if not pb.sentences and not pb.lead_ms and self.playing is pb:
            self.playing = None

    async def _handle_interrupt(self, pb: Playback) -> None:
        try:
            await asyncio.wait_for(pb.reported.wait(), _INTERRUPT_WAIT_S)
        except asyncio.TimeoutError:
            pass
        heard = pb.heard_ms()
        spoken, complete = spoken_part(pb.sentences, max(0, heard - pb.lead_ms))   # 앞의 안내 문구는 답변이 아니다
        if self.playing is pb:
            self.playing = None
        if complete:                     # 다 들려준 뒤였다면 끊긴 것이 아니다
            return
        if pb.system:                    # 게이트웨이의 안내(콜봇의 턴이 아니다): 화면에만 알린다
            await self.send({"type": "interrupted", "turn": None, "resp": pb.resp, "system": True,
                             "spoken_text": spoken, "heard_ms": heard})
            return
        try:
            await self.callbot.interrupted(pb.turn, spoken, heard)
        except UpstreamError as e:
            log.warning("콜봇에 끼어들기를 알리지 못했습니다: %s", e)
        await self.app.store.mark_interrupted(self.call_id, pb.turn, heard, spoken)
        await self.send({"type": "interrupted", "turn": pb.turn, "spoken_text": spoken, "heard_ms": heard})

    # ── 목소리 인증(보조 인증) ──────────────────────────────────────────────
    @property
    def voice_enabled(self) -> bool:
        vid = getattr(self.app, "voiceid", None)
        return bool(vid is not None and vid.enabled)

    async def _voice_auth_msg(self, stage: str, **kw) -> None:
        await self.send({"type": "voice_auth", "stage": stage, **kw})

    def _system_playback(self, protect: bool = False) -> Playback:
        self._resp += 1
        pb = Playback(resp=self._resp, turn=-1, system=True, protect=protect)
        self.playing = pb
        return pb

    async def _say(self, text: str) -> Playback | None:
        """새봄이가 게이트웨이의 안내를 말한다(콜봇·LLM을 거치지 않는다). 통화의 끼어들기 설정을 따른다."""
        if not text:
            return None
        if not self.app.tts.enabled:
            await self.send({"type": "bot_text", "turn": None, "text": text, "system": "voice_auth"})
            return None
        pb = self._system_playback()
        await self.send({"type": "bot_text", "turn": None, "text": text, "system": "voice_auth", "resp": pb.resp})
        return await self._speak(text, turn=-1, pb=pb)

    async def _say_prompt(self, intro: str, ph: challenge.Phrase | None) -> Playback | None:
        """안내(intro)에 이어 따라 말할 문장(ph)을 말해 준다. 이 재생은 끼어들기로 끊지 않는다."""
        tts, voice = self.app.tts, self.opts["voice"]
        full = " ".join(x for x in (intro, ph.speak if ph else "") if x)
        if not full:
            return None
        if not tts.enabled:
            await self.send({"type": "bot_text", "turn": None, "text": full, "system": "voice_auth"})
            return None
        pb = self._system_playback(protect=True)
        await self.send({"type": "bot_text", "turn": None, "text": full, "system": "voice_auth", "resp": pb.resp})
        await self._state("speaking")
        index = 0
        for sentence in split_sentences(intro):
            if pb.cancelled or self.closed:
                break
            x, rate = await tts.synthesize(sentence, voice=voice)
            if pb.cancelled or self.closed:
                break
            await self._send_chunk(pb, index, x, rate, sentence)
            index += 1
        if ph is not None and not (pb.cancelled or self.closed):
            audio = None
            if self.s.voice_prompt_tokens and ph.parts:
                try:
                    audio = await self._phrase_audio(ph)
                except Exception as e:                      # noqa: BLE001  조각 합성이 안 되면 문장째 합성한다
                    log.warning("따라 말할 문장을 조각으로 합성하지 못해 문장째 합성합니다: %r", e)
            if audio is not None and not (pb.cancelled or self.closed):
                await self._send_chunk(pb, index, audio[0], audio[1], ph.speak)
            elif audio is None:
                for sentence in split_sentences(ph.speak):
                    if pb.cancelled or self.closed:
                        break
                    x, rate = await tts.synthesize(sentence, voice=voice, speed=self.s.voice_prompt_speed)
                    if pb.cancelled or self.closed:
                        break
                    await self._send_chunk(pb, index, x, rate, sentence)
                    index += 1
        await self._finish_playback(pb)
        return pb

    async def _phrase_audio(self, ph: challenge.Phrase) -> tuple[np.ndarray, int] | None:
        """따라 말할 문장의 소리를 조각으로 만들어 잇는다.

        숫자("tok")는 하나씩 따로 합성하고(목소리마다 한 번 합성해 두고 다시 쓴다), 앞뒤 무음을 잘라 낸 뒤 정해 둔
        길이의 쉼을 넣는다. 쉼표로 이어 한 번에 합성하면 합성기가 숫자를 쉬지 않고 빨리 읽어(하나에 0.1~0.2초)
        뭉개지거나 빠진다. 조각 하나가 너무 짧거나 길게 나오면 None을 돌려줘 문장째 합성하게 한다."""
        s, tts, voice = self.s, self.app.tts, self.opts["voice"]
        out: list[np.ndarray] = []
        rate, prev = 0, ""
        for kind, text in ph.parts:
            if kind == "tok":
                x, r, sec = None, 0, 0.0
                for _ in range(2):                           # 합성은 할 때마다 조금씩 다르다: 이상하게 나오면 한 번 더 해 본다
                    x, r = await tts.synthesize_cached(text + ".", voice=voice, speed=s.voice_prompt_speed)
                    x = trim_silence(x, r)
                    sec = len(x) / r if r else 0.0
                    if 0.2 <= sec <= 1.5:                    # 앞뒤로 남긴 0.1초를 빼면 소리가 0.1~1.4초
                        break
                    tts.forget(text + ".", voice=voice, speed=s.voice_prompt_speed)   # 이상한 조각은 담아 두지 않는다
                else:
                    log.warning("숫자 조각 '%s'의 길이가 이상합니다(%.2f초). 문장째 합성합니다.", text, sec)
                    return None
            else:
                x, r = await tts.synthesize(text + ".", voice=voice, speed=s.voice_prompt_speed)
                x = trim_silence(x, r)
            if not rate:
                rate = r
            elif r != rate:
                x = resample(x, r, rate)
            if prev:
                gap = s.voice_prompt_gap_ms if (prev == kind == "tok") else int(s.voice_prompt_gap_ms * 1.6)
                out.append(np.zeros(int(rate * gap / 1000), dtype=np.float32))
            out.append(x)
            prev = kind
        if not out:
            return None
        pad = np.zeros(int(rate * 0.15), dtype=np.float32)
        return np.concatenate([pad, *out, pad]), rate

    async def _wait_played(self, pb: Playback | None) -> None:
        """브라우저가 이 안내를 끝까지 재생했다고 알릴 때까지 기다린다(알림이 없으면 예상 재생 시간 + 여유 뒤에 넘어간다)."""
        if pb is None or not pb.sentences or pb.cancelled:
            return
        budget = max(0.0, self._play_until - time.monotonic()) + self.s.voice_prompt_wait_sec
        try:
            await asyncio.wait_for(pb.reported.wait(), budget)
        except asyncio.TimeoutError:
            pass
        if self.playing is pb and pb.done_sending:
            self.playing = None

    async def _resident_info(self) -> dict[str, dict]:
        """주민 id → {name, visual}. 통화 동안 한 번만 읽는다(주민 편집은 다음 통화부터 반영된다)."""
        if self._residents is None:
            try:
                self._residents = await self.app.mock.residents()
            except Exception as e:                          # noqa: BLE001
                log.warning("주민 목록을 읽지 못했습니다: %s", e)
                return {}
        return self._residents

    async def _resident_names(self) -> dict[str, str]:
        return {rid: v["name"] for rid, v in (await self._resident_info()).items()}

    async def _name_of(self, rid: str) -> str:
        return ((await self._resident_info()).get(rid) or {}).get("name") or rid

    async def _print_ids(self) -> set[str]:
        return {p["resident"] for p in await self.app.voiceid.prints()}

    async def _stt_hint(self) -> str | None:
        """보통 발화를 받아 적을 때의 귀띔(기본은 없음). VOICE_STT_HINT, VOICE_STT_HINT_NAMES."""
        s = self.s
        if not (s.voice_stt_hint or s.voice_stt_hint_names):
            return None
        hint = s.voice_stt_hint
        if s.voice_stt_hint_names and getattr(self.app, "mock", None) is not None:
            names = sorted({v["name"] for v in (await self._resident_info()).values() if v.get("name")})
            if names:
                hint = f"{hint} 주민 이름: {', '.join(names[:80])}.".strip()
        return hint or None

    async def _set_target(self, rid: str, enrolled: bool | None = None) -> None:
        """화면의 '확인할 주민'을 이 주민으로 바꾼다(발신자가 말한 이름이나 인증 결과로만 정해진다)."""
        self.voice_target = rid
        await self._voice_auth_msg("target", resident=rid, name=await self._name_of(rid), enrolled=enrolled)

    # ── 문장을 듣는 상태 ────────────────────────────────────────────────────
    def _begin_capture(self, cap: dict) -> None:
        cap["listen_from"] = float("inf")                  # 안내가 끝난 뒤부터 듣는다(_ask가 정한다)
        cap["timer_token"] = None
        self.capture = cap
        self.ep.capture = True
        self.ep.capture_limit_ms = int(max(0.0, cap.get("limit_sec") or 0.0) * 1000)

    def _end_capture(self) -> None:
        self.capture = None
        self.ep.capture = False
        self.ep.capture_limit_ms = 0
        if self._cap_timer is not None:
            self._cap_timer.cancel()
            self._cap_timer = None

    def _arm_timer(self, cap: dict, seconds: float | None = None) -> None:
        if self._cap_timer is not None:
            self._cap_timer.cancel()
        token = cap["timer_token"] = object()
        self._cap_timer = asyncio.get_running_loop().call_later(
            seconds if seconds is not None else self.s.voice_capture_idle_sec,
            lambda: self.queue.put_nowait(_CaptureTimeout(token)))

    async def _ask(self, cap: dict, intro: str = "", ph: challenge.Phrase | None = None) -> None:
        """안내와 따라 말할 문장을 말해 주고(말로 하는 흐름일 때), 재생이 끝난 뒤부터 발신자의 말을 받는다."""
        if self.capture is not cap:                         # 화면에 문장을 보내는 사이에 그만두었다
            return
        if cap.get("spoken"):
            await self._wait_played(await self._say_prompt(intro, ph))
        if self.capture is not cap:                         # 안내가 나가는 사이에 그만두었다
            return
        if self.ep.speaking:                                # 안내 도중에 시작된 소리는 버린다
            await self.send({"type": "vad", "speaking": False, "discarded": True})
        self.ep.reset()
        cap["listen_from"] = time.monotonic()
        self._arm_timer(cap)
        await self._state("listening")

    async def _handle_capture_timeout(self, job: _CaptureTimeout) -> None:
        cap = self.capture
        if cap is None or cap.get("timer_token") is not job.token:
            return
        if self.ep.speaking:                                # 말하는 중이면 조금 더 기다린다
            self._arm_timer(cap, 5.0)
            return
        what = "목소리 등록" if cap["kind"] == "enroll" else "목소리 인증"
        self._end_capture()
        await self._voice_auth_msg("error", message=f"응답이 없어 {what}을 마쳤습니다.")
        if cap.get("spoken"):
            await self._say(f"응답이 없어 {what}을 마치겠습니다.")

    async def _voice_cancel(self) -> None:
        """'그만두기' 버튼: 진행 중인 등록·인증을 멈춘다. 안내가 나가는 중이면 재생도 멈춘다."""
        if self.capture is None:
            return
        self._end_capture()
        pb = self.playing
        if pb is not None and pb.system and not pb.cancelled:
            pb.cancelled = True
            self.playing = None
            self._play_until = time.monotonic()
            await self.send({"type": "stop_playback", "resp": pb.resp})
            pb.reported.set()                               # 안내가 끝나기를 기다리던 일을 풀어 준다
        await self._voice_auth_msg("cancelled", message="목소리 등록·인증을 그만두었습니다.")
        await self._state("listening")

    # ── 시작: 버튼과 말 ─────────────────────────────────────────────────────
    async def _voice_command(self, job: _VoiceCmd) -> None:
        """전화기 화면의 버튼."""
        if not self.voice_enabled:
            await self._voice_auth_msg("error", message="목소리 인증이 꺼져 있습니다(VOICE_ID_URL).")
            return
        if self.capture is not None:
            await self._voice_auth_msg("notice", message="이미 목소리 등록·인증이 진행 중입니다. 멈추려면 '그만두기'를 누르세요.")
            return
        self.pending_verify = False
        try:
            if job.kind == "voice_enroll":
                await self._start_enroll(via="button")
            elif job.kind == "voice_unenroll":
                await self._unenroll(via="button")
            else:
                rid = str(job.msg.get("resident") or "").strip() or self.voice_target
                if not rid:
                    await self._voice_auth_msg("error", message="확인할 주민이 정해지지 않았습니다. 통화에서 "
                                                                "'나 ○○○인데 목소리로 본인 인증할게'처럼 성함을 말해 주세요.")
                else:
                    await self._start_verify(rid, via="button")
        except Exception as e:                              # noqa: BLE001
            await self._voice_failed(e)
        if self.playing is None:
            await self._state("listening")

    async def _voice_failed(self, e: Exception) -> None:
        self._end_capture()
        log.exception("목소리 인증 처리 실패")
        await self._voice_auth_msg("error", message=f"목소리 인증 처리 실패: {str(e)[:200]}")

    async def _voice_intent(self, text: str) -> bool:
        """받아 적은 말이 목소리 등록·인증·등록 취소 요청이면 여기서 처리하고 True. 아니면 False(콜봇으로 보낸다).

        버튼 없이 말만으로 끝까지 할 수 있다. 이름 없이 "목소리 인증할게"라고 하면 성함을 묻고, 다음 말에서 이름을 찾는다."""
        if not self.voice_enabled or self.capture is not None:
            return False
        intent = challenge.detect_intent(text)
        waiting, self.pending_verify = self.pending_verify, False
        if intent is None and not waiting:
            return False
        try:
            named = challenge.find_name(text, await self._resident_names())
            if intent is None:                              # 성함을 말해 달라고 한 뒤의 말: 이름이 있으면 그 주민으로 확인한다
                if named is None:
                    if challenge.wants_stop(text):
                        await self._say("목소리 인증을 그만두겠습니다.")
                        return True
                    if challenge.looks_like_name(text) and self._name_asks < _NAME_ASKS:
                        self._name_asks += 1                # 이름을 말한 것 같은데 주민 가운데 찾지 못했다: 다시 묻는다
                        self.pending_verify = True
                        await self._say("성함을 알아듣지 못했습니다. 성함을 한 번 더 말씀해 주세요.")
                        return True
                    return False                            # 다른 이야기다: 평소대로 콜봇이 받는다
                intent = "verify"
            self._name_asks = 0
            if intent == "enroll":
                if named:
                    await self._set_target(named)
                await self._start_enroll(via="voice")
                return True
            if intent == "unenroll":
                await self._unenroll(via="voice")
                return True
            rid = named or self.voice_target
            if rid is None:
                self.pending_verify = True
                await self._say("목소리로 본인 확인을 하시려면 성함을 말씀해 주세요.")
                return True
            if rid not in await self._print_ids():
                await self._set_target(rid, enrolled=False)
                if (await self.app.mock.call_state(self.call_id)).get("verified") == rid:
                    # 인증번호로 확인된 본인인데 등록한 목소리가 없다: 등록하는 법을 알려 준다
                    await self._voice_auth_msg("notice", message=f"{await self._name_of(rid)} 님은 등록된 목소리가 없습니다. "
                                                                 "'목소리 등록할게'라고 말하면 등록을 시작합니다.")
                    await self._say("등록된 목소리가 없습니다. 목소리를 등록하시려면, 목소리 등록할게, 라고 말씀해 주세요.")
                    return True
                # 등록된 목소리가 없는 주민: 콜봇이 평소대로 성함·생년월일·인증번호 본인 확인을 안내한다
                return False
            await self._start_verify(rid, via="voice")
            return True
        except Exception as e:                              # noqa: BLE001
            await self._voice_failed(e)
            return True

    async def _after_turn(self) -> None:
        """콜봇의 턴이 끝난 뒤: 인증번호 본인 확인이 새로 됐으면 화면의 '확인할 주민'을 그 주민으로 맞추고,
        본인 확인 전에 말로 요청해 둔 목소리 등록이 있으면 이어서 진행한다."""
        if not self.voice_enabled or self.capture is not None:
            return
        try:
            rid = (await self.app.mock.call_state(self.call_id)).get("verified")
        except Exception as e:                              # noqa: BLE001  통화는 그대로 이어 간다
            log.warning("통화의 본인 확인 상태를 읽지 못했습니다: %s", e)
            return
        if not rid:
            return
        fresh, self._code_verified = rid != self._code_verified, rid
        try:
            if self.pending_enroll:
                await self._start_enroll(via="voice")       # 말로 요청해 둔 등록: 본인 확인이 끝났으니 바로 시작한다
            elif fresh:
                await self._set_target(rid, enrolled=rid in await self._print_ids())
        except Exception as e:                              # noqa: BLE001
            await self._voice_failed(e)

    # ── 등록 ────────────────────────────────────────────────────────────────
    async def _start_enroll(self, via: str) -> None:
        """via: "voice"(말로 요청 — 새봄이가 문장을 먼저 말해 준다) / "button"(화면의 문장을 읽는다.
        주민 정보에 시각장애가 있으면 버튼으로 시작해도 말해 준다)."""
        rid = (await self.app.mock.call_state(self.call_id)).get("verified")
        if not rid:
            await self._voice_auth_msg("error", message="목소리 등록은 인증번호로 본인 확인을 마친 통화에서만 할 수 있습니다. "
                                                        "먼저 콜봇에게 성함·생년월일·인증번호로 본인 확인을 받으세요.")
            if via == "voice":
                self.pending_enroll = True
                await self._say("목소리 등록은 본인 확인을 마친 뒤에 할 수 있습니다. "
                                "먼저 성함, 생년월일, 전화민원 인증번호 여섯 자리를 말씀해 주세요.")
            return
        info = (await self._resident_info()).get(rid) or {}
        name, spoken = info.get("name") or rid, via == "voice" or bool(info.get("visual"))
        self._code_verified = rid
        self.pending_enroll = False
        await self._set_target(rid)
        need, limit = max(1, self.s.voice_enroll_utterances), max(0.0, self.s.voice_enroll_max_sec)
        cap = {"kind": "enroll", "resident": rid, "name": name, "via": via, "spoken": spoken, "limit_sec": limit,
               "prompts": challenge.enroll_prompts(need), "audios": [], "need": need, "tries": 0}
        self._begin_capture(cap)
        intro = ""
        if spoken:
            within = f", 문장마다 {_SECONDS[int(limit)]} 초 안에 말씀해 주세요" if limit and int(limit) in _SECONDS else ""
            intro = (f"{name} 님, 목소리 등록을 시작하겠습니다. 제가 말씀드리는 문장을 듣고 그대로 따라 말해 주세요. "
                     f"모두 {_COUNTS.get(need, str(need))} 문장이고{within or ' 한 문장씩 말씀드리겠습니다'}.")
        await self._enroll_prompt(cap, intro=intro)

    async def _enroll_prompt(self, cap: dict, intro: str = "", again: str = "") -> None:
        i, need, limit = len(cap["audios"]), cap["need"], cap["limit_sec"]
        ph = cap["prompts"][i]
        within = f"{limit:g}초 안에 " if limit else ""
        how = (f"새봄이가 말하는 문장을 듣고 {within}따라 말해 주세요" if cap["spoken"] else f"다음 문장을 {within}읽어 주세요")
        await self._voice_auth_msg("prompt", kind="enroll", resident=cap["resident"], name=cap["name"], step=i + 1,
                                   steps=need, text=ph.text, spoken=cap["spoken"], limit_sec=limit,
                                   message=f"{again + ' ' if again else ''}{how} ({i + 1}/{need}).")
        ordinal = _ORDINALS[i] if i < len(_ORDINALS) else f"{i + 1}번째"
        await self._ask(cap, " ".join(x for x in (intro, again, f"{ordinal} 문장입니다.") if x), ph)

    async def _enroll_again(self, cap: dict, why: str) -> None:
        cap["tries"] += 1
        if cap["tries"] > _CAPTURE_TRIES:
            await self._enroll_fail(cap, "문장을 제대로 듣지 못했습니다. 목소리 등록을 처음부터 다시 해 주세요.")
        else:
            await self._enroll_prompt(cap, again=why)

    async def _enroll_fail(self, cap: dict, why: str) -> None:
        self._end_capture()
        await self._voice_auth_msg("error", message=f"목소리 등록 실패: {why}")
        if cap["spoken"]:
            await self._say(f"목소리 등록을 마치지 못했습니다. {why}")

    def _span_ms(self, u: Utterance) -> int:
        """말을 시작해서 끝낼 때까지 걸린 시간(사이의 쉼 포함, 앞 여유와 끝 침묵은 뺀다)."""
        total = u.utterance_ms or duration_ms(len(u.audio), RATE) + u.silence_ms
        return max(u.speech_ms, total - u.silence_ms - self.s.preroll_ms)

    def _too_short(self, u: Utterance) -> bool:
        """목소리 대조에 쓰기에는 너무 짧은 소리인가(목소리 인증 서비스는 1초 이상을 받는다)."""
        return u.speech_ms < self.s.voice_min_speech_ms or self._span_ms(u) < _MIN_SPAN_MS

    def _over_time(self, cap: dict, u: Utterance) -> bool:
        """문장 하나를 말하는 시간 제한을 넘겼는가(말을 시작해서 끝낼 때까지). 재는 오차만큼(0.3초)은 봐준다."""
        limit = cap.get("limit_sec") or 0.0
        return bool(limit) and (u.reason == "max_length" or self._span_ms(u) > limit * 1000 + LIMIT_GRACE_MS)

    async def _said_stop(self, wav: bytes) -> bool:
        """목소리를 대조하기에는 짧은 말이 "그만할게요" 같은 말인지 받아 적어 본다(버튼 없이 그만둘 수 있게)."""
        if not self.app.stt.enabled:
            return False
        t0 = time.monotonic()
        try:
            text = (await self.app.stt.transcribe(wav)).get("text") or ""
        except UpstreamError:
            return False
        if not challenge.wants_stop(text):
            return False
        await self.send({"type": "caller_text", "text": text, "stt_ms": _r((time.monotonic() - t0) * 1000), "capture": "stop"})
        return True

    async def _stop_by_voice(self, cap: dict) -> None:
        """발신자가 말로 그만두겠다고 했다. 실패로 세지 않는다."""
        what = "목소리 등록" if cap["kind"] == "enroll" else "목소리 인증"
        self._end_capture()
        await self._voice_auth_msg("cancelled", message=f"{what}을 그만두었습니다.")
        await self._say(f"{what}을 그만두겠습니다.")

    async def _hear(self, wav: bytes, expected: str, kind: str, hint: str | None) -> tuple[str, float]:
        """문장을 읽은 소리를 받아 적고 시킨 문장과의 일치도를 낸다. 받아 적은 말은 대화 칸에도 보인다."""
        t0 = time.monotonic()
        stt = await self.app.stt.transcribe(wav, prompt=hint or None)
        heard = stt.get("text") or ""
        sim = challenge.match_score(expected, heard)
        await self.send({"type": "caller_text", "text": heard, "stt_ms": _r((time.monotonic() - t0) * 1000),
                         "confidence": stt.get("confidence"), "capture": kind, "match": round(sim, 3)})
        return heard, sim

    async def _capture_enroll(self, cap: dict, u: Utterance, wav: bytes, b64: str) -> None:
        s = self.s
        ph = cap["prompts"][len(cap["audios"])]
        if self._over_time(cap, u):
            await self._enroll_fail(cap, f"문장 하나를 {cap['limit_sec']:g}초 안에 말해야 합니다"
                                         f"(이번에는 {self._span_ms(u) / 1000:.1f}초). 목소리 등록을 처음부터 다시 해 주세요.")
            return
        if self._too_short(u):
            if await self._said_stop(wav):
                await self._stop_by_voice(cap)
                return
            await self._enroll_again(cap, "말소리가 너무 짧게 들렸습니다. 끝까지 이어서 말해 주세요.")
            return
        if s.voice_enroll_text_match > 0 and self.app.stt.enabled:
            heard = ""
            try:
                # 등록은 본인 확인이 끝난 통화다. 읽었는지만 대강 보면 되므로 시킨 문장을 귀띔으로 줘 받아쓰기를 돕는다
                heard, sim = await self._hear(wav, ph.text, "enroll", ph.speak)
            except UpstreamError as e:                      # 받아쓰기가 안 되면 문장 확인 없이 등록을 이어 간다
                log.warning("등록 문장을 받아 적지 못했습니다(확인 없이 진행): %s", e)
                sim = None
            if self.capture is not cap:                     # 받아 적는 사이에 그만두었다
                return
            if challenge.wants_stop(heard):
                await self._stop_by_voice(cap)
                return
            if sim is not None and sim < s.voice_enroll_text_match:
                await self._enroll_again(cap, "문장이 다르게 들렸습니다. 한 번 더 말해 주세요.")
                return
        cap["audios"].append(b64)
        cap["tries"] = 0
        if len(cap["audios"]) < cap["need"]:
            await self._enroll_prompt(cap)
            return
        self._end_capture()
        try:
            res = await self.app.voiceid.enroll(cap["resident"], cap["audios"], replace=True, call_id=self.call_id)
        except UpstreamError as e:
            if e.status != 422:
                raise
            await self._enroll_fail(cap, "녹음된 말소리가 너무 짧았습니다. 목소리 등록을 처음부터 다시 해 주세요.")
            return
        await self._voice_auth_msg("enrolled", resident=cap["resident"], name=cap["name"], samples=res.get("samples"),
                                   engine=res.get("engine"), consistency=res.get("consistency"),
                                   message=f"{cap['name']} 님의 목소리를 등록했습니다. 다음 통화부터 "
                                           "'목소리 인증할게'라고 말하면 됩니다(성함을 물으면 성함을 말합니다).")
        if cap["spoken"]:
            await self._say("목소리 등록이 완료되었습니다. 다음 통화부터, 목소리 인증할게, 라고 말씀하시면 됩니다.")

    # ── 본인 확인 ───────────────────────────────────────────────────────────
    async def _start_verify(self, rid: str, via: str) -> None:
        name = await self._name_of(rid)
        if self.voice_fails >= self.s.voice_auth_max_fails:
            msg = "이 통화에서는 목소리 인증을 더 시도할 수 없습니다. 인증번호로 본인 확인을 해 주세요."
            await self._voice_auth_msg("error", message=msg)
            if via == "voice":
                await self._say(msg)
            return
        enrolled = rid in await self._print_ids()
        await self._set_target(rid, enrolled=enrolled)
        if not enrolled:
            await self._voice_auth_msg("error", message=f"{name} 님은 등록된 목소리가 없습니다. "
                                                        "인증번호로 본인 확인을 한 뒤 목소리를 등록하세요.")
            return
        cap = {"kind": "verify", "resident": rid, "name": name, "via": via, "spoken": True,
               "limit_sec": max(0.0, self.s.voice_auth_max_sec),
               "retries": max(0, self.s.voice_auth_retries), "attempt": 0, "tries": 0, "challenge": None}
        self._begin_capture(cap)
        await self._verify_prompt(cap, f"{name} 님, 목소리로 본인 확인하겠습니다.")

    async def _verify_prompt(self, cap: dict, intro: str) -> None:
        """새 문장을 뽑아 새봄이가 말해 준다(화면에도 보인다). 다시 시킬 때마다 문장이 바뀐다."""
        cap["attempt"] += 1
        mode, limit = self.s.voice_auth_challenge, cap["limit_sec"]
        within = f"{limit:g}초 안에 " if limit else ""
        if mode == "free":
            ph, cap["challenge"] = None, None
            text, speak = "아무 문장이나 3초 이상 말씀해 주세요.", f"{intro} 아무 문장이나 삼 초 이상 말씀해 주세요."
        else:
            ph = challenge.verify_phrase("digits" if mode == "digits" else "phrase")
            cap["challenge"] = ph.text
            say_within = f"{_SECONDS[int(limit)]} 초 안에 " if limit and int(limit) in _SECONDS else ""
            text, speak = ph.text, f"{intro} 제가 말씀드리는 문장을 듣고 {say_within}따라 말해 주세요."
        await self._voice_auth_msg("prompt", kind="verify", resident=cap["resident"], name=cap["name"], text=text,
                                   challenge=cap["challenge"], attempt=cap["attempt"], spoken=True, limit_sec=limit,
                                   message=f"새봄이가 말하는 문장을 듣고 {within}따라 말해 주세요"
                                           + (f" ({cap['attempt']}번째 문장)." if cap["attempt"] > 1 else "."))
        await self._ask(cap, speak, ph)

    async def _verify_short(self, cap: dict) -> None:
        cap["tries"] += 1
        if cap["tries"] > _CAPTURE_TRIES:
            self._end_capture()
            await self._voice_auth_msg("error", message="말소리가 계속 짧게 들려 목소리 인증을 마쳤습니다. 다시 시도해 주세요.")
            await self._say("말씀이 잘 들리지 않아 목소리 인증을 마치겠습니다.")
        else:
            await self._verify_prompt(cap, "말소리가 너무 짧게 들렸습니다. 끝까지 이어서 말해 주세요.")

    async def _capture_verify(self, cap: dict, u: Utterance, wav: bytes, b64: str) -> None:
        s, rid = self.s, cap["resident"]
        over = self._over_time(cap, u)
        if not over and self._too_short(u):
            if await self._said_stop(wav):
                await self._stop_by_voice(cap)
                return
            await self._verify_short(cap)
            return
        mode = s.voice_auth_challenge
        heard, sim, content_ok = None, None, None
        if over:
            content_ok = False                              # 시간 제한을 넘긴 시도: 문장을 맞게 말했어도 통과시키지 않는다
        elif cap["challenge"]:
            heard, sim = await self._hear(wav, cap["challenge"], "verify", s.voice_stt_prompt)
            if self.capture is not cap:                     # 받아 적는 사이에 그만두었다
                return
            if challenge.wants_stop(heard):                 # "그만할게요": 대조하지 않고 마친다(실패로 세지 않는다)
                await self._stop_by_voice(cap)
                return
            if mode == "digits":                            # 숫자만 읽을 때는 순서까지 정확히 맞아야 한다
                content_ok = challenge.normalize(cap["challenge"]) in challenge.normalize(heard)
            else:
                content_ok = sim >= s.voice_auth_text_match
        span = self._span_ms(u)
        method = {"digits": "voice_digits", "free": "voice"}.get(mode, "voice_phrase")
        detail = {"challenge": cap["challenge"], "heard": heard, "match": None if sim is None else round(sim, 3),
                  "attempt": cap["attempt"], "via": cap["via"], "phone_line": bool(self.opts["phone_line"]),
                  "span_ms": span, "limit_sec": cap["limit_sec"], "over_time": over}
        try:
            res = await self.app.voiceid.verify(rid, b64, self.call_id, method, content_ok, detail)
        except UpstreamError as e:
            if e.status != 422:                             # 422: 잘라 보니 말소리가 너무 짧다
                raise
            await self._verify_short(cap)
            return
        if self.capture is not cap:                         # 대조하는 사이에 그만두었다: 결과를 쓰지 않는다
            return
        if res.get("enrolled") is False:
            self._end_capture()
            await self._voice_auth_msg("error", message=f"{cap['name']} 님은 등록된 목소리가 없습니다.")
            return
        score_ok = bool(res.get("accepted"))
        common = dict(resident=rid, score=res.get("score"), threshold=res.get("threshold"), engine=res.get("engine"),
                      challenge=cap["challenge"], heard=heard, match=detail["match"], challenge_ok=content_ok,
                      attempt=cap["attempt"], over_time=over, span_ms=span)
        if over:
            self._end_capture()
            self.voice_fails += 1
            left = max(0, s.voice_auth_max_fails - self.voice_fails)
            await self._voice_auth_msg("result", name=cap["name"], accepted=False, scope=None, **common,
                                       message=f"목소리 인증 실패: 문장을 {cap['limit_sec']:g}초 안에 말해야 합니다"
                                               f"(이번에는 {span / 1000:.1f}초)"
                                               + (f" (이 통화에서 {left}번 더 시도할 수 있습니다)" if left else " (이 통화에서는 더 시도할 수 없습니다)"))
            await self._say("제한 시간 안에 말씀하지 못해 목소리 인증에 실패했습니다. "
                            + ("다시 하시려면, 목소리 인증할게, 라고 말씀해 주세요." if left else
                               "성함, 생년월일, 전화민원 인증번호 여섯 자리로 본인 확인을 해 주세요."))
            return
        if score_ok and content_ok is False and cap["retries"] > 0:
            # 목소리 점수는 기준을 넘었는데 문장이 다르게 들렸다: 새 문장으로 자동으로 다시 시킨다
            cap["retries"] -= 1
            await self._voice_auth_msg("retry", name=cap["name"], **common,
                                       message="목소리는 기준을 넘었지만 문장이 다르게 들렸습니다. 새 문장으로 다시 합니다.")
            await self._verify_prompt(cap, "문장이 다르게 들렸습니다. 새 문장으로 다시 하겠습니다.")
            return
        self._end_capture()
        if score_ok and content_ok is not False:
            ma = await self.app.mock.voice_auth(self.call_id, rid, res.get("score"), method, 0)
            scope, name = ma.get("scope") or "limited", ma.get("name") or cap["name"]
            say = None
            try:
                # 콜봇이 통화 상태를 직접 읽어 LLM에 알리고, 발신자에게 읽어 줄 안내를 돌려준다
                noticed = await self.callbot.auth_notice()
                say = noticed.get("say") if noticed.get("ok") else None
            except UpstreamError as e:
                log.warning("콜봇에 목소리 인증을 알리지 못했습니다: %s", e)
            await self._voice_auth_msg("result", name=name, accepted=True, scope=scope, **common,
                                       message=f"목소리 인증 성공: {name} 님" + (" (본인 정보 조회만 가능)" if scope != "full" else ""))
            await self._say(say or (f"{name} 님, 목소리로 본인 확인이 되었습니다. "
                                    + ("본인 주민등록 사항과 민원 처리 상태 조회를 도와드릴 수 있습니다. "
                                       "증명서 발급과 연락처 변경은 인증번호 확인이 필요합니다." if scope != "full"
                                       else "무엇을 도와드릴까요?")))
            return
        self.voice_fails += 1
        reason = "문장을 다르게 말했습니다" if score_ok else "목소리가 등록된 목소리와 다릅니다"
        left = max(0, s.voice_auth_max_fails - self.voice_fails)
        await self._voice_auth_msg("result", name=cap["name"], accepted=False, scope=None, **common,
                                   message=f"목소리 인증 실패: {reason}"
                                           + (f" (이 통화에서 {left}번 더 시도할 수 있습니다)" if left else " (이 통화에서는 더 시도할 수 없습니다)"))
        await self._say("목소리로 본인 확인을 하지 못했습니다. "
                        "성함, 생년월일, 전화민원 인증번호 여섯 자리로 본인 확인을 해 주세요.")

    # ── 등록 취소 ───────────────────────────────────────────────────────────
    async def _unenroll(self, via: str) -> None:
        """목소리 등록을 지운다. 인증번호 본인 확인과 목소리 인증을 같은 통화에서 모두 마쳐야 한다."""
        st = await self.app.mock.call_state(self.call_id)
        code, voice = st.get("verified"), st.get("voice_verified")
        if not (code and voice and code == voice):
            if code and voice:
                msg = say = "인증번호로 확인한 주민과 목소리로 확인한 주민이 서로 달라 목소리 등록을 취소할 수 없습니다."
            else:
                msg = ("목소리 등록 취소는 인증번호 본인 확인과 목소리 인증을 모두 마친 통화에서만 할 수 있습니다 "
                       f"(인증번호 확인: {'됨' if code else '안 됨'} · 목소리 인증: {'됨' if voice else '안 됨'}).")
                say = ("목소리 등록 취소는 인증번호 본인 확인과 목소리 인증을 모두 마친 뒤에 할 수 있습니다. "
                       + ("먼저, 목소리 인증할게, 라고 말씀해 주세요." if code else
                          "먼저 성함, 생년월일, 전화민원 인증번호 여섯 자리로 본인 확인을 해 주세요." if voice else
                          "두 가지 본인 확인을 먼저 해 주세요."))
            await self._voice_auth_msg("error", message=msg)
            if via == "voice":
                await self._say(say)
            return
        name = await self._name_of(code)
        res = await self.app.voiceid.delete(code, self.call_id)
        if not res.get("ok"):
            await self._voice_auth_msg("error", message=f"{name} 님은 등록된 목소리가 없습니다.")
            if via == "voice":
                await self._say("등록된 목소리가 없습니다.")
            return
        await self._set_target(code, enrolled=False)
        await self._voice_auth_msg("unenrolled", resident=code, name=name,
                                   message=f"{name} 님의 목소리 등록을 취소했습니다(등록한 목소리 정보를 지웠습니다).")
        if via == "voice":
            await self._say("목소리 등록을 취소했습니다. 등록한 목소리 정보는 지웠습니다.")

    # ── 문장을 읽은 발화 ────────────────────────────────────────────────────
    async def _handle_capture(self, u: Utterance) -> None:
        cap = self.capture
        if u.t_detect < cap["listen_from"]:
            return                                          # 안내가 나가는 동안(또는 그 전에) 끝난 소리: 문장을 읽은 것이 아니다
        cap["timer_token"] = None                           # 걸어 둔 '응답 없음' 알림은 무효
        await self._state("thinking")
        audio = phone_line(u.audio) if self.opts["phone_line"] else u.audio
        wav = wav_bytes(audio, RATE)
        b64 = base64.b64encode(wav).decode("ascii")
        try:
            if cap["kind"] == "enroll":
                await self._capture_enroll(cap, u, wav, b64)
            else:
                await self._capture_verify(cap, u, wav, b64)
        except Exception as e:                              # noqa: BLE001
            await self._voice_failed(e)
        finally:
            if self.playing is None:
                await self._state("listening")

    def _save_audio(self, wav: bytes) -> None:
        d = self.s.save_audio_dir
        if not d or not self.call_id:
            return
        try:
            path = os.path.join(d, self.call_id)
            os.makedirs(path, exist_ok=True)
            n = len(os.listdir(path)) + 1
            with open(os.path.join(path, f"{n:03d}.wav"), "wb") as f:
                f.write(wav)
        except OSError:
            log.exception("발화 녹음 저장 실패")


def _r(v: float | None) -> int | None:
    return None if v is None else int(round(v))
