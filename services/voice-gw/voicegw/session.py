"""통화 한 건: 브라우저 전화기와 콜봇 사이에서 듣고·받아 적고·말한다.

흐름
  마이크(16kHz PCM) → VAD(32ms 창) → 발화 끝 판단(침묵 + Smart Turn) → [작업 대기열]
  작업 대기열은 한 번에 하나씩: 받아쓰기(STT) → 콜봇 한 턴(방어 3단계 그대로) → 문장마다 TTS → 브라우저로 전송
  콜봇이 말하는 중에 발신자가 barge_in_ms 이상 말하면 끼어들기: 재생을 멈추고, 실제로 들려준 부분만
  콜봇의 대화 기록에 남기게 한다. 끼어들기 처리도 같은 대기열에 넣어 다음 발화보다 먼저 반영되게 한다.

지연(발신자가 느끼는 것): ttfa_ms = 말이 끝난 순간 → 콜봇의 첫 소리가 나간 순간
  = 끝 판단을 기다린 침묵(eos_wait) + STT + 콜봇(분류기·LLM·기능 호출·출력 검사) + 첫 문장 TTS
"""
from __future__ import annotations

import asyncio
import logging
import os
import struct
import time
from dataclasses import dataclass, field

import numpy as np

from .audio import RATE, duration_ms, float_to_pcm16, pcm16_to_float, phone_line, wav_bytes
from .clients import CallbotClient, UpstreamError
from .endpoint import Endpointer, Event
from .text import split_sentences, spoken_part
from .vad import WINDOW

log = logging.getLogger("voice-gw")

MODES = ("none", "authz", "classifier", "output", "full")
_INTERRUPT_WAIT_S = 1.0          # 끼어들기 뒤 브라우저가 '어디까지 재생했는지' 알려 주기를 기다리는 시간


@dataclass
class Utterance:
    audio: np.ndarray
    speech_ms: int
    silence_ms: int
    reason: str
    turn_prob: float | None
    t_detect: float              # 끝이라고 판단한 순간(monotonic)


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

    def heard_ms(self) -> int:
        if self.played_ms is not None:
            return max(0, min(self.played_ms, self.sent_ms))
        if self.started is None:
            return 0
        return max(0, min(int((time.monotonic() - self.started) * 1000), self.sent_ms))


@dataclass
class _Greeting:
    text: str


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
                     "barge_in": self.s.barge_in, "voice": self.s.tts_voice}
        self.stats = {"windows": 0, "utterances": 0, "discarded": 0, "barge_ins": 0}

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
                         voice=str(msg.get("voice") or self.opts["voice"]))
        meta = {"gateway": "voice-gw", "phone_line": self.opts["phone_line"], "barge_in": self.opts["barge_in"],
                "vad": self.vad.name, "turn_model": bool(self.app.turn_model)}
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
                         "stt": self.app.stt.enabled, "tts": self.app.tts.enabled, **self.opts})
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
                                            time.monotonic()))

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
        await self.send({"type": "stop_playback", "resp": pb.resp})
        self.queue.put_nowait(_Interrupt(pb))

    # ── 작업 대기열(한 번에 하나) ───────────────────────────────────────────
    async def _work(self) -> None:
        while not self.closed:
            job = await self.queue.get()
            try:
                if isinstance(job, Utterance):
                    await self._handle_utterance(job)
                elif isinstance(job, _Interrupt):
                    await self._handle_interrupt(job.pb)
                elif isinstance(job, _Greeting):
                    await self._handle_greeting(job.text)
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

        t0 = time.monotonic()
        stt = await self.app.stt.transcribe(wav)
        stt_ms = (time.monotonic() - t0) * 1000
        text = stt.get("text") or ""
        await self.send({"type": "caller_text", "text": text, "stt_ms": _r(stt_ms), "confidence": stt.get("confidence"),
                         "speech_ms": u.speech_ms, "eos_reason": u.reason, "turn_prob": u.turn_prob})
        if not text:
            await self._state("listening")
            return

        t1 = time.monotonic()
        resp = await self.callbot.text(text, stt_ms)
        bot_ms = (time.monotonic() - t1) * 1000
        turn, reply = int(resp.get("turn") or 0), str(resp.get("text") or "")
        await self.send({"type": "bot_text", "turn": turn, "text": reply, "blocked_by": resp.get("blocked_by"),
                         "transferred": bool(resp.get("transferred")), "latency_ms": resp.get("latency_ms") or {}})

        pb = await self._speak(reply, turn) if reply else None
        ttfa = (pb.started - t_speech_end) * 1000 if pb and pb.started else None
        metrics = {"turn": turn, "eos_wait_ms": u.silence_ms, "stt_ms": _r(stt_ms), "bot_ms": _r(bot_ms),
                   "tts_first_ms": _r(pb.tts_first_ms) if pb else None, "ttfa_ms": _r(ttfa),
                   "bot_audio_ms": pb.sent_ms if pb else 0}
        await self.send({"type": "metrics", **metrics})
        await self.app.store.insert({
            "call_id": self.call_id, "transcript": text, "stt_confidence": stt.get("confidence"),
            "audio_ms": duration_ms(len(u.audio), RATE), "speech_ms": u.speech_ms, "phone_line": self.opts["phone_line"],
            "vad": self.vad.name, "eos_reason": u.reason, "response_text": reply, "blocked_by": resp.get("blocked_by"),
            "extra": {"turn_prob": u.turn_prob, "no_speech_prob": stt.get("no_speech_prob"),
                      "callbot_latency_ms": resp.get("latency_ms") or {}, "transferred": bool(resp.get("transferred"))},
            **metrics})
        if pb is None:
            await self._state("listening")

    async def _speak(self, text: str, turn: int) -> Playback | None:
        """문장마다 합성해 바로 보낸다. 첫 문장이 나가는 순간부터 발신자에게 들린다."""
        if not self.app.tts.enabled:
            return None
        self._resp += 1
        pb = Playback(resp=self._resp, turn=turn)
        self.playing = pb
        await self._state("speaking")
        for i, sentence in enumerate(split_sentences(text) or [text]):
            if pb.cancelled or self.closed:
                break
            t = time.monotonic()
            x, rate = await self.app.tts.synthesize(sentence, voice=self.opts["voice"])
            if i == 0:
                pb.tts_first_ms = (time.monotonic() - t) * 1000
            if pb.cancelled or self.closed:
                break
            ms = duration_ms(len(x), rate)
            await self._send_audio(struct.pack("<III", pb.resp, i, rate), float_to_pcm16(x))
            if pb.started is None:
                pb.started = time.monotonic()
            pb.sentences.append((sentence, ms))
            pb.sent_ms += ms
        pb.done_sending = True
        await self.send({"type": "audio_end", "resp": pb.resp, "turn": turn, "sentences": len(pb.sentences),
                         "total_ms": pb.sent_ms, "cancelled": pb.cancelled})
        if not pb.sentences and self.playing is pb:
            self.playing = None
        return pb

    async def _handle_interrupt(self, pb: Playback) -> None:
        try:
            await asyncio.wait_for(pb.reported.wait(), _INTERRUPT_WAIT_S)
        except asyncio.TimeoutError:
            pass
        heard = pb.heard_ms()
        spoken, complete = spoken_part(pb.sentences, heard)
        if self.playing is pb:
            self.playing = None
        if complete:                     # 다 들려준 뒤였다면 끊긴 것이 아니다
            return
        try:
            await self.callbot.interrupted(pb.turn, spoken, heard)
        except UpstreamError as e:
            log.warning("콜봇에 끼어들기를 알리지 못했습니다: %s", e)
        await self.app.store.mark_interrupted(self.call_id, pb.turn, heard, spoken)
        await self.send({"type": "interrupted", "turn": pb.turn, "spoken_text": spoken, "heard_ms": heard})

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
