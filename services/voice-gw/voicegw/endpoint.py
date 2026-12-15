"""발화 시작·끝 판단(엔드포인팅). 32ms 창마다 VAD 확률을 받아 사건을 낸다.

    start    말이 시작됐다(앞 preroll_ms를 붙여 녹음을 시작)
    check    잠깐 조용하다 — 턴 모델에게 "말이 끝났나?"를 물어볼 때(audio 포함). 답은 resolve_check로 준다
    end      말이 끝났다(audio, 말한 길이, 끝 판단까지 기다린 침묵, 이유)
    discard  너무 짧아 잡음으로 버렸다

끝 판단 규칙
  - 턴 모델이 없으면: 침묵이 eos_silence_ms 이어지면 끝.
  - 턴 모델이 있으면: 침묵이 turn_check_ms가 되면 묻고, 끝났다고 하면(확률 ≥ turn_threshold) 바로 끝.
    아직이라 하면 turn_recheck_ms마다 다시 묻고, 침묵이 max_silence_ms에 이르면 끝.
  - 말이 max_utterance_ms를 넘으면 끊는다.
  - capture(목소리 등록·확인 문장을 듣는 중)이면 턴 모델을 쓰지 않고, 침묵이 voice_capture_silence_ms 이어져야 끝.
    숫자나 낱말을 하나씩 읽다 잠깐 쉬어도 한 발화로 받는다.
    capture_limit_ms(문장 하나를 말하는 시간 제한)가 있으면, 말을 시작한 뒤 그 시간을 넘겨서도 말하고 있을 때 바로 끊는다
    (reason=max_length). 다 말하고 조용히 있는 시간(끝 판단을 기다리는 침묵)은 세지 않는다.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .vad import WINDOW_MS

_KEEP_TAIL_MS = 192          # 끝 쪽 침묵은 이만큼만 남기고 잘라 STT에 보낸다
LIMIT_GRACE_MS = 300        # 시간 제한을 이만큼 넘겨야 끊는다(제한에 딱 맞춰 끝낸 말을 자르지 않게)


@dataclass
class Event:
    kind: str
    audio: np.ndarray | None = None
    speech_ms: int = 0           # 말소리로 본 길이
    silence_ms: int = 0          # 끝으로 판단한 순간까지 이어진 침묵(= 말이 끝나고 흐른 시간의 근사)
    utterance_ms: int = 0        # 녹음 전체 길이(preroll 포함)
    reason: str = ""             # silence | smart_turn | max_length
    turn_prob: float | None = None


class Endpointer:
    def __init__(self, s, has_turn_model: bool):
        self.s = s
        self.has_turn_model = has_turn_model
        self.capture = False         # 목소리 등록·확인 문장을 듣는 중
        self.capture_limit_ms = 0    # 그 문장을 말하는 시간 제한(0이면 없음)
        self._ring: deque[np.ndarray] = deque(maxlen=max(1, (s.preroll_ms + s.start_ms) // WINDOW_MS + 1))
        self.reset()

    def reset(self) -> None:
        self.speaking = False
        self.speech_ms = 0
        self.silence_ms = 0
        self._run_ms = 0
        self._utt: list[np.ndarray] = []
        self._total_ms = 0
        self._next_check = self.s.turn_check_ms
        self._pending = False
        self._ring.clear()

    # ── 창 하나 ─────────────────────────────────────────────────────────────
    def feed(self, window: np.ndarray, prob: float) -> list[Event]:
        s = self.s
        if not self.speaking:
            self._ring.append(window)
            self._run_ms = self._run_ms + WINDOW_MS if prob >= s.vad_start else 0
            if self._run_ms >= s.start_ms:
                self.speaking = True
                self._utt = list(self._ring)
                self._ring.clear()
                self._total_ms = len(self._utt) * WINDOW_MS
                self.speech_ms, self.silence_ms = self._run_ms, 0
                self._next_check, self._pending = s.turn_check_ms, False
                return [Event("start", speech_ms=self.speech_ms)]
            return []

        self._utt.append(window)
        self._total_ms += WINDOW_MS
        if prob >= s.vad_end:
            self.speech_ms += WINDOW_MS
            self.silence_ms = 0
            self._next_check, self._pending = s.turn_check_ms, False
        else:
            self.silence_ms += WINDOW_MS

        if self.capture:
            spoken = self._total_ms - self.silence_ms - s.preroll_ms      # 말을 시작해 지금까지(끝의 침묵은 뺀다)
            if self.capture_limit_ms and spoken > self.capture_limit_ms + LIMIT_GRACE_MS:
                return [self._finish("max_length")]
            if self._total_ms >= min(s.max_utterance_ms, s.voice_capture_max_ms):
                return [self._finish("max_length")]
            if self.silence_ms >= s.voice_capture_silence_ms:
                return [self._finish("silence")]
            return []
        if self._total_ms >= s.max_utterance_ms:
            return [self._finish("max_length")]
        if self.has_turn_model:
            if self.silence_ms >= s.max_silence_ms:
                return [self._finish("silence")]
            if self.silence_ms >= self._next_check and not self._pending:
                self._pending = True
                self._next_check += s.turn_recheck_ms
                return [Event("check", audio=self._audio(trim=False), speech_ms=self.speech_ms,
                              silence_ms=self.silence_ms)]
        elif self.silence_ms >= s.eos_silence_ms:
            return [self._finish("silence")]
        return []

    def resolve_check(self, prob: float) -> list[Event]:
        """턴 모델의 답. 그 사이 다시 말하기 시작했으면 무시한다."""
        self._pending = False
        if self.capture:
            return []
        if self.speaking and self.silence_ms > 0 and prob >= self.s.turn_threshold:
            return [self._finish("smart_turn", prob)]
        return []

    # ── 내부 ────────────────────────────────────────────────────────────────
    def _audio(self, trim: bool) -> np.ndarray:
        utt = self._utt
        if trim:
            drop = max(0, (self.silence_ms - _KEEP_TAIL_MS) // WINDOW_MS)
            utt = utt[: len(utt) - drop] if drop else utt
        return np.concatenate(utt) if utt else np.zeros(0, dtype=np.float32)

    def _finish(self, reason: str, prob: float | None = None) -> Event:
        ev = Event("end", audio=self._audio(trim=True), speech_ms=self.speech_ms, silence_ms=self.silence_ms,
                   utterance_ms=self._total_ms, reason=reason, turn_prob=prob)
        if self.speech_ms < self.s.min_speech_ms:
            ev.kind = "discard"
        self.reset()
        return ev
