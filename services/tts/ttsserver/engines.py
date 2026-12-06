"""합성 엔진.

  supertonic  Supertonic 3(Supertone, 가중치 BigScience OpenRAIL-M, 31개 언어·한국어 포함, CPU로 충분).
              원 프로젝트는 2026년에 개발이 멈추고 저장소가 보관 처리됐다. 그래서 모델은 tts-pull로 받아
              tts-models 볼륨에 두고, 받는 저장소·리비전을 환경 변수로 바꿀 수 있게 했다(pull.py).
  tone        시험·시연용. 글자 수에 비례한 길이의 부드러운 음을 낸다(말소리가 아니다). 모델 없이 배관을 볼 때.

엔진을 하나 더 붙이려면 synth(text, voice, lang, speed) → (float32 모노, 표본화율)과 voices를 갖춘 클래스를
만들고 load_engine에 이름을 더한다.
"""
from __future__ import annotations

import logging
import os
import threading

import numpy as np

log = logging.getLogger("tts")


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


class SupertonicEngine:
    name = "supertonic"

    def __init__(self):
        from supertonic import TTS
        self.model_name = _env("SUPERTONIC_MODEL", "supertonic-3")
        self.model_dir = _env("TTS_MODEL_DIR", "/models/supertonic-3")
        self.steps = int(_env("TTS_STEPS", "8"))
        self.tts = TTS(model=self.model_name, model_dir=self.model_dir, auto_download=False)
        self.rate = int(self.tts.sample_rate)
        self.voices = sorted(self.tts.voice_style_names)
        wanted = _env("TTS_DEFAULT_VOICE", "F1")
        self.default_voice = wanted if wanted in self.voices else self.voices[0]
        self._styles: dict = {}
        self._lock = threading.Lock()                    # ONNX 추론은 한 번에 하나(코어를 나눠 먹지 않게)

    def info(self) -> dict:
        return {"engine": self.name, "model": self.model_name, "model_dir": self.model_dir, "sample_rate": self.rate,
                "voices": self.voices, "steps": self.steps}

    def synth(self, text: str, voice: str | None, lang: str, speed: float) -> tuple[np.ndarray, int]:
        v = voice if voice in self.voices else self.default_voice
        with self._lock:
            style = self._styles.get(v)
            if style is None:
                style = self._styles[v] = self.tts.get_voice_style(v)
            wav, _ = self.tts.synthesize(text, voice_style=style, lang=lang or "ko", speed=speed,
                                         total_steps=self.steps)
        return np.asarray(wav, dtype=np.float32).reshape(-1), self.rate


class ToneEngine:
    """말소리가 아닌 시험용 음. 음절마다 짧은 음을 내서 길이·끊김·재생 흐름을 확인할 수 있다."""
    name = "tone"
    rate = 16000
    voices = ["F1", "F2", "M1", "M2"]
    default_voice = "F1"

    def info(self) -> dict:
        return {"engine": self.name, "sample_rate": self.rate, "voices": self.voices}

    def synth(self, text: str, voice: str | None, lang: str, speed: float) -> tuple[np.ndarray, int]:
        syll = max(1, sum(1 for ch in text if not ch.isspace()))
        per = 0.12 / max(0.5, speed)
        base = 220.0 if (voice or "F").startswith("F") else 140.0
        parts = []
        for k in range(min(syll, 160)):
            n = int(per * self.rate)
            t = np.arange(n) / self.rate
            f = base * (1.0 + 0.08 * np.sin(k * 1.7))
            tone = 0.6 * np.sin(2 * np.pi * f * t) + 0.25 * np.sin(4 * np.pi * f * t)
            env = np.minimum(1.0, np.minimum(t / 0.015, (per - t) / 0.03)).clip(0)
            parts.append(0.18 * tone * env)
            if text and k < len(text) and text[k] in ".?!,":
                parts.append(np.zeros(int(0.12 * self.rate)))
        return np.concatenate(parts).astype(np.float32), self.rate


def load_engine():
    kind = _env("TTS_ENGINE", "supertonic")
    if kind == "tone":
        return ToneEngine()
    return SupertonicEngine()
