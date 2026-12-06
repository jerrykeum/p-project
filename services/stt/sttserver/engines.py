"""받아쓰기 엔진.

  faster-whisper  실제 모델(기본 whisper-large-v3-turbo CTranslate2 변환본). 모델은 stt-pull로 미리 받아 둔다.
  script          시험·시연용. 정해 둔 문장을 차례로 돌려준다(소리를 듣지 않는다). STT_SCRIPT 파일의 줄 또는
                  POST /v1/script 로 넣은 문장. 실제 모델 없이 실시간 통화 배관을 확인할 때 쓴다.
"""
from __future__ import annotations

import io
import os
import threading
from collections import deque


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _decode(blob: bytes):
    """[주 PC 수정] 16kHz·모노·16비트 WAV(실시간 통화와 통화 시험이 보내는 형식)는 PyAV를 거치지 않고 바로 읽는다.
    그 밖의 형식(webm 등)은 faster-whisper(PyAV)에 그대로 넘긴다."""
    if blob[:4] == b"RIFF" and blob[8:12] == b"WAVE":
        import wave
        import numpy as np
        try:
            with wave.open(io.BytesIO(blob), "rb") as w:
                if w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2:
                    pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
                    return pcm.astype(np.float32) / 32768.0
        except (wave.Error, EOFError):
            pass
    return io.BytesIO(blob)


class FasterWhisperEngine:
    name = "faster-whisper"

    def __init__(self):
        from faster_whisper import WhisperModel
        self.model_name = _env("WHISPER_MODEL", "deepdml/faster-whisper-large-v3-turbo-ct2")
        self.device = _env("STT_DEVICE", "cpu")
        self.compute_type = _env("STT_COMPUTE_TYPE", "int8" if self.device == "cpu" else "float16")
        self.beam_size = int(_env("STT_BEAM_SIZE", "5"))
        local_only = _env("STT_LOCAL_ONLY", "1").lower() in ("1", "true", "yes")
        self._lock = threading.Lock()                  # 한 번에 하나(GPU 메모리·CPU 코어를 다투지 않게)
        self.model = WhisperModel(self.model_name, device=self.device, compute_type=self.compute_type,
                                  local_files_only=local_only)

    def info(self) -> dict:
        return {"engine": self.name, "model": self.model_name, "device": self.device,
                "compute_type": self.compute_type, "beam_size": self.beam_size}

    def transcribe(self, blob: bytes, language: str | None, temperature: float, prompt: str | None) -> dict:
        with self._lock:
            segments, info = self.model.transcribe(
                _decode(blob), language=language or None, beam_size=self.beam_size, temperature=temperature,
                initial_prompt=prompt or None, vad_filter=False, condition_on_previous_text=False)
            segs = list(segments)
        return {"text": "".join(s.text for s in segs).strip(), "language": info.language,
                "duration": round(float(info.duration), 3),
                "segments": [{"id": s.id, "start": round(s.start, 3), "end": round(s.end, 3), "text": s.text,
                              "avg_logprob": round(s.avg_logprob, 4), "no_speech_prob": round(s.no_speech_prob, 4),
                              "compression_ratio": round(s.compression_ratio, 3)} for s in segs]}


class ScriptEngine:
    name = "script"

    def __init__(self):
        self._lines: deque[str] = deque()
        self._lock = threading.Lock()
        # STT_SCRIPT_LOOP=1 이면 다 쓴 문장을 뒤에 다시 붙여 계속 돈다(도커로 배관만 볼 때)
        self.loop = _env("STT_SCRIPT_LOOP", "0").lower() in ("1", "true", "yes", "on")
        path = _env("STT_SCRIPT")
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.load([ln.strip() for ln in f if ln.strip() and not ln.startswith("#")])
        elif _env("STT_SCRIPT_LINES"):                     # 파일 대신 "문장1|문장2|…"
            self.load([ln.strip() for ln in _env("STT_SCRIPT_LINES").split("|") if ln.strip()])

    def load(self, lines: list[str]) -> int:
        with self._lock:
            self._lines = deque(lines)
            return len(self._lines)

    def info(self) -> dict:
        return {"engine": self.name, "model": "script", "remaining": len(self._lines)}

    def transcribe(self, blob: bytes, language: str | None, temperature: float, prompt: str | None) -> dict:
        with self._lock:
            text = self._lines.popleft() if self._lines else ""
            if text and self.loop:
                self._lines.append(text)
        return {"text": text, "language": language or "ko", "duration": 0.0,
                "segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": text, "avg_logprob": -0.1,
                              "no_speech_prob": 0.01, "compression_ratio": 1.0}] if text else []}


def load_engine():
    kind = _env("STT_ENGINE", "faster-whisper")
    return ScriptEngine() if kind == "script" else FasterWhisperEngine()
