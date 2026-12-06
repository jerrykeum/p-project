"""환경 변수로 받는 설정. 기본값은 전화 통화에 맞춘 값이다(지연과 끊김 사이의 절충)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _int(name: str, default: int) -> int:
    v = _env(name)
    return int(v) if v else default


def _float(name: str, default: float) -> float:
    v = _env(name)
    return float(v) if v else default


def _bool(name: str, default: bool) -> bool:
    v = _env(name).lower()
    return default if not v else v in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    host: str = field(default_factory=lambda: _env("VOICE_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: _int("VOICE_PORT", 8766))

    callbot_url: str = field(default_factory=lambda: _env("CALLBOT_URL", "ws://callbot:8765"))
    stt_url: str = field(default_factory=lambda: _env("STT_URL").rstrip("/"))
    stt_model: str = field(default_factory=lambda: _env("STT_MODEL", "deepdml/faster-whisper-large-v3-turbo-ct2"))
    stt_language: str = field(default_factory=lambda: _env("STT_LANGUAGE", "ko"))
    tts_url: str = field(default_factory=lambda: _env("TTS_URL").rstrip("/"))
    tts_model: str = field(default_factory=lambda: _env("TTS_MODEL", "supertonic-3"))
    tts_voice: str = field(default_factory=lambda: _env("TTS_VOICE", "F1"))
    tts_lang: str = field(default_factory=lambda: _env("TTS_LANG", "ko"))
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL"))
    default_defense_mode: str = field(default_factory=lambda: _env("PHONE_DEFENSE_MODE", "full"))

    # 모델 파일. 없으면 VAD는 소리 크기 기반으로, 턴 판단은 침묵 길이만으로 대신한다.
    vad_model: str = field(default_factory=lambda: _env("VAD_MODEL", "/models/silero_vad.onnx"))
    vad_engine: str = field(default_factory=lambda: _env("VAD_ENGINE", "auto"))          # auto | silero | energy
    turn_model: str = field(default_factory=lambda: _env("TURN_MODEL", "/models/smart-turn-v3.2-cpu.onnx"))
    use_smart_turn: bool = field(default_factory=lambda: _bool("USE_SMART_TURN", True))

    # 발화 시작·끝 판단(밀리초). VAD 창 하나는 32ms(16kHz 512샘플)다.
    vad_start: float = field(default_factory=lambda: _float("VAD_START", 0.5))      # 이 확률 이상이면 말소리
    vad_end: float = field(default_factory=lambda: _float("VAD_END", 0.35))         # 이 확률 미만이면 침묵
    start_ms: int = field(default_factory=lambda: _int("SPEECH_START_MS", 96))     # 이만큼 이어져야 말 시작
    preroll_ms: int = field(default_factory=lambda: _int("PREROLL_MS", 300))       # 말 시작 앞을 이만큼 붙인다
    min_speech_ms: int = field(default_factory=lambda: _int("MIN_SPEECH_MS", 250))  # 이보다 짧으면 잡음으로 버린다
    eos_silence_ms: int = field(default_factory=lambda: _int("EOS_SILENCE_MS", 700))   # 턴 모델이 없을 때 끝 판단
    turn_check_ms: int = field(default_factory=lambda: _int("TURN_CHECK_MS", 200))     # 이만큼 조용하면 턴 모델에 묻는다
    turn_threshold: float = field(default_factory=lambda: _float("TURN_THRESHOLD", 0.5))
    turn_recheck_ms: int = field(default_factory=lambda: _int("TURN_RECHECK_MS", 300))  # 아직이면 이 간격으로 다시
    max_silence_ms: int = field(default_factory=lambda: _int("MAX_SILENCE_MS", 1200))  # 턴 모델이 아직이라 해도 여기서 끝
    max_utterance_ms: int = field(default_factory=lambda: _int("MAX_UTTERANCE_MS", 15000))

    # 끼어들기: 콜봇이 말하는 중에 발신자가 이만큼 말하면 콜봇을 멈춘다.
    barge_in: bool = field(default_factory=lambda: _bool("BARGE_IN", True))
    barge_in_ms: int = field(default_factory=lambda: _int("BARGE_IN_MS", 300))

    phone_line: bool = field(default_factory=lambda: _bool("PHONE_LINE", True))          # 8kHz·G.711 μ-law 흉내
    save_audio_dir: str = field(default_factory=lambda: _env("VOICE_SAVE_AUDIO_DIR"))    # 비우면 저장하지 않는다
    http_timeout: float = field(default_factory=lambda: _float("VOICE_HTTP_TIMEOUT", 60.0))
    # 통화 WebSocket을 열 수 있는 웹 페이지 출처. 비우면 이 게이트웨이가 낸 전화기 화면(같은 호스트:포트)만 받는다.
    allowed_origins: tuple = field(default_factory=lambda: tuple(
        o.strip().rstrip("/") for o in _env("VOICE_ALLOWED_ORIGINS").split(",") if o.strip()))
