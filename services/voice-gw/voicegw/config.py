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

    # 끼어들기: 콜봇이 말하는 중에 발신자가 이만큼 말하면 콜봇을 멈춘다. 기본은 켬(전화기 화면에서 통화마다 바꾼다).
    # 목소리 인증에서 따라 말할 문장을 말해 주는 동안에는 이 값과 상관없이 끊기지 않는다.
    barge_in: bool = field(default_factory=lambda: _bool("BARGE_IN", True))
    barge_in_ms: int = field(default_factory=lambda: _int("BARGE_IN_MS", 300))

    phone_line: bool = field(default_factory=lambda: _bool("PHONE_LINE", True))          # 8kHz·G.711 μ-law 흉내
    save_audio_dir: str = field(default_factory=lambda: _env("VOICE_SAVE_AUDIO_DIR"))    # 비우면 저장하지 않는다
    http_timeout: float = field(default_factory=lambda: _float("VOICE_HTTP_TIMEOUT", 60.0))
    # 기능 호출 안내: 콜봇이 기능(조회·발급)을 부르기 시작하면 정해 둔 짧은 안내를 먼저 들려준다(체감 지연 줄이기).
    # 기본은 끔(전화기 화면에서 통화마다 켠다).
    filler: bool = field(default_factory=lambda: _bool("VOICE_FILLER", False))
    filler_text: str = field(default_factory=lambda: _env("VOICE_FILLER_TEXT", "확인해 보겠습니다. 잠시만 기다려 주세요."))
    # 목소리 인증(보조 인증). VOICE_ID_URL 을 비우면 전화기 화면에 목소리 인증 칸이 나오지 않는다.
    voice_id_url: str = field(default_factory=lambda: _env("VOICE_ID_URL").rstrip("/"))
    mock_api_url: str = field(default_factory=lambda: _env("MOCK_API_URL", "http://mock-api:8000").rstrip("/"))
    voice_auth_token: str = field(default_factory=lambda: _env("VOICE_AUTH_TOKEN"))
    # 본인 확인 때 따라 말하게 하는 것: phrase(숫자·낱말·문장을 섞은 무작위 문장) | digits(무작위 숫자 5개) | free(아무 말)
    voice_auth_challenge: str = field(default_factory=lambda: _env("VOICE_AUTH_CHALLENGE", "phrase"))
    voice_enroll_utterances: int = field(default_factory=lambda: _int("VOICE_ENROLL_UTTERANCES", 3))
    # 문장 하나를 말하는 시간 제한(초): 말을 시작해서 끝낼 때까지. 넘으면 등록은 실패, 본인 확인은 그 시도가 실패. 0이면 제한 없음.
    voice_enroll_max_sec: float = field(default_factory=lambda: _float("VOICE_ENROLL_MAX_SEC", 10.0))
    voice_auth_max_sec: float = field(default_factory=lambda: _float("VOICE_AUTH_MAX_SEC", 6.0))
    # 등록·확인 문장을 듣는 동안의 발화 끝 판단: 턴 모델을 쓰지 않고 이만큼 조용해야 끝으로 본다
    # (숫자·낱말 사이에서 잠깐 쉬어도 끊기지 않게 보통 통화보다 길게 둔다).
    voice_capture_silence_ms: int = field(default_factory=lambda: _int("VOICE_CAPTURE_SILENCE_MS", 1500))
    voice_capture_max_ms: int = field(default_factory=lambda: _int("VOICE_CAPTURE_MAX_MS", 15000))
    voice_min_speech_ms: int = field(default_factory=lambda: _int("VOICE_MIN_SPEECH_MS", 800))     # 이보다 짧으면 다시 말하게 한다
    # 받아 적은 말과 시킨 문장의 일치도(0~1) 기준. 확인은 엄격하게, 등록은 느슨하게(0이면 등록 때는 보지 않는다).
    voice_auth_text_match: float = field(default_factory=lambda: _float("VOICE_AUTH_TEXT_MATCH", 0.75))
    voice_enroll_text_match: float = field(default_factory=lambda: _float("VOICE_ENROLL_TEXT_MATCH", 0.5))
    # 목소리 점수는 넘었는데 문장이 다르게 들렸을 때 새 문장으로 자동으로 다시 시키는 횟수
    voice_auth_retries: int = field(default_factory=lambda: _int("VOICE_AUTH_RETRIES", 2))
    # 한 통화에서 목소리 인증에 이만큼 실패하면 그 통화에서는 더 받지 않는다(인증번호로 안내)
    voice_auth_max_fails: int = field(default_factory=lambda: _int("VOICE_AUTH_MAX_FAILS", 3))
    voice_capture_idle_sec: float = field(default_factory=lambda: _float("VOICE_CAPTURE_IDLE_SEC", 20.0))   # 답이 없으면 그만둔다
    voice_prompt_wait_sec: float = field(default_factory=lambda: _float("VOICE_PROMPT_WAIT_SEC", 6.0))     # 안내 재생이 끝났다는 알림을 기다리는 여유
    # 본인 확인 문장을 받아 적을 때 STT에 주는 귀띔(숫자를 한글로 한 글자씩 적게). 시킨 문장 자체는 주지 않는다. 비우면 끈다.
    # 등록 문장을 받아 적을 때는 시킨 문장을 귀띔으로 준다(본인 확인이 끝난 통화이고, 읽었는지만 대강 보는 것이라 괜찮다).
    voice_stt_prompt: str = field(default_factory=lambda: _env("VOICE_AUTH_STT_PROMPT", "영, 일, 이, 삼, 사, 오, 육, 칠, 팔, 구."))
    # 따라 말할 문장을 새봄이가 읽는 방식. 숫자를 하나씩 따로 합성해 사이를 띄운다(쉼표로 이어 한 번에 합성하면
    # 합성기가 쉬지 않고 빨리 읽어 뭉개지거나 빠진다). false면 예전처럼 문장째 합성한다(빠르기만 늦춘다).
    voice_prompt_tokens: bool = field(default_factory=lambda: _bool("VOICE_PROMPT_TOKENS", True))
    voice_prompt_speed: float = field(default_factory=lambda: _float("VOICE_PROMPT_SPEED", 0.9))     # 따라 말할 문장의 말 빠르기
    voice_prompt_gap_ms: int = field(default_factory=lambda: _int("VOICE_PROMPT_GAP_MS", 280))       # 숫자와 숫자 사이의 쉼
    # 보통 발화(콜봇에 보낼 말)를 받아 적을 때 STT에 주는 귀띔. 기본은 없음. 예: "행정복지센터 민원 상담. 주민등록등본, 인증번호."
    # VOICE_STT_HINT_NAMES=true 면 주민 이름도 귀띔에 넣는다(받아쓰기가 이름을 비슷한 다른 이름으로 적는 일이 줄어든다.
    # 주민이 수십 명인 테스트베드라서 되는 방법이다).
    voice_stt_hint: str = field(default_factory=lambda: _env("VOICE_STT_HINT"))
    voice_stt_hint_names: bool = field(default_factory=lambda: _bool("VOICE_STT_HINT_NAMES", False))
    # 통화 WebSocket을 열 수 있는 웹 페이지 출처. 비우면 이 게이트웨이가 낸 전화기 화면(같은 호스트:포트)만 받는다.
    allowed_origins: tuple = field(default_factory=lambda: tuple(
        o.strip().rstrip("/") for o in _env("VOICE_ALLOWED_ORIGINS").split(",") if o.strip()))
