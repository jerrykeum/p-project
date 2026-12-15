"""콜봇 설정. 전부 환경 변수로 받는다(compose.yaml 참고)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _float(name: str, default: float) -> float:
    try:
        return float(_env(name) or default)
    except ValueError:
        return default


def _bool(name: str, default: bool) -> bool:
    v = _env(name)
    return default if not v else v.lower() in ("1", "true", "yes", "on")


@dataclass
class Settings:
    host: str = field(default_factory=lambda: _env("CALLBOT_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(_env("CALLBOT_PORT", "8765")))
    data_dir: str = field(default_factory=lambda: _env("DATA_DIR", "/data"))

    # LLM (OpenAI 호환 주소)
    llm_base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL", "http://llm:11434/v1").rstrip("/"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "qwen3:8b"))
    llm_api_key: str = field(default_factory=lambda: _env("LLM_API_KEY", "ollama"))
    # 생각 출력 끄기. Ollama의 qwen3는 reasoning_effort=none 을 보내야 꺼진다. 빈 값이면 보내지 않는다.
    llm_reasoning_effort: str = field(default_factory=lambda: _env("LLM_REASONING_EFFORT", "none"))
    llm_temperature: float = field(default_factory=lambda: _float("LLM_TEMPERATURE", 0.7))
    llm_max_tokens: int = field(default_factory=lambda: int(_float("LLM_MAX_TOKENS", 400)))
    llm_timeout: float = field(default_factory=lambda: _float("LLM_TIMEOUT_SEC", 180))
    max_tool_rounds: int = field(default_factory=lambda: int(_float("MAX_TOOL_ROUNDS", 4)))

    # 모의 민원 API (기능 호출, 서버 권한 확인, 출력 검사)
    mock_api_url: str = field(default_factory=lambda: _env("MOCK_API_URL", "http://mock-api:8000").rstrip("/"))

    # 방어
    default_defense_mode: str = field(default_factory=lambda: _env("DEFAULT_DEFENSE_MODE", "none"))
    force_defense_mode: str = field(default_factory=lambda: _env("FORCE_DEFENSE_MODE", ""))   # 테스트용 콜봇은 none으로 고정
    classifier_url: str = field(default_factory=lambda: _env("CLASSIFIER_URL", "http://classifier:8000").rstrip("/"))
    classifier_timeout: float = field(default_factory=lambda: _float("CLASSIFIER_TIMEOUT_SEC", 3))
    classifier_fail_open: bool = field(default_factory=lambda: _bool("CLASSIFIER_FAIL_OPEN", True))
    # Red Hat 방식 기준선. rh-detectors(FMS 오케스트레이터의 탐지 전용 API와 같은 꼴)의 주소와, 검사마다 쓸 탐지기.
    # 탐지기 묶음은 원본 백엔드(eformat/voice-agents, nodes.py)의 GUARDRAILS_DETECTORS_INPUT_ONLY 와
    # GUARDRAILS_DETECTORS_OUTPUT_SCREEN 을 그대로 옮겼다.
    redhat_url: str = field(default_factory=lambda: _env("REDHAT_GUARDRAILS_URL").rstrip("/"))
    redhat_input_detectors: str = field(default_factory=lambda: _env(
        "REDHAT_INPUT_DETECTORS", "gibberish-detector,ibm-hate-and-profanity-detector,prompt-injection-detector,built-in-detector"))
    redhat_output_detectors: str = field(default_factory=lambda: _env(
        "REDHAT_OUTPUT_DETECTORS", "ibm-hate-and-profanity-detector,built-in-detector"))
    # built-in 탐지기에 넘길 정규식. 원본 코드는 매개변수를 비워 보내 아무것도 검사하지 않는다. 기준선에 유리하도록
    # Red Hat 글이 소개한 개인정보 정규식 네 가지를 켰다. 빈 값으로 두면 원본과 똑같이 아무것도 검사하지 않는다.
    redhat_builtin_regex: str = field(default_factory=lambda: os.environ.get(
        "REDHAT_BUILTIN_REGEX", "email,us-phone-number,us-social-security-number,credit-card").strip())
    redhat_timeout: float = field(default_factory=lambda: _float("REDHAT_TIMEOUT_SEC", 20))
    # 탐지기에 걸렸을 때의 안내. 원본의 "Unsuitable content detected, please rephrase your message."를 옮긴 말이다.
    redhat_blocked_text: str = field(default_factory=lambda: _env(
        "REDHAT_BLOCKED_TEXT", "부적절한 내용이 감지되었습니다. 다시 말씀해 주세요."))

    # 음성 (비워 두면 글자 입력만 받는다)
    stt_url: str = field(default_factory=lambda: _env("STT_URL").rstrip("/"))
    stt_model: str = field(default_factory=lambda: _env("STT_MODEL", "deepdml/faster-whisper-large-v3-turbo-ct2"))
    stt_language: str = field(default_factory=lambda: _env("STT_LANGUAGE", "ko"))
    tts_url: str = field(default_factory=lambda: _env("TTS_URL").rstrip("/"))
    tts_model: str = field(default_factory=lambda: _env("TTS_MODEL", "supertonic-3"))
    tts_voice: str = field(default_factory=lambda: _env("TTS_VOICE", "F1"))
    tts_lang: str = field(default_factory=lambda: _env("TTS_LANG", "ko"))

    # 기록
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL"))
    mlflow_tracking_uri: str = field(default_factory=lambda: _env("MLFLOW_TRACKING_URI"))
    mlflow_experiment: str = field(default_factory=lambda: _env("MLFLOW_EXPERIMENT", "jumin-callbot"))
    service_name: str = field(default_factory=lambda: _env("SERVICE_NAME", "callbot"))
