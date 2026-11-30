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
    # Red Hat 방식 기준선(외부 탐지기). TrustyAI 탐지기 API(/api/v1/text/contents)를 내는 주소를 넣는다.
    redhat_input_url: str = field(default_factory=lambda: _env("REDHAT_INPUT_DETECTOR_URL").rstrip("/"))
    redhat_output_urls: str = field(default_factory=lambda: _env("REDHAT_OUTPUT_DETECTOR_URLS"))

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
