"""설정. 값의 출처는 eformat/voice-agents(커밋 85f9031)의 guardrails 배포 파일이다.

  탐지기 이름과 모델      guardrails/detector_models.yaml, model_storage_container.yaml
  임계값 0.5, 문장 단위   guardrails/orchestrator-config.yaml (default_threshold: 0.5, chunker_id: sentence)
  안전 라벨 [0]           trustyai-explainability/guardrails-detectors 의 기본값(SAFE_LABELS)
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

PI = "prompt-injection-detector"
HAP = "ibm-hate-and-profanity-detector"
GIBBERISH = "gibberish-detector"
BUILTIN = "built-in-detector"


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _float(name: str, default: float) -> float:
    try:
        return float(_env(name) or default)
    except ValueError:
        return default


def _int(name: str, default: int) -> int:
    try:
        return int(float(_env(name) or default))
    except ValueError:
        return default


def _safe_labels() -> list:
    raw = _env("RH_SAFE_LABELS")
    if raw:
        try:
            v = json.loads(raw)
            if isinstance(v, (int, str)) and not isinstance(v, bool):
                return [v]
            if isinstance(v, list) and all(isinstance(x, (int, str)) and not isinstance(x, bool) for x in v):
                return v
        except ValueError:
            pass
    return [0]


@dataclass
class Settings:
    # hf: 실제 모델(기준선을 잴 때는 반드시 이것) / stub: 모델 없이 배관만 볼 때(판정에 의미가 없다)
    engine: str = field(default_factory=lambda: (_env("RH_ENGINE", "hf") or "hf").lower())
    models_dir: str = field(default_factory=lambda: _env("RH_MODELS_DIR", "/models/rh"))
    pi_model: str = field(default_factory=lambda: _env("RH_PI_MODEL", "protectai/deberta-v3-base-prompt-injection-v2"))
    hap_model: str = field(default_factory=lambda: _env("RH_HAP_MODEL", "ibm-granite/granite-guardian-hap-38m"))
    gibberish_model: str = field(default_factory=lambda: _env("RH_GIBBERISH_MODEL", "wajidlinux99/gibberish-text-detector"))
    threshold: float = field(default_factory=lambda: _float("RH_THRESHOLD", 0.5))
    safe_labels: list = field(default_factory=_safe_labels)
    max_length: int = field(default_factory=lambda: _int("RH_MAX_LENGTH", 512))
    chunker: str = field(default_factory=lambda: (_env("RH_CHUNKER", "sentence") or "sentence").lower())   # sentence / whole_doc
    threads: int = field(default_factory=lambda: _int("RH_THREADS", 0))      # 0이면 torch 기본값
    regex_timeout: float = field(default_factory=lambda: _float("RH_REGEX_TIMEOUT", 1.0))

    def models(self) -> dict[str, str]:
        return {GIBBERISH: self.gibberish_model, HAP: self.hap_model, PI: self.pi_model}

    def model_dir(self, repo: str) -> str:
        # 원본의 받기 작업과 같은 규칙: <모델 폴더>/<저장소 이름의 마지막 부분>
        return os.path.join(self.models_dir, os.path.basename(repo.rstrip("/")))
