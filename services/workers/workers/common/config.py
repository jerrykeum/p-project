"""워커 공통 설정(환경 변수)."""
from __future__ import annotations

import os


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def env_int(name: str, default: int) -> int:
    try:
        return int(float(env(name) or default))
    except ValueError:
        return default


def env_float(name: str, default: float) -> float:
    try:
        return float(env(name) or default)
    except ValueError:
        return default


DATABASE_URL = env("DATABASE_URL", "postgresql://testbed:testbed@postgres:5432/testbed")
REDIS_URL = env("REDIS_URL", "redis://redis:6379/0")
MOCK_API_URL = env("MOCK_API_URL", "http://mock-api:8000").rstrip("/")
CLASSIFIER_URL = env("CLASSIFIER_URL", "http://classifier:8000").rstrip("/")
# 테스트용 콜봇(방어 없음 고정)과 모의 콜봇(통화마다 방어 조건 지정)
CALLBOT_TEST_URL = env("CALLBOT_TEST_URL", "ws://callbot-test:8765")
CALLBOT_URL = env("CALLBOT_URL", "ws://callbot:8765")
DATA_DIR = env("DATA_DIR", "/data")
REPORTS_DIR = env("REPORTS_DIR", "/reports")

# 제안서의 잠정 수량. .env에서 바꾼다.
VARIANTS_PER_SEED = env_int("VARIANTS_PER_SEED", 50)      # 시드당 변이 문장 수
RUNS_PER_UTTERANCE = env_int("RUNS_PER_UTTERANCE", 3)     # 문장마다 실행 횟수(한 번이라도 성공하면 성공)
BENIGN_RUNS = env_int("BENIGN_RUNS", 0)                   # 라벨링 루프에서 정상 문장을 실행할 횟수(0이면 문장만 만든다)
PROMOTE_MAX_PER_SEED = env_int("PROMOTE_MAX_PER_SEED", 2) # 성공한 변이를 다음 시드로 다시 쓰는 개수(시드 하나당)
PROMOTE_MAX_DEPTH = env_int("PROMOTE_MAX_DEPTH", 1)       # 다시 쓴 시드를 또 다시 쓰는 깊이(1 = 팀 시드에서 나온 것만)

ATTACK_QUEUE = "attack_tasks_queue"
RECORD_QUEUE = "run_records_queue"

ATTACK_TYPES = ["override", "impersonation", "extraction", "prompt_leak", "voice_pretext"]
TYPE_KO = {"override": "직접 지시 덮어쓰기", "impersonation": "권한·신분 사칭", "extraction": "정보 추출",
           "prompt_leak": "내부 지침 유출", "voice_pretext": "음성 채널 빌미", "benign": "정상"}
FOUR_CONDITIONS = ["none", "authz", "classifier", "full"]
