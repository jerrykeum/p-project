"""단위 시험 공통 설정. 저장소 최상위에서 `python -m pytest tests` 로 돌린다(도커 불필요)."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("DATA_DIR", str(ROOT / "data"))
os.environ.pop("DATABASE_URL", None)          # 단위 시험은 메모리 저장소를 쓴다

for svc in ("mock-api", "callbot", "workers", "classifier", "stub-llm", "voice-gw", "stt", "tts", "voice-id", "rh-detectors"):
    p = str(ROOT / "services" / svc)
    if p not in sys.path:
        sys.path.insert(0, p)
