"""워커 공통 로그 설정."""
from __future__ import annotations

import logging
import os


def setup(name: str) -> logging.Logger:
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)      # 요청마다 찍히는 로그를 줄인다
    return logging.getLogger(name)
