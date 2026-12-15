"""`python -m workers <명령> ...` — tools 서비스의 진입점."""
from __future__ import annotations

import sys

COMMANDS = {
    "init": "workers.init_db", "scheduler": "workers.scheduler", "simulator": "workers.simulator",
    "judge": "workers.judge", "fixer": "workers.fixer", "evaluator": "workers.evaluator",
    "audio": "workers.audio", "pipeline": "workers.pipeline", "replay": "workers.replay",
    "admin": "workers.admin", "chat": "workers.chat", "selftest": "workers.selftest",
    "bypass": "workers.bypass", "latency": "workers.latency", "voiceauth": "workers.voiceauth",
    "rhcheck": "workers.redhat",
}


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("사용: python -m workers <" + " | ".join(COMMANDS) + "> [옵션]")
        return 2
    import importlib
    mod = importlib.import_module(COMMANDS[sys.argv[1]])
    return int(mod.main(sys.argv[2:]) or 0)


if __name__ == "__main__":
    sys.exit(main())
