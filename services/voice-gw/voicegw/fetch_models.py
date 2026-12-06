"""이미지를 만들 때 PyPI 패키지에 함께 든 작은 모델 두 개를 꺼내 /models에 둔다.

  silero-vad (MIT)          silero_vad/data/silero_vad.onnx                         말소리 감지
  pipecat-ai (BSD 2-Clause) pipecat/audio/turn/smart_turn/data/smart-turn-v3.2-cpu.onnx  발화 끝 판단

두 패키지는 의존성 없이(--no-deps) 설치하고, import하지 않고 파일 위치만 찾는다(torch 등이 필요 없다).
실행: python -m voicegw.fetch_models /models
"""
from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

FILES = [("silero_vad", "data/silero_vad.onnx", "silero_vad.onnx"),
         ("pipecat", "audio/turn/smart_turn/data/smart-turn-v3.2-cpu.onnx", "smart-turn-v3.2-cpu.onnx")]


def main(argv: list[str] | None = None) -> int:
    dest = Path((argv or sys.argv[1:] or ["/models"])[0])
    dest.mkdir(parents=True, exist_ok=True)
    for pkg, rel, name in FILES:
        spec = importlib.util.find_spec(pkg)
        if spec is None or not spec.submodule_search_locations:
            print(f"패키지 {pkg} 가 없습니다", file=sys.stderr)
            return 1
        src = Path(list(spec.submodule_search_locations)[0]) / rel
        if not src.exists():
            print(f"{src} 가 없습니다", file=sys.stderr)
            return 1
        shutil.copyfile(src, dest / name)
        print(f"{name}: {src.stat().st_size // 1024} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
