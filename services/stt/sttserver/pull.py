"""STT 모델 받기: docker compose run --rm stt-pull  (edge 망에서 한 번만. 받은 모델은 hf-cache 볼륨에 남는다)

받는 저장소는 WHISPER_MODEL(기본 deepdml/faster-whisper-large-v3-turbo-ct2)이다. 한국어로 미세조정한 모델을
비교하려면 CTranslate2로 변환된 저장소 이름을 WHISPER_MODEL에 넣고 다시 받는다.
"""
from __future__ import annotations

import os
import sys


def main() -> int:
    from huggingface_hub import snapshot_download
    repo = os.environ.get("WHISPER_MODEL", "deepdml/faster-whisper-large-v3-turbo-ct2").strip()
    print(f"받는 중: {repo}  →  {os.environ.get('HF_HUB_CACHE', '~/.cache/huggingface/hub')}", flush=True)
    path = snapshot_download(repo_id=repo)
    need = ["model.bin", "config.json"]
    missing = [f for f in need if not os.path.exists(os.path.join(path, f))]
    if missing:
        print(f"CTranslate2 모델이 아닌 것 같습니다(없는 파일: {missing}). faster-whisper용 변환본을 받으세요.",
              file=sys.stderr)
        return 1
    print(f"완료: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
