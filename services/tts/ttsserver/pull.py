"""TTS 모델 받기: docker compose run --rm tts-pull  (edge 망에서 한 번만. 받은 모델은 tts-models 볼륨에 남는다)

기본은 supertonic 패키지가 고정해 둔 저장소·리비전(Supertone/supertonic-3의 특정 커밋)을 그대로 받는다.
원 프로젝트는 개발이 멈추고 저장소가 보관 처리됐으므로, 원 저장소에서 받을 수 없게 되면 미러를 지정한다.

    .env에 SUPERTONIC_REPO=<미러 저장소>  (리비전을 비우면 미러의 main을 받는다)

미러는 원본과 같은 파일(onnx/*, voice_styles/*)인지 확인하고 쓴다. 가중치 라이선스(OpenRAIL-M)는 미러에도 그대로 적용된다.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> int:
    from huggingface_hub import snapshot_download
    from supertonic.config import MODEL_CONFIGS
    from supertonic.loader import has_all_onnx_modules

    model = os.environ.get("SUPERTONIC_MODEL", "supertonic-3").strip()
    cfg = MODEL_CONFIGS[model]
    mirror = os.environ.get("SUPERTONIC_REPO", "").strip()
    repo = mirror or cfg["repo"]
    # 고정 리비전은 원 저장소의 커밋이라 미러에는 없다. 미러를 쓰면서 리비전을 비우면 미러의 main을 받는다.
    revision = os.environ.get("SUPERTONIC_REVISION", "").strip() or ("main" if mirror else cfg["revision"])
    dest = Path(os.environ.get("TTS_MODEL_DIR", "/models/supertonic-3"))
    dest.mkdir(parents=True, exist_ok=True)
    print(f"받는 중: {repo} @ {revision[:12]}  →  {dest}", flush=True)
    try:
        snapshot_download(repo_id=repo, revision=revision, local_dir=str(dest))
    except Exception as e:                                       # noqa: BLE001
        print(f"받지 못했습니다: {type(e).__name__}: {e}", file=sys.stderr)
        if not mirror:
            print("원 저장소에서 받을 수 없으면 .env에 SUPERTONIC_REPO=<미러 저장소>를 넣고 다시 받으세요(README 6.6).",
                  file=sys.stderr)
        return 1
    if not has_all_onnx_modules(dest):
        print("ONNX 모듈이 모두 있지 않습니다. 저장소가 맞는지 확인하세요.", file=sys.stderr)
        return 1
    voices = sorted(p.stem for p in (dest / "voice_styles").glob("*.json"))
    print(f"완료: 목소리 {voices}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
