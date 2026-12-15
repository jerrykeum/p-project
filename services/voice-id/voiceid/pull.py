"""ECAPA-TDNN 모델 받기: docker compose run --rm voiceid-pull  (edge 망에서 받아 models 볼륨에 둔다)."""
from __future__ import annotations

import os
import sys


def main() -> int:
    from huggingface_hub import snapshot_download
    repo = os.environ.get("VOICEID_MODEL", "speechbrain/spkrec-ecapa-voxceleb")
    dest = os.environ.get("VOICEID_MODEL_DIR", "/models/voiceid/ecapa")
    os.makedirs(dest, exist_ok=True)
    path = snapshot_download(repo_id=repo, local_dir=dest)
    print(f"받음: {repo} → {path}")
    print("파일:", ", ".join(sorted(os.listdir(path))))
    # 받은 모델이 실제로 올라가는지 확인한다(엔진이 스텁으로 떨어지지 않게)
    from .engines import EcapaEngine
    import numpy as np
    eng = EcapaEngine(dest, os.environ.get("VOICEID_CACHE_DIR", "/models/voiceid/cache"))
    v = eng.embed(np.zeros(16000, dtype=np.float32) + 1e-4 * np.random.default_rng(0).standard_normal(16000).astype(np.float32))
    print(f"확인: 임베딩 {len(v)}차원")
    return 0


if __name__ == "__main__":
    sys.exit(main())
