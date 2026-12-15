"""기준선 탐지기 모델 받기: docker compose run --rm rh-pull  (edge 망에서 한 번만. models 볼륨의 rh 폴더에 남는다)

받는 것(원본의 받기 작업과 같은 저장소)
  protectai/deberta-v3-base-prompt-injection-v2   인젝션 탐지 (약 740MB)
  ibm-granite/granite-guardian-hap-38m            혐오·비속어 탐지
  wajidlinux99/gibberish-text-detector            뜻 없는 글 탐지 (약 270MB)
가중치는 model.safetensors가 있으면 그것만, 없으면 pytorch_model.bin을 받는다. 그 밖에는 저장소 맨 위의 설정·토크나이저
파일(.json, .txt, .model)만 받는다. ONNX 등 쓰지 않는 파일은 받지 않는다.
받은 시점의 저장소 커밋을 모델 폴더의 revision.txt 에 적어 둔다(평가 보고서에 실린다. 원본도 버전을 고정하지 않고 받는다).
"""
from __future__ import annotations

import os
import sys

from .config import Settings

_SMALL = (".json", ".txt", ".model")          # 설정·토크나이저 파일
REVISION_FILE = "revision.txt"


def _wanted(names: set[str], weights: str) -> list[str]:
    return sorted({n for n in names if "/" not in n and n.endswith(_SMALL) and n != REVISION_FILE} | {weights})


def main() -> int:
    from huggingface_hub import HfApi, hf_hub_download
    s = Settings()
    failed = []
    for det_id, repo in s.models().items():
        dest = s.model_dir(repo)
        print(f"받는 중: {repo}  →  {dest}   ({det_id})", flush=True)
        try:
            api = HfApi()
            sha = getattr(api.model_info(repo), "sha", None)     # 파일을 모두 같은 커밋에서 받는다
            names = set(api.list_repo_files(repo, revision=sha))
            weights = "model.safetensors" if "model.safetensors" in names else "pytorch_model.bin"
            if weights not in names:
                raise RuntimeError("가중치 파일(model.safetensors / pytorch_model.bin)이 저장소에 없습니다.")
            os.makedirs(dest, exist_ok=True)
            for name in _wanted(names, weights):
                if name == weights:
                    print(f"  {name} 받는 중 … (수백 MB. 몇 분 걸릴 수 있습니다)", flush=True)
                hf_hub_download(repo_id=repo, filename=name, local_dir=dest, revision=sha)
                size = os.path.getsize(os.path.join(dest, name))
                print(f"  {name}  {size / 1e6:.1f} MB", flush=True)
            if sha:
                with open(os.path.join(dest, REVISION_FILE), "w", encoding="utf-8") as f:
                    f.write(sha + "\n")
                print(f"  커밋 {sha}", flush=True)
            other = "pytorch_model.bin" if weights == "model.safetensors" else "model.safetensors"
            if os.path.exists(os.path.join(dest, other)):
                print(f"  (참고) 예전에 받은 {other} 가 남아 있습니다.", flush=True)
        except Exception as e:                                   # noqa: BLE001
            failed.append(repo)
            print(f"실패: {repo}: {e!r}", file=sys.stderr, flush=True)
    if failed:
        print(f"받지 못한 모델: {failed}. 같은 명령을 다시 돌리면 이어서 받습니다.", file=sys.stderr)
        return 1
    print(f"완료: {s.models_dir}  (이제 docker compose up -d rh-detectors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
