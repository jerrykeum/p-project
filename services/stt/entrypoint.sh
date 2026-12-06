#!/bin/sh
# GPU 빌드(CUDA=1)라면 pip로 설치한 NVIDIA 라이브러리(cuBLAS·cuDNN 등) 폴더를 라이브러리 경로에 넣는다.
# [주 PC 수정] 예전에는 nvidia.cublas.lib.__file__ 로 폴더를 찾았다(faster-whisper 안내의 방법). 요즘 휠은 lib 폴더에
# __init__.py가 없어 __file__ 이 None이고, 그 오류가 2>/dev/null 에 가려져 경로가 빈 채로 떴다. 그래서 첫 받아쓰기에서
# "Library libcublas.so.12 is not found or cannot be loaded" 가 났다. site-packages/nvidia/*/lib 폴더를 직접 찾는다.
LIBS=$(python -c 'import glob, os, sysconfig
paths = sysconfig.get_paths()
dirs = []
for base in dict.fromkeys([paths["purelib"], paths["platlib"]]):
    dirs += sorted(d for d in glob.glob(os.path.join(base, "nvidia", "*", "lib")) if os.path.isdir(d))
print(":".join(dirs))')
if [ -n "$LIBS" ]; then
  export LD_LIBRARY_PATH="$LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
elif [ "$STT_DEVICE" = "cuda" ]; then
  echo "stt: 경고 - STT_DEVICE=cuda 인데 cuBLAS·cuDNN 폴더를 찾지 못했습니다. compose.gpu-voice.yaml(CUDA=1)로 빌드했는지 확인하세요." >&2
fi
exec "$@"
