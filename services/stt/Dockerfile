# 자체 음성 인식(STT): faster-whisper(CTranslate2). OpenAI 호환 /v1/audio/transcriptions.
# 모델은 처음에 `docker compose run --rm stt-pull` 로 받아 둔다(이 서비스는 바깥으로 나가지 못한다).
# GPU: compose.gpu-voice.yaml이 CUDA=1로 빌드한다(cuBLAS·cuDNN 9 휠을 함께 넣는다).
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}
ARG CUDA=0
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_CACHE=/models/hf HF_HUB_DISABLE_TELEMETRY=1
WORKDIR /srv
COPY requirements.txt .
RUN pip install -r requirements.txt \
 && if [ "$CUDA" = "1" ]; then pip install "nvidia-cublas-cu12" "nvidia-cudnn-cu12==9.*"; fi
COPY sttserver ./sttserver
COPY entrypoint.sh /usr/local/bin/stt-entrypoint
# 윈도에서 줄 끝이 CRLF로 바뀌어도 돌도록 고친 뒤 실행 권한을 준다
RUN sed -i "s/\r$//" /usr/local/bin/stt-entrypoint && chmod +x /usr/local/bin/stt-entrypoint && mkdir -p /models/hf
EXPOSE 8000
ENTRYPOINT ["stt-entrypoint"]
CMD ["uvicorn", "sttserver.main:app", "--host", "0.0.0.0", "--port", "8000"]
