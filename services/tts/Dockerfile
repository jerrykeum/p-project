# 자체 음성 합성(TTS): 엔진을 바꿔 끼울 수 있는 OpenAI 호환 /v1/audio/speech (기본 엔진 Supertonic 3).
# 모델은 처음에 `docker compose run --rm tts-pull` 로 받아 둔다(이 서비스는 바깥으로 나가지 못한다).
# 시험·시연용으로 TTS_ENGINE=tone 이면 모델 없이 음만 낸다.
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TTS_MODEL_DIR=/models/supertonic-3 HF_HUB_DISABLE_TELEMETRY=1
WORKDIR /srv
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY ttsserver ./ttsserver
RUN mkdir -p /models
EXPOSE 7788
CMD ["uvicorn", "ttsserver.main:app", "--host", "0.0.0.0", "--port", "7788"]
