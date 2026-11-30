# 한국어 음성 합성 (Supertonic 3). OpenAI 호환 /v1/audio/speech 를 낸다.
# 모델은 처음에 `docker compose run --rm tts-pull` 로 받아 둔다(이 서비스는 바깥으로 나가지 못한다).
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    SUPERTONIC_CACHE_DIR=/models
RUN pip install "supertonic[serve]==1.3.1"
RUN mkdir -p /models
VOLUME /models
EXPOSE 7788
CMD ["supertonic", "serve", "--host", "0.0.0.0", "--port", "7788", "--model", "supertonic-3"]
