# 목소리 인증(보조 인증) 서비스: SpeechBrain ECAPA-TDNN 화자 임베딩 + 코사인 유사도.
# 모델은 처음에 `docker compose run --rm voiceid-pull` 로 받아 둔다(이 서비스는 바깥으로 나가지 못한다).
# CPU로 충분하다(발화 하나 대조에 수백 ms). 목소리 원본은 저장하지 않고 임베딩(192차원 숫자)만 기록 DB에 둔다.
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_TELEMETRY=1
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchaudio==2.5.1 \
 && pip install -r requirements.txt
COPY voiceid ./voiceid
EXPOSE 8000
CMD ["uvicorn", "voiceid.main:app", "--host", "0.0.0.0", "--port", "8000"]
