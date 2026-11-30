# 스텁 LLM (GPU 없이 배관을 확인하기 위한 가짜 모델 서버 + 가짜 STT/TTS)
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /srv
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY stubllm ./stubllm
EXPOSE 8000
CMD ["uvicorn", "stubllm.main:app", "--host", "0.0.0.0", "--port", "8000"]
