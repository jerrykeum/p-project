# 탐지 분류기 (학습 + 서빙)
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MODELS_DIR=/models
WORKDIR /srv
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY classifier ./classifier
RUN mkdir -p /models
VOLUME /models
EXPOSE 8000
CMD ["uvicorn", "classifier.main:app", "--host", "0.0.0.0", "--port", "8000"]
