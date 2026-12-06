# 워커: init(스키마·시드 적재), 스케줄러, 시뮬레이터, 탐지기, 수정기, 평가, 리플레이, 관리 명령
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /srv
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY workers ./workers
ENTRYPOINT ["python", "-m", "workers"]
