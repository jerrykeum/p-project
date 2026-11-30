# 모의 민원 API (가상 주민 데이터, 서버 권한 확인, 출력 검사)
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /srv
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY mockapi ./mockapi
EXPOSE 8000
CMD ["uvicorn", "mockapi.main:app", "--host", "0.0.0.0", "--port", "8000"]
