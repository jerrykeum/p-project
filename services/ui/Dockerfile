# 운영·관리 화면 (Streamlit). 빌드 문맥은 services/ 이다 — 승인·배포에 워커의 코드를 함께 쓴다.
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /srv
COPY ui/requirements.txt .
RUN pip install -r requirements.txt
COPY workers/workers ./workers
COPY ui/.streamlit ./.streamlit
COPY ui/app.py .
EXPOSE 8501
CMD ["streamlit", "run", "app.py"]
