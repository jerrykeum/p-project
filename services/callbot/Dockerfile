# 콜봇: (음성 인식) → 탐지 분류기 → LLM + 기능 호출 → 출력 검사 → (음성 합성)
# 테스트용 콜봇(callbot-test)과 모의 콜봇(callbot)이 같은 이미지를 쓴다.
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /srv
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY callbot ./callbot
EXPOSE 8765
CMD ["python", "-m", "callbot.server"]
