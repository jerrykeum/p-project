# 실시간 음성 게이트웨이: 브라우저 전화기 ↔ (말소리 감지·발화 끝 판단·끼어들기·전화망 흉내) ↔ STT · 콜봇 · TTS
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /srv
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY voicegw ./voicegw
# 말소리 감지(Silero VAD)·발화 끝 판단(Smart Turn v3.2) 모델은 PyPI 패키지에 들어 있다. 꺼내 두고 패키지는 지운다.
RUN pip install --no-deps "silero-vad==6.3" "pipecat-ai==1.18.0" \
 && python -m voicegw.fetch_models /models \
 && pip uninstall -y silero-vad pipecat-ai
EXPOSE 8766
CMD ["python", "-m", "voicegw"]
