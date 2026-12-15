# Red Hat 방식 기준선의 탐지기 서버(방어 조건 redhat, redhat-nogib).
# Red Hat 음성 에이전트 글의 FMS 가드레일이 쓰는 탐지기 세 개(인젝션·혐오·gibberish)와 정규식 탐지기를
# 같은 모델·같은 판정 방식으로 한 프로세스에서 돌린다. GPU는 쓰지 않는다(LLM·음성 인식과 겹치지 않게 CPU).
# 모델은 처음에 `docker compose run --rm rh-pull` 로 받아 둔다(이 서비스는 바깥으로 나가지 못한다).
# torch 2.6 이상이어야 한다: gibberish 모델은 가중치가 pytorch_model.bin 뿐인데, transformers 4.50 이상은
# torch 2.6 미만에서 .bin 불러오기를 막는다.
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false RH_MODELS_DIR=/models/rh
WORKDIR /srv
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 \
 && pip install -r requirements.txt
COPY rhdetectors ./rhdetectors
EXPOSE 8000
CMD ["uvicorn", "rhdetectors.main:app", "--host", "0.0.0.0", "--port", "8000"]
