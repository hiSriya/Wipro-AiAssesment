# Reproducible environment for tests and fake-provider benchmarks.
#   docker build -t voice-agent .
#   docker run --rm voice-agent                       # full test suite
#   docker run --rm voice-agent make bench            # benchmarks -> reports/metrics
# Real models: docker build --build-arg EXTRAS=test,vad,local_phase3 -t voice-agent-models .
# (live microphone/camera/speaker access from a container is host-specific and
# not configured here; run scripts.live_multimodal_demo on the host.)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      make libgl1 libglib2.0-0 libportaudio2 libsndfile1 espeak-ng \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ARG EXTRAS=test
COPY pyproject.toml ./
RUN pip install ".[${EXTRAS}]"

COPY . .
CMD ["python", "-m", "pytest", "-q"]
