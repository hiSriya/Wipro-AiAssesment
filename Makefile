# Linux/macOS entry points. Windows: use make/test.ps1 (same targets).
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: help install install-models test phase1 phase2 phase3 phase4 bench bench-local live demo docker-build docker-test

help:
	@echo "install         core + test + live I/O + Silero VAD + WebRTC extras"
	@echo "install-models  real local ASR/VLM/TTS (torch, transformers, kokoro)"
	@echo "test            full pytest suite (no network, no models)"
	@echo "phase1..phase4  one phase's tests"
	@echo "bench           fake-provider TTFAB + barge-in benchmarks -> reports/metrics/"
	@echo "bench-local     TTFAB with the real local models -> reports/metrics/"
	@echo "live            webcam + microphone agent (use headphones)"
	@echo "demo            scripted end-to-end demo on the recorded capture"
	@echo "docker-build / docker-test"

install:
	$(PYTHON) -m pip install ".[test,live,vad,webrtc]"

install-models:
	$(PYTHON) -m pip install ".[local_phase3]"

test:
	$(PYTHON) -m pytest -q

phase1:
	$(PYTHON) -m pytest -q tests/unit/phase1 tests/integration/test_phase1_session_lifecycle.py

phase2:
	$(PYTHON) -m pytest -q tests/unit/phase2 tests/integration/test_phase2_pipeline.py

phase3:
	$(PYTHON) -m pytest -q tests/unit/phase3 tests/unit/common tests/integration/test_pipeline.py

phase4:
	$(PYTHON) -m pytest -q tests/unit/phase4 tests/integration/test_phase4_pipeline.py

bench:
	$(PYTHON) -m scripts.benchmark_phase3 --backend fake
	$(PYTHON) -m tests.benchmarks.benchmark_barge_in

bench-local:
	$(PYTHON) -m scripts.benchmark_phase3 --backend local

live:
	$(PYTHON) -m scripts.live_multimodal_demo

demo:
	$(PYTHON) -m scripts.run_end_to_end_demo

docker-build:
	docker build -t voice-agent .

docker-test: docker-build
	docker run --rm voice-agent
