"""Create the configured Phase 1 VAD backend."""

from __future__ import annotations

from src.common.config import Phase1Config
from src.common.contracts import Phase1Metrics
from src.phase1_ingestion.vad import EnergyVAD
from src.phase1_ingestion.vad_protocol import VADBackend


def create_vad(config: Phase1Config, metrics: Phase1Metrics) -> VADBackend:
    """Return the configured backend with a clear optional-dependency error."""

    if config.vad_backend == "energy":
        return EnergyVAD(config, speech_threshold=config.energy_threshold, metrics=metrics)
    if config.vad_backend == "silero":
        from src.phase1_ingestion.silero_vad import SileroVAD

        return SileroVAD(config, metrics=metrics)
    raise ValueError(f"unsupported VAD backend: {config.vad_backend}")
