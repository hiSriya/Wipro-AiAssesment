"""Tests VAD backend configuration and common backend selection.

Input: Phase1Config values selecting energy or Silero.
Expected output: energy creates the existing EnergyVAD; unsupported backends
are rejected before runtime; Silero remains optional until its dependency is
installed.
"""

import pytest

from src.common.config import Phase1Config
from src.common.contracts import Phase1Metrics
from src.phase1_ingestion.vad import EnergyVAD
from src.phase1_ingestion.vad_factory import create_vad


def test_energy_backend_remains_the_default() -> None:
    backend = create_vad(Phase1Config(), Phase1Metrics())

    assert isinstance(backend, EnergyVAD)


@pytest.mark.parametrize("backend_name", ["unknown", "webrtc"])
def test_unknown_backend_is_rejected(backend_name: str) -> None:
    with pytest.raises(ValueError):
        Phase1Config(vad_backend=backend_name)
