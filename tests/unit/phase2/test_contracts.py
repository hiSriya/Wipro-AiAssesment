"""Tests Phase 2 contracts and configuration validation.

Input: valid and invalid Phase2Config values plus VisualContext objects.
Expected output: valid values are accepted; invalid limits raise ValueError;
VisualContext preserves selected frames and accounting fields.
"""

from dataclasses import FrozenInstanceError

import pytest

from src.common.config import Phase2Config
from src.common.contracts import FrameScore, VisualContext, VisualFrame


def _frame(sequence_id: int = 1) -> VisualFrame:
    return VisualFrame(
        session_id="test",
        sequence_id=sequence_id,
        capture_timestamp=1.0,
        receive_timestamp=1.01,
        width=2,
        height=2,
        payload=b"jpeg",
    )


def test_phase2_config_has_valid_defaults() -> None:
    config = Phase2Config()

    assert config.buffer_max_frames == 64
    assert config.token_budget == 1024


@pytest.mark.parametrize(
    "kwargs",
    [
        {"buffer_max_frames": 0},
        {"normalized_width": 0},
        {"scene_change_threshold": 1.1},
        {"token_budget": 0},
    ],
)
def test_phase2_config_rejects_invalid_limits(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        Phase2Config(**kwargs)


def test_visual_context_preserves_selection_accounting() -> None:
    frame = _frame()
    context = VisualContext(
        frames=(frame,),
        scores=(FrameScore(sequence_id=1, score=1.0, reasons=("initial_frame",)),),
        estimated_token_cost=256,
        dropped_frame_count=2,
        duplicate_frame_count=1,
        selection_reasons={1: ("initial_frame",)},
    )

    assert context.frames == (frame,)
    assert context.estimated_token_cost == 256
    assert context.selection_reasons[1] == ("initial_frame",)


def test_visual_frame_is_immutable() -> None:
    with pytest.raises(FrozenInstanceError):
        _frame().width = 4  # type: ignore[misc]
