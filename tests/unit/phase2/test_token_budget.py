"""Tests Phase 2 token estimation and budget enforcement.

Input: scored visual candidates and a fixed token budget.
Expected output: selected candidates never exceed the budget, highest scores
are preferred, chronological order is restored, and dropped counts are clear.
"""

from src.common.config import Phase2Config
from src.common.contracts import FrameScore, ScoredVisualFrame, VisualFrame
from src.phase2_visual.token_budget import TokenBudgetEnforcer


def _candidate(sequence_id: int, score: float) -> ScoredVisualFrame:
    frame = VisualFrame(
        session_id="test",
        sequence_id=sequence_id,
        capture_timestamp=float(sequence_id),
        receive_timestamp=float(sequence_id),
        width=4,
        height=4,
        payload=b"frame",
    )
    return ScoredVisualFrame(
        frame=frame,
        score=FrameScore(sequence_id, score, ("test",)),
    )


def test_estimate_uses_fixed_cost_per_frame() -> None:
    enforcer = TokenBudgetEnforcer(Phase2Config(tokens_per_frame=100))

    assert enforcer.estimate(3) == 300


def test_selection_never_exceeds_budget_and_prefers_high_scores() -> None:
    enforcer = TokenBudgetEnforcer(
        Phase2Config(tokens_per_frame=100, token_budget=200)
    )

    context = enforcer.select(
        (_candidate(1, 0.2), _candidate(2, 0.9), _candidate(3, 0.7))
    )

    assert context.estimated_token_cost == 200
    assert [frame.sequence_id for frame in context.frames] == [2, 3]
    assert context.estimated_token_cost <= 200
    assert context.dropped_frame_count == 1


def test_selected_frames_are_returned_in_time_order() -> None:
    enforcer = TokenBudgetEnforcer(
        Phase2Config(tokens_per_frame=10, token_budget=20)
    )

    context = enforcer.select((_candidate(2, 0.9), _candidate(1, 0.8)))

    assert [frame.sequence_id for frame in context.frames] == [1, 2]
