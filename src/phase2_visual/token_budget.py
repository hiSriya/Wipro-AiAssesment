"""Visual token-cost estimation and budget enforcement."""

from __future__ import annotations

from src.common.config import Phase2Config
from src.common.contracts import Phase2Metrics, ScoredVisualFrame, VisualContext


class TokenBudgetEnforcer:
    """Keep the highest-scoring frames within a fixed visual budget."""

    def __init__(
        self,
        config: Phase2Config | None = None,
        metrics: Phase2Metrics | None = None,
    ) -> None:
        self.config = config or Phase2Config()
        self.metrics = metrics or Phase2Metrics()

    def estimate(self, candidate_count: int) -> int:
        """Estimate cost using the configured fixed cost per normalized frame."""

        if candidate_count < 0:
            raise ValueError("candidate_count must be non-negative")
        return candidate_count * self.config.tokens_per_frame

    def select(self, candidates: tuple[ScoredVisualFrame, ...]) -> VisualContext:
        """Select candidates by score while preserving chronological output."""

        accepted: list[ScoredVisualFrame] = []
        estimated_cost = 0
        for candidate in sorted(
            candidates,
            key=lambda item: (-item.score.score, item.frame.capture_timestamp),
        ):
            next_cost = estimated_cost + self.config.tokens_per_frame
            if next_cost > self.config.token_budget:
                continue
            accepted.append(candidate)
            estimated_cost = next_cost

        accepted.sort(key=lambda item: item.frame.capture_timestamp)
        # Per-build values (see Phase2Metrics): assign, never accumulate.
        self.metrics.selected_frames = len(accepted)
        self.metrics.estimated_token_cost = estimated_cost
        dropped = len(candidates) - len(accepted)
        scores = tuple(item.score for item in accepted)
        reasons = {
            item.frame.sequence_id: item.score.reasons for item in accepted
        }
        return VisualContext(
            frames=tuple(item.frame for item in accepted),
            scores=scores,
            estimated_token_cost=estimated_cost,
            dropped_frame_count=dropped,
            duplicate_frame_count=self.metrics.duplicate_frames,
            selection_reasons=reasons,
        )

