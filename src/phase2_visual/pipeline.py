"""Composable Phase 2 visual buffering pipeline."""

from __future__ import annotations

from src.common.config import Phase2Config
from src.common.contracts import Phase2Metrics, VideoFrame, VisualContext, VisualFrame
from src.phase2_visual.buffer import VisualRingBuffer
from src.phase2_visual.embedding_selector import DinoV2Selector
from src.phase2_visual.selector import VisualSelector
from src.phase2_visual.token_budget import TokenBudgetEnforcer


class VisualPipeline:
    """Connect normalization, buffering, scoring, and budget enforcement."""

    def __init__(self, config: Phase2Config | None = None) -> None:
        self.config = config or Phase2Config()
        self.metrics = Phase2Metrics()
        self.buffer = VisualRingBuffer(self.config, self.metrics)
        if self.config.visual_backend == "rules":
            self.selector = VisualSelector(self.config, self.metrics)
        else:
            self.selector = DinoV2Selector(self.config, self.metrics)
        self.budget = TokenBudgetEnforcer(self.config, self.metrics)

    def ingest(self, frame: VideoFrame) -> VisualFrame | None:
        """Normalize and buffer one incoming Phase 1 video frame."""

        return self.buffer.add(frame)

    def build_context(self, *, current_timestamp: float | None = None) -> VisualContext:
        """Build a bounded, scored, budget-compliant visual context."""

        frames = self.buffer.snapshot(current_timestamp=current_timestamp)
        candidates = self.selector.score_candidates(frames)
        return self.budget.select(candidates)

