"""Optional DINOv2 embedding-based Phase 2 selector."""

from __future__ import annotations

import time
from collections.abc import Callable

import cv2
import numpy as np

from src.common.config import Phase2Config
from src.common.contracts import FrameScore, Phase2Metrics, ScoredVisualFrame, VisualFrame


class DinoV2Selector:
    """Use pretrained DINOv2 embeddings for visual frame similarity."""

    def __init__(
        self,
        config: Phase2Config | None = None,
        metrics: Phase2Metrics | None = None,
        embedder: Callable[[VisualFrame], np.ndarray] | None = None,
    ) -> None:
        self.config = config or Phase2Config(visual_backend="dinov2")
        self.metrics = metrics or Phase2Metrics()
        self._embedder = embedder or self._load_embedder()

    def score_candidates(self, frames: tuple[VisualFrame, ...]) -> tuple[ScoredVisualFrame, ...]:
        self.metrics.duplicate_frames = 0
        self.metrics.selection_latency_ms = 0.0
        if not frames:
            return ()
        candidates: list[ScoredVisualFrame] = [
            ScoredVisualFrame(
                frames[0],
                FrameScore(frames[0].sequence_id, 0.5, ("initial_frame",)),
            )
        ]
        previous_embedding = self._embed(frames[0])
        previous_frame = frames[0]
        for frame in frames[1:]:
            embedding = self._embed(frame)
            similarity = float(np.dot(previous_embedding, embedding))
            if similarity >= self.config.embedding_similarity_threshold:
                self.metrics.duplicate_frames += 1
                previous_embedding = embedding
                continue
            change = max(0.0, min(1.0, 1.0 - similarity))
            reasons = ["embedding_change"]
            if (frame.capture_timestamp - previous_frame.capture_timestamp) * 1000 >= self.config.minimum_spacing_ms:
                reasons.append("minimum_time_spacing")
            candidates.append(
                ScoredVisualFrame(
                    frame,
                    FrameScore(frame.sequence_id, min(1.0, change + 0.1), tuple(reasons)),
                )
            )
            previous_embedding = embedding
            previous_frame = frame
        return tuple(candidates)

    def _embed(self, frame: VisualFrame) -> np.ndarray:
        started = time.perf_counter()
        embedding = np.asarray(self._embedder(frame), dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(embedding))
        if norm == 0.0:
            raise ValueError("DINOv2 returned a zero embedding")
        self.metrics.selection_latency_ms += (time.perf_counter() - started) * 1000
        return embedding / norm

    def _load_embedder(self) -> Callable[[VisualFrame], np.ndarray]:
        try:
            import torch
            from PIL import Image
            from transformers import AutoImageProcessor, AutoModel
        except ImportError as exc:
            raise RuntimeError(
                "DinoV2Selector requires the optional transformers, torch, and pillow dependencies"
            ) from exc
        try:
            processor = AutoImageProcessor.from_pretrained(self.config.embedding_model_name)
            model = AutoModel.from_pretrained(self.config.embedding_model_name)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load DINOv2 model '{self.config.embedding_model_name}'. "
                "Download the model weights and retry."
            ) from exc
        model.eval()

        def embed(frame: VisualFrame) -> np.ndarray:
            encoded = np.frombuffer(frame.payload, dtype=np.uint8)
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("cannot decode frame for DINOv2")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            inputs = processor(images=Image.fromarray(image), return_tensors="pt")
            with torch.inference_mode():
                output = model(**inputs).last_hidden_state[:, 0, :]
            return output.squeeze(0).cpu().numpy()

        return embed
