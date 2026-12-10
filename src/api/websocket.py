"""Transport-neutral WebSocket message adapter.

An actual FastAPI route can call ``handle`` after decoding its JSON metadata
and binary payload. Keeping this adapter framework-neutral makes it testable
without opening a network socket.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.phase1_ingestion.session import Phase1Session
from src.phase1_ingestion.transport import FrameValidationError


@dataclass(frozen=True, slots=True)
class ClientMessage:
    kind: str
    sequence_id: int
    capture_timestamp: float
    payload: bytes
    sample_rate: int | None = None
    channels: int | None = None
    sample_width: int | None = None
    width: int | None = None
    height: int | None = None
    codec: str = "jpeg"


async def handle(session: Phase1Session, message: ClientMessage, receive_timestamp: float) -> None:
    """Validate and route one decoded client message into a Phase 1 session."""
    if message.kind == "audio":
        if message.sample_rate is None or message.channels is None or message.sample_width is None:
            raise FrameValidationError("audio metadata is incomplete")
        await session.ingest_audio(
            sequence_id=message.sequence_id,
            capture_timestamp=message.capture_timestamp,
            receive_timestamp=receive_timestamp,
            sample_rate=message.sample_rate,
            channels=message.channels,
            sample_width=message.sample_width,
            payload=message.payload,
        )
    elif message.kind == "video":
        if message.width is None or message.height is None:
            raise FrameValidationError("video metadata is incomplete")
        await session.ingest_video(
            sequence_id=message.sequence_id,
            capture_timestamp=message.capture_timestamp,
            receive_timestamp=receive_timestamp,
            width=message.width,
            height=message.height,
            payload=message.payload,
            codec=message.codec,
        )
    else:
        raise FrameValidationError(f"unsupported message kind: {message.kind}")

