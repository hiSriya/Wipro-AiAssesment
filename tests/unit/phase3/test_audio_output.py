"""Audio output path: PCM ring buffer, float->PCM16 conversion, play_stream.

Input: int16/float sample arrays and queued AudioChunks.
Expected: buffer reads are FIFO and zero-padded, clear() empties it (barge-in),
float audio is clipped and converted to little-endian int16, play_stream plays
until the end marker and stops immediately on cancel.
"""

import asyncio

import numpy as np

from src.adapters.kokoro_tts import float_audio_to_pcm16
from src.adapters.phase4_fakes import FakePlayback
from src.adapters.playback import PcmBuffer, play_stream
from src.common.contracts import AudioChunk


def test_pcm_buffer_is_fifo_and_zero_pads() -> None:
    buffer = PcmBuffer()
    buffer.write(np.array([1, 2, 3], dtype=np.int16))
    buffer.write(np.array([4, 5], dtype=np.int16))
    first, real = buffer.read(4)
    assert first.tolist() == [1, 2, 3, 4] and real == 4
    second, real = buffer.read(4)
    assert second.tolist() == [5, 0, 0, 0] and real == 1
    assert buffer.pending_samples == 0


def test_pcm_buffer_clear_discards_pending_audio() -> None:
    buffer = PcmBuffer()
    buffer.write(np.ones(480, dtype=np.int16))
    buffer.clear()
    samples, real = buffer.read(10)
    assert real == 0 and not samples.any()


def test_float_audio_to_pcm16_clips_and_scales() -> None:
    pcm = np.frombuffer(float_audio_to_pcm16(np.array([0.0, 0.5, 2.0, -2.0])), dtype="<i2")
    assert pcm.tolist() == [0, 16383, 32767, -32767]


def test_play_stream_plays_until_end_marker() -> None:
    async def run() -> tuple[int, FakePlayback]:
        queue: asyncio.Queue = asyncio.Queue()
        for index in range(3):
            queue.put_nowait(AudioChunk(index, "t", b"\x00\x00"))
        queue.put_nowait(None)
        playback = FakePlayback()
        return await play_stream(queue, playback, asyncio.Event()), playback

    played, playback = asyncio.run(run())
    assert played == 3 and len(playback.played) == 3


def test_play_stream_returns_on_cancel_while_waiting() -> None:
    async def run() -> int:
        cancel = asyncio.Event()
        task = asyncio.create_task(play_stream(asyncio.Queue(), FakePlayback(), cancel))
        await asyncio.sleep(0.01)
        cancel.set()
        return await asyncio.wait_for(task, 0.2)

    assert asyncio.run(run()) == 0
