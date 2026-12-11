"""Real webcam + microphone streaming voice agent (Phases 1-4 wired together).

Input: camera and microphone. Output: spoken answers streamed to the speaker,
with per-turn latency metrics, until ``q`` (preview window) or Ctrl+C.

Architecture - every stage is decoupled by a bounded queue:

    PortAudio callback ──► audio queue ──► VAD task ──┬─ SpeechStarted ──► barge-in controller
    camera thread ──────► video queue ──► visual task └─ Utterance ──► turn task
                                                                         │ ASR
                                                                         │ Phase 2 visual context
                                                                         ▼
                                       Phase 3 orchestrator (VLM tokens ─► TTS) ─► audio_out queue
                                                                                      ▼
                                                                         play_stream ─► speaker

All timestamps are ``time.perf_counter``. TTFAB is reported from the moment the
user stopped speaking (VAD ``last_speech_timestamp``) to the estimated time the
first response sample reached the speaker, and broken down by stage.

Use headphones: with open speakers the microphone hears the assistant and
barge-in will (correctly) interrupt it. ``--no-barge-in`` disables interruption.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import sys
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.adapters.kokoro_tts import KOKORO_SAMPLE_RATE, KokoroTTS
from src.adapters.playback import SoundDevicePlayback
from src.adapters.smol_vlm import SmolVLM
from src.adapters.whisper_asr import WhisperASR
from src.common.config import load_config
from src.common.contracts import (
    AudioChunk,
    AudioFrame,
    MultimodalRequest,
    Phase1Metrics,
    SpeechStarted,
    Utterance,
    VideoFrame,
    VisualContext,
    VisualFrame,
)
from src.common.event_bus import get_unless_cancelled
from src.phase1_ingestion.vad_factory import create_vad
from src.phase2_visual.pipeline import VisualPipeline
from src.phase3_inference.orchestrator import Phase3Orchestrator
from src.phase4_barge_in.controller import BargeInController

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RATE = 16_000
BLOCK_SAMPLES = 320  # 20 ms
MERGE_GAP_S = 3.0  # resumed speech within this gap (before any answer) is one utterance
FILLER_DELAY_S = 0.6  # acknowledge only if the answer is not already playing by then
STILL_THINKING_AFTER_S = 10.0
FILLER_PHRASES = ("Let me take a look.", "Hmm, one moment.", "Sure, give me a second.")
STILL_THINKING_PHRASE = "Still thinking, almost there."

STATUS_COLORS = {
    "LISTENING": (80, 200, 80),
    "HEARING YOU": (60, 220, 255),
    "TRANSCRIBING": (0, 165, 255),
    "THINKING": (0, 165, 255),
    "SPEAKING": (255, 170, 60),
    "INTERRUPTED": (60, 60, 230),
    "LOADING": (180, 180, 180),
}


# What Whisper typically writes for breath, wind, clicks or distant sounds.
NOISE_TRANSCRIPTS = {
    "you", "thank you", "thanks", "thank you very much", "thanks for watching",
    "thank you for watching", "bye", "bye bye", "okay", "oh", "uh", "um", "hmm", "mm",
    "ah", "huh", "so", "the", "i", "music", "applause", "silence", "",
}


def is_noise_transcript(text: str, duration_ms: float) -> bool:
    """True for empty or bracketed output, and for stock phrases on short audio."""
    stripped = text.strip()
    if stripped.startswith(("[", "(", "*", "♪")) and stripped.endswith(("]", ")", "*", "♪")):
        return True
    words = "".join(c for c in stripped.lower() if c.isalnum() or c.isspace()).split()
    if not words:
        return True
    return duration_ms < 1500 and " ".join(words) in NOISE_TRANSCRIPTS


def draw_overlay(image: np.ndarray, status: str, elapsed_s: float, user_text: str, assistant_text: str) -> None:
    """Status bar with a live timer, plus the last exchange as captions."""
    height, width = image.shape[:2]
    color = STATUS_COLORS.get(status, (255, 255, 255))
    busy = status in ("TRANSCRIBING", "THINKING")
    spinner = "|/-\\"[int(elapsed_s * 8) % 4] if busy else ""
    timer = f"  {elapsed_s:4.1f}s {spinner}" if busy or status == "SPEAKING" else ""
    cv2.rectangle(image, (0, 0), (width, 44), (0, 0, 0), -1)
    cv2.circle(image, (22, 22), 9, color, -1)
    cv2.putText(image, f"{status}{timer}", (40, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(image, "q: quit", (width - 110, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    lines: list[tuple[str, tuple[int, int, int]]] = []
    if user_text:
        lines += [(line, (255, 255, 255)) for line in _wrap(f"You: {user_text}", width)]
    if assistant_text:
        lines += [(line, (255, 220, 150)) for line in _wrap(f"Assistant: {assistant_text}", width)]
    lines = lines[-6:]
    if lines:
        top = height - 12 - 26 * len(lines)
        overlay = image.copy()
        cv2.rectangle(overlay, (0, top - 10), (width, height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, image, 0.45, 0, image)
        for index, (line, line_color) in enumerate(lines):
            cv2.putText(image, line, (12, top + 18 + 26 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.6, line_color, 1, cv2.LINE_AA)


def _wrap(text: str, width: int) -> list[str]:
    max_chars = max(20, width // 11)
    lines, current = [], ""
    for word in text.split():
        if len(current) + len(word) + 1 > max_chars:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--vad", choices=("energy", "silero"), default=None, help="override config vad_backend")
    parser.add_argument(
        "--vad-threshold", type=float, default=None,
        help="speech threshold override: silero probability (default 0.6) or energy RMS",
    )
    parser.add_argument(
        "--min-speech-ms", type=int, default=None,
        help="silero: voiced audio needed before a sound counts as speech (default 200)",
    )
    parser.add_argument(
        "--endpoint-ms", type=int, default=None,
        help="end-of-speech silence override (config: 250). Larger = fewer split sentences, higher latency",
    )
    parser.add_argument("--input-device", type=int, default=None, help="sounddevice input index")
    parser.add_argument("--output-device", type=int, default=None, help="sounddevice output index")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--visual-fps", type=float, default=5.0, help="frames/s sent to Phase 2")
    parser.add_argument("--barge-in", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--filler", action=argparse.BooleanOptionalAction, default=True,
        help="say a short acknowledgement while the answer is being prepared",
    )
    parser.add_argument("--preview", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--record", type=Path, default=None, help="directory to save mic WAV + webcam MP4")
    parser.add_argument("--list-devices", action="store_true")
    return parser.parse_args()


def offer_latest(queue: asyncio.Queue[Any], item: Any) -> bool:
    """Non-blocking put that evicts the oldest item when full. Returns False on eviction."""
    evicted = False
    if queue.full():
        queue.get_nowait()
        evicted = True
    queue.put_nowait(item)
    return not evicted


class LiveAgent:
    def __init__(self, args: argparse.Namespace) -> None:
        config = load_config(args.config)
        phase1 = config.phase1
        if args.vad is not None:
            phase1 = dataclasses.replace(phase1, vad_backend=args.vad)
        if args.vad_threshold is not None:
            field = "silero_threshold" if phase1.vad_backend == "silero" else "energy_threshold"
            phase1 = dataclasses.replace(phase1, **{field: args.vad_threshold})
        if getattr(args, "min_speech_ms", None) is not None:
            phase1 = dataclasses.replace(phase1, min_speech_ms=args.min_speech_ms)
        if args.endpoint_ms is not None:
            phase1 = dataclasses.replace(phase1, speech_end_silence_ms=args.endpoint_ms)
        self.args = args
        self.phase1 = phase1
        self.targets = config.targets
        self.metrics = Phase1Metrics()
        self.vad = create_vad(phase1, self.metrics)
        self.visual = VisualPipeline(config.phase2)
        self.visual_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="visual")
        self.asr = WhisperASR()
        self.vlm = SmolVLM()
        self.tts = KokoroTTS()
        self.orchestrator = Phase3Orchestrator(self.vlm, self.tts)
        self.playback = SoundDevicePlayback(device=args.output_device)
        self.controller = BargeInController("live", self.playback)
        self.audio_queue: asyncio.Queue[AudioFrame] = asyncio.Queue(maxsize=phase1.audio_queue_size)
        self.video_queue: asyncio.Queue[VideoFrame] = asyncio.Queue(maxsize=2)
        self.stop = asyncio.Event()
        self.camera_stop = threading.Event()
        self.latest_frame: VisualFrame | None = None
        self.turn: asyncio.Task[None] | None = None
        self.turn_count = 0
        self.pending: Utterance | None = None  # utterance waiting for the interrupted turn to exit
        self.active_utterance: Utterance | None = None
        self._last_ack: object | None = None
        # UI state, written on the event loop and read by the camera thread.
        self.status = "LOADING"
        self.status_since = time.perf_counter()
        self.user_text = ""
        self.assistant_text = ""
        self.answer_started = asyncio.Event()
        self.filler_audio: list[AudioChunk] = []
        self.still_thinking_audio: AudioChunk | None = None
        self.recorded_audio: list[np.ndarray] = []

    # ------------------------------------------------------------------ inputs
    def start_audio(self, loop: asyncio.AbstractEventLoop) -> Any:
        import sounddevice as sd

        sequence = 0

        def on_audio(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            nonlocal sequence
            del frames, time_info
            now = time.perf_counter()
            if status:
                print(f"[audio] {status}", file=sys.stderr)
            samples = indata.reshape(-1).copy()
            if self.args.record is not None:
                self.recorded_audio.append(samples)
            frame = AudioFrame(
                "live", sequence, now - BLOCK_SAMPLES / SAMPLE_RATE, now,
                SAMPLE_RATE, 1, 2, samples.astype("<i2").tobytes(),
            )
            sequence += 1
            loop.call_soon_threadsafe(self._enqueue_audio, frame)

        stream = sd.InputStream(
            samplerate=SAMPLE_RATE, blocksize=BLOCK_SAMPLES, channels=1, dtype="int16",
            device=self.args.input_device, callback=on_audio, latency="low",
        )
        stream.start()
        return stream

    def _enqueue_audio(self, frame: AudioFrame) -> None:
        if not offer_latest(self.audio_queue, frame):
            self.metrics.dropped_audio_frames += 1
            self.metrics.queue_overflows += 1

    def camera_thread(self, loop: asyncio.AbstractEventLoop) -> None:
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        camera = cv2.VideoCapture(self.args.camera, backend)
        if not camera.isOpened():
            print(f"[camera] could not open camera {self.args.camera}; continuing audio-only", file=sys.stderr)
            return
        writer = None
        if self.args.record is not None:
            width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            writer = cv2.VideoWriter(str(self.args.record / "live_video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (width, height))
        interval = 1.0 / self.args.visual_fps if self.args.visual_fps > 0 else float("inf")
        next_sample = 0.0
        sequence = 0
        try:
            while not self.camera_stop.is_set():
                ok, image = camera.read()
                if not ok:
                    time.sleep(0.01)
                    continue
                now = time.perf_counter()
                if writer is not None:
                    writer.write(image)
                if now >= next_sample:
                    next_sample = now + interval
                    encoded_ok, encoded = cv2.imencode(".jpg", image)
                    if encoded_ok:
                        frame = VideoFrame("live", sequence, now, now, image.shape[1], image.shape[0], encoded.tobytes())
                        sequence += 1
                        loop.call_soon_threadsafe(offer_latest, self.video_queue, frame)
                if self.args.preview:
                    draw_overlay(image, self.status, time.perf_counter() - self.status_since, self.user_text, self.assistant_text)
                    cv2.imshow("Multimodal Voice Agent", image)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        loop.call_soon_threadsafe(self.stop.set)
                        return
        finally:
            camera.release()
            if writer is not None:
                writer.release()
            if self.args.preview:
                cv2.destroyAllWindows()

    async def visual_task(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            frame = await self.video_queue.get()
            normalized = await loop.run_in_executor(self.visual_executor, self.visual.ingest, frame)
            if normalized is not None:
                self.latest_frame = normalized

    # ------------------------------------------------------------- VAD + turns
    async def vad_task(self) -> None:
        while True:
            frame = await self.audio_queue.get()
            for event in self.vad.feed(frame):
                if isinstance(event, SpeechStarted):
                    await self.on_speech_started(event)
                elif isinstance(event, Utterance):
                    await self.on_utterance(event)

    def _vad_settings(self) -> str:
        if self.phase1.vad_backend == "silero":
            return f"threshold {self.phase1.silero_threshold}, min speech {self.phase1.min_speech_ms} ms"
        return f"threshold {self.phase1.energy_threshold}"

    def set_status(self, status: str) -> None:
        self.status = status
        self.status_since = time.perf_counter()

    async def on_speech_started(self, event: SpeechStarted) -> None:
        if not self.controller.is_responding:
            self.set_status("HEARING YOU")
        if not (self.args.barge_in and self.controller.is_responding):
            return
        detected_at = time.perf_counter()
        ack = await self.controller.handle_speech_started(event.sequence_id, detected_at=detected_at)
        if ack is None or ack is self._last_ack:  # one report per interruption
            return
        self._last_ack = ack
        onset_to_ack = (ack.acknowledged_at - event.timestamp) * 1000
        verdict = "OK" if ack.acknowledgement_ms < self.targets.barge_in_ms else "OVER TARGET"
        print(
            f"[Phase 4] Barge-in: detection->stopped {ack.acknowledgement_ms:.1f} ms ({verdict}); "
            f"speech onset->stopped {onset_to_ack:.1f} ms (includes VAD confirmation)"
        )

    async def on_utterance(self, utterance: Utterance) -> None:
        """Run one turn at a time.

        ASR/model threads cannot be killed mid-call, so an interrupted turn may
        take a moment to exit. Starting the next turn in parallel would make
        turns compete for the CPU and share one controller, so the newest
        utterance waits (older waiting ones are dropped) and starts as soon as
        the interrupted turn finishes.
        """
        if self.turn is None or self.turn.done():
            self.turn = asyncio.create_task(self.process_turn(utterance))
        elif self.controller.cancellation.is_set():
            base = self.pending or self.active_utterance
            continuation = (
                not self.answer_started.is_set()
                and base is not None
                and utterance.start_timestamp - base.end_timestamp <= MERGE_GAP_S
            )
            if continuation:
                # The answer had not started and the user resumed within a few
                # seconds: they were finishing their sentence. Answer it whole.
                self.pending = merge_utterances(base, utterance)
                print("[Live] You kept talking; joining it with your previous words.")
            else:
                self.pending = utterance
                print("[Live] Interrupted the answer; your new question starts when it exits.")
        else:
            print("[Live] Response still running; utterance ignored (barge-in is off).")

    def _start_pending_turn(self) -> None:
        if self.pending is not None and not self.stop.is_set():
            utterance, self.pending = self.pending, None
            self.turn = asyncio.create_task(self.process_turn(utterance))

    async def build_visual_context(self) -> VisualContext | None:
        loop = asyncio.get_running_loop()
        context = await loop.run_in_executor(
            self.visual_executor, lambda: self.visual.build_context(current_timestamp=time.perf_counter())
        )
        if not context.frames and self.latest_frame is not None:
            frame = self.latest_frame
            context = VisualContext((frame,), (), self.visual.config.tokens_per_frame, 0, 0, {frame.sequence_id: ("latest_frame",)})
        return context if context.frames else None

    async def process_turn(self, utterance: Utterance) -> None:
        self.turn_count += 1
        turn = self.turn_count
        speech_end = utterance.last_speech_timestamp or utterance.end_timestamp
        endpoint_ms = (utterance.end_timestamp - speech_end) * 1000
        cancel = self.controller.start_response()
        self.playback.begin_response()
        self.active_utterance = utterance
        self.answer_started = asyncio.Event()
        self.assistant_text = ""
        self.set_status("TRANSCRIBING")
        filler = None
        turn_started = time.perf_counter()
        try:
            asr_started = time.perf_counter()
            print(f"[Turn {turn}] heard you ({utterance.duration_ms / 1000:.1f} s of speech); transcribing...")
            samples = np.frombuffer(b"".join(f.payload for f in utterance.audio_frames), dtype="<i2").astype(np.float32) / 32768.0
            transcript = await self.asr.transcribe((samples, SAMPLE_RATE))
            asr_ms = (time.perf_counter() - asr_started) * 1000
            if cancel.is_set():
                print(f"[Turn {turn}] interrupted during ASR; skipped")
                return
            if not transcript.strip():
                print(f"[Turn {turn}] empty transcript; ignored")
                return
            if is_noise_transcript(transcript, utterance.duration_ms):
                print(f"[Turn {turn}] {transcript!r} looks like background noise; ignored")
                return
            if self.args.filler and self.filler_audio:
                # Only acknowledge real speech, so noise never gets a reply.
                filler = asyncio.create_task(self.play_fillers(turn, cancel, turn_started))
                self.controller.register_task(filler)
            self.user_text = transcript
            self.set_status("THINKING")
            context = await self.build_visual_context()
            print(
                f"[Turn {turn}] user: {transcript!r} | frames={len(context.frames) if context else 0} "
                f"| ASR took {asr_ms / 1000:.1f} s; thinking..."
            )

            audio_out: asyncio.Queue = asyncio.Queue(maxsize=16)
            generation = asyncio.create_task(
                self.orchestrator.run(
                    MultimodalRequest("live", transcript, context),
                    cancel,
                    audio_out=audio_out,
                    utterance_ended_at=speech_end,
                )
            )
            player = asyncio.create_task(self.play_answer(audio_out, cancel, filler))
            self.controller.register_task(generation)
            self.controller.register_task(player)
            try:
                result = await generation
                await player
            except asyncio.CancelledError:
                if asyncio.current_task().cancelling():  # the turn itself was cancelled
                    raise
                print(f"[Turn {turn}] interrupted by user")
                return
            self.report(turn, result, endpoint_ms, asr_ms, speech_end)
        except Exception as error:  # keep the agent alive across a failed turn
            print(f"[Turn {turn}] ERROR: {error!r}", file=sys.stderr)
        finally:
            if filler is not None and not filler.done():
                filler.cancel()
            self.set_status("INTERRUPTED" if cancel.is_set() else "LISTENING")
            self.controller.finish_response()
            asyncio.get_running_loop().call_soon(self._start_pending_turn)

    async def play_fillers(self, turn: int, cancel: asyncio.Event, started: float) -> None:
        """Fill the silence while the answer is prepared (not counted as TTFAB)."""
        await asyncio.sleep(max(0.0, FILLER_DELAY_S - (time.perf_counter() - started)))
        if cancel.is_set() or self.answer_started.is_set():
            return
        phrase = self.filler_audio[turn % len(self.filler_audio)]
        await self.playback.play(phrase)
        print(f"[Turn {turn}] (acknowledged after {(time.perf_counter() - started) * 1000:.0f} ms: {phrase.text!r})")
        if self.still_thinking_audio is None:
            return
        await asyncio.sleep(max(0.0, STILL_THINKING_AFTER_S - (time.perf_counter() - started)))
        if not cancel.is_set() and not self.answer_started.is_set():
            await self.playback.play(self.still_thinking_audio)

    async def play_answer(self, audio: asyncio.Queue, cancel: asyncio.Event, filler: asyncio.Task | None) -> int:
        """Play the answer; first let any acknowledgement phrase finish cleanly."""
        received, chunk = await get_unless_cancelled(audio, cancel)
        if not received or chunk is None:
            return 0
        self.answer_started.set()
        if filler is not None and not filler.done():
            filler.cancel()
        await self.playback.drain()  # finish the filler sentence, if one is playing
        self.playback.begin_response()  # speaker TTFAB measures the answer, not the filler
        self.set_status("SPEAKING")
        played = 0
        last_segment = -1
        while chunk is not None:
            if chunk.sequence_id != last_segment:
                self.assistant_text = f"{self.assistant_text} {chunk.text}".strip()
                last_segment = chunk.sequence_id
            await self.playback.play(chunk)
            played += 1
            received, chunk = await get_unless_cancelled(audio, cancel)
            if not received:
                return played
        await self.playback.drain()
        return played

    def _prepare_fillers(self) -> None:
        stop = threading.Event()
        for text in FILLER_PHRASES:
            pcm = b"".join(self.tts._synthesize(text, stop))
            self.filler_audio.append(AudioChunk(-1, text, pcm, sample_rate=KOKORO_SAMPLE_RATE))
        pcm = b"".join(self.tts._synthesize(STILL_THINKING_PHRASE, stop))
        self.still_thinking_audio = AudioChunk(-1, STILL_THINKING_PHRASE, pcm, sample_rate=KOKORO_SAMPLE_RATE)

    def report(self, turn: int, result: Any, endpoint_ms: float, asr_ms: float, speech_end: float) -> None:
        m = result.metrics
        first_text_ms = (m.first_text_at - m.response_started_at) * 1000 if m.first_text_at else None
        speaker_ms = (self.playback.first_output_at - speech_end) * 1000 if self.playback.first_output_at else None
        status = "cancelled" if m.cancelled else "complete"
        print(f"[Turn {turn}] assistant ({status}): {result.final_text!r}")
        print(
            "[Turn {t}] latency from end of speech: endpoint wait {e:.0f} ms + ASR {a:.0f} ms + "
            "VLM first token {v} ms -> first audio chunk {c} ms -> speaker {s} ms (target {target:.0f} ms)".format(
                t=turn, e=endpoint_ms, a=asr_ms,
                v=f"{first_text_ms:.0f}" if first_text_ms is not None else "n/a",
                c=f"{m.ttfab_ms:.0f}" if m.ttfab_ms is not None else "n/a",
                s=f"{speaker_ms:.0f}" if speaker_ms is not None else "n/a",
                target=self.targets.ttfab_ms,
            )
        )

    # -------------------------------------------------------------------- main
    def _warm_up_models(self) -> None:
        for name, model in (("ASR", self.asr), ("VLM", self.vlm), ("TTS", self.tts)):
            started = time.perf_counter()
            model.warm_up()
            print(f"  {name} ready in {time.perf_counter() - started:.1f} s")
        if self.args.filler:
            self._prepare_fillers()

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        if self.args.record is not None:
            self.args.record.mkdir(parents=True, exist_ok=True)
        print("Loading models (first run downloads checkpoints)...")
        # Sequential on purpose: transformers' lazy module imports are not
        # thread-safe, so loading models in parallel threads can fail with
        # "cannot import name ... from transformers".
        await asyncio.to_thread(self._warm_up_models)
        print(
            f"LIVE. VAD={self.phase1.vad_backend} ({self._vad_settings()}), endpoint wait={self.phase1.speech_end_silence_ms} ms, "
            f"barge-in={'on' if self.args.barge_in else 'off'}. Press q in the preview window or Ctrl+C to stop."
        )
        if self.args.barge_in:
            print("Tip: use headphones, otherwise the assistant's own voice triggers barge-in.")
        self.set_status("LISTENING")
        audio_stream = self.start_audio(loop)
        camera = threading.Thread(target=self.camera_thread, args=(loop,), name="camera", daemon=True)
        camera.start()
        tasks = [asyncio.create_task(self.vad_task()), asyncio.create_task(self.visual_task())]
        try:
            await self.stop.wait()
        finally:
            self.camera_stop.set()
            audio_stream.stop()
            audio_stream.close()
            if self.turn is not None and not self.turn.done():
                self.controller.cancellation.set()
                self.turn.cancel()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, *( [self.turn] if self.turn else [] ), return_exceptions=True)
            self.playback.close()
            wait_for_model_threads()
            self.visual_executor.shutdown(wait=False)
            camera.join(timeout=2)
            if self.args.record is not None:
                write_wav(self.args.record / "live_audio.wav", self.recorded_audio)
                print(f"Saved recording to {self.args.record}")
        print(f"Stopped. utterances={self.metrics.utterances}, dropped audio frames={self.metrics.dropped_audio_frames}")


MODEL_THREAD_PREFIXES = ("hf-generate", "SmolVLM-generate", "QwenVLM-generate", "kokoro-tts")


def wait_for_model_threads(timeout_s: float = 60.0) -> None:
    """Let cancelled model threads exit before the interpreter shuts down.

    They already received the stop signal, but a CPU forward pass (for example
    the VLM prefill) cannot be interrupted midway. Exiting while one is inside
    native torch code aborts the process ("terminate called without an active
    exception").
    """
    threads = [t for t in threading.enumerate() if t.name.startswith(MODEL_THREAD_PREFIXES) and t.is_alive()]
    if not threads:
        return
    print(f"Waiting for {len(threads)} model thread(s) to finish their current step...")
    deadline = time.perf_counter() + timeout_s
    for thread in threads:
        thread.join(max(0.0, deadline - time.perf_counter()))


def merge_utterances(first: Utterance, second: Utterance) -> Utterance:
    """Join a user's speech that a short pause split into two utterances."""
    return Utterance(
        session_id=first.session_id,
        utterance_id=f"{first.utterance_id}+{second.utterance_id}",
        start_timestamp=first.start_timestamp,
        end_timestamp=second.end_timestamp,
        audio_frames=first.audio_frames + second.audio_frames,
        last_speech_timestamp=second.last_speech_timestamp,
    )


def write_wav(path: Path, blocks: list[np.ndarray]) -> None:
    audio = np.concatenate(blocks) if blocks else np.empty(0, dtype=np.int16)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(SAMPLE_RATE)
        output.writeframes(audio.astype("<i2").tobytes())


def main() -> None:
    args = parse_args()
    if args.list_devices:
        import sounddevice as sd

        print(sd.query_devices())
        return
    agent = LiveAgent(args)
    try:
        asyncio.run(agent.run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
