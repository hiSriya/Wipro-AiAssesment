"""Long-running real webcam/microphone multimodal assistant demo.

Input: live camera 0 and microphone 0. Output: live phase metrics, real local
ASR/VLM/TTS responses, and speaker playback until the user presses q.
The default model path is SmolVLM + Distil-Whisper + Kokoro only.
"""

from __future__ import annotations

import asyncio
import argparse
import queue
import time
import wave
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import sounddevice as sd

from src.adapters.kokoro_tts import KokoroTTS
from src.adapters.playback import SoundDevicePlayback
from src.adapters.smol_vlm import SmolVLM
from src.adapters.whisper_asr import WhisperASR
from src.common.config import Phase1Config, Phase2Config
from src.common.contracts import AudioFrame, MultimodalRequest, Phase1Metrics, VideoFrame, VisualContext, VisualFrame
from src.phase1_ingestion.vad import EnergyVAD
from src.phase2_visual.pipeline import VisualPipeline
from src.phase3_inference.memory import ConversationMemory
from src.phase3_inference.orchestrator import Phase3Orchestrator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=None, help="sounddevice input device index")
    parser.add_argument("--vad-threshold", type=float, default=0.005, help="live energy threshold, default 0.005")
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("data/output/live_capture"))
    args = parser.parse_args()
    if args.list_devices:
        print(sd.query_devices())
        return
    input_device = args.device if args.device is not None else find_microphone_array()
    audio_queue: queue.Queue[np.ndarray] = queue.Queue()
    config = Phase1Config()
    metrics = Phase1Metrics()
    vad = EnergyVAD(config, speech_threshold=args.vad_threshold, metrics=metrics)
    visual = VisualPipeline(Phase2Config())
    asr = WhisperASR()
    vlm = SmolVLM()
    tts = KokoroTTS()
    memory = ConversationMemory()
    playback = SoundDevicePlayback()
    frame_sequence = 0
    audio_sequence = 0
    utterance_frames: list[AudioFrame] = []
    latest_frame: VisualFrame | None = None
    recorded_audio: list[np.ndarray] = []
    audio_callbacks = 0
    audio_peak = 0.0

    def on_audio(indata: np.ndarray, frames: int, callback_time: object, status: object) -> None:
        del frames, callback_time
        if status:
            print(f"[audio] {status}")
        nonlocal audio_callbacks, audio_peak
        audio_callbacks += 1
        audio_peak = max(audio_peak, float(np.max(np.abs(indata))))
        if audio_callbacks % 100 == 0:
            print(f"[audio] callbacks={audio_callbacks} peak={audio_peak:.0f} vad_required>={args.vad_threshold * 32768:.0f}")
        audio_queue.put(indata.copy().reshape(-1))

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not camera.isOpened():
        raise RuntimeError("Could not open webcam 0")
    width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    args.output.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output / "live_video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (width, height))
    if not writer.isOpened():
        camera.release()
        raise RuntimeError("Could not create live video recording")
    turn_future: Future[None] | None = None
    executor = ThreadPoolExecutor(max_workers=1)
    print("LIVE mode started. Speak naturally; press q in the webcam window to stop.")
    print("Selected real models: Distil-Whisper ASR + SmolVLM + Kokoro TTS")
    print(f"Input device: {input_device}; VAD threshold: {args.vad_threshold}")
    print("Waiting for speech; VAD needs speech plus about 500 ms of silence before processing.")
    try:
        with sd.InputStream(samplerate=16_000, blocksize=320, channels=1, dtype="int16", device=input_device, callback=on_audio):
            while True:
                ok, image = camera.read()
                if not ok:
                    continue
                encoded_ok, encoded = cv2.imencode(".jpg", image)
                if encoded_ok:
                    latest_frame = VisualFrame("live", frame_sequence, time.time(), time.time(), image.shape[1], image.shape[0], encoded.tobytes())
                    visual.ingest(VideoFrame("live", frame_sequence, time.time(), time.time(), image.shape[1], image.shape[0], encoded.tobytes()))
                    frame_sequence += 1
                writer.write(image)
                cv2.putText(image, "LIVE - q to quit", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.imshow("Multimodal Voice Agent", image)
                while not audio_queue.empty():
                    samples = audio_queue.get_nowait()
                    recorded_audio.append(samples.copy())
                    payload = samples.astype(np.int16).tobytes()
                    frame = AudioFrame("live", audio_sequence, audio_sequence * 0.02, time.time(), 16_000, 1, 2, payload)
                    audio_sequence += 1
                    events = vad.feed(frame)
                    if metrics.speech_started > metrics.speech_ended:
                        utterance_frames.append(frame)
                    for event in events:
                        if hasattr(event, "audio_frames"):
                            print("\n[Phase 1] SpeechEnded / utterance complete")
                            if turn_future is None or turn_future.done():
                                if turn_future is not None:
                                    try:
                                        turn_future.result()
                                    except Exception as exc:
                                        print(f"[ERROR] Turn failed: {exc!r}")
                                turn_future = executor.submit(
                                    lambda frames=event.audio_frames, current_frame=latest_frame: asyncio.run(
                                        process_turn(frames, current_frame, visual, asr, vlm, tts, playback, memory)
                                    )
                                )
                                print("[Live] Turn sent to background inference; webcam remains active.")
                            else:
                                print("[Live] Response still running; new utterance ignored until it completes.")
                            utterance_frames.clear()
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        camera.release()
        writer.release()
        executor.shutdown(wait=True)
        cv2.destroyAllWindows()
        sd.stop()
        write_audio(args.output / "live_audio.wav", recorded_audio)
    print(f"Stopped. Phase 1 utterances={metrics.utterances}; Phase 2 frames={visual.metrics.received_frames}")
    print(f"Saved video/audio recording to {args.output}")


def write_audio(path: Path, blocks: list[np.ndarray]) -> None:
    audio = np.concatenate(blocks) if blocks else np.empty(0, dtype=np.int16)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16_000)
        output.writeframes(audio.astype(np.int16).tobytes())


def find_microphone_array() -> int | None:
    """Prefer a Windows microphone-array input, otherwise sounddevice default."""
    devices = sd.query_devices()
    for index, device in enumerate(devices):
        name = str(device["name"]).lower()
        if "microphone array" in name and int(device["max_input_channels"]) > 0:
            return index
    default_input = sd.default.device[0]
    return int(default_input) if default_input is not None else None


async def process_turn(audio_frames: tuple[AudioFrame, ...], frame: VisualFrame | None, visual: VisualPipeline, asr: WhisperASR, vlm: SmolVLM, tts: KokoroTTS, playback: SoundDevicePlayback, memory: ConversationMemory) -> None:
    samples = np.frombuffer(b"".join(item.payload for item in audio_frames), dtype=np.int16).astype(np.float32) / 32768.0
    print("[Phase 1] Running real ASR; first turn may load the checkpoint...")
    transcript = await asr.transcribe((samples, 16_000))
    context = visual.build_context(current_timestamp=time.time())
    if frame is not None and not context.frames:
        context = VisualContext((frame,), (), 256, 0, 0, {frame.sequence_id: ("latest_live_frame",)})
    print(f"[Phase 1] ASR: {transcript!r}")
    print(f"[Phase 2] selected={len(context.frames)} buffered={visual.metrics.buffer_peak_size} tokens={context.estimated_token_cost}")
    started = time.perf_counter()
    print("[Phase 3] Running real SmolVLM and Kokoro TTS; CPU inference can take minutes...")
    result = await Phase3Orchestrator(vlm, tts, memory).run(MultimodalRequest("live", transcript, context))
    print(f"[Phase 3] VLM/TTS response: {result.final_text!r}; TTFAB={result.metrics.ttfab_ms} ms")
    for chunk in result.audio_chunks:
        await playback.play(chunk)
    print("[Phase 4] Playback completed; speak during a future response for barge-in testing.")
    print(f"[Turn] total_ms={(time.perf_counter() - started) * 1000:.1f}")


if __name__ == "__main__":
    main()
