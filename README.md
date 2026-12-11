# Real-Time Multimodal Voice Agent

A streaming voice assistant that watches a webcam, listens to a microphone, and
answers out loud. It is built for the challenge in
[Problem_Statement.md](./Problem_Statement.md): first audio **< 500 ms** after the
user stops speaking (TTFAB), and barge-in cancellation **< 150 ms**.

```text
mic ─► VAD ─► utterance ─► ASR ─┐
cam ─► visual buffer/selector ──┴─► VLM (token stream) ─► sentence segmenter ─► TTS (chunk stream) ─► speaker
                         speech during a response ─► barge-in controller ─► stops VLM, TTS and playback
```

Every stage runs concurrently and is connected by bounded queues. Audio is
played the moment the first sentence is synthesized, while the model is still
generating. See [ARCHITECTURE.md](./ARCHITECTURE.md) and `docs/phases/`.

## Quick start (Linux / macOS)

```bash
python3 -m venv .venv
make install          # core + tests + mic/speaker + Silero VAD + WebRTC
make test             # full suite: no network, no model downloads
make bench            # fake-provider TTFAB + barge-in benchmarks -> reports/metrics/
```

Real models (Distil-Whisper ASR, SmolVLM-256M, Kokoro-82M TTS):

```bash
make install-models
make bench-local      # TTFAB with the real models on the recorded capture
make live             # webcam + microphone agent; use headphones
```

Windows: `.\make\test.ps1 <target>` (for example `phase1`, `phase3`, `live`).
Docker: `make docker-test` builds the image and runs the suite.

## Status

| Phase | State |
|---|---|
| 1. Ingestion and VAD | Frame validation, sequence tracking, energy and Silero VAD (Silero is the configured default), WebRTC loopback script. **No network WebSocket server yet, and reconnect is not tested.** |
| 2. Visual buffering | Bounded ring buffer, perceptual-hash and scene-change selection (optional DINOv2), token budget. Semantic retention is unmeasured: there are no human keyframe labels. |
| 3. Streaming inference | VLM token streaming → sentence segmentation → per-phrase TTS streaming → playback queue. TTFAB is measured from the end of user speech. Conversation memory reaches the model. |
| 4. Barge-in | Wired into the live agent. Cancellation stops the model worker threads at the next decoding step, clears the playback buffer, and is safe under repeated or overlapping events. |

### What the numbers mean

- `reports/metrics/phase3_ttfab_fake.json`: pipeline overhead with fake
  providers. The 250 ms end-of-speech wait plus fake ASR/VLM/TTS delays give
  about 340 ms, and first audio always arrives before the response completes.
  This is **not** model latency.
- `reports/metrics/barge_in.json`: barge-in against a response that is
  actually streaming. Generation threads stop about 12 ms after detection,
  with zero stale chunks and zero duplicate acknowledgements. Excluded: the
  VAD's speech confirmation (~40 ms) and the audio device's output latency.
- `reports/metrics/phase3_ttfab_local.json` (produced by `make bench-local`)
  is the number that decides the 500 ms target. On a CPU-only machine,
  SmolVLM/Kokoro take seconds to minutes, so **the target needs a GPU** (or a
  hosted model that streams). See [TECHNOLOGY_STACK.txt](./TECHNOLOGY_STACK.txt).

### Latency budget (from the end of user speech)

| Stage | Budget | Where it is configured |
|---|---|---|
| End-of-speech wait | 250 ms | `phase1.speech_end_silence_ms` in `configs/default.yaml` |
| ASR (batch, after endpoint) | ≤ 80 ms | GPU required; streaming ASR is the next step |
| VLM first sentence | ≤ 120 ms | short prompt, few image tokens, GPU |
| TTS first chunk | ≤ 50 ms | Kokoro streams per phrase |

## Configuration

`configs/default.yaml` is loaded by `src.common.config.load_config`, and
unknown keys are rejected. No credentials are needed; nothing calls a paid API.

## Layout

See [FOLDER_STRUCTURE.txt](./FOLDER_STRUCTURE.txt). Test strategy:
[TESTING_STRATEGY.txt](./TESTING_STRATEGY.txt).
