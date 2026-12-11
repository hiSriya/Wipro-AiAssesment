# Real-Time Multimodal Voice Agent — Implementation Plan

## 1. Goal

Build an event-driven assistant that receives continuous microphone audio and webcam video, keeps useful visual context, reasons over the current conversation, and streams speech back to the user. The primary success target is **Time-To-First-Audio-Byte (TTFAB) < 500 ms after the user finishes speaking**. A second hard target is cancelling generation and playback within **150 ms of barge-in**.

## 2. End-to-end contract

**Input:** WebSocket/WebRTC audio frames, video frames, session metadata, and user utterance events.

**Processing:** ingestion → VAD/utterance segmentation → visual sampling and deduplication → multimodal reasoning → incremental TTS → playback; all stages communicate through bounded asynchronous queues.

**Output:** streamed audio chunks, optional partial transcript, assistant text, timing metrics, and structured error/cancellation events.

## 3. Phase gates

| Phase | Build | Input | Output | Exit test |
|---|---|---|---|---|
| 1 | Transport and VAD | audio/video stream | validated frames, utterance events | transport survives reconnects; VAD precision/recall is reported |
| 2 | Visual buffer | video frames | selected semantic frames + token budget | frame reduction and retention metrics are reported |
| 3 | Pipelined response | utterance + visual context | text/audio chunks | median and p95 TTFAB are reported across repeated runs |
| 4 | Barge-in and tuning | speech while playback is active | cancellation acknowledgement | cancellation completes within 150 ms |

Do not move to the next phase until the current phase has deterministic unit tests, an integration test, and a benchmark result saved under `reports/metrics/`.

## 4. Recommended implementation sequence

1. Define typed events and timestamps in `src/common/contracts.py`.
2. Implement fake adapters first so all phases can be tested without paid or remote models.
3. Implement Phase 1 with recorded fixtures and synthetic network faults.
4. Implement Phase 2 using a bounded ring buffer, motion/semantic change scoring, and a token budget.
5. Implement Phase 3 with concurrent VLM and TTS tasks and first-byte instrumentation.
6. Implement Phase 4 with a cancellation token shared by inference, TTS, and playback.
7. Replace fake adapters with production adapters behind the same interfaces.
8. Run the complete benchmark matrix and write the report/demo script.

## 5. Real interactive demo commands

Linux/macOS (Windows: `.\make\test.ps1 <target>`):

```bash
make install install-models
make live          # webcam + microphone agent; press q or Ctrl+C to stop
make bench-local   # end-of-speech TTFAB with the real models, cold and warm runs
```

The live agent prints, for each turn, the latency from the end of user speech:
the endpoint wait, ASR, the VLM's first token, the first audio chunk, and the
estimated time the audio reached the speaker. Barge-in prints
detection-to-stopped and speech-onset-to-stopped times.

## 6. Gate status (honest)

| Phase | Exit test | Status |
|---|---|---|
| 1 | transport survives reconnects; VAD precision/recall reported | VAD reported; **reconnect and network server not done** |
| 2 | frame reduction and retention reported | reduction reported; **retention needs labelled keyframes** |
| 3 | median/p95 TTFAB across repeated runs | fake: done; **real models: run `make bench-local` on a GPU** |
| 4 | cancellation within 150 ms | done against a streaming response (in-process); device-level test pending |
