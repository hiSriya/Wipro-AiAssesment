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

The default interactive path uses the selected real local stack only:

```powershell
.\make\test.ps1 live
```

It opens the webcam and microphone, runs continuously until `q` is pressed,
and reports each phase per utterance. `phase3-real` evaluates only the selected
SmolVLM backend. Model comparison is explicit and isolated:

```powershell
.\make\test.ps1 phase3-compare
```
