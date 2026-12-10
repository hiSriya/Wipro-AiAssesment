# Architecture and data flow

```text
WebRTC/WebSocket client
        │
        ▼
Transport adapter ──► bounded audio/video queues ──► timestamped event bus
        │                                      │
        │                                      ├─► VAD ──► utterance events
        │                                      └─► visual sampler ──► visual context
        │                                                        │
        └────────────────────────────────────────────────────────┘
                             ▼
                    multimodal inference pipeline
                             │ partial text
                             ▼
                         streaming TTS
                             │ audio chunks
                             ▼
                    playback / client WebSocket

                    barge-in controller can cancel
                    inference, TTS, and playback at any point
```

## Design rules

- Use `asyncio` tasks and bounded queues; backpressure is preferable to unbounded memory growth.
- Every event carries `session_id`, `sequence_id`, `created_at`, and a monotonic timestamp.
- Keep transport, model providers, and playback behind protocols so tests can use deterministic fakes.
- Never block the event loop with image encoding, model calls, or disk I/O; use async clients or worker executors.
- Record stage timestamps: capture, VAD start/end, visual selection, model first token, TTS first byte, playback, barge-in detection, and cancellation acknowledgement.
- Treat cancellation as a normal control-flow event, not as an error log.
