
## Table of Contents

1. [Background](https://www.topcoder.com/opportunities/challenge/4170bd94-996f-40cb-9c2d-c0afd57c3fb0#background-3)
2. [Objective](https://www.topcoder.com/opportunities/challenge/4170bd94-996f-40cb-9c2d-c0afd57c3fb0#objective-7)
3. [Problem Statement](https://www.topcoder.com/opportunities/challenge/4170bd94-996f-40cb-9c2d-c0afd57c3fb0#problem-statement-10)
4. [System Requirements &amp; Deliverables](https://www.topcoder.com/opportunities/challenge/4170bd94-996f-40cb-9c2d-c0afd57c3fb0#system-requirements-deliverables-13)
5. [Task Breakdown](https://www.topcoder.com/opportunities/challenge/4170bd94-996f-40cb-9c2d-c0afd57c3fb0#task-breakdown-20)
6. [Evaluation Criteria](https://www.topcoder.com/opportunities/challenge/4170bd94-996f-40cb-9c2d-c0afd57c3fb0#evaluation-criteria-29)

## Problem : Real-Time Multimodal Voice Agent (Sub-500ms Video-to-Speech Streaming)

# Background

Most modern conversational AI systems rely on turn-based, text-first interactions: the user speaks, an Automated Speech Recognition (ASR) system transcribes the audio, a Large Language Model (LLM) generates a text response, and a Text-to-Speech (TTS) engine synthesizes audio. When vision is introduced, systems typically capture a single, static image at prompt-time.
This sequential architecture introduces latency overheads ranging from 2.5 to 5.0 seconds and ignores continuous visual context. Achieving human-like interaction requires streaming comprehension where vision, speech input, reasoning, and speech output occur simultaneously over continuous streams, supporting natural interruptions (barge-in) and real-time visual grounding.

# Objective

The objective of this challenge is to design, implement, and benchmark a low-latency, end-to-end streaming multimodal voice assistant. The system must process continuous video frames alongside real-time audio input, execute multimodal reasoning, and stream synthesized audio responses back to the user with a Time-To-First-Audio-Byte (TTFAB) of less than 500ms from the moment the user finishes an utterance.

# Problem Statement

Build an event-driven streaming multimodal pipeline that ingests continuous webcam video and microphone audio streams via WebSockets or WebRTC. The system must: Dynamically downsample and extract critical semantic visual information from the video stream without overloading the model's context window. Maintain active conversational context across turns. Stream audio responses token-by-token (audio chunk by audio chunk) to minimize perceived latency. Detect mid-utterance user interruptions (barge-in) and immediately cancel both generation and playback within 150ms.

# System Requirements & Deliverables

You should finally submit:
• The codebase (Git or any repo link)
• A demo video of the simulation and task execution
• A report on what was done and how the task was achieved

# Task Breakdown

**Phase 1:** Streaming Ingestion & VAD Pipeline
**Phase 2:** Dynamic Visual Buffering & Token Optimization
**Phase 3:** Pipelined Streaming Inference (VLM + TTS)
**Phase 4:** Interruption Handling (Barge-In) & Final Optimization

# Evaluation Criteria

You will be evaluated on:

| Evaluation Area                                  | Sub-Criteria / Details                                                                    | Points |
| ------------------------------------------------ | ----------------------------------------------------------------------------------------- | ------ |
| Task Completion: Phase 1                         | Robustness of WebRTC/WebSocket transport and precision of Voice Activity Detection (VAD)  | 15     |
| Task Completion: Phase 2                         | Efficiency of visual frame filtering (compute-saving vs. visual information retention)    | 15     |
| Task Completion: Phase 3                         | Pipelined TTFAB benchmarked across multiple runs; visual-verbal accuracy                  | 25     |
| Task Completion: Phase 4                         | Instantaneous interruption (barge-in) execution ( cancellation time)                      | 15     |
| Overall Solution Design and Architecture         | Clean asynchronous/event-driven design, decoupling of ingestion, inference, and rendering | 15     |
| Code Quality, Documentation, and Reproducibility | Clear README, containerized/scripted setup, clear profiling metrics, reproducible demo    | 15     |
