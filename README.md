# Real-Time Multimodal Voice Agent

This repository is structured around the four phases in [Problem_Statement.md](./Problem_Statement.md). Start with [PROJECT_PLAN.md](./PROJECT_PLAN.md) for the phase gates and [ARCHITECTURE.md](./ARCHITECTURE.md) for the event flow.

The current commit is an implementation scaffold: modules and tests contain contracts and intent comments so each phase can be implemented and verified independently. See [TECHNOLOGY_STACK.txt](./TECHNOLOGY_STACK.txt), [TESTING_STRATEGY.txt](./TESTING_STRATEGY.txt), and `docs/phases/` for details.

Targets:

- TTFAB: less than 500 ms after utterance completion.
- Barge-in cancellation acknowledgement: less than 150 ms.
- No network credentials required for unit, integration, or benchmark tests.
