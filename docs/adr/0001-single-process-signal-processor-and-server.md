# ADR 0001: Single-process signal processor and state server

**Status:** Accepted
**Date:** 2026-04-12

## Context

The BCI pipeline has two logically distinct responsibilities:

1. **Signal processing** -- acquire EEG from BrainFlow, run Welch's method DSP, classify brain state
2. **State serving** -- expose the latest state over HTTP for the OpenClaw plugin to consume

An earlier architecture proposal split these into two separate processes communicating over ZeroMQ, on the theory that "do one thing well" would keep each component small and independently deployable.

## Decision

Collapse both responsibilities into a single Python process. The DSP runs on a background thread; the FastAPI HTTP server runs on the main event loop. A shared thread-safe `StateManager` is the only synchronization point between them.

## Consequences

**Positive:**

- **One thing to deploy.** `python -m src --synthetic` is the entire application. Docker and systemd configurations are trivial.
- **Zero IPC latency.** The plugin sees state within microseconds of it being classified, bounded only by HTTP request time.
- **Simpler testing.** Integration tests can exercise the full pipeline in a single TestClient context.
- **Fewer failure modes.** No broker, no queue, no "the signal processor is up but the state server isn't" partial failure.

**Negative:**

- **Can't scale components independently.** If one day we want to run 10 DSP pipelines feeding one state server, we'd need to split. For a single-user BCI this is not a real concern.
- **Python GIL.** DSP on a background thread still contends with the HTTP handler for the GIL. Measured latency stays under 10ms per window, so this is fine for now.
- **Coupled failure.** A crash in DSP crashes the state server. Mitigated by catching all exceptions in the acquisition loop and logging them.

## Alternatives Considered

- **Two processes + ZeroMQ** -- rejected for the prototype. Would be reconsidered if we needed to scale DSP horizontally, which there is no current demand for.
- **Two processes + shared memory** -- rejected. Adds complexity (mmap, locks) for no measurable benefit over a shared object on a single thread.
- **asyncio DSP loop** -- rejected because BrainFlow's Python API is blocking. Wrapping every call in `run_in_executor` gains nothing over a thread.
