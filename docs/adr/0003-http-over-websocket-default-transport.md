# ADR 0003: HTTP polling as default plugin transport, WebSocket as opt-in

**Status:** Accepted
**Date:** 2026-04-12

## Context

The OpenClaw plugin needs the most recent brain state on every AI turn. Two transports are supported:

1. **HTTP polling** -- plugin calls `GET /state` once per `before_prompt_build` hook
2. **WebSocket streaming** -- plugin holds a persistent connection; server pushes state on every classification window

WebSocket has lower latency (cached state is already in memory when the hook fires) but adds connection-lifecycle complexity: reconnection logic, stale-state handling, and the risk of a broken connection silently masking missing data.

## Decision

Default to HTTP polling. WebSocket is opt-in via `BCI_USE_WEBSOCKET=true` in the plugin config, with an automatic fallback to HTTP when the WebSocket has no cached state yet.

## Consequences

**Positive:**

- **Simplicity wins.** HTTP polling has no connection state, no reconnect logic, no "what if the socket closes mid-turn". A single `fetch()` call per turn is easy to reason about.
- **Bounded freshness.** The plugin fetches right before the LLM call, so the state is always fresh to within one HTTP round trip (~2ms locally).
- **Debuggable.** Users can curl `/state` to see exactly what the plugin sees.
- **Opt-in to complexity.** Users who need sub-millisecond state updates can turn on WebSocket streaming and accept the operational complexity.

**Negative:**

- **Slightly higher latency per turn.** ~2ms HTTP round trip vs. <1ms for a cached WebSocket value. Negligible compared to LLM response time.
- **Server load for high-frequency AI turns.** HTTP overhead is a few hundred microseconds per request. Not meaningful for conversational AI.

## Alternatives Considered

- **WebSocket by default** -- rejected because connection-state bugs are a classic source of "works on my machine" failures, and the latency gain is not user-visible.
- **Server-sent events (SSE)** -- rejected because it's one-way server-to-client, which is what we need, but it still has persistent-connection lifecycle issues without the bidirectional benefit of WebSocket.
- **gRPC streaming** -- rejected because it adds a protobuf compile step and a runtime dependency for no gain over HTTP/JSON in a single-machine deployment.
