# Documentation

This directory holds the design docs, operator guides, and architecture decision records for OpenClaw-BCI. Start with [architecture.md](architecture.md) if you're new to the project.

## Guides

| Doc | What it covers |
| --- | --- |
| [architecture.md](architecture.md) | Full system design: components, data flow, interface contracts, tech choices, error strategy. Read this first. |
| [hardware.md](hardware.md) | Supported BCI boards, tested hardware matrix, signal quality baselines, troubleshooting per device. |
| [troubleshooting.md](troubleshooting.md) | Common setup and runtime issues (signal processor, plugin, Docker, tests, logging). |
| [config.md](config.md) | Every `BCI_*` environment variable, what it controls, and tuning hints. |

## Architecture Decision Records

[adr/](adr/) — design decisions that shaped the current codebase. See [adr/README.md](adr/README.md) for the index.

Current ADRs:

- [0001](adr/0001-single-process-signal-processor-and-server.md) — Single-process signal processor + state server
- [0002](adr/0002-heuristic-classifier-by-default.md) — Heuristic classifier by default, ML as opt-in
- [0003](adr/0003-http-over-websocket-default-transport.md) — HTTP polling as default plugin transport

## Suggested reading order

1. Top-level [README.md](../README.md) — 30-second pitch, quick start
2. [architecture.md](architecture.md) — system design
3. [hardware.md](hardware.md) — if you have physical BCI hardware
4. [config.md](config.md) — when you need to tune something
5. [troubleshooting.md](troubleshooting.md) — when something breaks
6. [adr/](adr/) — when you want to understand *why* a decision was made
