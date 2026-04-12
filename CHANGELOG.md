# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-04-12

### Added

- Initial public release of OpenClaw-BCI
- Python signal processor with BrainFlow SDK integration
  - Welch's method band power computation (delta, theta, alpha, beta, gamma)
  - Derived cognitive scores (attention, relaxation, cognitive_load)
  - Heuristic brain state classifier (6 states)
  - Optional ML classifier (Random Forest via scikit-learn)
  - FastAPI HTTP server with `/state`, `/health`, `/webhooks`, `/pause`, `/ws` endpoints
  - WebSocket streaming with auto-reconnect
  - Webhook notifications on state change
  - Session recording and replay
  - Pause detection (jaw clench, drowsiness, headset removal)
- TypeScript OpenClaw plugin
  - `before_prompt_build` hook for brain state context injection
  - `bci.status` tool for detailed inspection
  - Graceful fallback for stale data and unreachable state server
  - Optional WebSocket streaming mode
- BCI SKILL.md for LLM brain state interpretation
- JSON Schemas for all data contracts
- Docker container and docker-compose for one-command deployment
- Real-time web dashboard at `/dashboard`
- CSV and EDF+ session export
- Hardware compatibility documentation (`docs/hardware.md`)
- Architecture documentation (`docs/architecture.md`)
- GitHub Actions CI for Python 3.10-3.12 and Node.js 18/20
- 198 tests across 13 test modules
- CONTRIBUTING.md and SECURITY.md

[Unreleased]: https://github.com/henrycashe26/OpenClaw-BCI/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/henrycashe26/OpenClaw-BCI/releases/tag/v0.1.0
