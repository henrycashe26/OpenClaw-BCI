# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Phase 1 (Adaptive AI): 6 features
  - `TrendTracker` rolling-window aggregator with fatigue score and trend direction (`GET /trend`)
  - `complexity.py`: sample entropy, Hurst (DFA), Lempel-Ziv complexity in pure numpy
  - `flow.py::compute_flow_probability` and `flow_probability` field on `TrendSnapshot`
  - Adaptive LLM temperature and response length in the TypeScript plugin (`deriveLLMConfig`)
  - Emotional valence and arousal via frontal alpha asymmetry with degraded fallback
  - Signal complexity metrics (sample entropy, Hurst, Lempel-Ziv) as pure-numpy implementations
- Phase 2 (Persistence & Personalization): 5 features
  - `Storage` class: SQLite-backed persistence with WAL mode, tables for sessions, state_samples, events, calibration_baselines
  - `POST /sessions/{id}/metadata` and `POST /sessions/{id}/events` for context tagging
  - `GET /metrics/compare?from_ms=&to_ms=&group_by=` for temporal aggregation
  - `GET /metrics/focus-curve?days=N` for 24-hour focus profile with peak and trough detection
  - `POST /calibration/start|phase|finish` and `GET /calibration/{user_id}` per-user baseline workflow
- Phase 3 (Research-grade DSP): 5 features
  - `compute_band_powers_wavelet`: Morlet wavelet alternative to Welch
  - `connectivity.py`: coherence and phase-locking value across standard 10-20 network pairs
  - `microstates.py`: k-means topographic clustering with coverage and transition rate
  - `preprocessing/ica_denoise.py`: FastICA-based artifact rejection with kurtosis flagging
  - `preprocessing/asr_denoise.py`: lightweight Artifact Subspace Reconstruction via eigenbasis projection
- Operational hardening
  - `BCI_ENABLE_PERSISTENCE` env var now plumbed through `__main__.py` to Storage
  - `BCI_CALIBRATION_SESSION_TTL_S` with automatic sweep of stale sessions
  - Valence and arousal now surfaced in the `/state` scores dict alongside attention, relaxation, cognitive_load
  - `band_powers` is now a required field on `BCIStateModel` and `bci_state.schema.json` (matching the brainflow_reader invariant)
- Testing and quality
  - 454 Python tests across 32 test modules, 27 TypeScript tests, 481 total
  - New test suites for trend_tracker, complexity, flow, exporter (CSV + EDF+), storage,
    metadata events API, metrics compare, focus curve, calibration, connectivity, microstates,
    ICA denoiser, ASR denoiser, wavelet CWT, emotional valence/arousal, logging config, integration
  - Hypothesis property-based tests for DSP invariants
  - pytest-benchmark suite under a `benchmark` marker
  - bandit security scan and pip-audit steps in CI

### Changed

- Dockerfile default `BCI_HOST` is now `127.0.0.1` (was `0.0.0.0`). The docker-compose
  file still sets it to `0.0.0.0` to make port-forwarding work, with a security warning.
- CONTRIBUTING.md clone URL corrected from the `your-org` placeholder to the actual repository.

### Fixed

- Calibration session memory leak: `_calibration_sessions` dict now evicts sessions idle
  longer than the configured TTL on every calibration endpoint invocation.
- Schema drift: `band_powers` is always produced by `brainflow_reader.py`, so it is now
  marked required in both the Pydantic model and the JSON schema.
- `test_complexity.py`: four tests asserted non-zero outputs that the antropy-backed
  implementation could not deliver when the (unlisted) `antropy` extra was absent.
  Replaced with pure-numpy Richman-Moorman SE, DFA, and LZ76 so the suite runs without
  heavy JIT dependencies.
- `openclaw-plugin` CI install failed on npm >= 7 because the `openclaw` peer was
  auto-resolved from the public registry where it is not published. Marked the peer
  optional via `peerDependenciesMeta`, and added an ambient `.d.ts` so `tsc --noEmit`
  resolves the `openclaw` import against a typed surface instead of the JS stub.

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
- 198 tests across 13 test modules at 0.1.0 cut
- CONTRIBUTING.md and SECURITY.md

[Unreleased]: https://github.com/henrycashe26/OpenClaw-BCI/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/henrycashe26/OpenClaw-BCI/releases/tag/v0.1.0
