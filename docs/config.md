# Configuration reference

Every setting the signal processor reads from the environment. All values have sensible defaults - you only need to set what you want to change. See [`.env.example`](../.env.example) for a ready-to-copy template.

## Server

| Variable | Type | Default | Description |
| --- | --- | --- | --- |
| `BCI_PORT` | int | `7680` | HTTP server listen port. |
| `BCI_HOST` | str | `127.0.0.1` | HTTP server bind address. Stay on localhost unless you are running behind a reverse proxy. |
| `BCI_CORS_ORIGINS` | csv | *(empty)* | Comma-separated list of allowed CORS origins. Empty means same-origin only. `"*"` is only safe on localhost deployments. |

## DSP

| Variable | Type | Default | Description |
| --- | --- | --- | --- |
| `BCI_SAMPLE_RATE` | int | `250` | EEG sample rate in Hz. Must match the BrainFlow board output. |
| `BCI_WINDOW_SIZE_MS` | int | `1000` | Sliding window duration for band power analysis. Larger = better frequency resolution, worse time resolution. |
| `BCI_WINDOW_STEP_MS` | int | `250` | How often the DSP pipeline produces a new state sample. |
| `BCI_ARTIFACT_AMPLITUDE_UV` | float | `100.0` | Samples exceeding this magnitude are flagged as likely artifacts. |

## Staleness and health

| Variable | Type | Default | Description |
| --- | --- | --- | --- |
| `BCI_STALE_THRESHOLD_MS` | int | `2000` | Above this staleness the server marks the state as unknown. |
| `BCI_STALE_WARNING_MS` | int | `5000` | Above this staleness the plugin injects a warning prefix. Should be >= `BCI_STALE_THRESHOLD_MS`. |

## Pause detection

| Variable | Type | Default | Description |
| --- | --- | --- | --- |
| `BCI_CLENCH_THRESHOLD_FACTOR` | float | `3.0` | Jaw-clench gamma power must exceed `factor * baseline_std` to fire. Raise to reduce false positives. |
| `BCI_CLENCH_WINDOW_S` | float | `2.0` | Rolling window for the clench baseline in seconds. |
| `BCI_CLENCH_MIN_DURATION_MS` | int | `100` | Minimum duration a clench must hold before the pause fires. |
| `BCI_DROWSINESS_WINDOW_SIZE` | int | `20` | Number of recent samples inspected for drowsiness detection. |
| `BCI_DROWSINESS_ATTENTION_THRESHOLD` | float | `0.25` | Attention below this for the whole window triggers a drowsiness pause. |
| `BCI_HEADSET_REMOVED_WINDOW_SIZE` | int | `8` | Number of recent samples inspected for headset-removed detection. |
| `BCI_HEADSET_REMOVED_QUALITY_THRESHOLD` | float | `0.05` | Signal quality below this for the whole window triggers a headset-removed pause. |

## ML classifier

| Variable | Type | Default | Description |
| --- | --- | --- | --- |
| `BCI_MODEL_PATH` | str | *(unset)* | Path to a joblib file produced by `src.train_model`. If unset, the heuristic classifier is used. |

## Webhooks

| Variable | Type | Default | Description |
| --- | --- | --- | --- |
| `BCI_WEBHOOK_COOLDOWN_MS` | int | `1000` | Minimum gap between two webhook fires for the same target, to prevent storms. |
| `BCI_WEBHOOK_TIMEOUT_S` | int | `5` | httpx timeout per webhook delivery attempt. |

## WebSocket

| Variable | Type | Default | Description |
| --- | --- | --- | --- |
| `BCI_WS_HEARTBEAT_INTERVAL_S` | int | `30` | How often the WebSocket sends a heartbeat to keep the connection alive. |

## Persistence (Phase 2 features)

| Variable | Type | Default | Description |
| --- | --- | --- | --- |
| `BCI_ENABLE_PERSISTENCE` | bool | `false` | Set to `true` to unlock `/sessions/*`, `/calibration/*`, `/metrics/*` endpoints backed by SQLite. |
| `BCI_DB_PATH` | str | `./bci_data.db` | Path to the SQLite database file. Ignored unless persistence is enabled. |
| `BCI_CALIBRATION_SESSION_TTL_S` | int | `3600` | Calibration sessions idle longer than this are evicted from memory. |

## Logging

| Variable | Type | Default | Description |
| --- | --- | --- | --- |
| `BCI_LOG_FORMAT` | `text`/`json` | `text` | `json` emits one structured JSON object per line (log aggregator friendly). Equivalent to `--log-format=json`. |

## OpenClaw plugin (client side)

These are read by the TypeScript plugin, not the Python server.

| Variable | Type | Default | Description |
| --- | --- | --- | --- |
| `BCI_STATE_SERVER_URL` | str | `http://127.0.0.1:7680` | Base URL of the state server the plugin talks to. |
| `BCI_USE_WEBSOCKET` | bool | `false` | Use persistent WebSocket streaming instead of per-turn HTTP polling. Lower latency, more connection state. |
