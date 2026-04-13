# Troubleshooting

Common issues and their fixes when running OpenClaw-BCI.

## Signal Processor

### `ModuleNotFoundError: No module named 'brainflow'`

Install dependencies:

```bash
cd signal-processor
pip install -e ".[dev,train]"
```

### Server starts but `/state` returns `available: false`

The signal processor starts before any BCI data has been acquired. For the synthetic board, data should appear within 1-2 seconds. If it doesn't:

1. Check the server logs for `"BrainFlow streaming started"` and `"EEG channels: [...]"`.
2. Confirm the DSP window is long enough: with `BCI_SAMPLE_RATE=250` and `BCI_WINDOW_SIZE_MS=1000`, the first valid window arrives after ~1 second.
3. Try hitting `GET /health` - if `device_connected: false`, the board failed to start.

### `BrainFlowError: BOARD_NOT_READY_ERROR`

The BrainFlow board didn't initialize. Common causes:

- Wrong `board-id` for your hardware. Run with `--synthetic` to confirm the rest of the stack works.
- Missing permissions (Linux: add your user to `dialout` for serial devices).
- Driver not installed. See the [BrainFlow supported boards docs](https://brainflow.readthedocs.io/en/stable/SupportedBoards.html) for per-board setup.

### High `artifact_probability` and low `signal_quality`

Signal quality issues are usually hardware-level:

- Electrodes not making good contact with scalp / forehead
- Dry electrodes in a dry environment (reduce impedance with saline)
- Mains interference (unplug laptop charger, move away from power supplies)
- Subject blinking, jaw clenching, or moving (the pause detector may fire)

If the synthetic board also shows high artifact, something is wrong in DSP - file a bug with logs.

### `pyedflib` import error when running `python -m src.exporter --format edf`

EDF+ export is optional. Install the extra:

```bash
pip install -e ".[export]"
```

CSV export has no extra dependencies and should always work.

## OpenClaw Plugin

### `Cannot find module 'openclaw'` when running `npm test`

Expected in standalone dev. The plugin depends on the OpenClaw SDK as a **peer dependency** - the host OpenClaw installation provides it. For local testing without OpenClaw, stub it:

```bash
mkdir -p node_modules/openclaw
echo '{"name":"openclaw","version":"0.1.0","main":"index.js"}' > node_modules/openclaw/package.json
echo 'module.exports.definePluginEntry = function(e) { return e; };' > node_modules/openclaw/index.js
npm test
```

(This is exactly what CI does.)

### Plugin reports `BCI: state server unavailable`

The plugin can't reach the signal processor. Check:

1. Is the signal processor running? Try `curl http://127.0.0.1:7680/health`.
2. Is `BCI_STATE_SERVER_URL` set correctly in the OpenClaw plugin config?
3. Firewall blocking the port?

### Plugin reports `BCI: device not connected`

The signal processor is reachable but reports `available: false`. The state server is up but the BCI board hasn't produced data yet. See "Server starts but /state returns available: false" above.

### Stale data warning in every prompt

The `staleness_ms` threshold is 5000ms by default. If you see this constantly:

- The signal processor is running but its acquisition loop is stuck - check logs for exceptions.
- The signal processor crashed and didn't restart - check `device_connected` in `/health`.
- Clock skew between machines if running the plugin remotely.

## Docker

### `docker compose up` fails with BrainFlow native library errors

The Dockerfile installs `libgomp1` which is required by BrainFlow. If you're building a minimal image, make sure that system package is present.

### Dashboard not accessible at `http://localhost:7680/dashboard`

Check that the port is forwarded: `docker compose ps` should show `0.0.0.0:7680->7680/tcp`. If `BCI_HOST` is set to `127.0.0.1` inside the container, it won't be reachable from outside - leave it at `0.0.0.0` in Docker.

## Tests

### `make test-python` fails with `ModuleNotFoundError: No module named 'hypothesis'`

You need the dev dependencies:

```bash
make install-all
```

### Integration tests time out on CI

The synthetic board needs ~1 second to produce the first valid window. If CI is slow, bump the timeouts in `tests/test_integration.py`.

### `pytest-benchmark` shows huge variance

Benchmarks on shared CI runners are noisy. Treat the absolute numbers as informational, not a gate. Use `pytest -m "not benchmark"` to skip them in routine test runs.

## Logging

### Log output is hard to parse programmatically

Switch to JSON format:

```bash
python -m src --synthetic --log-format json
# or
BCI_LOG_FORMAT=json python -m src --synthetic
```

Each line is a JSON object with `timestamp`, `level`, `logger`, `message`, `module`, `line`, plus any extra fields.

## Filing a Bug

If your issue isn't listed here, open a GitHub issue with:

- Your OS and Python/Node versions
- The output of `brainflow_get_board_descr <board-id>` if hardware-related
- Signal processor logs (redact any secrets)
- Minimal reproduction steps
