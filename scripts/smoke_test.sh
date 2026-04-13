#!/usr/bin/env bash
# Smoke test: verify the signal processor starts, serves /health and /state,
# and produces at least one valid brain state within 10 seconds.
#
# Exit codes:
#   0 - all checks passed
#   1 - server failed to start
#   2 - /health not ok
#   3 - /state never became available
#   4 - /dashboard not reachable

set -euo pipefail

PORT="${BCI_PORT:-7680}"
BASE="http://127.0.0.1:${PORT}"
TIMEOUT=10
LOG=$(mktemp)

cleanup() {
    if [ -n "${PID:-}" ] && kill -0 "$PID" 2>/dev/null; then
        kill "$PID" 2>/dev/null || true
        wait "$PID" 2>/dev/null || true
    fi
    rm -f "$LOG"
}
trap cleanup EXIT INT TERM

echo "→ Starting signal processor on port $PORT..."
cd "$(dirname "$0")/../signal-processor"
python -m src --synthetic --port "$PORT" --log-level WARNING > "$LOG" 2>&1 &
PID=$!

echo "→ Waiting for /health to respond..."
for _ in $(seq 1 "$TIMEOUT"); do
    if curl -sf "$BASE/health" > /dev/null 2>&1; then
        echo "  ✓ /health is up"
        break
    fi
    sleep 1
done

if ! curl -sf "$BASE/health" > /dev/null 2>&1; then
    echo "  ✗ Server failed to start within ${TIMEOUT}s" >&2
    cat "$LOG" >&2
    exit 1
fi

echo "→ Checking /health status..."
HEALTH=$(curl -sf "$BASE/health")
STATUS=$(echo "$HEALTH" | python3 -c "import sys, json; print(json.load(sys.stdin).get('status', 'unknown'))")
echo "  Status: $STATUS"
if [ "$STATUS" != "ok" ] && [ "$STATUS" != "degraded" ] && [ "$STATUS" != "no_signal" ]; then
    echo "  ✗ Unexpected health status: $STATUS" >&2
    exit 2
fi

echo "→ Waiting for /state to become available..."
AVAILABLE=false
for _ in $(seq 1 "$TIMEOUT"); do
    RESP=$(curl -sf "$BASE/state" || echo '{"available":false}')
    IS_AVAIL=$(echo "$RESP" | python3 -c "import sys, json; d=json.load(sys.stdin); print('true' if d.get('available') else 'false')" 2>/dev/null || echo "false")
    if [ "$IS_AVAIL" = "true" ]; then
        AVAILABLE=true
        break
    fi
    sleep 1
done

if [ "$AVAILABLE" != "true" ]; then
    echo "  ✗ /state never became available within ${TIMEOUT}s" >&2
    cat "$LOG" >&2
    exit 3
fi

PRIMARY=$(echo "$RESP" | python3 -c "import sys, json; print(json.load(sys.stdin)['bci_state']['state']['primary'])")
QUALITY=$(echo "$RESP" | python3 -c "import sys, json; print(json.load(sys.stdin)['bci_state']['signal_quality'])")
echo "  ✓ /state available - primary: $PRIMARY, signal_quality: $QUALITY"

echo "→ Checking /dashboard..."
if curl -sf "$BASE/dashboard" | grep -q "OpenClaw-BCI Dashboard"; then
    echo "  ✓ /dashboard serves HTML"
else
    echo "  ✗ /dashboard did not return expected content" >&2
    exit 4
fi

echo ""
echo "✅ All smoke checks passed."
