"""End-to-end integration tests for the BCI signal processor pipeline.

These tests verify the full data flow from BrainFlow synthetic board ->
DSP -> classifier -> state manager -> HTTP server, without mocking at
the module level. They're slower than unit tests and run synthetic
hardware, so they're grouped under a separate class.
"""

import time

import pytest
from fastapi.testclient import TestClient

from src.server import create_app
from src.state_manager import StateManager


@pytest.mark.integration
class TestFullPipeline:
    """Full synthetic-board -> HTTP endpoint integration."""

    def test_synthetic_pipeline_produces_valid_state(self):
        """Start synthetic board, wait for data, verify /state response."""
        sm = StateManager()
        app = create_app(synthetic=True, state_manager=sm)
        client = TestClient(app)

        # TestClient triggers the lifespan (which starts the reader)
        with client:
            # Wait up to 5 seconds for the first valid state
            deadline = time.time() + 5.0
            state_data = None
            while time.time() < deadline:
                resp = client.get("/state")
                if resp.status_code == 200 and resp.json().get("available"):
                    state_data = resp.json()
                    break
                time.sleep(0.1)

            assert state_data is not None, "No state received within 5 seconds"
            assert state_data["available"] is True
            bci = state_data["bci_state"]

            # Validate top-level structure
            assert "timestamp_unix_ms" in bci
            assert "session_id" in bci
            assert "device_id" in bci
            assert bci["device_id"].startswith("brainflow-board-")

            # Validate state classification
            assert bci["state"]["primary"] in {
                "focused",
                "relaxed",
                "stressed",
                "drowsy",
                "meditative",
                "active",
                "unknown",
            }
            assert 0.0 <= bci["state"]["confidence"] <= 1.0

            # Validate scores are in [0, 1]
            for score_name in ("attention", "relaxation", "cognitive_load"):
                val = bci["scores"].get(score_name, 0)
                assert 0.0 <= val <= 1.0, f"{score_name} out of range: {val}"

            # Validate band powers are non-negative
            for band in ("delta", "theta", "alpha", "beta", "gamma"):
                val = bci["band_powers"].get(band, 0)
                assert val >= 0.0, f"{band} is negative: {val}"

            # Signal quality should be reasonable for synthetic board
            assert 0.0 <= bci["signal_quality"] <= 1.0

            # Natural language summary should be present and non-trivial
            summary = bci["natural_language_summary"]
            assert isinstance(summary, str)
            assert len(summary) > 20

    def test_health_endpoint_reports_connected_after_stream_starts(self):
        """After stream starts, /health should report ok or degraded."""
        sm = StateManager()
        app = create_app(synthetic=True, state_manager=sm)
        client = TestClient(app)

        with client:
            # Wait for stream to start producing
            deadline = time.time() + 5.0
            while time.time() < deadline:
                resp = client.get("/health")
                data = resp.json()
                if data["device_connected"]:
                    break
                time.sleep(0.1)

            resp = client.get("/health")
            data = resp.json()
            assert resp.status_code == 200
            assert data["device_connected"] is True
            assert data["uptime_seconds"] >= 0
            assert data["status"] in {"ok", "degraded", "no_signal"}

    def test_dashboard_accessible_during_streaming(self):
        """The dashboard HTML should be served while the stream is running."""
        sm = StateManager()
        app = create_app(synthetic=True, state_manager=sm)
        client = TestClient(app)

        with client:
            resp = client.get("/dashboard")
            assert resp.status_code == 200
            assert "OpenClaw-BCI Dashboard" in resp.text

    def test_multiple_state_requests_return_fresh_data(self):
        """Repeated /state calls should return increasingly recent timestamps."""
        sm = StateManager()
        app = create_app(synthetic=True, state_manager=sm)
        client = TestClient(app)

        with client:
            # Wait for first data
            deadline = time.time() + 5.0
            while time.time() < deadline:
                resp = client.get("/state")
                if resp.json().get("available"):
                    break
                time.sleep(0.1)

            # Grab timestamps from multiple requests
            timestamps = []
            for _ in range(3):
                time.sleep(0.4)  # Longer than window step
                resp = client.get("/state")
                data = resp.json()
                if data.get("available"):
                    timestamps.append(data["bci_state"]["timestamp_unix_ms"])

            assert len(timestamps) >= 2, "Should get multiple state updates"
            # Timestamps should be strictly increasing
            assert timestamps == sorted(timestamps)
            assert len(set(timestamps)) == len(timestamps)
