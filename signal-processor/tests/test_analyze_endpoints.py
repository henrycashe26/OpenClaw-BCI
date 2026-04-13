"""Tests for /analyze/* on-demand DSP endpoints.

These endpoints expose Phase 3 DSP modules (complexity, connectivity,
microstates, ICA/ASR preprocessing) as on-demand HTTP operations so
clients can invoke them without the acquisition loop running them on
every window.
"""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.server import create_app
from src.state_manager import StateManager


@pytest.fixture
def client():
    sm = StateManager()
    sm.device_connected = True
    app = create_app(synthetic=True, state_manager=sm)
    return TestClient(app)


def _sine_window(n_channels: int = 4, n_samples: int = 250) -> list[list[float]]:
    """Return a list of lists: (channels, samples) in Python-JSON form."""
    t = np.linspace(0, 1, n_samples, endpoint=False)
    data = np.vstack([np.sin(2 * np.pi * 10 * t) for _ in range(n_channels)])
    return data.tolist()


class TestAnalyzeComplexity:
    def test_returns_three_metrics(self, client):
        body = {"data": _sine_window(), "sample_rate": 250}
        resp = client.post("/analyze/complexity", json=body)
        assert resp.status_code == 200
        data = resp.json()
        assert "sample_entropy" in data
        assert "hurst" in data
        assert "lempel_ziv" in data

    def test_rejects_empty_data(self, client):
        resp = client.post("/analyze/complexity", json={"data": [], "sample_rate": 250})
        assert resp.status_code == 400


class TestAnalyzeConnectivity:
    def test_returns_profile(self, client):
        body = {
            "data": _sine_window(n_channels=4, n_samples=500),
            "sample_rate": 250,
            "channel_names": ["F3", "F4", "P3", "P4"],
        }
        resp = client.post("/analyze/connectivity", json=body)
        assert resp.status_code == 200
        data = resp.json()
        assert "profile" in data
        assert isinstance(data["profile"], dict)

    def test_mismatched_channel_names_rejected(self, client):
        body = {
            "data": _sine_window(n_channels=4),
            "sample_rate": 250,
            "channel_names": ["F3", "F4"],  # only 2, data has 4
        }
        resp = client.post("/analyze/connectivity", json=body)
        assert resp.status_code == 400


class TestAnalyzeMicrostates:
    def test_fits_and_returns_summary(self, client):
        body = {
            "data": _sine_window(n_channels=8, n_samples=400),
            "k": 4,
        }
        resp = client.post("/analyze/microstates", json=body)
        assert resp.status_code == 200
        data = resp.json()
        assert "dominant_microstate" in data
        assert "coverage" in data
        assert "transition_rate" in data

    def test_too_few_samples_returns_400(self, client):
        body = {
            "data": [[1.0], [2.0], [3.0], [4.0]],
            "k": 4,
        }
        resp = client.post("/analyze/microstates", json=body)
        assert resp.status_code == 400


class TestPreprocessEndpoints:
    def test_ica_round_trip(self, client):
        body = {
            "data": _sine_window(n_channels=6, n_samples=500),
            "n_components": 3,
        }
        resp = client.post("/preprocess/ica", json=body)
        assert resp.status_code == 200
        data = resp.json()
        assert "cleaned" in data
        assert "bad_components" in data
        # Same shape as input
        assert len(data["cleaned"]) == 6
        assert len(data["cleaned"][0]) == 500

    def test_asr_round_trip(self, client):
        body = {
            "data": _sine_window(n_channels=6, n_samples=500),
            "cutoff": 5.0,
        }
        resp = client.post("/preprocess/asr", json=body)
        assert resp.status_code == 200
        data = resp.json()
        assert "cleaned" in data
        assert len(data["cleaned"]) == 6
