"""Tests for the calibration HTTP API."""

import pytest
from fastapi.testclient import TestClient

from src.server import create_app
from src.state_manager import StateManager
from src.storage import Storage


@pytest.fixture
def client_and_storage():
    storage = Storage(":memory:")
    sm = StateManager()
    sm.device_connected = True
    app = create_app(synthetic=True, state_manager=sm, storage=storage)
    client = TestClient(app)
    yield client, storage
    storage.close()


def _feed_phase(sm: StateManager, attention: float, count: int) -> None:
    """Push `count` state samples with a given attention into the manager."""
    for _ in range(count):
        sm.update_state(
            {
                "timestamp_unix_ms": 0,
                "session_id": "s",
                "device_id": "d",
                "state": {"primary": "focused", "confidence": 0.8},
                "scores": {
                    "attention": attention,
                    "relaxation": 0.5,
                    "cognitive_load": 0.5,
                },
                "signal_quality": 0.9,
                "natural_language_summary": "",
            }
        )


class TestCalibrationStart:
    def test_start_creates_session(self, client_and_storage):
        client, _ = client_and_storage
        resp = client.post("/calibration/start", json={"user_id": "alice"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["user_id"] == "alice"
        assert data["current_phase"] is None

    def test_start_503_when_storage_disabled(self):
        sm = StateManager()
        app = create_app(synthetic=True, state_manager=sm)
        client = TestClient(app)
        resp = client.post("/calibration/start", json={"user_id": "alice"})
        assert resp.status_code == 503


class TestCalibrationPhase:
    def test_advance_phase(self, client_and_storage):
        client, _ = client_and_storage
        client.post("/calibration/start", json={"user_id": "alice"})
        resp = client.post(
            "/calibration/phase",
            json={"user_id": "alice", "phase": "rest"},
        )
        assert resp.status_code == 200
        assert resp.json()["current_phase"] == "rest"

    def test_invalid_phase_rejected(self, client_and_storage):
        client, _ = client_and_storage
        client.post("/calibration/start", json={"user_id": "alice"})
        resp = client.post(
            "/calibration/phase",
            json={"user_id": "alice", "phase": "bogus"},
        )
        assert resp.status_code == 400

    def test_phase_before_start_is_404(self, client_and_storage):
        client, _ = client_and_storage
        resp = client.post(
            "/calibration/phase",
            json={"user_id": "nobody", "phase": "rest"},
        )
        assert resp.status_code == 404


class TestCalibrationFinishAndGet:
    def test_finish_saves_baseline(self, client_and_storage):
        client, storage = client_and_storage
        import src.server as server_mod

        client.post("/calibration/start", json={"user_id": "alice"})
        # Advance to rest phase and feed state samples
        client.post(
            "/calibration/phase",
            json={"user_id": "alice", "phase": "rest"},
        )
        _feed_phase(server_mod._state_manager, attention=0.4, count=10)
        # Advance to focus phase
        client.post(
            "/calibration/phase",
            json={"user_id": "alice", "phase": "focus"},
        )
        _feed_phase(server_mod._state_manager, attention=0.85, count=10)
        # Finish
        resp = client.post("/calibration/finish", json={"user_id": "alice"})
        assert resp.status_code == 200

        stored = storage.get_baseline("alice")
        assert stored is not None
        assert stored["thresholds"]["rest"]["attention_mean"] == pytest.approx(0.4)
        assert stored["thresholds"]["focus"]["attention_mean"] == pytest.approx(0.85)

    def test_get_baseline(self, client_and_storage):
        client, storage = client_and_storage
        storage.save_baseline(
            "alice",
            {"rest": {"attention_mean": 0.5, "sample_count": 10}},
        )
        resp = client.get("/calibration/alice")
        assert resp.status_code == 200
        data = resp.json()
        assert data["user_id"] == "alice"
        assert data["thresholds"]["rest"]["attention_mean"] == 0.5

    def test_get_unknown_user_returns_404(self, client_and_storage):
        client, _ = client_and_storage
        resp = client.get("/calibration/ghost")
        assert resp.status_code == 404

    def test_finish_unknown_user_returns_404(self, client_and_storage):
        client, _ = client_and_storage
        resp = client.post("/calibration/finish", json={"user_id": "nobody"})
        assert resp.status_code == 404
