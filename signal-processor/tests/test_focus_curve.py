"""Tests for the daily focus curve aggregation."""

import pytest
from fastapi.testclient import TestClient

from src.server import create_app
from src.state_manager import StateManager
from src.storage import Storage

# Reference timestamp: Mon Apr 13 2026 00:00:00 UTC
DAY_START_MS = 1_776_211_200_000
HOUR_MS = 3_600_000


def _state(attention: float, ts: int) -> dict:
    return {
        "timestamp_unix_ms": ts,
        "state": {"primary": "focused", "confidence": 0.85},
        "scores": {
            "attention": attention,
            "relaxation": 0.5,
            "cognitive_load": 0.5,
        },
        "signal_quality": 0.9,
    }


@pytest.fixture
def storage():
    s = Storage(":memory:")
    s.create_session("sess1", "device1")
    yield s
    s.close()


@pytest.fixture
def client(storage):
    sm = StateManager()
    sm.device_connected = True
    app = create_app(synthetic=True, state_manager=sm, storage=storage)
    return TestClient(app)


class TestFocusCurveStorage:
    def test_empty_storage_returns_24_buckets(self, storage):
        curve = storage.focus_curve(days=7, anchor_ms=DAY_START_MS + 2 * 86_400_000)
        assert len(curve["hours"]) == 24
        assert all(b["attention_mean"] is None for b in curve["hours"])
        assert all(b["n_samples"] == 0 for b in curve["hours"])

    def test_single_sample_at_10am_populates_bucket(self, storage):
        storage.insert_state_sample(
            "sess1", _state(0.85, DAY_START_MS + 10 * HOUR_MS)
        )
        curve = storage.focus_curve(days=7, anchor_ms=DAY_START_MS + 2 * 86_400_000)
        hour_10 = next(b for b in curve["hours"] if b["hour"] == 10)
        assert hour_10["attention_mean"] == pytest.approx(0.85)
        assert hour_10["n_samples"] == 1

    def test_bucket_averages_across_days(self, storage):
        # Two samples at 10am on consecutive days: 0.7 and 0.9 -> mean 0.8
        storage.insert_state_sample(
            "sess1", _state(0.7, DAY_START_MS + 10 * HOUR_MS)
        )
        storage.insert_state_sample(
            "sess1",
            _state(0.9, DAY_START_MS + 10 * HOUR_MS + 86_400_000),
        )
        curve = storage.focus_curve(days=7, anchor_ms=DAY_START_MS + 2 * 86_400_000)
        hour_10 = next(b for b in curve["hours"] if b["hour"] == 10)
        assert hour_10["attention_mean"] == pytest.approx(0.8)
        assert hour_10["n_samples"] == 2

    def test_peak_detection_identifies_morning_peak(self, storage):
        # Build a clear bimodal curve: peaks at 10am and 4pm, trough at 2pm.
        # Use broad, well-separated peaks so prominence filtering passes.
        profile = {
            8: 0.60, 9: 0.70, 10: 0.90, 11: 0.70, 12: 0.55,
            13: 0.45, 14: 0.30, 15: 0.55,
            16: 0.85, 17: 0.70, 18: 0.55,
        }
        for hour, attn in profile.items():
            storage.insert_state_sample(
                "sess1", _state(attn, DAY_START_MS + hour * HOUR_MS)
            )

        curve = storage.focus_curve(days=7, anchor_ms=DAY_START_MS + 2 * 86_400_000)
        peak_hours = {p["hour"] for p in curve["peaks"]}
        assert 10 in peak_hours or 16 in peak_hours

    def test_trough_detection(self, storage):
        # Peak at 10, trough at 14
        profile = {8: 0.55, 9: 0.7, 10: 0.9, 11: 0.7, 12: 0.5, 13: 0.4, 14: 0.2, 15: 0.4, 16: 0.6}
        for hour, attn in profile.items():
            storage.insert_state_sample(
                "sess1", _state(attn, DAY_START_MS + hour * HOUR_MS)
            )
        curve = storage.focus_curve(days=7, anchor_ms=DAY_START_MS + 2 * 86_400_000)
        assert curve["trough"] is not None
        assert curve["trough"]["hour"] == 14

    def test_days_param_limits_lookback(self, storage):
        # Sample 10 days ago
        old_ts = DAY_START_MS - (10 * 86_400_000) + 10 * HOUR_MS
        storage.insert_state_sample("sess1", _state(0.9, old_ts))
        # With 7-day lookback from an anchor just after DAY_START_MS,
        # the 10-day-old sample should be excluded.
        curve = storage.focus_curve(
            days=7, anchor_ms=DAY_START_MS + 1 * HOUR_MS
        )
        hour_10 = next(b for b in curve["hours"] if b["hour"] == 10)
        assert hour_10["n_samples"] == 0


class TestFocusCurveEndpoint:
    def test_returns_200(self, client):
        resp = client.get("/metrics/focus-curve")
        assert resp.status_code == 200

    def test_response_shape(self, client, storage):
        storage.insert_state_sample(
            "sess1", _state(0.85, DAY_START_MS + 10 * HOUR_MS)
        )
        resp = client.get("/metrics/focus-curve")
        data = resp.json()
        assert "hours" in data
        assert "peaks" in data
        assert "trough" in data
        assert "days" in data
        assert len(data["hours"]) == 24

    def test_days_query_param(self, client):
        resp = client.get("/metrics/focus-curve", params={"days": 14})
        assert resp.status_code == 200
        assert resp.json()["days"] == 14

    def test_503_when_storage_disabled(self):
        sm = StateManager()
        sm.device_connected = True
        app = create_app(synthetic=True, state_manager=sm)
        client = TestClient(app)
        resp = client.get("/metrics/focus-curve")
        assert resp.status_code == 503
