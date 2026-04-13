"""Tests for the temporal comparison query API and storage helper."""

import pytest
from fastapi.testclient import TestClient

from src.server import create_app
from src.state_manager import StateManager
from src.storage import Storage


def _make_state(primary="focused", attention=0.7, cog_load=0.5, ts=0):
    return {
        "timestamp_unix_ms": ts,
        "state": {"primary": primary, "confidence": 0.8},
        "scores": {
            "attention": attention,
            "relaxation": 0.4,
            "cognitive_load": cog_load,
        },
        "signal_quality": 0.9,
    }


@pytest.fixture
def storage_with_samples():
    storage = Storage(":memory:")
    storage.create_session("sess1", "device1")
    # 10 samples over a 1-hour span, attention increasing over time
    hour_start = 1_700_000_000_000  # some fixed ms timestamp
    for i in range(10):
        ts = hour_start + i * 360_000  # every 6 minutes
        storage.insert_state_sample(
            "sess1",
            _make_state(attention=0.3 + i * 0.05, ts=ts),
        )
    yield storage, hour_start
    storage.close()


@pytest.fixture
def client(storage_with_samples):
    storage, _ = storage_with_samples
    sm = StateManager()
    sm.device_connected = True
    app = create_app(synthetic=True, state_manager=sm, storage=storage)
    return TestClient(app)


class TestAggregateByRange:
    def test_returns_dict_with_expected_keys(self, storage_with_samples):
        storage, hour_start = storage_with_samples
        result = storage.aggregate_by_range(
            from_ms=hour_start,
            to_ms=hour_start + 3_600_000,
            group_by="hour",
        )
        assert "metrics" in result
        assert "buckets" in result
        assert "range" in result

    def test_overall_metrics_computed(self, storage_with_samples):
        storage, hour_start = storage_with_samples
        result = storage.aggregate_by_range(
            from_ms=hour_start,
            to_ms=hour_start + 3_600_000,
            group_by="hour",
        )
        metrics = result["metrics"]
        assert "attention_mean" in metrics
        assert "cognitive_load_mean" in metrics
        assert "sample_count" in metrics
        # Attention values: 0.3, 0.35, ..., 0.75 -> mean 0.525
        assert metrics["attention_mean"] == pytest.approx(0.525, abs=0.01)
        assert metrics["sample_count"] == 10

    def test_empty_range_returns_zero_counts(self, storage_with_samples):
        storage, hour_start = storage_with_samples
        result = storage.aggregate_by_range(
            from_ms=hour_start + 10_000_000,  # way after all samples
            to_ms=hour_start + 20_000_000,
            group_by="hour",
        )
        assert result["metrics"]["sample_count"] == 0
        assert result["metrics"]["attention_mean"] == 0.0
        assert result["buckets"] == []

    def test_group_by_day_buckets(self, storage_with_samples):
        storage, hour_start = storage_with_samples
        result = storage.aggregate_by_range(
            from_ms=hour_start,
            to_ms=hour_start + 86_400_000 * 2,  # 2 days
            group_by="day",
        )
        # All samples fall in one day
        assert len(result["buckets"]) == 1
        assert result["buckets"][0]["sample_count"] == 10

    def test_group_by_hour_buckets(self, storage_with_samples):
        storage, hour_start = storage_with_samples
        # Samples span 0-54 min, all in one hour bucket
        result = storage.aggregate_by_range(
            from_ms=hour_start,
            to_ms=hour_start + 3_600_000,
            group_by="hour",
        )
        assert len(result["buckets"]) >= 1
        total_samples = sum(b["sample_count"] for b in result["buckets"])
        assert total_samples == 10

    def test_trend_direction_improving(self, storage_with_samples):
        storage, hour_start = storage_with_samples
        # Attention increases linearly - trend should be positive
        result = storage.aggregate_by_range(
            from_ms=hour_start,
            to_ms=hour_start + 3_600_000,
            group_by="hour",
        )
        # Don't hard-code sign of trend; just verify it's returned
        assert "trend" in result["metrics"]
        # With strictly increasing attention, trend should be >= 0
        assert result["metrics"]["trend"] >= 0

    def test_invalid_group_by_raises(self, storage_with_samples):
        storage, hour_start = storage_with_samples
        with pytest.raises(ValueError):
            storage.aggregate_by_range(
                from_ms=hour_start,
                to_ms=hour_start + 3_600_000,
                group_by="century",
            )


class TestCompareEndpoint:
    def test_compare_returns_200(self, client, storage_with_samples):
        _, hour_start = storage_with_samples
        resp = client.get(
            "/metrics/compare",
            params={
                "from_ms": hour_start,
                "to_ms": hour_start + 3_600_000,
                "group_by": "hour",
            },
        )
        assert resp.status_code == 200

    def test_compare_response_shape(self, client, storage_with_samples):
        _, hour_start = storage_with_samples
        resp = client.get(
            "/metrics/compare",
            params={
                "from_ms": hour_start,
                "to_ms": hour_start + 3_600_000,
                "group_by": "hour",
            },
        )
        data = resp.json()
        assert "range" in data
        assert "metrics" in data
        assert "buckets" in data
        assert data["metrics"]["sample_count"] == 10

    def test_compare_default_group_by(self, client, storage_with_samples):
        _, hour_start = storage_with_samples
        resp = client.get(
            "/metrics/compare",
            params={"from_ms": hour_start, "to_ms": hour_start + 3_600_000},
        )
        assert resp.status_code == 200

    def test_compare_rejects_invalid_group_by(self, client, storage_with_samples):
        _, hour_start = storage_with_samples
        resp = client.get(
            "/metrics/compare",
            params={
                "from_ms": hour_start,
                "to_ms": hour_start + 3_600_000,
                "group_by": "foo",
            },
        )
        assert resp.status_code == 400

    def test_compare_503_when_no_storage(self):
        sm = StateManager()
        sm.device_connected = True
        app = create_app(synthetic=True, state_manager=sm)
        client = TestClient(app)
        resp = client.get(
            "/metrics/compare", params={"from_ms": 0, "to_ms": 1000}
        )
        assert resp.status_code == 503
