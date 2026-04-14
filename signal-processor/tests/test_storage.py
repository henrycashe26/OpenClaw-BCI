"""Tests for the SQLite persistence layer."""

import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.storage import Storage


@pytest.fixture
def storage(tmp_path):
    db_path = tmp_path / "test.db"
    s = Storage(str(db_path))
    yield s
    s.close()


def _sample_state(
    primary: str = "focused",
    attention: float = 0.75,
    timestamp_ms: int | None = None,
) -> dict:
    return {
        "timestamp_unix_ms": timestamp_ms or int(time.time() * 1000),
        "state": {"primary": primary, "confidence": 0.85},
        "scores": {
            "attention": attention,
            "relaxation": 0.4,
            "cognitive_load": 0.5,
        },
        "band_powers": {
            "delta": 1.0,
            "theta": 2.0,
            "alpha": 3.0,
            "beta": 4.0,
            "gamma": 0.5,
        },
        "signal_quality": 0.9,
    }


class TestStorageInit:
    def test_creates_db_file(self, tmp_path):
        db_path = tmp_path / "new.db"
        s = Storage(str(db_path))
        try:
            assert db_path.exists()
        finally:
            s.close()

    def test_idempotent_init(self, tmp_path):
        db_path = tmp_path / "idempotent.db"
        s1 = Storage(str(db_path))
        s1.close()
        # Opening again should not wipe the schema
        s2 = Storage(str(db_path))
        try:
            s2.create_session("sess1", "device1")
            assert s2.get_session("sess1") is not None
        finally:
            s2.close()

    def test_in_memory_db(self):
        s = Storage(":memory:")
        try:
            s.create_session("sess1", "device1")
            assert s.get_session("sess1") is not None
        finally:
            s.close()


class TestSessions:
    def test_create_and_get_session(self, storage):
        storage.create_session("sess1", "device1")
        session = storage.get_session("sess1")
        assert session is not None
        assert session["session_id"] == "sess1"
        assert session["device_id"] == "device1"
        assert session["started_at_ms"] > 0
        assert session["ended_at_ms"] is None

    def test_create_session_with_metadata(self, storage):
        storage.create_session(
            "sess2", "device2", metadata={"project": "foo", "activity": "coding"}
        )
        session = storage.get_session("sess2")
        assert session["metadata"] == {"project": "foo", "activity": "coding"}

    def test_end_session(self, storage):
        storage.create_session("sess3", "device3")
        storage.end_session("sess3")
        session = storage.get_session("sess3")
        assert session["ended_at_ms"] is not None

    def test_get_unknown_session_returns_none(self, storage):
        assert storage.get_session("nonexistent") is None

    def test_update_session_metadata(self, storage):
        storage.create_session("sess4", "device4", metadata={"a": 1})
        storage.update_session_metadata("sess4", {"a": 1, "b": 2})
        session = storage.get_session("sess4")
        assert session["metadata"] == {"a": 1, "b": 2}


class TestStateSamples:
    def test_insert_and_query(self, storage):
        storage.create_session("sess1", "device1")
        storage.insert_state_sample("sess1", _sample_state(timestamp_ms=1000))
        storage.insert_state_sample("sess1", _sample_state(timestamp_ms=2000))
        samples = storage.query_state_samples("sess1")
        assert len(samples) == 2
        assert samples[0]["timestamp_ms"] == 1000
        assert samples[1]["timestamp_ms"] == 2000

    def test_time_range_filter(self, storage):
        storage.create_session("sess1", "device1")
        for t in [1000, 2000, 3000, 4000]:
            storage.insert_state_sample("sess1", _sample_state(timestamp_ms=t))
        samples = storage.query_state_samples("sess1", from_ms=2000, to_ms=3000)
        assert len(samples) == 2
        assert samples[0]["timestamp_ms"] == 2000
        assert samples[1]["timestamp_ms"] == 3000

    def test_sample_contains_expected_fields(self, storage):
        storage.create_session("sess1", "device1")
        storage.insert_state_sample(
            "sess1",
            _sample_state(primary="relaxed", attention=0.3, timestamp_ms=5000),
        )
        [row] = storage.query_state_samples("sess1")
        assert row["primary_state"] == "relaxed"
        assert row["attention"] == pytest.approx(0.3)
        assert row["relaxation"] == pytest.approx(0.4)
        assert row["cognitive_load"] == pytest.approx(0.5)
        assert row["signal_quality"] == pytest.approx(0.9)
        assert row["band_powers"] == {
            "delta": 1.0,
            "theta": 2.0,
            "alpha": 3.0,
            "beta": 4.0,
            "gamma": 0.5,
        }

    def test_handles_missing_optional_fields(self, storage):
        storage.create_session("sess1", "device1")
        minimal = {"timestamp_unix_ms": 123, "state": {}, "scores": {}}
        storage.insert_state_sample("sess1", minimal)
        [row] = storage.query_state_samples("sess1")
        assert row["primary_state"] is None
        assert row["attention"] is None


class TestEvents:
    def test_insert_and_query_event(self, storage):
        storage.create_session("sess1", "device1")
        storage.insert_event(
            "sess1",
            timestamp_ms=1000,
            event_type="task_start",
            payload={"task": "debugging"},
        )
        events = storage.query_events("sess1")
        assert len(events) == 1
        assert events[0]["event_type"] == "task_start"
        assert events[0]["payload"] == {"task": "debugging"}

    def test_filter_events_by_type(self, storage):
        storage.create_session("sess1", "device1")
        storage.insert_event("sess1", 1000, "task_start")
        storage.insert_event("sess1", 2000, "break_start")
        storage.insert_event("sess1", 3000, "task_start")
        events = storage.query_events("sess1", event_type="task_start")
        assert len(events) == 2
        assert all(e["event_type"] == "task_start" for e in events)

    def test_filter_events_by_time_range(self, storage):
        storage.create_session("sess1", "device1")
        for t in [1000, 2000, 3000, 4000]:
            storage.insert_event("sess1", t, "custom")
        events = storage.query_events("sess1", from_ms=2000, to_ms=3000)
        assert len(events) == 2

    def test_event_without_payload(self, storage):
        storage.create_session("sess1", "device1")
        storage.insert_event("sess1", 1000, "break_start")
        [e] = storage.query_events("sess1")
        assert e["payload"] is None


class TestCalibrationBaselines:
    def test_save_and_get(self, storage):
        thresholds = {
            "attention_mean": 0.62,
            "attention_std": 0.08,
            "relaxation_mean": 0.5,
        }
        storage.save_baseline("alice", thresholds)
        baseline = storage.get_baseline("alice")
        assert baseline is not None
        assert baseline["user_id"] == "alice"
        assert baseline["thresholds"] == thresholds
        assert baseline["created_at_ms"] > 0

    def test_save_overwrites_existing(self, storage):
        storage.save_baseline("alice", {"v": 1})
        storage.save_baseline("alice", {"v": 2})
        baseline = storage.get_baseline("alice")
        assert baseline["thresholds"] == {"v": 2}

    def test_get_unknown_user_returns_none(self, storage):
        assert storage.get_baseline("bob") is None


class TestConcurrency:
    def test_concurrent_sample_inserts(self, storage):
        storage.create_session("sess1", "device1")
        errors = []

        def worker(start: int, n: int):
            try:
                for i in range(n):
                    storage.insert_state_sample("sess1", _sample_state(timestamp_ms=start + i))
            except Exception as e:
                errors.append(e)

        with ThreadPoolExecutor(max_workers=4) as ex:
            futures = [ex.submit(worker, 1000 * i, 50) for i in range(4)]
            for f in futures:
                f.result()

        assert errors == []
        samples = storage.query_state_samples("sess1")
        assert len(samples) == 200


class TestDropSession:
    def test_drop_removes_session_and_samples(self, storage):
        storage.create_session("sess1", "device1")
        storage.insert_state_sample("sess1", _sample_state(timestamp_ms=1000))
        storage.insert_event("sess1", 1000, "task_start")
        storage.drop_session("sess1")
        assert storage.get_session("sess1") is None
        assert storage.query_state_samples("sess1") == []
        assert storage.query_events("sess1") == []
