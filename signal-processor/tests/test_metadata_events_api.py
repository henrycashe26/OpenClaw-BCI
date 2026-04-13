"""Tests for the session metadata and event annotation HTTP API."""

import pytest
from fastapi.testclient import TestClient

from src.server import create_app
from src.state_manager import StateManager
from src.storage import Storage


@pytest.fixture
def client_and_storage():
    storage = Storage(":memory:")
    storage.create_session("sess1", "device1")
    sm = StateManager()
    sm.device_connected = True
    app = create_app(synthetic=True, state_manager=sm, storage=storage)
    client = TestClient(app)
    yield client, storage
    storage.close()


class TestMetadataGet:
    def test_get_empty_metadata(self, client_and_storage):
        client, _ = client_and_storage
        resp = client.get("/sessions/sess1/metadata")
        assert resp.status_code == 200
        assert resp.json() == {"session_id": "sess1", "metadata": None}

    def test_get_metadata_after_set(self, client_and_storage):
        client, storage = client_and_storage
        storage.update_session_metadata("sess1", {"project": "foo"})
        resp = client.get("/sessions/sess1/metadata")
        assert resp.status_code == 200
        assert resp.json() == {
            "session_id": "sess1",
            "metadata": {"project": "foo"},
        }

    def test_get_metadata_unknown_session_is_404(self, client_and_storage):
        client, _ = client_and_storage
        resp = client.get("/sessions/ghost/metadata")
        assert resp.status_code == 404


class TestMetadataPost:
    def test_post_sets_metadata(self, client_and_storage):
        client, storage = client_and_storage
        resp = client.post(
            "/sessions/sess1/metadata",
            json={"activity": "coding", "project": "bci"},
        )
        assert resp.status_code == 200
        stored = storage.get_session("sess1")
        assert stored["metadata"] == {"activity": "coding", "project": "bci"}

    def test_post_replaces_existing_metadata(self, client_and_storage):
        client, storage = client_and_storage
        storage.update_session_metadata("sess1", {"old": "value"})
        client.post("/sessions/sess1/metadata", json={"new": "value"})
        stored = storage.get_session("sess1")
        assert stored["metadata"] == {"new": "value"}

    def test_post_unknown_session_is_404(self, client_and_storage):
        client, _ = client_and_storage
        resp = client.post("/sessions/ghost/metadata", json={"k": "v"})
        assert resp.status_code == 404


class TestEventsPost:
    def test_post_event_inserts(self, client_and_storage):
        client, storage = client_and_storage
        resp = client.post(
            "/sessions/sess1/events",
            json={
                "timestamp_unix_ms": 1000,
                "event_type": "task_start",
                "payload": {"task": "debug"},
            },
        )
        assert resp.status_code == 200
        events = storage.query_events("sess1")
        assert len(events) == 1
        assert events[0]["event_type"] == "task_start"
        assert events[0]["payload"] == {"task": "debug"}

    def test_post_event_without_payload(self, client_and_storage):
        client, storage = client_and_storage
        resp = client.post(
            "/sessions/sess1/events",
            json={"timestamp_unix_ms": 2000, "event_type": "break_start"},
        )
        assert resp.status_code == 200
        events = storage.query_events("sess1")
        assert len(events) == 1
        assert events[0]["payload"] is None

    def test_post_event_unknown_session_is_404(self, client_and_storage):
        client, _ = client_and_storage
        resp = client.post(
            "/sessions/ghost/events",
            json={"timestamp_unix_ms": 1000, "event_type": "task_start"},
        )
        assert resp.status_code == 404

    def test_post_event_rejects_negative_timestamp(self, client_and_storage):
        client, _ = client_and_storage
        resp = client.post(
            "/sessions/sess1/events",
            json={"timestamp_unix_ms": -1, "event_type": "bad"},
        )
        assert resp.status_code == 400

    def test_post_event_missing_type_is_422(self, client_and_storage):
        client, _ = client_and_storage
        resp = client.post(
            "/sessions/sess1/events",
            json={"timestamp_unix_ms": 1000},
        )
        assert resp.status_code == 422


class TestEventsGet:
    def test_get_events_empty(self, client_and_storage):
        client, _ = client_and_storage
        resp = client.get("/sessions/sess1/events")
        assert resp.status_code == 200
        assert resp.json() == {"session_id": "sess1", "events": []}

    def test_get_events_returns_all(self, client_and_storage):
        client, storage = client_and_storage
        storage.insert_event("sess1", 1000, "task_start")
        storage.insert_event("sess1", 2000, "break_start")
        resp = client.get("/sessions/sess1/events")
        data = resp.json()
        assert len(data["events"]) == 2

    def test_get_events_filter_by_type(self, client_and_storage):
        client, storage = client_and_storage
        storage.insert_event("sess1", 1000, "task_start")
        storage.insert_event("sess1", 2000, "break_start")
        storage.insert_event("sess1", 3000, "task_start")
        resp = client.get("/sessions/sess1/events", params={"type": "task_start"})
        data = resp.json()
        assert len(data["events"]) == 2
        assert all(e["event_type"] == "task_start" for e in data["events"])

    def test_get_events_filter_by_time_range(self, client_and_storage):
        client, storage = client_and_storage
        for t in [1000, 2000, 3000, 4000]:
            storage.insert_event("sess1", t, "custom")
        resp = client.get(
            "/sessions/sess1/events",
            params={"from_ms": 2000, "to_ms": 3000},
        )
        data = resp.json()
        assert len(data["events"]) == 2

    def test_get_events_unknown_session_is_404(self, client_and_storage):
        client, _ = client_and_storage
        resp = client.get("/sessions/ghost/events")
        assert resp.status_code == 404


class TestPersistenceDisabled:
    def test_endpoints_503_when_no_storage(self):
        sm = StateManager()
        sm.device_connected = True
        # No storage passed - persistence endpoints should 503
        app = create_app(synthetic=True, state_manager=sm)
        client = TestClient(app)
        resp = client.get("/sessions/sess1/metadata")
        assert resp.status_code == 503
        resp = client.post("/sessions/sess1/metadata", json={})
        assert resp.status_code == 503
        resp = client.post(
            "/sessions/sess1/events",
            json={"timestamp_unix_ms": 1000, "event_type": "x"},
        )
        assert resp.status_code == 503
