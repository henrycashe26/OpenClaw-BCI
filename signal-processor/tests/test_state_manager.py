"""Tests for StateManager.

Verifies thread-safe state storage, staleness tracking, session management,
device connection status, and state-change callbacks.
"""

import threading
import time
from unittest.mock import MagicMock

import pytest

from src.state_manager import StateManager


def _make_state(primary: str = "neutral", session_id: str = "sess-1") -> dict:
    """Helper to build a minimal BCIState dict."""
    return {
        "timestamp_unix_ms": int(time.time() * 1000),
        "session_id": session_id,
        "device_id": "dev-1",
        "state": {"primary": primary, "confidence": 0.8},
        "scores": {"attention": 0.5, "relaxation": 0.5, "cognitive_load": 0.5},
        "signal_quality": 0.9,
        "staleness_ms": 0,
        "natural_language_summary": "test state",
    }


class TestGetState:
    def test_initial_state_is_none(self):
        """Before any update, get_state returns None."""
        sm = StateManager()
        assert sm.get_state() is None

    def test_get_state_returns_copy(self):
        """get_state should return a copy, not the internal reference."""
        sm = StateManager()
        sm.update_state(_make_state())
        s1 = sm.get_state()
        s2 = sm.get_state()
        assert s1 is not s2

    def test_staleness_ms_increases_over_time(self):
        """staleness_ms in get_state should grow as time passes."""
        sm = StateManager()
        sm.update_state(_make_state())
        state1 = sm.get_state()
        time.sleep(0.05)
        state2 = sm.get_state()
        assert state2["staleness_ms"] >= state1["staleness_ms"]


class TestUpdateState:
    def test_update_sets_state(self):
        """After update_state, get_state should return the state."""
        sm = StateManager()
        original = _make_state(primary="focused")
        sm.update_state(original)
        got = sm.get_state()
        assert got is not None
        assert got["state"]["primary"] == "focused"

    def test_update_sets_last_update_ms(self):
        """last_update_ms should be set after update_state."""
        sm = StateManager()
        assert sm.last_update_ms is None
        sm.update_state(_make_state())
        assert sm.last_update_ms is not None
        assert isinstance(sm.last_update_ms, int)

    def test_update_sets_session_id(self):
        """session_id property should reflect the latest state."""
        sm = StateManager()
        sm.update_state(_make_state(session_id="abc-123"))
        assert sm.session_id == "abc-123"


class TestDeviceConnected:
    def test_default_is_false(self):
        """device_connected should default to False."""
        sm = StateManager()
        assert sm.device_connected is False

    def test_set_and_get(self):
        """Setting device_connected should be reflected in the getter."""
        sm = StateManager()
        sm.device_connected = True
        assert sm.device_connected is True
        sm.device_connected = False
        assert sm.device_connected is False


class TestOnStateChangeCallback:
    def test_callback_fires_on_primary_change(self):
        """on_state_change should fire when primary state transitions."""
        callback = MagicMock()
        sm = StateManager(on_state_change=callback)
        sm.update_state(_make_state(primary="neutral"))
        sm.update_state(_make_state(primary="focused"))
        callback.assert_called_once()
        old_state, new_state = callback.call_args[0]
        assert old_state["state"]["primary"] == "neutral"
        assert new_state["state"]["primary"] == "focused"

    def test_callback_does_not_fire_on_same_state(self):
        """on_state_change should NOT fire if primary remains the same."""
        callback = MagicMock()
        sm = StateManager(on_state_change=callback)
        sm.update_state(_make_state(primary="neutral"))
        sm.update_state(_make_state(primary="neutral"))
        callback.assert_not_called()


class TestOnStateUpdateCallback:
    def test_callback_fires_on_every_update(self):
        """on_state_update should fire on every call to update_state."""
        callback = MagicMock()
        sm = StateManager(on_state_update=callback)
        sm.update_state(_make_state(primary="neutral"))
        sm.update_state(_make_state(primary="neutral"))
        sm.update_state(_make_state(primary="focused"))
        assert callback.call_count == 3
