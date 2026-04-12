"""Shared pytest fixtures for the signal processor test suite.

Fixtures defined here are available to every test file without import.
"""

import time

import pytest

from src.state_manager import StateManager


def _make_bci_state(
    primary: str = "focused",
    confidence: float = 0.85,
    signal_quality: float = 0.9,
    session_id: str = "test-session",
    device_id: str = "test-device",
) -> dict:
    """Build a minimal valid BCIState dict for tests.

    Kept as a helper (not a fixture) so tests can call it with arguments.
    """
    return {
        "timestamp_unix_ms": int(time.time() * 1000),
        "session_id": session_id,
        "device_id": device_id,
        "state": {"primary": primary, "confidence": confidence, "secondary": []},
        "scores": {
            "attention": 0.8,
            "relaxation": 0.2,
            "cognitive_load": 0.6,
        },
        "band_powers": {
            "delta": 5.0,
            "theta": 3.0,
            "alpha": 4.0,
            "beta": 8.0,
            "gamma": 1.0,
        },
        "signal_quality": signal_quality,
        "artifact_probability": 0.05,
        "staleness_ms": 0,
        "natural_language_summary": f"User brain state: {primary.upper()}",
    }


@pytest.fixture
def make_bci_state():
    """Factory fixture for building BCIState dicts with custom overrides."""
    return _make_bci_state


@pytest.fixture
def empty_state_manager() -> StateManager:
    """A StateManager with no state yet, device_connected=False."""
    return StateManager()


@pytest.fixture
def connected_state_manager() -> StateManager:
    """A StateManager marked device_connected with one sample state loaded."""
    sm = StateManager()
    sm.device_connected = True
    sm.update_state(_make_bci_state())
    return sm
