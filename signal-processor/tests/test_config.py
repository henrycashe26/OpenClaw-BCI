"""Tests for configuration module.

Verifies that config values are loaded from environment variables with
correct types and defaults, and that derived values are computed correctly.
"""

import importlib
import os

import pytest


class TestDefaults:
    """Config module should provide sensible defaults when no env vars are set."""

    def test_default_port(self):
        """Default BCI_PORT should be 7680."""
        from src import config

        assert config.PORT == 7680

    def test_default_host(self):
        """Default BCI_HOST should be 127.0.0.1."""
        from src import config

        assert config.HOST == "127.0.0.1"

    def test_default_sample_rate(self):
        """Default BCI_SAMPLE_RATE should be 250."""
        from src import config

        assert config.SAMPLE_RATE == 250

    def test_default_model_path_is_none(self):
        """MODEL_PATH should be None when BCI_MODEL_PATH is not set."""
        from src import config

        assert config.MODEL_PATH is None


class TestDerivedValues:
    """Derived values should be computed correctly from base config."""

    def test_window_size_samples_at_default(self):
        """WINDOW_SIZE_SAMPLES = SAMPLE_RATE * WINDOW_SIZE_MS / 1000."""
        from src import config

        expected = int(config.SAMPLE_RATE * config.WINDOW_SIZE_MS / 1000)
        assert config.WINDOW_SIZE_SAMPLES == expected

    def test_window_size_samples_value(self):
        """With defaults (250 Hz, 1000 ms), WINDOW_SIZE_SAMPLES should be 250."""
        from src import config

        assert config.WINDOW_SIZE_SAMPLES == 250


class TestEnvironmentOverrides:
    """Config values should be overridable via environment variables."""

    def test_port_override(self, monkeypatch):
        """BCI_PORT env var should override the default port."""
        monkeypatch.setenv("BCI_PORT", "9999")
        import src.config as config_mod

        reloaded = importlib.reload(config_mod)
        assert reloaded.PORT == 9999
        # Restore
        monkeypatch.delenv("BCI_PORT", raising=False)
        importlib.reload(config_mod)
