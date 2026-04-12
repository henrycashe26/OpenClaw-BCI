"""Tests for BCIReader and _generate_nl_summary in brainflow_reader module."""

from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pytest

from src.brainflow_reader import BCIReader, _generate_nl_summary
from src.state_manager import StateManager


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_state_manager() -> MagicMock:
    """Return a lightweight mock StateManager."""
    sm = MagicMock(spec=StateManager)
    sm.device_connected = False
    return sm


# ---------------------------------------------------------------------------
# _generate_nl_summary tests
# ---------------------------------------------------------------------------

class TestGenerateNlSummary:
    def test_good_signal_quality(self):
        """Signal quality >= 0.6 should be labelled 'good'."""
        result = _generate_nl_summary("focused", 0.85, 0.80, 0.20, 0.60, 0.75)
        assert "signal quality: good" in result

    def test_fair_signal_quality(self):
        """Signal quality >= 0.3 but < 0.6 should be labelled 'fair'."""
        result = _generate_nl_summary("relaxed", 0.70, 0.50, 0.60, 0.30, 0.45)
        assert "signal quality: fair" in result

    def test_poor_signal_quality(self):
        """Signal quality < 0.3 should be labelled 'poor'."""
        result = _generate_nl_summary("drowsy", 0.40, 0.30, 0.40, 0.50, 0.10)
        assert "signal quality: poor" in result

    def test_primary_state_uppercased(self):
        """The primary state should be rendered in uppercase."""
        result = _generate_nl_summary("meditative", 0.60, 0.40, 0.70, 0.25, 0.80)
        assert "MEDITATIVE" in result

    def test_format_includes_all_scores(self):
        """The summary should contain all numeric scores formatted to 2 decimals."""
        result = _generate_nl_summary("focused", 0.85, 0.80, 0.20, 0.60, 0.90)
        assert "confidence: 0.85" in result
        assert "attention: 0.80" in result
        assert "relaxation: 0.20" in result
        assert "cognitive_load: 0.60" in result

    def test_boundary_signal_quality_good(self):
        """Signal quality exactly at 0.6 should be 'good'."""
        result = _generate_nl_summary("active", 0.50, 0.50, 0.50, 0.50, 0.6)
        assert "signal quality: good" in result

    def test_boundary_signal_quality_fair(self):
        """Signal quality exactly at 0.3 should be 'fair'."""
        result = _generate_nl_summary("active", 0.50, 0.50, 0.50, 0.50, 0.3)
        assert "signal quality: fair" in result


# ---------------------------------------------------------------------------
# BCIReader tests
# ---------------------------------------------------------------------------

_BOARD_SHIM_PATH = "src.brainflow_reader.BoardShim"
_PARAMS_PATH = "src.brainflow_reader.BrainFlowInputParams"
_BOARD_IDS_PATH = "src.brainflow_reader.BoardIds"


@pytest.fixture
def mock_brainflow():
    """Patch BoardShim, BrainFlowInputParams, and BoardIds for all BCIReader tests."""
    with (
        patch(_BOARD_SHIM_PATH) as mock_board_cls,
        patch(_PARAMS_PATH) as mock_params_cls,
        patch(_BOARD_IDS_PATH) as mock_board_ids,
    ):
        mock_board_ids.SYNTHETIC_BOARD.value = -1
        mock_board_instance = MagicMock()
        mock_board_cls.return_value = mock_board_instance
        mock_board_cls.get_eeg_channels.return_value = [1, 2, 3, 4]
        yield {
            "board_cls": mock_board_cls,
            "board_instance": mock_board_instance,
            "params_cls": mock_params_cls,
            "board_ids": mock_board_ids,
        }


class TestBCIReaderInit:
    def test_synthetic_true_uses_synthetic_board_id(self, mock_brainflow):
        """When synthetic=True, board_id should be SYNTHETIC_BOARD.value."""
        sm = _make_state_manager()
        reader = BCIReader(sm, synthetic=True)
        assert reader._board_id == -1

    def test_synthetic_false_with_explicit_board_id(self, mock_brainflow):
        """When synthetic=False and board_id is given, that board_id should be used."""
        sm = _make_state_manager()
        reader = BCIReader(sm, synthetic=False, board_id=42)
        assert reader._board_id == 42

    def test_synthetic_false_no_board_id_defaults_to_synthetic(self, mock_brainflow):
        """When synthetic=False and board_id is None, defaults to SYNTHETIC_BOARD."""
        sm = _make_state_manager()
        reader = BCIReader(sm, synthetic=False, board_id=None)
        assert reader._board_id == mock_brainflow["board_ids"].SYNTHETIC_BOARD.value

    def test_session_id_format(self, mock_brainflow):
        """Session ID should follow 'session-<hex>' format."""
        sm = _make_state_manager()
        reader = BCIReader(sm, synthetic=True)
        assert reader._session_id.startswith("session-")
        hex_part = reader._session_id[len("session-"):]
        assert len(hex_part) == 12
        int(hex_part, 16)  # should not raise


class TestBCIReaderDeviceId:
    def test_device_id_property(self, mock_brainflow):
        """device_id should return 'brainflow-board-<board_id>'."""
        sm = _make_state_manager()
        reader = BCIReader(sm, synthetic=True)
        assert reader.device_id == f"brainflow-board-{reader._board_id}"


class TestBCIReaderStart:
    def test_start_prepares_session_and_starts_stream(self, mock_brainflow):
        """start() should call prepare_session, get_eeg_channels, start_stream."""
        sm = _make_state_manager()
        reader = BCIReader(sm, synthetic=True)
        reader._acquisition_loop = MagicMock()  # prevent real loop

        reader.start()

        mock_brainflow["board_instance"].prepare_session.assert_called_once()
        mock_brainflow["board_cls"].get_eeg_channels.assert_called_once_with(reader._board_id)
        mock_brainflow["board_instance"].start_stream.assert_called_once()

    def test_start_sets_device_connected(self, mock_brainflow):
        """start() should set device_connected=True on the state manager."""
        sm = _make_state_manager()
        reader = BCIReader(sm, synthetic=True)
        reader._acquisition_loop = MagicMock()

        reader.start()

        assert sm.device_connected is True


class TestBCIReaderStop:
    def test_stop_calls_stop_stream_and_release_session(self, mock_brainflow):
        """stop() should call stop_stream and release_session."""
        sm = _make_state_manager()
        reader = BCIReader(sm, synthetic=True)
        reader._running = True
        reader._thread = None

        reader.stop()

        mock_brainflow["board_instance"].stop_stream.assert_called_once()
        mock_brainflow["board_instance"].release_session.assert_called_once()

    def test_stop_sets_device_disconnected(self, mock_brainflow):
        """stop() should set device_connected=False on the state manager."""
        sm = _make_state_manager()
        reader = BCIReader(sm, synthetic=True)
        reader._running = True
        reader._thread = None

        reader.stop()

        assert sm.device_connected is False

    def test_stop_handles_stop_stream_exception(self, mock_brainflow):
        """If stop_stream raises, release_session should still be called."""
        sm = _make_state_manager()
        reader = BCIReader(sm, synthetic=True)
        reader._running = True
        reader._thread = None
        mock_brainflow["board_instance"].stop_stream.side_effect = RuntimeError("stream error")

        reader.stop()  # should not raise

        mock_brainflow["board_instance"].release_session.assert_called_once()
        assert sm.device_connected is False

    def test_stop_handles_release_session_exception(self, mock_brainflow):
        """If release_session raises, stop() should still complete gracefully."""
        sm = _make_state_manager()
        reader = BCIReader(sm, synthetic=True)
        reader._running = True
        reader._thread = None
        mock_brainflow["board_instance"].release_session.side_effect = RuntimeError("release error")

        reader.stop()  # should not raise

        assert sm.device_connected is False
