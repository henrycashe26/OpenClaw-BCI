"""Tests for SessionRecorder.

Verifies JSONL recording lifecycle: start, record, stop, and thread safety.
"""

import json
import os
import threading
import time

import pytest

from src.recorder import SessionRecorder


@pytest.fixture
def tmp_jsonl(tmp_path):
    """Provide a temporary JSONL file path."""
    return str(tmp_path / "test_session.jsonl")


def _make_bci_state(label: str = "neutral") -> dict:
    """Helper to build a minimal BCIState dict for recording."""
    return {
        "timestamp_unix_ms": int(time.time() * 1000),
        "session_id": "sess-test",
        "device_id": "dev-test",
        "state": {"primary": label, "confidence": 0.9},
        "scores": {"attention": 0.5, "relaxation": 0.5, "cognitive_load": 0.5},
        "signal_quality": 0.9,
        "staleness_ms": 0,
        "natural_language_summary": f"state: {label}",
    }


class TestRecorderLifecycle:
    def test_start_and_stop(self, tmp_jsonl):
        """Recorder should start and stop without error."""
        rec = SessionRecorder(tmp_jsonl)
        rec.start()
        assert rec.is_recording is True
        count = rec.stop()
        assert rec.is_recording is False
        assert count == 0

    def test_double_start_raises(self, tmp_jsonl):
        """Calling start() twice should raise RuntimeError."""
        rec = SessionRecorder(tmp_jsonl)
        rec.start()
        with pytest.raises(RuntimeError, match="already started"):
            rec.start()
        rec.stop()

    def test_stop_without_start(self, tmp_jsonl):
        """Stopping before starting should return 0 and not raise."""
        rec = SessionRecorder(tmp_jsonl)
        count = rec.stop()
        assert count == 0


class TestRecording:
    def test_record_writes_jsonl(self, tmp_jsonl):
        """Each recorded state should appear as a valid JSON line."""
        rec = SessionRecorder(tmp_jsonl)
        rec.start()
        rec.record(_make_bci_state("focused"))
        rec.record(_make_bci_state("relaxed"))
        count = rec.stop()
        assert count == 2

        with open(tmp_jsonl, "r", encoding="utf-8") as f:
            lines = f.readlines()
        assert len(lines) == 2
        for line in lines:
            parsed = json.loads(line)
            assert "state" in parsed
            assert "timestamp_unix_ms" in parsed

    def test_record_before_start_is_noop(self, tmp_jsonl):
        """Recording without start() should silently do nothing."""
        rec = SessionRecorder(tmp_jsonl)
        rec.record(_make_bci_state())
        assert rec.lines_recorded == 0

    def test_lines_recorded_counter(self, tmp_jsonl):
        """lines_recorded property should track the number of records."""
        rec = SessionRecorder(tmp_jsonl)
        rec.start()
        assert rec.lines_recorded == 0
        rec.record(_make_bci_state())
        rec.record(_make_bci_state())
        rec.record(_make_bci_state())
        assert rec.lines_recorded == 3
        rec.stop()


class TestRecordAfterStop:
    def test_record_after_stop_is_noop(self, tmp_jsonl):
        """Recording after stop() should silently do nothing."""
        rec = SessionRecorder(tmp_jsonl)
        rec.start()
        rec.record(_make_bci_state("before"))
        rec.stop()
        rec.record(_make_bci_state("after"))
        # Only the 'before' record should be in the file
        with open(tmp_jsonl, "r", encoding="utf-8") as f:
            lines = f.readlines()
        assert len(lines) == 1
        assert json.loads(lines[0])["state"]["primary"] == "before"

    def test_is_recording_reflects_state(self, tmp_jsonl):
        """is_recording should be False before start, True after, False after stop."""
        rec = SessionRecorder(tmp_jsonl)
        assert rec.is_recording is False
        rec.start()
        assert rec.is_recording is True
        rec.stop()
        assert rec.is_recording is False


class TestRecorderThreadSafety:
    def test_concurrent_writes(self, tmp_jsonl):
        """Multiple threads writing concurrently should not corrupt the file."""
        rec = SessionRecorder(tmp_jsonl)
        rec.start()
        errors = []

        def _writer(n: int):
            try:
                for i in range(50):
                    rec.record(_make_bci_state(f"thread-{n}-{i}"))
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=_writer, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        count = rec.stop()
        assert len(errors) == 0
        assert count == 200

        # Every line should be valid JSON
        with open(tmp_jsonl, "r", encoding="utf-8") as f:
            lines = f.readlines()
        assert len(lines) == 200
        for line in lines:
            json.loads(line)  # Should not raise
