"""Tests for the TrendTracker rolling-window brain state aggregator."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.trend_tracker import TrendSnapshot, TrendTracker


def _make_state(
    primary: str = "focused",
    attention: float = 0.7,
    relaxation: float = 0.5,
    cognitive_load: float = 0.4,
    timestamp_unix_ms: int | None = None,
) -> dict:
    return {
        "timestamp_unix_ms": timestamp_unix_ms or int(time.time() * 1000),
        "session_id": "t",
        "device_id": "d",
        "state": {"primary": primary, "confidence": 0.8, "secondary": []},
        "scores": {
            "attention": attention,
            "relaxation": relaxation,
            "cognitive_load": cognitive_load,
        },
        "signal_quality": 0.9,
        "natural_language_summary": "",
    }


class TestTrendTrackerInit:
    def test_empty_tracker_has_no_samples(self):
        tracker = TrendTracker()
        assert tracker.get_trend().sample_count == 0

    def test_custom_window_sizes_accepted(self):
        tracker = TrendTracker(window_sizes_s=(30, 120))
        assert tracker.get_trend().sample_count == 0

    def test_default_window_sizes_are_sensible(self):
        tracker = TrendTracker()
        # Should include at least 60s, 600s, 3600s or similar
        assert max(tracker._window_sizes_s) >= 600


class TestTrendTrackerUpdate:
    def test_single_update_increments_sample_count(self):
        tracker = TrendTracker()
        tracker.update(_make_state())
        assert tracker.get_trend().sample_count == 1

    def test_multiple_updates_accumulate(self):
        tracker = TrendTracker()
        now = int(time.time() * 1000)
        for i in range(10):
            tracker.update(_make_state(timestamp_unix_ms=now + i * 100))
        assert tracker.get_trend().sample_count == 10

    def test_old_samples_evicted_beyond_longest_window(self):
        tracker = TrendTracker(window_sizes_s=(1,))  # 1 second max window
        now = int(time.time() * 1000)
        # Add a sample 10 seconds ago
        tracker.update(_make_state(timestamp_unix_ms=now - 10_000))
        # Add a current sample
        tracker.update(_make_state(timestamp_unix_ms=now))
        # Old sample should be evicted
        assert tracker.get_trend().sample_count == 1

    def test_missing_scores_default_to_zero(self):
        tracker = TrendTracker()
        tracker.update({"timestamp_unix_ms": 1000, "scores": None})
        snap = tracker.get_trend()
        assert snap.sample_count == 1
        assert snap.attention_avg_1m == 0.0


class TestTrendTrackerAverages:
    def test_averages_computed_from_samples(self):
        tracker = TrendTracker(window_sizes_s=(60, 600, 3600))
        now = int(time.time() * 1000)
        # Add 5 samples with attention 0.8 each, within the 1-minute window
        for i in range(5):
            tracker.update(_make_state(attention=0.8, timestamp_unix_ms=now - i * 100))
        snap = tracker.get_trend()
        assert snap.attention_avg_1m == pytest.approx(0.8, abs=0.001)
        assert snap.attention_avg_10m == pytest.approx(0.8, abs=0.001)

    def test_cognitive_load_average(self):
        tracker = TrendTracker()
        now = int(time.time() * 1000)
        for i in range(10):
            tracker.update(_make_state(cognitive_load=0.5, timestamp_unix_ms=now - i * 100))
        snap = tracker.get_trend()
        assert snap.cognitive_load_avg_1m == pytest.approx(0.5, abs=0.001)

    def test_different_values_average_correctly(self):
        tracker = TrendTracker()
        now = int(time.time() * 1000)
        # Attention values: 0.2, 0.4, 0.6, 0.8 -> mean 0.5
        for i, attn in enumerate([0.2, 0.4, 0.6, 0.8]):
            tracker.update(_make_state(attention=attn, timestamp_unix_ms=now - i * 100))
        snap = tracker.get_trend()
        assert snap.attention_avg_1m == pytest.approx(0.5, abs=0.001)


class TestTrendTrackerFatigueScore:
    def test_fatigue_score_in_unit_interval_for_any_input(self):
        tracker = TrendTracker()
        now = int(time.time() * 1000)
        tracker.update(
            _make_state(
                attention=0.1,
                relaxation=0.0,
                cognitive_load=1.0,
                timestamp_unix_ms=now,
            )
        )
        snap = tracker.get_trend()
        assert 0.0 <= snap.fatigue_score <= 1.0

    def test_low_load_and_high_attention_yields_low_fatigue(self):
        tracker = TrendTracker()
        now = int(time.time() * 1000)
        for i in range(20):
            tracker.update(
                _make_state(
                    attention=0.9,
                    relaxation=0.6,
                    cognitive_load=0.2,
                    timestamp_unix_ms=now - i * 100,
                )
            )
        snap = tracker.get_trend()
        assert snap.fatigue_score < 0.4

    def test_high_load_and_low_attention_yields_high_fatigue(self):
        tracker = TrendTracker()
        now = int(time.time() * 1000)
        for i in range(20):
            tracker.update(
                _make_state(
                    attention=0.15,
                    relaxation=0.2,
                    cognitive_load=0.85,
                    timestamp_unix_ms=now - i * 100,
                )
            )
        snap = tracker.get_trend()
        assert snap.fatigue_score > 0.6

    def test_empty_tracker_returns_zero_fatigue(self):
        tracker = TrendTracker()
        snap = tracker.get_trend()
        assert snap.fatigue_score == 0.0
        assert snap.fatigue_trend == "stable"


class TestTrendTrackerDirection:
    def test_improving_trend_when_recent_attention_higher(self):
        tracker = TrendTracker()
        now = int(time.time() * 1000)
        # Old samples with low attention
        for i in range(10):
            tracker.update(
                _make_state(
                    attention=0.3,
                    timestamp_unix_ms=now - (500 * 1000) + i * 100,
                )
            )
        # Recent samples with high attention
        for i in range(10):
            tracker.update(
                _make_state(
                    attention=0.9,
                    timestamp_unix_ms=now - i * 100,
                )
            )
        snap = tracker.get_trend()
        assert snap.fatigue_trend == "improving"

    def test_worsening_trend_when_recent_attention_lower(self):
        tracker = TrendTracker()
        now = int(time.time() * 1000)
        for i in range(10):
            tracker.update(
                _make_state(
                    attention=0.9,
                    timestamp_unix_ms=now - (500 * 1000) + i * 100,
                )
            )
        for i in range(10):
            tracker.update(
                _make_state(
                    attention=0.3,
                    timestamp_unix_ms=now - i * 100,
                )
            )
        snap = tracker.get_trend()
        assert snap.fatigue_trend == "worsening"

    def test_stable_trend_when_attention_flat(self):
        tracker = TrendTracker()
        now = int(time.time() * 1000)
        for i in range(20):
            tracker.update(
                _make_state(
                    attention=0.7,
                    timestamp_unix_ms=now - (i * 10_000),
                )
            )
        snap = tracker.get_trend()
        assert snap.fatigue_trend == "stable"


class TestTrendTrackerThreadSafety:
    def test_concurrent_updates_do_not_crash(self):
        tracker = TrendTracker()
        errors = []

        def writer(n: int):
            try:
                now = int(time.time() * 1000)
                for i in range(n):
                    tracker.update(_make_state(timestamp_unix_ms=now + i))
            except Exception as e:
                errors.append(e)

        with ThreadPoolExecutor(max_workers=4) as ex:
            futures = [ex.submit(writer, 100) for _ in range(4)]
            for f in futures:
                f.result()

        assert errors == []
        assert tracker.get_trend().sample_count == 400

    def test_concurrent_read_write(self):
        tracker = TrendTracker()
        stop = threading.Event()
        errors = []

        def writer():
            now = int(time.time() * 1000)
            i = 0
            while not stop.is_set():
                try:
                    tracker.update(_make_state(timestamp_unix_ms=now + i))
                    i += 1
                except Exception as e:
                    errors.append(e)
                    return

        def reader():
            while not stop.is_set():
                try:
                    tracker.get_trend()
                except Exception as e:
                    errors.append(e)
                    return

        threads = [threading.Thread(target=writer), threading.Thread(target=reader)]
        for t in threads:
            t.start()
        time.sleep(0.1)
        stop.set()
        for t in threads:
            t.join()

        assert errors == []


class TestTrendSnapshotShape:
    def test_snapshot_has_expected_fields(self):
        tracker = TrendTracker()
        tracker.update(_make_state())
        snap = tracker.get_trend()
        assert isinstance(snap, TrendSnapshot)
        assert hasattr(snap, "attention_avg_1m")
        assert hasattr(snap, "attention_avg_10m")
        assert hasattr(snap, "cognitive_load_avg_1m")
        assert hasattr(snap, "cognitive_load_avg_10m")
        assert hasattr(snap, "cognitive_load_avg_1h")
        assert hasattr(snap, "fatigue_score")
        assert hasattr(snap, "fatigue_trend")
        assert hasattr(snap, "sample_count")
        assert hasattr(snap, "flow_probability")


class TestTrendTrackerFlowProbability:
    def test_empty_tracker_has_zero_flow(self):
        tracker = TrendTracker()
        snap = tracker.get_trend()
        assert snap.flow_probability == 0.0

    def test_sustained_focus_yields_high_flow(self):
        tracker = TrendTracker()
        now = int(time.time() * 1000)
        # 20 samples with sustained high attention and moderate relaxation
        for i in range(20):
            tracker.update(
                _make_state(
                    attention=0.85,
                    relaxation=0.5,
                    cognitive_load=0.4,
                    timestamp_unix_ms=now - i * 100,
                )
            )
        snap = tracker.get_trend()
        assert snap.flow_probability > 0.55

    def test_jittery_attention_yields_low_flow(self):
        tracker = TrendTracker()
        now = int(time.time() * 1000)
        # High average attention but wildly oscillating
        oscillating = [0.95, 0.2, 0.9, 0.15, 0.85, 0.25, 0.9, 0.2, 0.85, 0.3]
        for i, attn in enumerate(oscillating):
            tracker.update(
                _make_state(
                    attention=attn,
                    relaxation=0.5,
                    cognitive_load=0.4,
                    timestamp_unix_ms=now - i * 100,
                )
            )
        snap = tracker.get_trend()
        assert snap.flow_probability < 0.4

    def test_flow_probability_in_unit_interval(self):
        tracker = TrendTracker()
        now = int(time.time() * 1000)
        for i in range(5):
            tracker.update(
                _make_state(
                    attention=0.7,
                    timestamp_unix_ms=now - i * 100,
                )
            )
        snap = tracker.get_trend()
        assert 0.0 <= snap.flow_probability <= 1.0
