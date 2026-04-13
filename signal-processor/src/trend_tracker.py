"""Rolling-window tracker for brain state trends and cumulative fatigue.

Instantaneous brain state tells you what the user is feeling right now.
This module adds memory: it buffers recent states and exposes time-windowed
averages plus a composite fatigue score. Foundation for flow-state detection,
break suggestions, and any UX that says "you've been X for a while."
"""

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

from .flow import compute_flow_probability


@dataclass
class TrendSnapshot:
    """A point-in-time view of brain state trends across multiple windows."""

    attention_avg_1m: float
    attention_avg_10m: float
    cognitive_load_avg_1m: float
    cognitive_load_avg_10m: float
    cognitive_load_avg_1h: float
    fatigue_score: float
    fatigue_trend: str  # "improving", "stable", "worsening"
    flow_probability: float
    sample_count: int


class TrendTracker:
    """Thread-safe rolling-window aggregator for BCI state samples.

    Keeps samples within the longest requested window and computes
    time-averaged metrics on demand. The composite fatigue score weights
    cognitive load, stress proxy, and attention decline over a 10-minute
    window (matching typical break-recommendation cadence).

    Args:
        window_sizes_s: Tuple of window sizes in seconds. The longest
            determines the eviction horizon. Default (60, 600, 3600)
            gives 1-minute, 10-minute, and 1-hour views.
    """

    def __init__(self, window_sizes_s: tuple[int, ...] = (60, 600, 3600)) -> None:
        if not window_sizes_s:
            raise ValueError("window_sizes_s must contain at least one window")
        self._lock = threading.Lock()
        self._window_sizes_s = tuple(sorted(window_sizes_s))
        # Each sample is (timestamp_ms, attention, cognitive_load, stress_proxy)
        self._samples: deque[tuple[int, float, float, float]] = deque()
        self._max_window_ms = max(window_sizes_s) * 1000

    def update(self, bci_state: dict[str, Any]) -> None:
        """Append a new state sample and evict anything outside the longest window.

        Safe to call from the acquisition thread.
        """
        scores = bci_state.get("scores") or {}
        timestamp_ms = int(
            bci_state.get("timestamp_unix_ms") or (time.time() * 1000)
        )
        attention = float(scores.get("attention", 0.0))
        cognitive_load = float(scores.get("cognitive_load", 0.0))
        relaxation = float(scores.get("relaxation", 0.5))
        # Simple stress proxy: low relaxation == high stress
        stress_proxy = max(0.0, min(1.0, 1.0 - relaxation))

        with self._lock:
            self._samples.append(
                (timestamp_ms, attention, cognitive_load, stress_proxy)
            )
            cutoff_ms = timestamp_ms - self._max_window_ms
            while self._samples and self._samples[0][0] < cutoff_ms:
                self._samples.popleft()

    def get_trend(self) -> TrendSnapshot:
        """Return a snapshot of windowed averages and composite fatigue score."""
        with self._lock:
            if not self._samples:
                return TrendSnapshot(
                    attention_avg_1m=0.0,
                    attention_avg_10m=0.0,
                    cognitive_load_avg_1m=0.0,
                    cognitive_load_avg_10m=0.0,
                    cognitive_load_avg_1h=0.0,
                    fatigue_score=0.0,
                    fatigue_trend="stable",
                    flow_probability=0.0,
                    sample_count=0,
                )

            now_ms = self._samples[-1][0]
            samples_copy = list(self._samples)
            count = len(samples_copy)

        def window_slice(window_s: int) -> list[tuple[int, float, float, float]]:
            cutoff = now_ms - window_s * 1000
            return [s for s in samples_copy if s[0] >= cutoff]

        def mean(values: list[float]) -> float:
            return sum(values) / len(values) if values else 0.0

        win_1m = window_slice(60)
        win_10m = window_slice(600)
        win_1h = window_slice(3600)

        attention_1m = mean([s[1] for s in win_1m])
        attention_10m = mean([s[1] for s in win_10m])
        cognitive_load_1m = mean([s[2] for s in win_1m])
        cognitive_load_10m = mean([s[2] for s in win_10m])
        cognitive_load_1h = mean([s[2] for s in win_1h])
        stress_10m = mean([s[3] for s in win_10m])

        # Composite fatigue score in [0, 1]:
        # - 40% cognitive load (high load wears people out)
        # - 30% stress (sustained stress drains)
        # - 30% attention decline (low attention = tired)
        fatigue_raw = (
            0.4 * cognitive_load_10m
            + 0.3 * stress_10m
            + 0.3 * (1.0 - attention_10m)
        )
        fatigue_score = max(0.0, min(1.0, fatigue_raw))

        # Trend direction by comparing recent (1m) to baseline (10m) attention.
        delta = attention_1m - attention_10m
        if delta > 0.05:
            trend = "improving"
        elif delta < -0.05:
            trend = "worsening"
        else:
            trend = "stable"

        # Flow probability uses the 1-minute window for variance calculation.
        # "Current" load and relaxation are the 1m averages too.
        attention_values_1m = [s[1] for s in win_1m]
        if len(attention_values_1m) >= 2:
            variance_1m = sum(
                (v - attention_1m) ** 2 for v in attention_values_1m
            ) / len(attention_values_1m)
        else:
            variance_1m = 0.0

        relaxation_values_1m = [1.0 - s[3] for s in win_1m]  # stress->relax
        relaxation_1m = mean(relaxation_values_1m)

        flow_probability = compute_flow_probability(
            attention=attention_1m,
            relaxation=relaxation_1m,
            cognitive_load=cognitive_load_1m,
            attention_variance=variance_1m,
        )

        return TrendSnapshot(
            attention_avg_1m=attention_1m,
            attention_avg_10m=attention_10m,
            cognitive_load_avg_1m=cognitive_load_1m,
            cognitive_load_avg_10m=cognitive_load_10m,
            cognitive_load_avg_1h=cognitive_load_1h,
            fatigue_score=fatigue_score,
            fatigue_trend=trend,
            flow_probability=flow_probability,
            sample_count=count,
        )
