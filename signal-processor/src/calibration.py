"""Per-user calibration workflow.

Walks the user through a short protocol (rest -> focus -> relax),
accumulates BCI samples per phase, and computes per-phase statistics
that can be saved as a baseline in Storage. The saved baseline is keyed
by user_id and can be loaded later so classifiers can z-score-normalise
their thresholds to the individual user.

This module is intentionally stateless about wall-clock timing. The
client (dashboard, CLI, test) is responsible for advancing phases when
they're complete - the server doesn't enforce a timer. This keeps the
protocol flexible and makes it easy to script or replay.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any

# Canonical protocol phases. Order is not enforced - clients can record
# phases in any sequence or skip phases, though most flows will use all
# three.
VALID_PHASES = ("rest", "focus", "relax")


class CalibrationSession:
    """Accumulates per-phase BCI samples during a calibration run.

    Thread-safe via a single lock. Clients call `start_phase(name)` to
    switch the current accumulator, then `record(bci_state)` to feed
    samples. `compute_baseline(session)` at the end yields the saveable
    baseline dict.
    """

    def __init__(self, user_id: str) -> None:
        self.user_id = user_id
        self._lock = threading.Lock()
        self._current_phase: str | None = None
        self._samples: dict[str, list[dict[str, Any]]] = {
            phase: [] for phase in VALID_PHASES
        }
        self._last_activity_ms: int = int(time.time() * 1000)

    @property
    def last_activity_ms(self) -> int:
        with self._lock:
            return self._last_activity_ms

    def _touch(self) -> None:
        """Update the last_activity timestamp. Caller must already hold the lock."""
        self._last_activity_ms = int(time.time() * 1000)

    def start_phase(self, phase: str) -> None:
        """Begin accumulating samples into `phase`.

        Raises:
            ValueError: if `phase` is not one of VALID_PHASES.
        """
        if phase not in VALID_PHASES:
            raise ValueError(
                f"Unknown calibration phase: {phase!r}. Valid: {VALID_PHASES}"
            )
        with self._lock:
            self._current_phase = phase
            self._touch()

    def record(self, bci_state: dict[str, Any]) -> None:
        """Record one BCIState sample under the current phase.

        No-op if no phase has been started yet.
        """
        scores = bci_state.get("scores") or {}
        sample = {
            "attention": float(scores.get("attention", 0.0)),
            "relaxation": float(scores.get("relaxation", 0.0)),
            "cognitive_load": float(scores.get("cognitive_load", 0.0)),
        }
        with self._lock:
            if self._current_phase is None:
                return
            self._samples[self._current_phase].append(sample)
            self._touch()

    def sample_count(self, phase: str) -> int:
        with self._lock:
            return len(self._samples.get(phase, []))

    def samples_for(self, phase: str) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._samples.get(phase, []))


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _stddev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = _mean(values)
    variance = sum((v - m) ** 2 for v in values) / len(values)
    return math.sqrt(variance)


def evict_stale_sessions(
    sessions: dict[str, CalibrationSession],
    ttl_seconds: int,
    now_ms: int | None = None,
) -> list[str]:
    """Remove calibration sessions whose last_activity is older than ttl_seconds.

    Args:
        sessions: Dict of user_id -> CalibrationSession. Mutated in place.
        ttl_seconds: Maximum session idle time in seconds.
        now_ms: Override for "now" in milliseconds (used in tests).

    Returns:
        List of user_ids that were evicted.
    """
    if ttl_seconds <= 0:
        return []
    if now_ms is None:
        now_ms = int(time.time() * 1000)
    cutoff_ms = now_ms - ttl_seconds * 1000

    stale = [
        user_id
        for user_id, session in sessions.items()
        if session.last_activity_ms < cutoff_ms
    ]
    for user_id in stale:
        sessions.pop(user_id, None)
    return stale


def compute_baseline(session: CalibrationSession) -> dict[str, dict[str, float]]:
    """Reduce a CalibrationSession to per-phase mean/std statistics.

    Returns a dict keyed by phase name, with each value containing
    attention/relaxation/cognitive_load mean and stddev. Empty phases
    yield zeros rather than being omitted, so downstream code can rely
    on all phases being present.
    """
    baseline: dict[str, dict[str, float]] = {}
    for phase in VALID_PHASES:
        samples = session.samples_for(phase)
        attention_values = [s["attention"] for s in samples]
        relaxation_values = [s["relaxation"] for s in samples]
        load_values = [s["cognitive_load"] for s in samples]
        baseline[phase] = {
            "attention_mean": _mean(attention_values),
            "attention_std": _stddev(attention_values),
            "relaxation_mean": _mean(relaxation_values),
            "relaxation_std": _stddev(relaxation_values),
            "cognitive_load_mean": _mean(load_values),
            "cognitive_load_std": _stddev(load_values),
            "sample_count": len(samples),
        }
    return baseline
