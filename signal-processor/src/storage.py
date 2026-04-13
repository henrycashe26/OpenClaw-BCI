"""SQLite persistence layer for BCI sessions, samples, events, and baselines.

Single-file module by design (Karpathy guideline: don't split until it hurts).
Covers the five tables needed for Phase 2 roadmap items: sessions, state
samples, events, metadata, and calibration baselines. Thread-safe via a
single lock around all write operations - SQLite in WAL mode handles
concurrent reads natively.

Opt-in via `BCI_ENABLE_PERSISTENCE=true` (plumbed elsewhere). The module
itself is usable standalone with any path, including ``:memory:``.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    device_id TEXT NOT NULL,
    started_at_ms INTEGER NOT NULL,
    ended_at_ms INTEGER,
    metadata_json TEXT
);

CREATE TABLE IF NOT EXISTS state_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    timestamp_ms INTEGER NOT NULL,
    primary_state TEXT,
    attention REAL,
    relaxation REAL,
    cognitive_load REAL,
    signal_quality REAL,
    band_powers_json TEXT,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
);

CREATE INDEX IF NOT EXISTS idx_state_samples_session_time
    ON state_samples(session_id, timestamp_ms);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    timestamp_ms INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    payload_json TEXT,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
);

CREATE INDEX IF NOT EXISTS idx_events_session_time
    ON events(session_id, timestamp_ms);

CREATE TABLE IF NOT EXISTS calibration_baselines (
    user_id TEXT PRIMARY KEY,
    created_at_ms INTEGER NOT NULL,
    thresholds_json TEXT NOT NULL
);
"""

_CURRENT_VERSION = 1


def _now_ms() -> int:
    return int(time.time() * 1000)


def _detect_peaks_and_trough(
    hours: list[dict],
    min_prominence: float = 0.1,
) -> tuple[list[dict], dict | None]:
    """Find local maxima and global minimum of a focus curve.

    A bucket is a peak if its mean is strictly greater than both neighbours
    AND exceeds the global minimum by `min_prominence`. Only considers
    buckets that have at least one sample.

    Returns a tuple `(peaks, trough)` where `peaks` is a list of
    `{hour, attention_mean}` dicts and `trough` is a single such dict or
    None if there are no samples.
    """
    filled = [h for h in hours if h["attention_mean"] is not None]
    if not filled:
        return [], None

    values = [h["attention_mean"] for h in filled]
    global_min = min(values)

    peaks = []
    for idx, bucket in enumerate(filled):
        prev_val = filled[idx - 1]["attention_mean"] if idx > 0 else float("-inf")
        next_val = (
            filled[idx + 1]["attention_mean"]
            if idx + 1 < len(filled)
            else float("-inf")
        )
        if (
            bucket["attention_mean"] > prev_val
            and bucket["attention_mean"] > next_val
            and bucket["attention_mean"] - global_min >= min_prominence
        ):
            peaks.append({
                "hour": bucket["hour"],
                "attention_mean": bucket["attention_mean"],
            })

    trough_bucket = min(filled, key=lambda b: b["attention_mean"])
    trough = {
        "hour": trough_bucket["hour"],
        "attention_mean": trough_bucket["attention_mean"],
    }

    return peaks, trough


class Storage:
    """SQLite-backed persistence for BCI data.

    Args:
        db_path: Path to the SQLite file, or ``:memory:`` for an in-memory DB.
    """

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        # check_same_thread=False because we serialise access ourselves
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        if db_path != ":memory:":
            # WAL mode enables concurrent readers with one writer. Not
            # meaningful for in-memory DBs.
            self._conn.execute("PRAGMA journal_mode = WAL")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(_SCHEMA)
            cur = self._conn.execute(
                "SELECT version FROM schema_version ORDER BY version DESC LIMIT 1"
            )
            row = cur.fetchone()
            if row is None:
                self._conn.execute(
                    "INSERT INTO schema_version (version) VALUES (?)",
                    (_CURRENT_VERSION,),
                )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ─── Sessions ────────────────────────────────────────────────────────────

    def create_session(
        self,
        session_id: str,
        device_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Insert a new session row. Idempotent on session_id (REPLACE)."""
        metadata_json = json.dumps(metadata) if metadata else None
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO sessions "
                "(session_id, device_id, started_at_ms, ended_at_ms, metadata_json) "
                "VALUES (?, ?, ?, NULL, ?)",
                (session_id, device_id, _now_ms(), metadata_json),
            )
            self._conn.commit()

    def end_session(self, session_id: str) -> None:
        """Mark a session as ended by stamping ended_at_ms."""
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET ended_at_ms = ? WHERE session_id = ?",
                (_now_ms(), session_id),
            )
            self._conn.commit()

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT session_id, device_id, started_at_ms, ended_at_ms, metadata_json "
                "FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "session_id": row["session_id"],
            "device_id": row["device_id"],
            "started_at_ms": row["started_at_ms"],
            "ended_at_ms": row["ended_at_ms"],
            "metadata": json.loads(row["metadata_json"]) if row["metadata_json"] else None,
        }

    def update_session_metadata(
        self, session_id: str, metadata: dict[str, Any]
    ) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET metadata_json = ? WHERE session_id = ?",
                (json.dumps(metadata), session_id),
            )
            self._conn.commit()

    def drop_session(self, session_id: str) -> None:
        """Delete a session and all its samples and events."""
        with self._lock:
            self._conn.execute(
                "DELETE FROM state_samples WHERE session_id = ?", (session_id,)
            )
            self._conn.execute(
                "DELETE FROM events WHERE session_id = ?", (session_id,)
            )
            self._conn.execute(
                "DELETE FROM sessions WHERE session_id = ?", (session_id,)
            )
            self._conn.commit()

    # ─── State samples ───────────────────────────────────────────────────────

    def insert_state_sample(
        self, session_id: str, bci_state: dict[str, Any]
    ) -> None:
        """Persist one BCIState dict as a row in state_samples."""
        timestamp_ms = int(bci_state.get("timestamp_unix_ms") or _now_ms())
        state = bci_state.get("state") or {}
        scores = bci_state.get("scores") or {}
        band_powers = bci_state.get("band_powers")
        band_powers_json = json.dumps(band_powers) if band_powers else None

        def _maybe_float(value: Any) -> float | None:
            if value is None:
                return None
            return float(value)

        with self._lock:
            self._conn.execute(
                "INSERT INTO state_samples "
                "(session_id, timestamp_ms, primary_state, attention, relaxation, "
                "cognitive_load, signal_quality, band_powers_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    timestamp_ms,
                    state.get("primary"),
                    _maybe_float(scores.get("attention")),
                    _maybe_float(scores.get("relaxation")),
                    _maybe_float(scores.get("cognitive_load")),
                    _maybe_float(bci_state.get("signal_quality")),
                    band_powers_json,
                ),
            )
            self._conn.commit()

    def query_state_samples(
        self,
        session_id: str,
        from_ms: int | None = None,
        to_ms: int | None = None,
    ) -> list[dict[str, Any]]:
        query = (
            "SELECT timestamp_ms, primary_state, attention, relaxation, "
            "cognitive_load, signal_quality, band_powers_json "
            "FROM state_samples WHERE session_id = ?"
        )
        params: list[Any] = [session_id]
        if from_ms is not None:
            query += " AND timestamp_ms >= ?"
            params.append(from_ms)
        if to_ms is not None:
            query += " AND timestamp_ms <= ?"
            params.append(to_ms)
        query += " ORDER BY timestamp_ms ASC"

        with self._lock:
            rows = self._conn.execute(query, params).fetchall()

        return [
            {
                "timestamp_ms": row["timestamp_ms"],
                "primary_state": row["primary_state"],
                "attention": row["attention"],
                "relaxation": row["relaxation"],
                "cognitive_load": row["cognitive_load"],
                "signal_quality": row["signal_quality"],
                "band_powers": (
                    json.loads(row["band_powers_json"])
                    if row["band_powers_json"]
                    else None
                ),
            }
            for row in rows
        ]

    # ─── Events ──────────────────────────────────────────────────────────────

    def insert_event(
        self,
        session_id: str,
        timestamp_ms: int,
        event_type: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        payload_json = json.dumps(payload) if payload is not None else None
        with self._lock:
            self._conn.execute(
                "INSERT INTO events "
                "(session_id, timestamp_ms, event_type, payload_json) "
                "VALUES (?, ?, ?, ?)",
                (session_id, timestamp_ms, event_type, payload_json),
            )
            self._conn.commit()

    def query_events(
        self,
        session_id: str,
        from_ms: int | None = None,
        to_ms: int | None = None,
        event_type: str | None = None,
    ) -> list[dict[str, Any]]:
        query = (
            "SELECT timestamp_ms, event_type, payload_json "
            "FROM events WHERE session_id = ?"
        )
        params: list[Any] = [session_id]
        if from_ms is not None:
            query += " AND timestamp_ms >= ?"
            params.append(from_ms)
        if to_ms is not None:
            query += " AND timestamp_ms <= ?"
            params.append(to_ms)
        if event_type is not None:
            query += " AND event_type = ?"
            params.append(event_type)
        query += " ORDER BY timestamp_ms ASC"

        with self._lock:
            rows = self._conn.execute(query, params).fetchall()

        return [
            {
                "timestamp_ms": row["timestamp_ms"],
                "event_type": row["event_type"],
                "payload": (
                    json.loads(row["payload_json"]) if row["payload_json"] else None
                ),
            }
            for row in rows
        ]

    # ─── Temporal aggregation ────────────────────────────────────────────────

    # Bucket sizes in milliseconds for each supported group_by value.
    _BUCKET_MS = {
        "hour": 3_600_000,
        "day": 86_400_000,
        "week": 86_400_000 * 7,
        "month": 86_400_000 * 30,
    }

    def aggregate_by_range(
        self,
        from_ms: int,
        to_ms: int,
        group_by: str = "day",
    ) -> dict[str, Any]:
        """Aggregate state samples across all sessions in [from_ms, to_ms].

        Returns a dict with an overall metrics summary and a list of
        time-bucketed mini-summaries, suitable for "compare this week to
        last week" style queries.

        Args:
            from_ms: Inclusive start of the time range.
            to_ms: Inclusive end of the time range.
            group_by: Bucket resolution - one of "hour", "day", "week", "month".

        Raises:
            ValueError: if group_by is not a supported value.
        """
        if group_by not in self._BUCKET_MS:
            raise ValueError(
                f"Unsupported group_by: {group_by!r}. "
                f"Valid: {sorted(self._BUCKET_MS)}"
            )
        bucket_ms = self._BUCKET_MS[group_by]

        with self._lock:
            rows = self._conn.execute(
                "SELECT timestamp_ms, attention, cognitive_load, relaxation, "
                "signal_quality FROM state_samples "
                "WHERE timestamp_ms >= ? AND timestamp_ms <= ? "
                "ORDER BY timestamp_ms ASC",
                (from_ms, to_ms),
            ).fetchall()

        def _mean(values: list[float]) -> float:
            clean = [v for v in values if v is not None]
            return sum(clean) / len(clean) if clean else 0.0

        if not rows:
            return {
                "range": {"from_ms": from_ms, "to_ms": to_ms},
                "group_by": group_by,
                "metrics": {
                    "attention_mean": 0.0,
                    "cognitive_load_mean": 0.0,
                    "relaxation_mean": 0.0,
                    "signal_quality_mean": 0.0,
                    "trend": 0.0,
                    "sample_count": 0,
                },
                "buckets": [],
            }

        attentions = [r["attention"] for r in rows]
        cognitive_loads = [r["cognitive_load"] for r in rows]
        relaxations = [r["relaxation"] for r in rows]
        signal_qualities = [r["signal_quality"] for r in rows]

        # Trend: first half mean vs second half mean for attention.
        # Positive = improving, negative = declining.
        half = len(rows) // 2
        trend = 0.0
        if half > 0:
            first_half_mean = _mean(attentions[:half])
            second_half_mean = _mean(attentions[half:])
            trend = second_half_mean - first_half_mean

        # Bucket rows by floor(timestamp / bucket_ms)
        buckets: dict[int, list] = {}
        for row in rows:
            bucket_start = (row["timestamp_ms"] // bucket_ms) * bucket_ms
            buckets.setdefault(bucket_start, []).append(row)

        bucket_list = []
        for bucket_start in sorted(buckets.keys()):
            bucket_rows = buckets[bucket_start]
            bucket_list.append({
                "bucket_start_ms": bucket_start,
                "attention_mean": _mean([r["attention"] for r in bucket_rows]),
                "cognitive_load_mean": _mean(
                    [r["cognitive_load"] for r in bucket_rows]
                ),
                "sample_count": len(bucket_rows),
            })

        return {
            "range": {"from_ms": from_ms, "to_ms": to_ms},
            "group_by": group_by,
            "metrics": {
                "attention_mean": _mean(attentions),
                "cognitive_load_mean": _mean(cognitive_loads),
                "relaxation_mean": _mean(relaxations),
                "signal_quality_mean": _mean(signal_qualities),
                "trend": trend,
                "sample_count": len(rows),
            },
            "buckets": bucket_list,
        }

    def focus_curve(
        self,
        days: int = 7,
        anchor_ms: int | None = None,
    ) -> dict[str, Any]:
        """Compute a 24-hour focus curve averaged across the last N days.

        Returns 24 hourly buckets (hour-of-day in UTC) with mean attention
        and sample count, plus detected peaks and trough of the curve.

        Args:
            days: Lookback window in days.
            anchor_ms: Reference "now" timestamp - samples before
                `anchor_ms - days*86400000` are ignored. Defaults to
                `_now_ms()` so callers normally don't need to set it.
        """
        if anchor_ms is None:
            anchor_ms = _now_ms()
        window_ms = days * 86_400_000
        from_ms = anchor_ms - window_ms

        with self._lock:
            rows = self._conn.execute(
                "SELECT timestamp_ms, attention FROM state_samples "
                "WHERE timestamp_ms >= ? AND timestamp_ms <= ? "
                "AND attention IS NOT NULL",
                (from_ms, anchor_ms),
            ).fetchall()

        # Bucket by UTC hour-of-day.
        buckets: list[list[float]] = [[] for _ in range(24)]
        for row in rows:
            hour = (row["timestamp_ms"] // 3_600_000) % 24
            buckets[int(hour)].append(row["attention"])

        hours = []
        for hour, values in enumerate(buckets):
            if values:
                hours.append({
                    "hour": hour,
                    "attention_mean": sum(values) / len(values),
                    "n_samples": len(values),
                })
            else:
                hours.append({
                    "hour": hour,
                    "attention_mean": None,
                    "n_samples": 0,
                })

        peaks, trough = _detect_peaks_and_trough(hours)

        return {
            "days": days,
            "anchor_ms": anchor_ms,
            "hours": hours,
            "peaks": peaks,
            "trough": trough,
        }

    # ─── Calibration baselines ───────────────────────────────────────────────

    def save_baseline(
        self, user_id: str, thresholds: dict[str, Any]
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO calibration_baselines "
                "(user_id, created_at_ms, thresholds_json) "
                "VALUES (?, ?, ?)",
                (user_id, _now_ms(), json.dumps(thresholds)),
            )
            self._conn.commit()

    def get_baseline(self, user_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT user_id, created_at_ms, thresholds_json "
                "FROM calibration_baselines WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "user_id": row["user_id"],
            "created_at_ms": row["created_at_ms"],
            "thresholds": json.loads(row["thresholds_json"]),
        }
