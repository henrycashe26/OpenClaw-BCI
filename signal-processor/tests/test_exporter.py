"""Tests for the session exporter (CSV + EDF+)."""

import csv
import json

import pytest

from src.exporter import (
    CSV_COLUMNS,
    EDF_SIGNAL_LABELS,
    _iter_session,
    _row_from_state,
    export_csv,
)


def _sample_state(ts: int = 1_000_000_000_000, primary: str = "focused") -> dict:
    return {
        "timestamp_unix_ms": ts,
        "session_id": "test-session",
        "device_id": "test-device",
        "state": {"primary": primary, "confidence": 0.85},
        "scores": {"attention": 0.75, "relaxation": 0.2, "cognitive_load": 0.6},
        "band_powers": {
            "delta": 1.1,
            "theta": 2.2,
            "alpha": 3.3,
            "beta": 4.4,
            "gamma": 5.5,
        },
        "signal_quality": 0.9,
        "artifact_probability": 0.1,
        "natural_language_summary": "focused",
    }


def _write_jsonl(path, states):
    with open(path, "w", encoding="utf-8") as f:
        for s in states:
            f.write(json.dumps(s) + "\n")


class TestIterSession:
    def test_yields_all_valid_lines(self, tmp_path):
        path = tmp_path / "session.jsonl"
        _write_jsonl(path, [_sample_state(1), _sample_state(2), _sample_state(3)])
        states = list(_iter_session(str(path)))
        assert len(states) == 3
        assert states[0]["timestamp_unix_ms"] == 1

    def test_skips_blank_lines(self, tmp_path):
        path = tmp_path / "session.jsonl"
        with open(path, "w") as f:
            f.write(json.dumps(_sample_state(1)) + "\n")
            f.write("\n")
            f.write("   \n")
            f.write(json.dumps(_sample_state(2)) + "\n")
        assert len(list(_iter_session(str(path)))) == 2

    def test_skips_invalid_json(self, tmp_path):
        path = tmp_path / "session.jsonl"
        with open(path, "w") as f:
            f.write(json.dumps(_sample_state(1)) + "\n")
            f.write("not valid json\n")
            f.write(json.dumps(_sample_state(2)) + "\n")
        assert len(list(_iter_session(str(path)))) == 2


class TestRowFromState:
    def test_flat_row_has_all_columns(self):
        row = _row_from_state(_sample_state())
        assert set(row.keys()) == set(CSV_COLUMNS)

    def test_row_values_match_state(self):
        row = _row_from_state(_sample_state())
        assert row["primary_state"] == "focused"
        assert row["state_confidence"] == 0.85
        assert row["attention"] == 0.75
        assert row["alpha"] == 3.3

    def test_row_handles_missing_fields(self):
        minimal = {"timestamp_unix_ms": 123}
        row = _row_from_state(minimal)
        assert row["primary_state"] == "unknown"
        assert row["attention"] == 0.0
        assert row["delta"] == 0.0

    def test_row_handles_none_nested(self):
        state = {"timestamp_unix_ms": 1, "scores": None, "band_powers": None, "state": None}
        row = _row_from_state(state)
        assert row["attention"] == 0.0
        assert row["delta"] == 0.0
        assert row["primary_state"] == "unknown"


class TestExportCsv:
    def test_writes_header_and_rows(self, tmp_path):
        input_path = tmp_path / "session.jsonl"
        output_path = tmp_path / "session.csv"
        _write_jsonl(input_path, [_sample_state(1), _sample_state(2, "relaxed")])

        count = export_csv(str(input_path), str(output_path))
        assert count == 2

        with open(output_path) as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == 2
        assert rows[0]["primary_state"] == "focused"
        assert rows[1]["primary_state"] == "relaxed"
        assert set(reader.fieldnames) == set(CSV_COLUMNS)

    def test_empty_input_produces_header_only(self, tmp_path):
        input_path = tmp_path / "empty.jsonl"
        output_path = tmp_path / "empty.csv"
        input_path.write_text("")

        count = export_csv(str(input_path), str(output_path))
        assert count == 0

        content = output_path.read_text()
        assert "timestamp_unix_ms" in content  # header written
        assert content.count("\n") == 1  # only header line

    def test_csv_values_are_parseable(self, tmp_path):
        input_path = tmp_path / "session.jsonl"
        output_path = tmp_path / "session.csv"
        _write_jsonl(input_path, [_sample_state(1)])

        export_csv(str(input_path), str(output_path))

        with open(output_path) as f:
            reader = csv.DictReader(f)
            row = next(reader)
        assert float(row["attention"]) == 0.75
        assert float(row["alpha"]) == 3.3


class TestEdfSignalLabels:
    def test_has_ten_signals(self):
        assert len(EDF_SIGNAL_LABELS) == 10

    def test_includes_core_metrics(self):
        assert "attention" in EDF_SIGNAL_LABELS
        assert "relaxation" in EDF_SIGNAL_LABELS
        assert "cognitive_load" in EDF_SIGNAL_LABELS
        assert "signal_quality" in EDF_SIGNAL_LABELS


# EDF+ tests only run if pyedflib is installed (optional [export] extra)
pyedflib = pytest.importorskip("pyedflib")


class TestExportEdf:
    def test_writes_edf_file(self, tmp_path):
        from src.exporter import export_edf

        input_path = tmp_path / "session.jsonl"
        output_path = tmp_path / "session.edf"

        # Write 10 states with 250ms spacing (4 Hz effective sample rate)
        states = []
        for i in range(10):
            s = _sample_state(ts=1_000_000_000_000 + i * 250)
            states.append(s)
        _write_jsonl(input_path, states)

        count = export_edf(str(input_path), str(output_path))
        assert count == 10
        assert output_path.exists()
        assert output_path.stat().st_size > 0

    def test_edf_file_is_readable(self, tmp_path):
        from src.exporter import export_edf

        input_path = tmp_path / "session.jsonl"
        output_path = tmp_path / "session.edf"

        states = [_sample_state(ts=1_000_000_000_000 + i * 250) for i in range(20)]
        _write_jsonl(input_path, states)
        export_edf(str(input_path), str(output_path))

        # Read it back with pyedflib to confirm it's valid
        reader = pyedflib.EdfReader(str(output_path))
        try:
            assert reader.signals_in_file == 10
            labels = reader.getSignalLabels()
            assert "attention" in labels
            assert "alpha_power" in labels
        finally:
            reader.close()

    def test_empty_input_returns_zero(self, tmp_path, caplog):
        from src.exporter import export_edf

        input_path = tmp_path / "empty.jsonl"
        output_path = tmp_path / "empty.edf"
        input_path.write_text("")

        count = export_edf(str(input_path), str(output_path))
        assert count == 0
