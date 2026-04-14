"""Tests for train_model: load_sessions, train_and_save, constants."""

import json

import joblib
import numpy as np
import pytest

from src.train_model import FEATURE_NAMES, VALID_STATES, load_sessions, train_and_save

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_record(
    primary: str = "focused",
    band_powers: dict | None = None,
    scores: dict | None = None,
    signal_quality: float = 0.8,
) -> dict:
    """Build a single JSONL record matching SessionRecorder output."""
    if band_powers is None:
        band_powers = {
            "delta": 0.1,
            "theta": 0.2,
            "alpha": 0.3,
            "beta": 0.4,
            "gamma": 0.05,
        }
    if scores is None:
        scores = {"attention": 0.7, "relaxation": 0.3, "cognitive_load": 0.5}
    return {
        "state": {"primary": primary},
        "band_powers": band_powers,
        "scores": scores,
        "signal_quality": signal_quality,
    }


def _write_jsonl(path, records: list[dict]) -> None:
    """Write a list of dicts as JSONL to *path*."""
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


class TestConstants:
    def test_valid_states_contains_expected(self):
        """VALID_STATES should contain the six known brain states."""
        expected = {"focused", "relaxed", "stressed", "drowsy", "meditative", "active"}
        assert VALID_STATES == expected

    def test_feature_names_length(self):
        """FEATURE_NAMES should have exactly 9 entries."""
        assert len(FEATURE_NAMES) == 9

    def test_feature_names_order(self):
        """FEATURE_NAMES should start with band powers then derived scores."""
        assert FEATURE_NAMES[:5] == ("delta", "theta", "alpha", "beta", "gamma")
        assert FEATURE_NAMES[5:] == ("attention", "relaxation", "cognitive_load", "signal_quality")


# ---------------------------------------------------------------------------
# load_sessions
# ---------------------------------------------------------------------------


class TestLoadSessions:
    def test_valid_jsonl_returns_correct_shapes(self, tmp_path):
        """Loading a valid JSONL file returns features (N, 9) and labels (N,)."""
        records = [_make_record("focused"), _make_record("relaxed"), _make_record("stressed")]
        path = tmp_path / "session.jsonl"
        _write_jsonl(str(path), records)

        features, labels = load_sessions([str(path)])

        assert features.shape == (3, 9)
        assert labels.shape == (3,)

    def test_skips_unknown_primary_labels(self, tmp_path):
        """Records with primary not in VALID_STATES should be skipped."""
        records = [
            _make_record("focused"),
            _make_record("unknown"),
            _make_record("invalid_state"),
            _make_record("relaxed"),
        ]
        path = tmp_path / "session.jsonl"
        _write_jsonl(str(path), records)

        features, labels = load_sessions([str(path)])

        assert features.shape == (2, 9)
        assert set(labels) == {"focused", "relaxed"}

    def test_skips_invalid_json_lines(self, tmp_path):
        """Lines that are not valid JSON should be skipped gracefully."""
        path = tmp_path / "session.jsonl"
        with open(str(path), "w", encoding="utf-8") as f:
            f.write(json.dumps(_make_record("focused")) + "\n")
            f.write("NOT VALID JSON\n")
            f.write(json.dumps(_make_record("relaxed")) + "\n")

        features, labels = load_sessions([str(path)])

        assert features.shape == (2, 9)

    def test_exits_when_no_valid_samples(self, tmp_path):
        """load_sessions should call sys.exit(1) when no valid samples are found."""
        records = [_make_record("unknown"), _make_record("invalid")]
        path = tmp_path / "session.jsonl"
        _write_jsonl(str(path), records)

        with pytest.raises(SystemExit) as exc_info:
            load_sessions([str(path)])

        assert exc_info.value.code == 1

    def test_handles_multiple_files(self, tmp_path):
        """load_sessions should combine records from multiple input files."""
        path1 = tmp_path / "session1.jsonl"
        path2 = tmp_path / "session2.jsonl"
        _write_jsonl(str(path1), [_make_record("focused")] * 3)
        _write_jsonl(str(path2), [_make_record("relaxed")] * 2)

        features, labels = load_sessions([str(path1), str(path2)])

        assert features.shape == (5, 9)
        assert list(labels).count("focused") == 3
        assert list(labels).count("relaxed") == 2

    def test_feature_vector_matches_feature_names_order(self, tmp_path):
        """Feature vector values should follow FEATURE_NAMES order."""
        bp = {"delta": 1.0, "theta": 2.0, "alpha": 3.0, "beta": 4.0, "gamma": 5.0}
        sc = {"attention": 0.6, "relaxation": 0.7, "cognitive_load": 0.8}
        sq = 0.9
        records = [_make_record("focused", band_powers=bp, scores=sc, signal_quality=sq)]
        path = tmp_path / "session.jsonl"
        _write_jsonl(str(path), records)

        features, _ = load_sessions([str(path)])

        expected = [1.0, 2.0, 3.0, 4.0, 5.0, 0.6, 0.7, 0.8, 0.9]
        np.testing.assert_array_almost_equal(features[0], expected)

    def test_skips_blank_lines(self, tmp_path):
        """Empty / whitespace-only lines should be silently skipped."""
        path = tmp_path / "session.jsonl"
        with open(str(path), "w", encoding="utf-8") as f:
            f.write(json.dumps(_make_record("focused")) + "\n")
            f.write("\n")
            f.write("   \n")
            f.write(json.dumps(_make_record("relaxed")) + "\n")

        features, labels = load_sessions([str(path)])

        assert features.shape == (2, 9)


# ---------------------------------------------------------------------------
# train_and_save
# ---------------------------------------------------------------------------


class TestTrainAndSave:
    def test_trains_and_saves_loadable_model(self, tmp_path):
        """train_and_save should produce a joblib file that can be loaded."""
        rng = np.random.RandomState(42)
        features = rng.rand(20, 9)
        labels = np.array(["focused"] * 10 + ["relaxed"] * 10)
        output = str(tmp_path / "model.joblib")

        train_and_save(features, labels, output)

        model = joblib.load(output)
        assert hasattr(model, "predict")

    def test_saved_model_has_expected_classes(self, tmp_path):
        """The saved model's classes_ should match the training labels."""
        rng = np.random.RandomState(42)
        features = rng.rand(30, 9)
        labels = np.array(["focused"] * 10 + ["relaxed"] * 10 + ["stressed"] * 10)
        output = str(tmp_path / "model.joblib")

        train_and_save(features, labels, output)

        model = joblib.load(output)
        assert set(model.classes_) == {"focused", "relaxed", "stressed"}

    def test_handles_small_dataset(self, tmp_path):
        """With fewer than 10 samples, train_and_save should still succeed."""
        rng = np.random.RandomState(42)
        features = rng.rand(5, 9)
        labels = np.array(["focused", "relaxed", "focused", "relaxed", "focused"])
        output = str(tmp_path / "model.joblib")

        train_and_save(features, labels, output)

        model = joblib.load(output)
        assert hasattr(model, "predict")
        predictions = model.predict(features)
        assert len(predictions) == 5
