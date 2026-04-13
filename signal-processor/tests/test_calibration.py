"""Tests for per-user calibration workflow."""

import pytest

from src.calibration import CalibrationSession, compute_baseline
from src.storage import Storage


def _sample(attention: float, relaxation: float = 0.5, cog_load: float = 0.5) -> dict:
    return {
        "state": {"primary": "focused", "confidence": 0.8},
        "scores": {
            "attention": attention,
            "relaxation": relaxation,
            "cognitive_load": cog_load,
        },
        "signal_quality": 0.9,
    }


class TestCalibrationSession:
    def test_empty_session_has_no_samples(self):
        session = CalibrationSession(user_id="alice")
        assert session.user_id == "alice"
        assert session.sample_count("rest") == 0
        assert session.sample_count("focus") == 0
        assert session.sample_count("relax") == 0

    def test_record_accumulates_in_current_phase(self):
        session = CalibrationSession(user_id="alice")
        session.start_phase("rest")
        for _ in range(5):
            session.record(_sample(0.4))
        assert session.sample_count("rest") == 5

    def test_phase_switch_starts_new_accumulator(self):
        session = CalibrationSession(user_id="alice")
        session.start_phase("rest")
        session.record(_sample(0.3))
        session.record(_sample(0.35))
        session.start_phase("focus")
        session.record(_sample(0.85))
        assert session.sample_count("rest") == 2
        assert session.sample_count("focus") == 1

    def test_record_before_start_phase_is_noop(self):
        session = CalibrationSession(user_id="alice")
        session.record(_sample(0.5))  # no-op, no phase set
        assert session.sample_count("rest") == 0
        assert session.sample_count("focus") == 0

    def test_unknown_phase_raises(self):
        session = CalibrationSession(user_id="alice")
        with pytest.raises(ValueError):
            session.start_phase("bogus")


class TestComputeBaseline:
    def test_computes_means_per_phase(self):
        session = CalibrationSession(user_id="alice")
        session.start_phase("rest")
        for attn in [0.3, 0.35, 0.4]:
            session.record(_sample(attn))
        session.start_phase("focus")
        for attn in [0.8, 0.85, 0.9]:
            session.record(_sample(attn))
        session.start_phase("relax")
        for attn in [0.4, 0.45, 0.5]:
            session.record(_sample(attn))
        baseline = compute_baseline(session)
        assert baseline["rest"]["attention_mean"] == pytest.approx(0.35)
        assert baseline["focus"]["attention_mean"] == pytest.approx(0.85)
        assert baseline["relax"]["attention_mean"] == pytest.approx(0.45)

    def test_includes_stddev(self):
        session = CalibrationSession(user_id="alice")
        session.start_phase("rest")
        for attn in [0.3, 0.35, 0.4]:
            session.record(_sample(attn))
        baseline = compute_baseline(session)
        assert "attention_std" in baseline["rest"]
        assert baseline["rest"]["attention_std"] > 0

    def test_empty_phase_has_zero_mean(self):
        session = CalibrationSession(user_id="alice")
        baseline = compute_baseline(session)
        assert baseline["rest"]["attention_mean"] == 0.0
        assert baseline["rest"]["attention_std"] == 0.0

    def test_includes_all_scores(self):
        session = CalibrationSession(user_id="alice")
        session.start_phase("rest")
        session.record(_sample(0.4, relaxation=0.6, cog_load=0.3))
        session.record(_sample(0.5, relaxation=0.7, cog_load=0.35))
        baseline = compute_baseline(session)
        assert "relaxation_mean" in baseline["rest"]
        assert "cognitive_load_mean" in baseline["rest"]
        assert baseline["rest"]["relaxation_mean"] == pytest.approx(0.65)


class TestBaselinePersistence:
    def test_save_and_load_baseline(self, tmp_path):
        storage = Storage(":memory:")
        try:
            session = CalibrationSession(user_id="alice")
            session.start_phase("rest")
            for attn in [0.3, 0.4, 0.5]:
                session.record(_sample(attn))
            baseline = compute_baseline(session)
            storage.save_baseline("alice", baseline)

            loaded = storage.get_baseline("alice")
            assert loaded is not None
            assert loaded["user_id"] == "alice"
            assert loaded["thresholds"]["rest"]["attention_mean"] == pytest.approx(0.4)
        finally:
            storage.close()
