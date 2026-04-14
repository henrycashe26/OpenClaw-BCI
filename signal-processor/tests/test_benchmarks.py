"""Performance benchmarks for critical DSP pipeline paths.

Run with: python -m pytest tests/test_benchmarks.py --benchmark-only

These benchmarks establish baselines for the latency-sensitive parts
of the signal processing pipeline. They're marked as `benchmark` so
they can be excluded from normal test runs:
    pytest -m "not benchmark"

CI runs these without enforcing thresholds - they're for tracking
regressions across commits when you opt in.
"""

import numpy as np
import pytest

from src.classifier import HeuristicClassifier
from src.dsp import (
    assess_signal_quality,
    compute_attention,
    compute_band_powers,
    compute_cognitive_load,
    compute_high_gamma_power,
    compute_relaxation,
    estimate_artifact_probability,
    sanitize_data,
)


@pytest.fixture
def synthetic_eeg_1s():
    """1 second of synthetic 8-channel EEG at 250 Hz."""
    rng = np.random.default_rng(42)
    # Mix of sine waves (alpha/beta) + noise, scaled to ~20 uV
    t = np.linspace(0, 1, 250)
    signal = (
        10 * np.sin(2 * np.pi * 10 * t)  # alpha
        + 5 * np.sin(2 * np.pi * 20 * t)  # beta
        + rng.normal(0, 2, 250)  # noise
    )
    return np.tile(signal, (8, 1))


@pytest.fixture
def band_powers_sample():
    return {
        "delta": 5.0,
        "theta": 3.0,
        "alpha": 8.0,
        "beta": 12.0,
        "gamma": 1.5,
    }


@pytest.mark.benchmark
class TestDspBenchmarks:
    def test_band_powers_single_window(self, benchmark, synthetic_eeg_1s):
        """Target: < 5ms for 1s of 8-channel EEG."""
        result = benchmark(compute_band_powers, synthetic_eeg_1s, 250)
        assert set(result.keys()) == {"delta", "theta", "alpha", "beta", "gamma"}

    def test_signal_quality_assessment(self, benchmark, synthetic_eeg_1s):
        """Target: < 1ms."""
        quality = benchmark(assess_signal_quality, synthetic_eeg_1s)
        assert 0.0 <= quality <= 1.0

    def test_artifact_probability(self, benchmark, synthetic_eeg_1s):
        """Target: < 1ms."""
        prob = benchmark(estimate_artifact_probability, synthetic_eeg_1s)
        assert 0.0 <= prob <= 1.0

    def test_sanitize_data(self, benchmark, synthetic_eeg_1s):
        """Target: < 0.5ms - should be nearly free for clean data."""
        cleaned = benchmark(sanitize_data, synthetic_eeg_1s)
        assert cleaned.shape == synthetic_eeg_1s.shape

    def test_high_gamma_power(self, benchmark, synthetic_eeg_1s):
        """Target: < 5ms."""
        power = benchmark(compute_high_gamma_power, synthetic_eeg_1s, 250)
        assert power >= 0.0

    def test_attention_score(self, benchmark, band_powers_sample):
        """Target: < 10us (essentially free)."""
        score = benchmark(compute_attention, band_powers_sample)
        assert 0.0 <= score <= 1.0

    def test_relaxation_score(self, benchmark, band_powers_sample):
        score = benchmark(compute_relaxation, band_powers_sample)
        assert 0.0 <= score <= 1.0

    def test_cognitive_load_score(self, benchmark, band_powers_sample):
        score = benchmark(compute_cognitive_load, band_powers_sample)
        assert 0.0 <= score <= 1.0


@pytest.mark.benchmark
class TestClassifierBenchmarks:
    def test_heuristic_classification(self, benchmark, band_powers_sample):
        """Target: < 50us - threshold-based should be near instant."""
        classifier = HeuristicClassifier()
        result = benchmark(
            classifier.classify,
            band_powers=band_powers_sample,
            attention=0.7,
            relaxation=0.4,
            cognitive_load=0.5,
            signal_quality=0.9,
        )
        assert result.primary in {
            "focused",
            "relaxed",
            "stressed",
            "drowsy",
            "meditative",
            "active",
            "unknown",
        }


@pytest.mark.benchmark
class TestFullPipelineBenchmark:
    def test_full_dsp_pipeline(self, benchmark, synthetic_eeg_1s):
        """End-to-end DSP pipeline: sanitize -> band powers -> scores -> quality.

        This is the critical path that runs every WINDOW_STEP_MS (250ms default).
        Target: < 10ms total.
        """

        def pipeline():
            eeg = sanitize_data(synthetic_eeg_1s)
            quality = assess_signal_quality(eeg)
            artifact = estimate_artifact_probability(eeg)
            bands = compute_band_powers(eeg, 250)
            attn = compute_attention(bands)
            relax = compute_relaxation(bands)
            load = compute_cognitive_load(bands)
            return quality, artifact, bands, attn, relax, load

        result = benchmark(pipeline)
        assert result is not None
