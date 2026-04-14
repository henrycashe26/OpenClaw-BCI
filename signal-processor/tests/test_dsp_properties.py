"""Property-based tests for the DSP module.

Uses hypothesis to generate random inputs and verify invariants that
should hold for ANY valid input. This catches edge cases that manual
tests miss (e.g., empty arrays, NaN at specific positions, extreme
values, unusual array shapes).

Invariants tested:
- All scores return values in [0, 1]
- Band powers are non-negative
- Sanitize always returns finite arrays
- NaN/Inf in input never crashes any function
- Output types are always float (not numpy scalars)
"""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import array_shapes, arrays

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

# ─── Strategies ──────────────────────────────────────────────────────────────

# Reasonable EEG-like data: 1D or 2D float arrays with values in typical uV range
eeg_data_1d = arrays(
    dtype=np.float64,
    shape=st.integers(min_value=4, max_value=500),
    elements=st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
)

eeg_data_2d = arrays(
    dtype=np.float64,
    shape=array_shapes(min_dims=2, max_dims=2, min_side=1, max_side=16),
    elements=st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
).filter(lambda a: a.shape[1] >= 4)

# Band-power dict with arbitrary non-negative values
band_powers_strategy = st.fixed_dictionaries(
    {
        "delta": st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False),
        "theta": st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False),
        "alpha": st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False),
        "beta": st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False),
        "gamma": st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False),
    }
)

# Arrays that may contain NaN/Inf (hypothesis disallows nan+bounds together,
# so we use unbounded floats but only generate at most a few values to stay fast).
dirty_eeg_data = arrays(
    dtype=np.float64,
    shape=st.integers(min_value=1, max_value=100),
    elements=st.floats(allow_nan=True, allow_infinity=True),
)


# ─── Score invariants (0-1 bounded) ──────────────────────────────────────────


class TestScoreInvariants:
    @given(bp=band_powers_strategy)
    def test_attention_always_in_unit_interval(self, bp):
        score = compute_attention(bp)
        assert 0.0 <= score <= 1.0
        assert isinstance(score, float)

    @given(bp=band_powers_strategy)
    def test_relaxation_always_in_unit_interval(self, bp):
        score = compute_relaxation(bp)
        assert 0.0 <= score <= 1.0
        assert isinstance(score, float)

    @given(bp=band_powers_strategy)
    def test_cognitive_load_always_in_unit_interval(self, bp):
        score = compute_cognitive_load(bp)
        assert 0.0 <= score <= 1.0
        assert isinstance(score, float)

    def test_empty_band_powers_does_not_crash(self):
        empty = {"delta": 0, "theta": 0, "alpha": 0, "beta": 0, "gamma": 0}
        assert 0.0 <= compute_attention(empty) <= 1.0
        assert 0.0 <= compute_relaxation(empty) <= 1.0
        assert 0.0 <= compute_cognitive_load(empty) <= 1.0


# ─── Band power invariants ────────────────────────────────────────────────────


class TestBandPowerInvariants:
    @given(data=eeg_data_1d)
    @settings(max_examples=50, deadline=None)
    def test_band_powers_are_non_negative(self, data):
        result = compute_band_powers(data, sample_rate=250)
        assert set(result.keys()) == {"delta", "theta", "alpha", "beta", "gamma"}
        for band, power in result.items():
            assert power >= 0.0, f"{band} has negative power: {power}"
            assert isinstance(power, float)
            assert np.isfinite(power), f"{band} is not finite: {power}"

    @given(data=eeg_data_2d)
    @settings(max_examples=30, deadline=None)
    def test_multichannel_band_powers_are_non_negative(self, data):
        result = compute_band_powers(data, sample_rate=250)
        for _band, power in result.items():
            assert power >= 0.0
            assert np.isfinite(power)

    @given(data=eeg_data_1d)
    @settings(max_examples=30, deadline=None)
    def test_high_gamma_is_non_negative(self, data):
        result = compute_high_gamma_power(data, sample_rate=250)
        assert result >= 0.0
        assert np.isfinite(result)


# ─── Sanitize invariants ─────────────────────────────────────────────────────


class TestSanitizeInvariants:
    @given(data=dirty_eeg_data)
    def test_sanitize_output_is_always_finite(self, data):
        cleaned = sanitize_data(data)
        assert np.all(np.isfinite(cleaned))
        assert cleaned.shape == data.shape
        assert cleaned.dtype == data.dtype

    @given(data=eeg_data_1d)
    def test_sanitize_preserves_finite_values(self, data):
        cleaned = sanitize_data(data)
        # No changes if input was already finite
        np.testing.assert_array_equal(cleaned, data)

    def test_sanitize_does_not_modify_original(self):
        data = np.array([1.0, np.nan, 3.0])
        cleaned = sanitize_data(data)
        assert np.isnan(data[1])  # Original untouched
        assert cleaned[1] == 0.0


# ─── Quality + artifact invariants ───────────────────────────────────────────


class TestQualityInvariants:
    @given(data=eeg_data_1d)
    @settings(max_examples=30, deadline=None)
    def test_signal_quality_in_unit_interval(self, data):
        quality = assess_signal_quality(data)
        assert 0.0 <= quality <= 1.0
        assert isinstance(quality, float)

    @given(data=dirty_eeg_data)
    def test_signal_quality_handles_nan_inf_without_crash(self, data):
        quality = assess_signal_quality(data)
        assert 0.0 <= quality <= 1.0

    @given(data=eeg_data_1d)
    @settings(max_examples=30, deadline=None)
    def test_artifact_probability_in_unit_interval(self, data):
        prob = estimate_artifact_probability(data)
        assert 0.0 <= prob <= 1.0
        assert isinstance(prob, float)

    @given(data=dirty_eeg_data)
    def test_artifact_probability_handles_nan_inf(self, data):
        prob = estimate_artifact_probability(data)
        assert 0.0 <= prob <= 1.0

    def test_flat_line_has_low_quality(self):
        flat = np.zeros(250)
        quality = assess_signal_quality(flat)
        assert quality <= 0.2

    def test_all_nan_has_zero_quality(self):
        nan_data = np.full(250, np.nan)
        quality = assess_signal_quality(nan_data)
        assert quality == 0.0
