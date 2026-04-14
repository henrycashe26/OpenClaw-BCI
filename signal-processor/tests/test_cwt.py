"""Tests for Continuous Wavelet Transform based band powers."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from src.dsp import BANDS, compute_band_powers_wavelet


def _sine(freq_hz: float, duration_s: float = 2.0, sample_rate: int = 250) -> np.ndarray:
    t = np.linspace(0, duration_s, int(duration_s * sample_rate), endpoint=False)
    return np.sin(2 * np.pi * freq_hz * t).astype(np.float64)


class TestWaveletShape:
    def test_returns_all_bands(self):
        data = _sine(10)
        result = compute_band_powers_wavelet(data, sample_rate=250)
        assert set(result.keys()) == set(BANDS.keys())

    def test_values_are_floats(self):
        data = _sine(10)
        result = compute_band_powers_wavelet(data, sample_rate=250)
        for _band, value in result.items():
            assert isinstance(value, float)

    def test_values_are_non_negative(self):
        data = _sine(10)
        result = compute_band_powers_wavelet(data, sample_rate=250)
        assert all(v >= 0.0 for v in result.values())

    def test_empty_returns_zeros(self):
        result = compute_band_powers_wavelet(np.array([]), sample_rate=250)
        assert all(v == 0.0 for v in result.values())


class TestWaveletFrequencySelectivity:
    def test_alpha_signal_dominates_alpha_band(self):
        # Pure 10 Hz sine -> alpha should be the dominant band
        data = _sine(10, duration_s=2.0)
        result = compute_band_powers_wavelet(data, sample_rate=250)
        max_band = max(result.items(), key=lambda x: x[1])[0]
        assert max_band == "alpha"

    def test_beta_signal_dominates_beta_band(self):
        data = _sine(20, duration_s=2.0)
        result = compute_band_powers_wavelet(data, sample_rate=250)
        max_band = max(result.items(), key=lambda x: x[1])[0]
        assert max_band == "beta"

    def test_theta_signal_dominates_theta_band(self):
        data = _sine(6, duration_s=2.0)
        result = compute_band_powers_wavelet(data, sample_rate=250)
        max_band = max(result.items(), key=lambda x: x[1])[0]
        assert max_band == "theta"


class TestWaveletMultichannel:
    def test_2d_input_averages_across_channels(self):
        ch1 = _sine(10)
        ch2 = _sine(10) * 0.5
        data = np.vstack([ch1, ch2])
        result = compute_band_powers_wavelet(data, sample_rate=250)
        # Should still dominate alpha band
        assert result["alpha"] > 0.0

    def test_2d_skips_non_finite_channels(self):
        good = _sine(10)
        bad = np.full_like(good, np.nan)
        data = np.vstack([good, bad])
        result = compute_band_powers_wavelet(data, sample_rate=250)
        # Good channel still contributes - alpha > 0
        assert result["alpha"] > 0.0


class TestWaveletPropertyBased:
    @given(
        data=arrays(
            dtype=np.float64,
            shape=st.integers(min_value=50, max_value=500),
            elements=st.floats(
                min_value=-100.0,
                max_value=100.0,
                allow_nan=False,
                allow_infinity=False,
            ),
        )
    )
    @settings(max_examples=30, deadline=None)
    def test_always_non_negative_and_finite(self, data):
        result = compute_band_powers_wavelet(data, sample_rate=250)
        for _band, value in result.items():
            assert value >= 0.0
            assert np.isfinite(value)
