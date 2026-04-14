"""Tests for functional connectivity (coherence and phase-locking value)."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from src.connectivity import compute_coherence, compute_connectivity_profile, compute_plv

SAMPLE_RATE = 250


def _sine(freq_hz: float, duration_s: float = 2.0, phase: float = 0.0) -> np.ndarray:
    t = np.linspace(0, duration_s, int(duration_s * SAMPLE_RATE), endpoint=False)
    return np.sin(2 * np.pi * freq_hz * t + phase)


def _noise(length: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal(length)


class TestCoherence:
    def test_identical_signals_have_high_coherence(self):
        s = _sine(10)
        coh = compute_coherence(s, s, SAMPLE_RATE, band=(8, 13))
        assert coh > 0.9

    def test_independent_noise_has_low_coherence(self):
        # Use more samples so Welch has enough segments to average out
        # the inherent noisy coherence estimate.
        a = _noise(5000, seed=1)
        b = _noise(5000, seed=2)
        coh = compute_coherence(a, b, SAMPLE_RATE, band=(8, 13))
        assert coh < 0.3

    def test_output_in_unit_interval(self):
        a = _sine(10)
        b = _sine(10, phase=np.pi / 4)
        coh = compute_coherence(a, b, SAMPLE_RATE, band=(8, 13))
        assert 0.0 <= coh <= 1.0

    def test_phase_shifted_sines_high_coherence(self):
        # Coherence is phase-insensitive within a frequency band
        a = _sine(10)
        b = _sine(10, phase=np.pi / 2)
        coh = compute_coherence(a, b, SAMPLE_RATE, band=(8, 13))
        assert coh > 0.9

    def test_empty_input_returns_zero(self):
        empty = np.array([])
        coh = compute_coherence(empty, empty, SAMPLE_RATE, band=(8, 13))
        assert coh == 0.0


class TestPlv:
    def test_identical_signals_have_high_plv(self):
        s = _sine(10)
        plv = compute_plv(s, s, SAMPLE_RATE, band=(8, 13))
        assert plv > 0.9

    def test_independent_noise_has_low_plv(self):
        a = _noise(1000, seed=1)
        b = _noise(1000, seed=2)
        plv = compute_plv(a, b, SAMPLE_RATE, band=(8, 13))
        assert plv < 0.5

    def test_constant_phase_offset_high_plv(self):
        # PLV measures consistency of phase differences, not equality
        a = _sine(10)
        b = _sine(10, phase=np.pi / 3)
        plv = compute_plv(a, b, SAMPLE_RATE, band=(8, 13))
        assert plv > 0.9

    def test_output_in_unit_interval(self):
        a = _sine(10)
        b = _sine(10, phase=np.pi / 4)
        plv = compute_plv(a, b, SAMPLE_RATE, band=(8, 13))
        assert 0.0 <= plv <= 1.0

    def test_empty_input_returns_zero(self):
        empty = np.array([])
        plv = compute_plv(empty, empty, SAMPLE_RATE, band=(8, 13))
        assert plv == 0.0


class TestConnectivityProfile:
    def test_returns_named_network_pairs(self):
        # 4-channel data, labels F3 F4 P3 P4
        data = np.vstack(
            [
                _sine(10),
                _sine(10, phase=0.1),
                _sine(10, phase=0.5),
                _sine(10),
            ]
        )
        channel_names = ["F3", "F4", "P3", "P4"]
        profile = compute_connectivity_profile(data, channel_names, SAMPLE_RATE)
        # Should have keys for known network pairs
        assert isinstance(profile, dict)
        # At least one "coherence" entry
        assert any("coherence" in k for k in profile.keys())

    def test_handles_missing_channels_gracefully(self):
        data = np.vstack([_sine(10), _sine(10)])
        channel_names = ["F3", "F4"]  # no P3/P4
        profile = compute_connectivity_profile(data, channel_names, SAMPLE_RATE)
        assert isinstance(profile, dict)
        # Still returns a dict, possibly smaller
        for value in profile.values():
            assert 0.0 <= value <= 1.0

    def test_empty_data_returns_empty_profile(self):
        data = np.array([]).reshape(0, 0)
        profile = compute_connectivity_profile(data, [], SAMPLE_RATE)
        assert profile == {}


class TestPropertyBased:
    @given(
        a=arrays(
            dtype=np.float64,
            shape=st.integers(min_value=100, max_value=500),
            elements=st.floats(
                min_value=-100.0,
                max_value=100.0,
                allow_nan=False,
                allow_infinity=False,
            ),
        ),
        b=arrays(
            dtype=np.float64,
            shape=st.integers(min_value=100, max_value=500),
            elements=st.floats(
                min_value=-100.0,
                max_value=100.0,
                allow_nan=False,
                allow_infinity=False,
            ),
        ),
    )
    @settings(max_examples=20, deadline=None)
    def test_coherence_always_in_unit_interval(self, a, b):
        # Align lengths
        n = min(len(a), len(b))
        coh = compute_coherence(a[:n], b[:n], SAMPLE_RATE, band=(8, 13))
        assert 0.0 <= coh <= 1.0
        assert np.isfinite(coh)

    @given(
        a=arrays(
            dtype=np.float64,
            shape=st.integers(min_value=100, max_value=500),
            elements=st.floats(
                min_value=-100.0,
                max_value=100.0,
                allow_nan=False,
                allow_infinity=False,
            ),
        ),
    )
    @settings(max_examples=20, deadline=None)
    def test_plv_always_in_unit_interval(self, a):
        b = a + 0.1  # correlated
        plv = compute_plv(a, b, SAMPLE_RATE, band=(8, 13))
        assert 0.0 <= plv <= 1.0
        assert np.isfinite(plv)
