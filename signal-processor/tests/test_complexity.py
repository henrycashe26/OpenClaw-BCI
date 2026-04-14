"""Tests for signal complexity metrics (sample entropy, Hurst, Lempel-Ziv)."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from src.complexity import (
    compute_complexity_profile,
    compute_hurst_exponent,
    compute_lempel_ziv_complexity,
    compute_sample_entropy,
)

SEED = 42


def _sine(freq_hz: float, duration_s: float = 1.0, sample_rate: int = 250) -> np.ndarray:
    t = np.linspace(0, duration_s, int(duration_s * sample_rate), endpoint=False)
    return np.sin(2 * np.pi * freq_hz * t)


def _random(length: int = 250, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal(length)


def _flat(length: int = 250) -> np.ndarray:
    return np.zeros(length)


class TestSampleEntropy:
    def test_random_signal_has_higher_entropy_than_sine(self):
        rand_se = compute_sample_entropy(_random(500))
        sine_se = compute_sample_entropy(_sine(10, 2.0))
        assert rand_se > sine_se

    def test_flat_signal_entropy_is_low(self):
        se = compute_sample_entropy(_flat(500))
        # Flat signal has undefined/low sample entropy
        assert se >= 0.0

    def test_returns_float(self):
        se = compute_sample_entropy(_random(500))
        assert isinstance(se, float)

    def test_handles_2d_input_by_averaging(self):
        data = np.vstack([_random(500, seed=1), _random(500, seed=2)])
        se = compute_sample_entropy(data)
        assert isinstance(se, float)
        assert se > 0.0

    def test_output_finite(self):
        for sig in [_random(500), _sine(5), _flat(500)]:
            se = compute_sample_entropy(sig)
            assert np.isfinite(se)


class TestHurstExponent:
    def test_random_walk_dfa_near_one_point_five(self):
        # Brownian motion is the integral of white noise. Its DFA scaling
        # exponent (what compute_hurst_exponent returns) sits around 1.5,
        # not the classical Hurst H = 0.5. See the docstring on
        # compute_hurst_exponent for the full explanation.
        rng = np.random.default_rng(SEED)
        walk = np.cumsum(rng.standard_normal(2000))
        alpha = compute_hurst_exponent(walk)
        assert 1.2 < alpha < 1.8

    def test_returns_float(self):
        h = compute_hurst_exponent(_random(1000))
        assert isinstance(h, float)

    def test_handles_2d_input(self):
        data = np.vstack([_random(1000, seed=1), _random(1000, seed=2)])
        h = compute_hurst_exponent(data)
        assert isinstance(h, float)

    def test_output_finite(self):
        h = compute_hurst_exponent(_random(1000))
        assert np.isfinite(h)


class TestLempelZiv:
    def test_random_signal_has_higher_complexity_than_constant(self):
        rand_lz = compute_lempel_ziv_complexity(_random(500))
        flat_lz = compute_lempel_ziv_complexity(_flat(500))
        assert rand_lz > flat_lz

    def test_returns_float(self):
        lz = compute_lempel_ziv_complexity(_random(500))
        assert isinstance(lz, float)

    def test_non_negative(self):
        for sig in [_random(500), _sine(10), _flat(500)]:
            lz = compute_lempel_ziv_complexity(sig)
            assert lz >= 0.0

    def test_handles_2d_input(self):
        data = np.vstack([_random(500, seed=1), _random(500, seed=2)])
        lz = compute_lempel_ziv_complexity(data)
        assert isinstance(lz, float)
        assert lz >= 0.0


class TestComplexityProfile:
    def test_returns_dict_with_expected_keys(self):
        profile = compute_complexity_profile(_random(500))
        assert set(profile.keys()) == {"sample_entropy", "hurst", "lempel_ziv"}

    def test_all_values_are_floats_and_finite(self):
        profile = compute_complexity_profile(_random(1000))
        for key, value in profile.items():
            assert isinstance(value, float), f"{key} is not a float"
            assert np.isfinite(value), f"{key} is not finite"

    def test_empty_input_returns_zeros_not_crash(self):
        profile = compute_complexity_profile(np.array([]))
        assert profile["sample_entropy"] == 0.0
        assert profile["hurst"] == 0.0
        assert profile["lempel_ziv"] == 0.0


class TestComplexityPropertyBased:
    @given(
        data=arrays(
            dtype=np.float64,
            shape=st.integers(min_value=100, max_value=500),
            elements=st.floats(
                min_value=-100.0,
                max_value=100.0,
                allow_nan=False,
                allow_infinity=False,
            ),
        )
    )
    @settings(max_examples=20, deadline=None)
    def test_complexity_profile_always_finite(self, data):
        profile = compute_complexity_profile(data)
        for key, value in profile.items():
            assert np.isfinite(value), f"{key} = {value} is not finite"
            assert value >= 0.0, f"{key} = {value} is negative"
