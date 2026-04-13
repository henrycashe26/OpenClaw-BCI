"""Tests for emotional valence and arousal computation."""

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from src.dsp import compute_arousal, compute_valence


class TestValenceBasic:
    def test_returns_float(self):
        bp = {"delta": 1.0, "theta": 1.0, "alpha": 1.0, "beta": 1.0, "gamma": 1.0}
        v = compute_valence(bp)
        assert isinstance(v, float)

    def test_output_in_range(self):
        bp = {"delta": 1.0, "theta": 1.0, "alpha": 1.0, "beta": 1.0, "gamma": 1.0}
        v = compute_valence(bp)
        assert -1.0 <= v <= 1.0

    def test_empty_band_powers_returns_zero(self):
        bp = {"delta": 0.0, "theta": 0.0, "alpha": 0.0, "beta": 0.0, "gamma": 0.0}
        assert compute_valence(bp) == 0.0

    def test_frontal_laterality_right_dominance_negative_valence(self):
        # Classic alpha asymmetry: more right-frontal alpha = negative valence
        bp = {"delta": 1.0, "theta": 1.0, "alpha": 5.0, "beta": 2.0, "gamma": 1.0}
        laterality = {"alpha_frontal_left": 2.0, "alpha_frontal_right": 6.0}
        v = compute_valence(bp, channel_laterality=laterality)
        assert v < 0.0

    def test_frontal_laterality_left_dominance_positive_valence(self):
        bp = {"delta": 1.0, "theta": 1.0, "alpha": 5.0, "beta": 2.0, "gamma": 1.0}
        laterality = {"alpha_frontal_left": 6.0, "alpha_frontal_right": 2.0}
        v = compute_valence(bp, channel_laterality=laterality)
        assert v > 0.0

    def test_balanced_laterality_near_zero(self):
        bp = {"delta": 1.0, "theta": 1.0, "alpha": 5.0, "beta": 2.0, "gamma": 1.0}
        laterality = {"alpha_frontal_left": 5.0, "alpha_frontal_right": 5.0}
        v = compute_valence(bp, channel_laterality=laterality)
        assert abs(v) < 0.01


class TestValenceFallback:
    def test_falls_back_when_laterality_missing(self):
        # Without laterality, fall back to overall alpha ratio
        bp = {"delta": 1.0, "theta": 1.0, "alpha": 3.0, "beta": 1.0, "gamma": 1.0}
        v = compute_valence(bp)
        assert -1.0 <= v <= 1.0

    def test_falls_back_when_laterality_incomplete(self):
        bp = {"delta": 1.0, "theta": 1.0, "alpha": 3.0, "beta": 1.0, "gamma": 1.0}
        v = compute_valence(bp, channel_laterality={"alpha_frontal_left": 2.0})
        assert -1.0 <= v <= 1.0

    def test_falls_back_when_laterality_zero_sum(self):
        bp = {"delta": 1.0, "theta": 1.0, "alpha": 3.0, "beta": 1.0, "gamma": 1.0}
        laterality = {"alpha_frontal_left": 0.0, "alpha_frontal_right": 0.0}
        v = compute_valence(bp, channel_laterality=laterality)
        assert -1.0 <= v <= 1.0


class TestArousalBasic:
    def test_returns_float(self):
        bp = {"delta": 1.0, "theta": 1.0, "alpha": 1.0, "beta": 1.0, "gamma": 1.0}
        a = compute_arousal(bp)
        assert isinstance(a, float)

    def test_output_in_range(self):
        bp = {"delta": 1.0, "theta": 1.0, "alpha": 1.0, "beta": 1.0, "gamma": 1.0}
        a = compute_arousal(bp)
        assert 0.0 <= a <= 1.0

    def test_empty_band_powers_returns_zero(self):
        bp = {"delta": 0.0, "theta": 0.0, "alpha": 0.0, "beta": 0.0, "gamma": 0.0}
        assert compute_arousal(bp) == 0.0

    def test_high_theta_and_gamma_yields_high_arousal(self):
        bp = {"delta": 0.5, "theta": 5.0, "alpha": 0.5, "beta": 0.5, "gamma": 5.0}
        a = compute_arousal(bp)
        assert a > 0.5

    def test_low_theta_and_gamma_yields_low_arousal(self):
        bp = {"delta": 1.0, "theta": 0.1, "alpha": 3.0, "beta": 1.0, "gamma": 0.1}
        a = compute_arousal(bp)
        assert a < 0.5


class TestPropertyBased:
    @given(
        delta=st.floats(min_value=0.0, max_value=100.0, allow_nan=False),
        theta=st.floats(min_value=0.0, max_value=100.0, allow_nan=False),
        alpha=st.floats(min_value=0.0, max_value=100.0, allow_nan=False),
        beta=st.floats(min_value=0.0, max_value=100.0, allow_nan=False),
        gamma=st.floats(min_value=0.0, max_value=100.0, allow_nan=False),
    )
    @settings(max_examples=100, deadline=None)
    def test_valence_always_in_minus_one_to_one(self, delta, theta, alpha, beta, gamma):
        bp = {"delta": delta, "theta": theta, "alpha": alpha, "beta": beta, "gamma": gamma}
        v = compute_valence(bp)
        assert -1.0 <= v <= 1.0
        assert isinstance(v, float)

    @given(
        delta=st.floats(min_value=0.0, max_value=100.0, allow_nan=False),
        theta=st.floats(min_value=0.0, max_value=100.0, allow_nan=False),
        alpha=st.floats(min_value=0.0, max_value=100.0, allow_nan=False),
        beta=st.floats(min_value=0.0, max_value=100.0, allow_nan=False),
        gamma=st.floats(min_value=0.0, max_value=100.0, allow_nan=False),
    )
    @settings(max_examples=100, deadline=None)
    def test_arousal_always_in_unit_interval(self, delta, theta, alpha, beta, gamma):
        bp = {"delta": delta, "theta": theta, "alpha": alpha, "beta": beta, "gamma": gamma}
        a = compute_arousal(bp)
        assert 0.0 <= a <= 1.0
        assert isinstance(a, float)
