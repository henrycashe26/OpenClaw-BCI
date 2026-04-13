"""Tests for flow state detection.

Flow is characterised by: high sustained attention, neither bored nor
stressed (moderate relaxation), not overloaded, and low attention
variance (the "sustained" part).
"""

import pytest
from hypothesis import given, settings, strategies as st

from src.flow import compute_flow_probability


class TestFlowBoundaries:
    def test_all_zero_inputs_return_zero_flow(self):
        flow = compute_flow_probability(
            attention=0.0,
            relaxation=0.0,
            cognitive_load=0.0,
            attention_variance=0.0,
        )
        assert flow == 0.0

    def test_low_attention_prevents_flow(self):
        # Even with perfect everything else, no attention = no flow
        flow = compute_flow_probability(
            attention=0.2,
            relaxation=0.5,
            cognitive_load=0.3,
            attention_variance=0.01,
        )
        assert flow < 0.3

    def test_high_stress_reduces_flow(self):
        # Stressed (low relaxation) + high load reduces flow
        flow = compute_flow_probability(
            attention=0.8,
            relaxation=0.1,
            cognitive_load=0.9,
            attention_variance=0.02,
        )
        assert flow < 0.5

    def test_high_variance_reduces_flow(self):
        # Attention is jumping around - not sustained
        flow = compute_flow_probability(
            attention=0.8,
            relaxation=0.5,
            cognitive_load=0.4,
            attention_variance=0.3,
        )
        assert flow < 0.6


class TestFlowIdealCase:
    def test_ideal_flow_inputs_yield_high_flow(self):
        # High attention, moderate relaxation, moderate load, low variance
        flow = compute_flow_probability(
            attention=0.85,
            relaxation=0.5,
            cognitive_load=0.4,
            attention_variance=0.02,
        )
        assert flow > 0.7

    def test_perfect_flow_approaches_one(self):
        flow = compute_flow_probability(
            attention=0.95,
            relaxation=0.5,
            cognitive_load=0.3,
            attention_variance=0.0,
        )
        assert flow > 0.85

    def test_bored_state_not_flow(self):
        # High relaxation but no attention = not flow
        flow = compute_flow_probability(
            attention=0.3,
            relaxation=0.9,
            cognitive_load=0.1,
            attention_variance=0.02,
        )
        assert flow < 0.3


class TestFlowInvariants:
    def test_output_always_in_unit_interval(self):
        flow = compute_flow_probability(1.0, 1.0, 1.0, 1.0)
        assert 0.0 <= flow <= 1.0
        flow = compute_flow_probability(0.0, 0.0, 0.0, 0.0)
        assert 0.0 <= flow <= 1.0

    def test_returns_float(self):
        flow = compute_flow_probability(0.7, 0.5, 0.3, 0.05)
        assert isinstance(flow, float)

    @given(
        attention=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
        relaxation=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
        cognitive_load=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
        attention_variance=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    )
    @settings(max_examples=200, deadline=None)
    def test_property_flow_always_bounded(
        self, attention, relaxation, cognitive_load, attention_variance
    ):
        flow = compute_flow_probability(
            attention, relaxation, cognitive_load, attention_variance
        )
        assert 0.0 <= flow <= 1.0

    def test_handles_out_of_range_inputs_gracefully(self):
        # Defensive: weird inputs shouldn't crash or return NaN
        flow = compute_flow_probability(
            attention=1.5,
            relaxation=-0.2,
            cognitive_load=2.0,
            attention_variance=10.0,
        )
        assert 0.0 <= flow <= 1.0
