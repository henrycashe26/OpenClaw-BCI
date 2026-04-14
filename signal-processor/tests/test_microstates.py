"""Tests for EEG microstates analysis."""

import numpy as np
import pytest

from src.microstates import MicrostateAnalyzer

SEED = 42


def _random_multichannel(n_channels: int = 8, n_samples: int = 500, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_channels, n_samples))


def _structured_data(n_channels: int = 8, n_samples: int = 500) -> np.ndarray:
    """Produce data with 4 clear topographic patterns that repeat."""
    rng = np.random.default_rng(SEED)
    patterns = rng.standard_normal((4, n_channels))
    labels = np.tile(np.arange(4), n_samples // 4 + 1)[:n_samples]
    data = np.zeros((n_channels, n_samples))
    for i in range(n_samples):
        data[:, i] = patterns[labels[i]] + 0.1 * rng.standard_normal(n_channels)
    return data


class TestMicrostateAnalyzerFit:
    def test_fit_sets_n_clusters(self):
        a = MicrostateAnalyzer(k=4)
        a.fit(_structured_data())
        assert a.n_clusters == 4

    def test_fit_produces_centroids(self):
        a = MicrostateAnalyzer(k=4)
        a.fit(_structured_data(n_channels=8))
        assert a.centroids is not None
        assert a.centroids.shape == (4, 8)

    def test_fit_empty_data_raises(self):
        a = MicrostateAnalyzer(k=4)
        with pytest.raises(ValueError):
            a.fit(np.array([]).reshape(0, 0))

    def test_fit_too_few_samples_raises(self):
        a = MicrostateAnalyzer(k=4)
        with pytest.raises(ValueError):
            a.fit(np.random.randn(8, 2))


class TestMicrostateAnalyzerTransform:
    def test_transform_returns_labels(self):
        a = MicrostateAnalyzer(k=4)
        data = _structured_data()
        a.fit(data)
        labels = a.transform(data)
        assert len(labels) == data.shape[1]
        assert all(0 <= label < 4 for label in labels)

    def test_transform_before_fit_raises(self):
        a = MicrostateAnalyzer(k=4)
        with pytest.raises(RuntimeError):
            a.transform(_structured_data())


class TestSummarize:
    def test_summarize_returns_expected_keys(self):
        a = MicrostateAnalyzer(k=4)
        data = _structured_data()
        a.fit(data)
        summary = a.summarize(data)
        assert "dominant_microstate" in summary
        assert "coverage" in summary
        assert "transition_rate" in summary

    def test_coverage_sums_to_one(self):
        a = MicrostateAnalyzer(k=4)
        data = _structured_data()
        a.fit(data)
        summary = a.summarize(data)
        total = sum(summary["coverage"].values())
        assert total == pytest.approx(1.0, abs=0.01)

    def test_coverage_has_four_classes(self):
        a = MicrostateAnalyzer(k=4)
        data = _structured_data()
        a.fit(data)
        summary = a.summarize(data)
        assert len(summary["coverage"]) == 4

    def test_transition_rate_is_non_negative(self):
        a = MicrostateAnalyzer(k=4)
        data = _structured_data()
        a.fit(data)
        summary = a.summarize(data)
        assert summary["transition_rate"] >= 0

    def test_transition_rate_high_for_alternating_pattern(self):
        # Hand-build data that alternates every sample between two patterns
        n_channels, n_samples = 8, 200
        rng = np.random.default_rng(SEED)
        patterns = rng.standard_normal((2, n_channels)) * 5
        data = np.zeros((n_channels, n_samples))
        for i in range(n_samples):
            data[:, i] = patterns[i % 2] + 0.01 * rng.standard_normal(n_channels)
        a = MicrostateAnalyzer(k=2)
        a.fit(data)
        summary = a.summarize(data)
        # Every sample switches -> rate close to 1
        assert summary["transition_rate"] > 0.8

    def test_summarize_labels_are_strings(self):
        a = MicrostateAnalyzer(k=4)
        data = _structured_data()
        a.fit(data)
        summary = a.summarize(data)
        # Dominant microstate and coverage keys should use A/B/C/D labels
        assert summary["dominant_microstate"] in "ABCD"
        assert all(k in "ABCD" for k in summary["coverage"].keys())
