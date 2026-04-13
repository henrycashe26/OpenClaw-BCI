"""Tests for ICA-based artifact removal."""

import numpy as np
import pytest

from src.preprocessing import ICADenoiser


SAMPLE_RATE = 250
SEED = 42


def _clean_eeg(n_channels: int = 6, n_samples: int = 1000) -> np.ndarray:
    """Generate synthetic clean multi-channel EEG: mixture of band-limited noise."""
    rng = np.random.default_rng(SEED)
    # Each channel is a different mix of three independent sources
    sources = rng.standard_normal((3, n_samples))
    mixing = rng.uniform(-1, 1, size=(n_channels, 3))
    return mixing @ sources


def _blink_pattern(n_samples: int, blink_interval: int = 200) -> np.ndarray:
    """Generate a blink-like artifact signal: periodic sharp bumps."""
    signal = np.zeros(n_samples)
    for i in range(0, n_samples, blink_interval):
        end = min(i + 20, n_samples)
        signal[i:end] = np.exp(-np.arange(end - i) / 5) * 10
    return signal


class TestICADenoiserFit:
    def test_fit_accepts_valid_data(self):
        denoiser = ICADenoiser(n_components=3)
        denoiser.fit(_clean_eeg())
        assert denoiser.is_fit

    def test_fit_empty_raises(self):
        denoiser = ICADenoiser(n_components=3)
        with pytest.raises(ValueError):
            denoiser.fit(np.array([]).reshape(0, 0))

    def test_fit_1d_input_raises(self):
        denoiser = ICADenoiser(n_components=3)
        with pytest.raises(ValueError):
            denoiser.fit(np.zeros(100))

    def test_fit_too_few_samples_raises(self):
        denoiser = ICADenoiser(n_components=3)
        with pytest.raises(ValueError):
            denoiser.fit(np.zeros((6, 2)))


class TestICADenoiserTransform:
    def test_transform_before_fit_raises(self):
        denoiser = ICADenoiser(n_components=3)
        with pytest.raises(RuntimeError):
            denoiser.transform(_clean_eeg())

    def test_transform_preserves_shape(self):
        denoiser = ICADenoiser(n_components=3)
        data = _clean_eeg()
        denoiser.fit(data)
        cleaned = denoiser.transform(data)
        assert cleaned.shape == data.shape

    def test_transform_is_near_identity_on_clean_data(self):
        # Without flagging any components, transform should reconstruct
        denoiser = ICADenoiser(n_components=3, kurtosis_threshold=100.0)
        data = _clean_eeg()
        denoiser.fit(data)
        cleaned = denoiser.transform(data)
        # Reconstruction should be close to original
        mse = np.mean((cleaned - data) ** 2)
        assert mse < 0.5

    def test_transform_reduces_blink_artifact(self):
        # Inject blink pattern into channel 0
        clean = _clean_eeg(n_channels=6, n_samples=1000)
        blink = _blink_pattern(1000)
        dirty = clean.copy()
        dirty[0] += blink
        # Fit with a reasonable kurtosis threshold to flag the blink component
        denoiser = ICADenoiser(n_components=6, kurtosis_threshold=3.0)
        denoiser.fit(dirty)
        cleaned = denoiser.transform(dirty)
        # Cleaned channel 0 should have reduced variance relative to dirty
        dirty_var = np.var(dirty[0])
        cleaned_var = np.var(cleaned[0])
        assert cleaned_var < dirty_var

    def test_transform_handles_non_finite(self):
        denoiser = ICADenoiser(n_components=3)
        data = _clean_eeg()
        denoiser.fit(data)
        dirty = data.copy()
        dirty[0, :10] = np.nan
        # Should not crash; NaN handling sanitises before transform
        cleaned = denoiser.transform(dirty)
        assert np.all(np.isfinite(cleaned))


class TestICADenoiserArtifactFlags:
    def test_bad_components_tracked_after_fit(self):
        clean = _clean_eeg(n_channels=6, n_samples=1000)
        blink = _blink_pattern(1000)
        dirty = clean.copy()
        dirty[0] += blink
        denoiser = ICADenoiser(n_components=6, kurtosis_threshold=3.0)
        denoiser.fit(dirty)
        # bad_components should be a list of integer indices
        assert isinstance(denoiser.bad_components, list)
        assert all(isinstance(i, int) for i in denoiser.bad_components)

    def test_no_bad_components_on_clean_data(self):
        denoiser = ICADenoiser(n_components=3, kurtosis_threshold=10.0)
        denoiser.fit(_clean_eeg())
        assert len(denoiser.bad_components) == 0
