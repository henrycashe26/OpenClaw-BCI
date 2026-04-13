"""Tests for Artifact Subspace Reconstruction (ASR) denoising."""

import numpy as np
import pytest

from src.preprocessing import ASRDenoiser

SEED = 42


def _clean_eeg(n_channels: int = 6, n_samples: int = 1000, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sources = rng.standard_normal((3, n_samples))
    mixing = rng.uniform(-1, 1, size=(n_channels, 3))
    return mixing @ sources


class TestASRDenoiserFit:
    def test_fit_accepts_valid_data(self):
        denoiser = ASRDenoiser(cutoff=5.0)
        denoiser.fit(_clean_eeg())
        assert denoiser.is_fit

    def test_fit_empty_raises(self):
        denoiser = ASRDenoiser()
        with pytest.raises(ValueError):
            denoiser.fit(np.array([]).reshape(0, 0))

    def test_fit_1d_input_raises(self):
        denoiser = ASRDenoiser()
        with pytest.raises(ValueError):
            denoiser.fit(np.zeros(100))

    def test_fit_too_few_samples_raises(self):
        denoiser = ASRDenoiser()
        with pytest.raises(ValueError):
            denoiser.fit(np.zeros((6, 2)))


class TestASRDenoiserTransform:
    def test_transform_before_fit_raises(self):
        denoiser = ASRDenoiser()
        with pytest.raises(RuntimeError):
            denoiser.transform(_clean_eeg())

    def test_transform_preserves_shape(self):
        denoiser = ASRDenoiser(cutoff=5.0)
        data = _clean_eeg()
        denoiser.fit(data)
        cleaned = denoiser.transform(data)
        assert cleaned.shape == data.shape

    def test_transform_near_identity_on_clean_data(self):
        # A high cutoff should preserve clean data almost exactly
        denoiser = ASRDenoiser(cutoff=20.0)
        data = _clean_eeg()
        denoiser.fit(data)
        cleaned = denoiser.transform(data)
        # Reasonably close reconstruction - ASR is covariance-whitening
        mse = np.mean((cleaned - data) ** 2)
        baseline_variance = np.mean(data ** 2)
        assert mse / baseline_variance < 0.1

    def test_transform_reduces_large_artifact_variance(self):
        clean = _clean_eeg(n_channels=6, n_samples=1000)
        dirty = clean.copy()
        # Inject a large burst in channel 0
        dirty[0, 500:520] += 50.0
        denoiser = ASRDenoiser(cutoff=5.0)
        denoiser.fit(clean)  # fit on clean baseline
        cleaned = denoiser.transform(dirty)
        # Variance of the burst region should be reduced in channel 0
        dirty_burst_var = np.var(dirty[0, 500:520])
        cleaned_burst_var = np.var(cleaned[0, 500:520])
        assert cleaned_burst_var < dirty_burst_var

    def test_transform_handles_non_finite(self):
        denoiser = ASRDenoiser(cutoff=5.0)
        data = _clean_eeg()
        denoiser.fit(data)
        dirty = data.copy()
        dirty[0, :5] = np.nan
        dirty[1, :5] = np.inf
        cleaned = denoiser.transform(dirty)
        assert np.all(np.isfinite(cleaned))

    def test_transform_output_always_finite(self):
        denoiser = ASRDenoiser(cutoff=5.0)
        data = _clean_eeg()
        denoiser.fit(data)
        # Pathological input
        dirty = np.random.default_rng(1).standard_normal(data.shape) * 1000
        cleaned = denoiser.transform(dirty)
        assert np.all(np.isfinite(cleaned))


class TestASRDenoiserCutoffRange:
    def test_lower_cutoff_suppresses_more(self):
        clean = _clean_eeg()
        strict = ASRDenoiser(cutoff=2.0)
        lenient = ASRDenoiser(cutoff=20.0)
        strict.fit(clean)
        lenient.fit(clean)

        # Dirty window with pervasive noise
        rng = np.random.default_rng(123)
        dirty = clean + 5.0 * rng.standard_normal(clean.shape)

        cleaned_strict = strict.transform(dirty)
        cleaned_lenient = lenient.transform(dirty)

        # Strict cutoff should produce output closer to clean baseline
        mse_strict = np.mean((cleaned_strict - clean) ** 2)
        mse_lenient = np.mean((cleaned_lenient - clean) ** 2)
        assert mse_strict <= mse_lenient + 1e-6
