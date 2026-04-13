"""Artifact Subspace Reconstruction (lightweight implementation).

Canonical ASR projects each incoming window into the eigenbasis of a
clean baseline covariance matrix, suppresses components whose magnitude
exceeds `cutoff * baseline_std`, and reconstructs the signal. The
reference MATLAB implementation is more involved (sliding-window
re-estimation, channel reconstruction via asymmetric mixing), but the
core idea - clean-subspace projection - is what this module provides.

No external dependency beyond numpy. This is intentionally a small,
auditable implementation: for publication-grade research, substitute
the `meegkit` or `asrpy` libraries.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def _sanitize(data: np.ndarray) -> np.ndarray:
    cleaned = np.copy(data)
    bad = ~np.isfinite(cleaned)
    if np.any(bad):
        cleaned[bad] = 0.0
    return cleaned


class ASRDenoiser:
    """Clean-subspace reconstruction via baseline covariance decomposition.

    Args:
        cutoff: Multiplier applied to the per-component baseline standard
            deviation. Components in a new window whose magnitude exceeds
            `cutoff * baseline_std` are suppressed. Typical range 5-25
            (MATLAB ASR defaults to 20). Lower = stricter.
    """

    def __init__(self, cutoff: float = 5.0) -> None:
        if cutoff <= 0:
            raise ValueError("cutoff must be > 0")
        self.cutoff = cutoff
        self._eigvecs: np.ndarray | None = None
        self._baseline_std: np.ndarray | None = None

    @property
    def is_fit(self) -> bool:
        return self._eigvecs is not None and self._baseline_std is not None

    def fit(self, data: np.ndarray) -> None:
        """Compute the clean-subspace basis from a baseline window.

        Args:
            data: 2D array (channels, samples). Should be a clean
                segment of data - ASR treats this as ground truth for
                "normal" activity.

        Raises:
            ValueError: if data is empty, 1D, or has < 4 samples.
        """
        if data.ndim != 2:
            raise ValueError("ASRDenoiser.fit expects a 2D array (channels, samples)")
        if data.size == 0:
            raise ValueError("Cannot fit ASR on empty data")
        if data.shape[1] < 4:
            raise ValueError(
                f"Need at least 4 samples to fit ASR, got {data.shape[1]}"
            )

        clean = _sanitize(data)
        n_samples = clean.shape[1]

        # Covariance matrix of the baseline (channels x channels)
        mean = np.mean(clean, axis=1, keepdims=True)
        centered = clean - mean
        cov = (centered @ centered.T) / max(n_samples - 1, 1)

        # Symmetric eigendecomposition
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 0.0)
        self._eigvecs = eigvecs

        # Project the baseline onto the eigenbasis to get per-component std
        projected = eigvecs.T @ centered  # (components, samples)
        self._baseline_std = np.std(projected, axis=1) + 1e-12

    def transform(self, data: np.ndarray) -> np.ndarray:
        """Project onto clean subspace, suppress large components, reconstruct.

        Args:
            data: 2D array (channels, samples).

        Returns:
            Cleaned array with the same shape. Always finite.

        Raises:
            RuntimeError: if ``fit`` has not been called.
        """
        if not self.is_fit:
            raise RuntimeError("ASRDenoiser.transform called before fit")
        assert self._eigvecs is not None and self._baseline_std is not None

        cleaned_input = _sanitize(data)
        mean = np.mean(cleaned_input, axis=1, keepdims=True)
        centered = cleaned_input - mean

        # Project into eigenbasis
        projected = self._eigvecs.T @ centered  # (components, samples)

        # For each component, suppress samples exceeding cutoff * baseline_std.
        # "Suppress" here means scaling back to the allowed magnitude.
        threshold = self.cutoff * self._baseline_std[:, np.newaxis]
        magnitudes = np.abs(projected)
        over_threshold = magnitudes > threshold
        if np.any(over_threshold):
            scale = np.where(
                over_threshold,
                threshold / (magnitudes + 1e-12),
                1.0,
            )
            projected = projected * scale

        # Reconstruct
        reconstructed = self._eigvecs @ projected + mean
        return _sanitize(reconstructed)
