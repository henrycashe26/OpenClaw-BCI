"""ICA-based artifact removal for multi-channel EEG.

Uses scikit-learn's FastICA instead of the MNE-Python ICA API. This
keeps the dependency footprint small (sklearn is already a dev dep)
while giving the same core algorithm. The issue (#25) originally named
MNE but the essential functionality - fit ICA, flag stereotyped
artifact components, reconstruct without them - is independent of
which library runs FastICA.

Typical usage:
    denoiser = ICADenoiser(n_components=6)
    denoiser.fit(warmup_data)       # ~30s of EEG
    cleaned = denoiser.transform(live_window)
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def _sanitize(data: np.ndarray) -> np.ndarray:
    """Replace non-finite values with 0 (does not modify input)."""
    cleaned = np.copy(data)
    bad = ~np.isfinite(cleaned)
    if np.any(bad):
        cleaned[bad] = 0.0
    return cleaned


def _kurtosis(x: np.ndarray) -> float:
    """Excess kurtosis of a 1D array (0 for Gaussian)."""
    if x.size < 4:
        return 0.0
    mean = np.mean(x)
    std = np.std(x)
    if std < 1e-12:
        return 0.0
    z = (x - mean) / std
    return float(np.mean(z ** 4) - 3.0)


class ICADenoiser:
    """ICA-based artifact rejection via scikit-learn FastICA.

    Args:
        n_components: Number of independent components to extract. Must
            be <= the number of channels in the data.
        kurtosis_threshold: Components whose absolute excess kurtosis
            exceeds this are flagged as artifactual and zeroed out
            during reconstruction. Default 5.0 is a reasonable threshold
            for eye-blink and muscle artifacts; raise to be more
            conservative, lower to catch subtler artifacts.
        random_state: Seed for FastICA initialisation.
    """

    def __init__(
        self,
        n_components: int,
        kurtosis_threshold: float = 5.0,
        random_state: int = 0,
    ) -> None:
        if n_components < 1:
            raise ValueError("n_components must be >= 1")
        self.n_components = n_components
        self.kurtosis_threshold = kurtosis_threshold
        self._random_state = random_state
        self._ica = None
        self.bad_components: list[int] = []

    @property
    def is_fit(self) -> bool:
        return self._ica is not None

    def fit(self, data: np.ndarray) -> None:
        """Fit ICA on a warm-up window of EEG data.

        Args:
            data: 2D array (channels, samples).

        Raises:
            ValueError: if data is empty, not 2D, or has too few samples.
        """
        if data.ndim != 2:
            raise ValueError("ICADenoiser.fit expects a 2D array (channels, samples)")
        if data.size == 0:
            raise ValueError("Cannot fit ICA on empty data")
        if data.shape[1] < max(self.n_components, 4):
            raise ValueError(
                f"Need at least {max(self.n_components, 4)} samples to fit ICA, "
                f"got {data.shape[1]}"
            )

        from sklearn.decomposition import FastICA

        clean = _sanitize(data)
        # FastICA expects shape (samples, features/channels)
        X = clean.T
        self._ica = FastICA(
            n_components=self.n_components,
            random_state=self._random_state,
            max_iter=500,
            whiten="unit-variance",
        )
        try:
            sources = self._ica.fit_transform(X)  # (samples, components)
        except Exception as e:
            logger.warning("ICA fit failed: %s", e)
            self._ica = None
            raise

        self.bad_components = self._flag_artifacts(sources)
        if self.bad_components:
            logger.info(
                "ICADenoiser flagged %d / %d components as artifactual: %s",
                len(self.bad_components),
                self.n_components,
                self.bad_components,
            )

    def _flag_artifacts(self, sources: np.ndarray) -> list[int]:
        """Return indices of components with kurtosis above the threshold."""
        bad: list[int] = []
        for idx in range(sources.shape[1]):
            kurt = abs(_kurtosis(sources[:, idx]))
            if kurt > self.kurtosis_threshold:
                bad.append(idx)
        return bad

    def transform(self, data: np.ndarray) -> np.ndarray:
        """Remove flagged components and reconstruct the signal.

        Args:
            data: 2D array (channels, samples).

        Returns:
            Cleaned 2D array with the same shape as input. All values
            are finite.

        Raises:
            RuntimeError: if ``fit`` has not been called.
        """
        if self._ica is None:
            raise RuntimeError("ICADenoiser.transform called before fit")

        clean_input = _sanitize(data)
        X = clean_input.T
        sources = self._ica.transform(X)  # (samples, components)

        # Zero out flagged components
        if self.bad_components:
            sources = sources.copy()
            for idx in self.bad_components:
                sources[:, idx] = 0.0

        # Reconstruct: inverse_transform returns (samples, channels)
        reconstructed = self._ica.inverse_transform(sources).T

        # Defensive: ensure no NaNs slipped through
        return _sanitize(reconstructed)
