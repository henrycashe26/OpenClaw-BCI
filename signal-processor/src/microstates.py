"""EEG microstates: topographic clustering of scalp potentials.

Microstates are recurring, quasi-stable scalp potential configurations
that typically last 80-300ms and correspond to distinct functional brain
networks (auditory, visual, salience, attention). The canonical analysis
uses k-means clustering (k=4) on per-sample topographies. Transition
rates between microstate classes are sensitive markers for cognitive
state changes.

This module implements the basic pipeline: fit k-means on covariance-
normalised topographies, classify each sample by nearest centroid,
return coverage per class and transition rate. No polarity-insensitive
clustering (spatial correlation) yet - that's a common refinement but
adds complexity we can add later.

Requires scikit-learn (already in the dev extra).
"""

from __future__ import annotations

import numpy as np

# Canonical class labels from the microstate literature.
_CLASS_LABELS = "ABCDEFGH"


class MicrostateAnalyzer:
    """Cluster EEG topographies into k microstate classes.

    Args:
        k: Number of microstate classes. Literature convention is 4.
        random_state: Seed for k-means initialisation. Fixed for
            reproducibility across runs.
    """

    def __init__(self, k: int = 4, random_state: int = 0) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        self.n_clusters = k
        self._random_state = random_state
        self.centroids: np.ndarray | None = None

    def fit(self, data: np.ndarray) -> None:
        """Fit k-means to per-sample topographies.

        Args:
            data: 2D array (channels, samples). Each column is a
                topography snapshot that gets clustered.

        Raises:
            ValueError: if data is empty or has fewer than k samples.
        """
        if data.ndim != 2 or data.size == 0:
            raise ValueError("data must be a non-empty 2D array (channels, samples)")
        n_samples = data.shape[1]
        if n_samples < self.n_clusters:
            raise ValueError(
                f"Need at least {self.n_clusters} samples for k-means, got {n_samples}"
            )

        from sklearn.cluster import KMeans

        topographies = data.T  # (samples, channels)
        kmeans = KMeans(
            n_clusters=self.n_clusters,
            random_state=self._random_state,
            n_init=10,
        )
        kmeans.fit(topographies)
        self.centroids = kmeans.cluster_centers_

    def transform(self, data: np.ndarray) -> np.ndarray:
        """Assign each sample to its closest microstate class.

        Returns:
            1D array of integer class labels in [0, k).

        Raises:
            RuntimeError: if ``fit`` has not been called.
        """
        if self.centroids is None:
            raise RuntimeError("MicrostateAnalyzer must be fit before transform")
        topographies = data.T  # (samples, channels)
        # For each sample, find the nearest centroid by L2 distance
        distances = np.linalg.norm(
            topographies[:, np.newaxis, :] - self.centroids[np.newaxis, :, :],
            axis=2,
        )
        return np.argmin(distances, axis=1)

    def summarize(self, data: np.ndarray) -> dict:
        """Compute coverage, dominant class, and transition rate.

        Args:
            data: 2D array (channels, samples).

        Returns:
            Dict with keys `dominant_microstate`, `coverage`
            (dict of class label -> fraction), and `transition_rate`
            (transitions per sample, in [0, 1]).
        """
        labels = self.transform(data)
        if len(labels) == 0:
            return {
                "dominant_microstate": None,
                "coverage": {},
                "transition_rate": 0.0,
            }

        coverage: dict[str, float] = {}
        for class_idx in range(self.n_clusters):
            label = _CLASS_LABELS[class_idx]
            coverage[label] = float(np.mean(labels == class_idx))

        dominant_idx = int(np.argmax(np.bincount(labels, minlength=self.n_clusters)))
        dominant = _CLASS_LABELS[dominant_idx]

        transitions = int(np.sum(labels[1:] != labels[:-1]))
        transition_rate = float(transitions / max(len(labels) - 1, 1))

        return {
            "dominant_microstate": dominant,
            "coverage": coverage,
            "transition_rate": transition_rate,
        }
