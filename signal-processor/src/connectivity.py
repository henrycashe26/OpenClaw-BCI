"""Inter-channel functional connectivity measures.

Band powers describe what frequencies are present in each channel.
Connectivity describes how channels synchronise: coherence is spectral
correlation, and phase-locking value (PLV) is the consistency of phase
differences over time. These are sensitive markers for attention
integration, network-level fatigue, and state transitions that a pure
per-channel power spectrum will miss.

Implemented with scipy only (no new dependencies). The Hilbert transform
drives PLV; Welch's cross-spectral density drives coherence.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import csd, hilbert, welch

# Standard network pairs. Names reference 10-20 electrode positions.
# Values are tuples of (electrode_a, electrode_b, band_tuple, band_name).
_STANDARD_NETWORKS = [
    ("F3", "F4", (8, 13), "alpha", "frontocentral_alpha"),
    ("F3", "F4", (13, 30), "beta", "frontocentral_beta"),
    ("P3", "P4", (4, 8), "theta", "parietal_theta"),
    ("P3", "P4", (8, 13), "alpha", "parietal_alpha"),
    ("O1", "O2", (8, 13), "alpha", "occipital_alpha"),
    ("T7", "T8", (30, 100), "gamma", "temporal_gamma"),
]


def _bandpass(
    data: np.ndarray, sample_rate: int, band: tuple[float, float]
) -> np.ndarray:
    """Simple FFT-based bandpass: zero out coefficients outside the band."""
    if data.size == 0:
        return data
    fft = np.fft.rfft(data)
    freqs = np.fft.rfftfreq(len(data), d=1 / sample_rate)
    mask = (freqs >= band[0]) & (freqs < band[1])
    fft[~mask] = 0
    return np.fft.irfft(fft, n=len(data))


def compute_coherence(
    a: np.ndarray,
    b: np.ndarray,
    sample_rate: int,
    band: tuple[float, float],
) -> float:
    """Mean magnitude-squared coherence of two signals in a frequency band.

    Args:
        a: First signal, 1D.
        b: Second signal, 1D. Must be the same length as ``a``.
        sample_rate: Sampling rate in Hz.
        band: Tuple of (low, high) frequencies in Hz.

    Returns:
        Mean squared coherence in [0, 1] across the band.
    """
    if a.size < 4 or b.size < 4:
        return 0.0
    if a.size != b.size:
        return 0.0
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return 0.0

    nperseg = min(256, a.size)
    _, pxx = welch(a, fs=sample_rate, nperseg=nperseg)
    _, pyy = welch(b, fs=sample_rate, nperseg=nperseg)
    freqs, csd_vals = csd(a, b, fs=sample_rate, nperseg=nperseg)
    # Magnitude-squared coherence
    coherence = np.abs(csd_vals) ** 2 / (pxx * pyy + 1e-12)
    mask = (freqs >= band[0]) & (freqs < band[1])
    if not np.any(mask):
        return 0.0
    result = float(np.mean(coherence[mask]))
    return float(max(0.0, min(1.0, result)))


def compute_plv(
    a: np.ndarray,
    b: np.ndarray,
    sample_rate: int,
    band: tuple[float, float],
) -> float:
    """Phase-locking value of two signals in a frequency band.

    PLV = |mean(exp(i * phase_difference))|. Equal to 1 when the phase
    difference is constant over time, regardless of value, and 0 when
    phase differences are uniformly distributed.

    Args:
        a: First signal, 1D.
        b: Second signal, 1D. Must be the same length as ``a``.
        sample_rate: Sampling rate in Hz.
        band: (low, high) frequency range in Hz.

    Returns:
        PLV in [0, 1].
    """
    if a.size < 4 or b.size < 4 or a.size != b.size:
        return 0.0
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return 0.0

    filtered_a = _bandpass(a, sample_rate, band)
    filtered_b = _bandpass(b, sample_rate, band)
    analytic_a = hilbert(filtered_a)
    analytic_b = hilbert(filtered_b)
    phase_diff = np.angle(analytic_a) - np.angle(analytic_b)
    plv = float(np.abs(np.mean(np.exp(1j * phase_diff))))
    return float(max(0.0, min(1.0, plv)))


def compute_connectivity_profile(
    data: np.ndarray,
    channel_names: list[str],
    sample_rate: int,
) -> dict[str, float]:
    """Compute a dict of named connectivity features.

    Iterates over the standard network pairs and returns a dict keyed by
    `{pair_name}_coherence` and `{pair_name}_plv` for each pair whose
    electrodes are present in `channel_names`. Pairs that are missing
    are silently omitted.

    Args:
        data: 2D array (channels, samples).
        channel_names: List of labels for each row of ``data``.
        sample_rate: Sampling rate in Hz.

    Returns:
        Dict of connectivity feature name -> float in [0, 1].
    """
    if data.size == 0 or data.ndim != 2:
        return {}

    name_to_idx = {name: i for i, name in enumerate(channel_names)}
    profile: dict[str, float] = {}

    for ch_a, ch_b, band, _band_name, label in _STANDARD_NETWORKS:
        if ch_a not in name_to_idx or ch_b not in name_to_idx:
            continue
        a = data[name_to_idx[ch_a]]
        b = data[name_to_idx[ch_b]]
        profile[f"{label}_coherence"] = compute_coherence(a, b, sample_rate, band)
        profile[f"{label}_plv"] = compute_plv(a, b, sample_rate, band)

    return profile
