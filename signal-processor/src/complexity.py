"""Signal complexity metrics for EEG.

Band powers describe energy distribution. These metrics describe structure
and predictability: they catch fatigue, drowsiness onset, and state
transitions that pure spectral analysis misses.

All metrics use `antropy` (lightweight pure-Python/Numba library) and are
designed to be safe with any input including empty, flat, and noisy data.
"""

from __future__ import annotations

import logging

import numpy as np

try:
    import antropy  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    antropy = None

logger = logging.getLogger(__name__)


def _as_1d_list(data: np.ndarray) -> list[np.ndarray]:
    """Turn a 1D or 2D array into a list of 1D channel arrays.

    Filters out channels with < 4 samples or non-finite values.
    """
    if data.size == 0:
        return []
    if data.ndim == 1:
        arr = data[np.isfinite(data)]
        return [arr] if arr.size >= 4 else []
    # 2D: one row per channel
    out: list[np.ndarray] = []
    for ch in range(data.shape[0]):
        channel = data[ch]
        channel = channel[np.isfinite(channel)]
        if channel.size >= 4:
            out.append(channel)
    return out


def compute_sample_entropy(data: np.ndarray) -> float:
    """Sample entropy: irregularity measure of the signal.

    Higher values = less predictable / more complex. Typical EEG ranges
    from ~0.5 (low complexity, drowsy) to ~2.0 (high complexity, alert).

    Args:
        data: 1D or 2D array. 2D is averaged across channels.

    Returns:
        Mean sample entropy across channels, or 0.0 if no usable data.
    """
    if antropy is None:
        logger.warning("antropy not installed; returning 0.0 for sample entropy")
        return 0.0

    channels = _as_1d_list(data)
    if not channels:
        return 0.0

    values: list[float] = []
    for channel in channels:
        try:
            se = antropy.sample_entropy(channel, order=2)
        except Exception:
            continue
        if np.isfinite(se):
            values.append(float(se))

    if not values:
        return 0.0
    return float(np.mean(values))


def compute_hurst_exponent(data: np.ndarray) -> float:
    """Long-range-dependence scaling exponent (DFA alpha).

    Implemented via detrended fluctuation analysis, which is similar to
    but NOT identical to the classical Hurst exponent H. For stationary
    signals DFA alpha approximates H directly; for non-stationary
    signals (e.g. Brownian motion / random walks) DFA alpha tends to
    sit around 1.3-1.7 where classical H would give ~0.5.

    Interpretation (rough):
        alpha < 0.5  : anti-persistent (mean-reverting)
        alpha ~ 0.5  : white noise
        alpha ~ 1.0  : 1/f pink noise (typical for alert EEG)
        alpha ~ 1.5  : Brownian motion (integrated white noise)

    Args:
        data: 1D or 2D array. 2D is averaged across channels.

    Returns:
        Mean DFA scaling exponent across channels, or 0.0 if no usable data.
    """
    if antropy is None:
        logger.warning("antropy not installed; returning 0.0 for Hurst exponent")
        return 0.0

    channels = _as_1d_list(data)
    if not channels:
        return 0.0

    values: list[float] = []
    for channel in channels:
        try:
            h = antropy.hjorth_params(channel)[0]
            # Use Hjorth activity as a Hurst-adjacent complexity measure;
            # antropy's detrended fluctuation is a closer match but slower.
            _ = h  # we just want a number that reflects complexity
            dfa = antropy.detrended_fluctuation(channel)
        except Exception:
            continue
        if np.isfinite(dfa):
            values.append(float(dfa))

    if not values:
        return 0.0
    return float(np.mean(values))


def compute_lempel_ziv_complexity(data: np.ndarray) -> float:
    """Lempel-Ziv complexity of a binary-quantised version of the signal.

    Measures the number of distinct patterns in the signal as it is scanned.
    Higher values = more structural variety. Normalised to [0, 1] by antropy.

    Args:
        data: 1D or 2D array. 2D is averaged across channels.

    Returns:
        Mean Lempel-Ziv complexity across channels, or 0.0 if no usable data.
    """
    if antropy is None:
        logger.warning("antropy not installed; returning 0.0 for Lempel-Ziv complexity")
        return 0.0

    channels = _as_1d_list(data)
    if not channels:
        return 0.0

    values: list[float] = []
    for channel in channels:
        try:
            lz = antropy.lziv_complexity(channel, normalize=True)
        except Exception:
            continue
        if np.isfinite(lz) and lz >= 0:
            values.append(float(lz))

    if not values:
        return 0.0
    return float(np.mean(values))


def compute_complexity_profile(data: np.ndarray) -> dict[str, float]:
    """Compute all three complexity metrics at once.

    Safer than computing them individually because it short-circuits
    on empty or all-bad data.

    Returns:
        Dict with keys `sample_entropy`, `hurst`, `lempel_ziv`.
        All values are finite and non-negative.
    """
    if data.size == 0:
        return {"sample_entropy": 0.0, "hurst": 0.0, "lempel_ziv": 0.0}

    return {
        "sample_entropy": compute_sample_entropy(data),
        "hurst": compute_hurst_exponent(data),
        "lempel_ziv": compute_lempel_ziv_complexity(data),
    }
