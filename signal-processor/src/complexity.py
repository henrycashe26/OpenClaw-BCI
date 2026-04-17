"""Signal complexity metrics for EEG.

Band powers describe energy distribution. These metrics describe structure
and predictability: they catch fatigue, drowsiness onset, and state
transitions that pure spectral analysis misses.

Sample entropy, DFA, and Lempel-Ziv are implemented directly in numpy;
all three run in well under a second for the window sizes used here
(typically N <= 2000 samples).
"""

from __future__ import annotations

import numpy as np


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


def _sample_entropy_1d(x: np.ndarray, m: int = 2) -> float:
    """Sample entropy (Richman-Moorman) for a single 1D channel.

    Uses the standard definition: the negative log of the ratio of the
    number of matching (m+1)-length template pairs to the number of
    matching m-length template pairs, within Chebyshev distance r.
    r defaults to 0.2 * std(x), which is the textbook choice.

    Returns 0.0 for signals that are too short, flat, or produce no
    matches at the m+1 level (undefined log).
    """
    n = x.size
    if n < m + 2:
        return 0.0
    sd = float(np.std(x))
    # Constant series: SE is undefined. Peak-to-peak check guards
    # against FP noise where np.std(k*ones) is ~1e-16 rather than 0.
    if sd == 0.0 or float(np.max(x) - np.min(x)) == 0.0:
        return 0.0
    r = 0.2 * sd

    def _count_matches(templates: np.ndarray) -> int:
        # Count ordered pairs (i, j), i < j, whose Chebyshev distance <= r.
        # Returned as 2*count so the final ratio cancels the factor.
        t = templates.shape[0]
        if t < 2:
            return 0
        total = 0
        for i in range(t - 1):
            diffs = np.max(np.abs(templates[i + 1 :] - templates[i]), axis=1)
            total += int(np.sum(diffs <= r))
        return 2 * total

    templates_m = np.lib.stride_tricks.sliding_window_view(x, m)
    templates_m1 = np.lib.stride_tricks.sliding_window_view(x, m + 1)

    b = _count_matches(templates_m)
    a = _count_matches(templates_m1)
    if b == 0 or a == 0:
        return 0.0
    return float(-np.log(a / b))


def compute_sample_entropy(data: np.ndarray) -> float:
    """Sample entropy: irregularity measure of the signal.

    Higher values = less predictable / more complex. Typical EEG ranges
    from ~0.5 (low complexity, drowsy) to ~2.0 (high complexity, alert).

    Args:
        data: 1D or 2D array. 2D is averaged across channels.

    Returns:
        Mean sample entropy across channels, or 0.0 if no usable data.
    """
    channels = _as_1d_list(data)
    if not channels:
        return 0.0

    values: list[float] = []
    for channel in channels:
        se = _sample_entropy_1d(channel)
        if np.isfinite(se):
            values.append(float(se))

    if not values:
        return 0.0
    return float(np.mean(values))


def _dfa_1d(x: np.ndarray) -> float:
    """Detrended fluctuation analysis scaling exponent for a 1D channel.

    The signal is integrated (cumulative sum of the mean-centred series),
    split into windows at a range of scales, each window is linearly
    detrended, and the root-mean-square fluctuation is computed per
    scale. The slope of log(F(s)) vs log(s) is the DFA alpha.
    """
    n = x.size
    if n < 20:
        return 0.0
    # Constant series has no fluctuations and DFA is undefined. Use
    # peak-to-peak rather than std so FP noise (np.std on a constant
    # array is ~1e-16, not 0) doesn't leak through.
    if float(np.max(x) - np.min(x)) == 0.0:
        return 0.0
    y = np.cumsum(x - np.mean(x))

    # Pick ~20 log-spaced integer scales between 4 and N/4. The lower
    # bound 4 is the smallest window where a linear fit is meaningful;
    # the upper bound N/4 keeps at least 4 windows per scale so the RMS
    # is a reasonable estimate.
    max_scale = max(4, n // 4)
    if max_scale < 5:
        return 0.0
    scales = np.unique(np.logspace(np.log10(4), np.log10(max_scale), num=20).astype(int))
    scales = scales[scales >= 4]
    if scales.size < 2:
        return 0.0

    good_scales: list[int] = []
    fluctuations: list[float] = []
    for s in scales:
        nsegs = n // int(s)
        if nsegs < 1:
            continue
        segs = y[: nsegs * int(s)].reshape(nsegs, int(s))
        t = np.arange(int(s))
        rms_per_seg = np.empty(nsegs)
        for i, seg in enumerate(segs):
            coeffs = np.polyfit(t, seg, 1)
            trend = np.polyval(coeffs, t)
            rms_per_seg[i] = np.sqrt(np.mean((seg - trend) ** 2))
        mean_rms = float(np.mean(rms_per_seg))
        if mean_rms > 0 and np.isfinite(mean_rms):
            good_scales.append(int(s))
            fluctuations.append(mean_rms)

    if len(good_scales) < 2:
        return 0.0

    log_scales = np.log(np.asarray(good_scales, dtype=float))
    log_fluct = np.log(np.asarray(fluctuations, dtype=float))
    alpha, _intercept = np.polyfit(log_scales, log_fluct, 1)
    if not np.isfinite(alpha):
        return 0.0
    return float(alpha)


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
    channels = _as_1d_list(data)
    if not channels:
        return 0.0

    values: list[float] = []
    for channel in channels:
        alpha = _dfa_1d(channel)
        if np.isfinite(alpha):
            values.append(float(alpha))

    if not values:
        return 0.0
    return float(np.mean(values))


def _lempel_ziv_1d(x: np.ndarray) -> float:
    """Normalised Lempel-Ziv complexity for a 1D channel.

    Binary-quantises the signal at its median, then runs the classical
    LZ76 parsing to count distinct phrases. Normalised to c * log2(n) / n
    so that random binary sequences approach 1.0 and highly repetitive
    sequences approach 0.
    """
    n = x.size
    if n < 2:
        return 0.0
    median = float(np.median(x))
    b = (x > median).astype(np.int8)
    # All-same sequences (flat signal, or all above/below median) have
    # LZ complexity 1 by definition.
    ones = int(b.sum())
    if ones == 0 or ones == n:
        c = 1
    else:
        s = b.tobytes()  # 1 byte per sample, comparisons are cheap
        i = 0
        k = 1
        length = 1
        k_max = 1
        c = 1
        while True:
            if length + k - 1 >= n:
                c += 1
                break
            if s[i + k - 1] != s[length + k - 1]:
                if k > k_max:
                    k_max = k
                i += 1
                if i == length:
                    c += 1
                    length += k_max
                    if length >= n:
                        break
                    i = 0
                    k = 1
                    k_max = 1
                else:
                    k = 1
            else:
                k += 1

    return float(c * np.log2(n) / n)


def compute_lempel_ziv_complexity(data: np.ndarray) -> float:
    """Lempel-Ziv complexity of a binary-quantised version of the signal.

    Measures the number of distinct patterns in the signal as it is scanned.
    Higher values = more structural variety. Normalised to ~[0, 1].

    Args:
        data: 1D or 2D array. 2D is averaged across channels.

    Returns:
        Mean Lempel-Ziv complexity across channels, or 0.0 if no usable data.
    """
    channels = _as_1d_list(data)
    if not channels:
        return 0.0

    values: list[float] = []
    for channel in channels:
        lz = _lempel_ziv_1d(channel)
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
