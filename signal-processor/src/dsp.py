"""Pure DSP functions for EEG signal processing.

All functions are stateless and operate on numpy arrays.
"""

import numpy as np
from scipy.signal import welch

from . import config

# Frequency band definitions (Hz)
BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 100.0),
}


def _band_power(freqs: np.ndarray, psd: np.ndarray, low: float, high: float) -> float:
    """Compute average power in a frequency band."""
    mask = (freqs >= low) & (freqs < high)
    if not np.any(mask):
        return 0.0
    return float(np.mean(psd[mask]))


def compute_band_powers(
    data: np.ndarray, sample_rate: int = config.SAMPLE_RATE
) -> dict[str, float]:
    """Compute power spectral density per frequency band using Welch's method.

    Args:
        data: 1D or 2D array of EEG samples. If 2D, shape is (channels, samples)
              and results are averaged across channels.
        sample_rate: Sampling rate in Hz.

    Returns:
        Dict with keys: delta, theta, alpha, beta, gamma. Values are power (uV^2/Hz).
    """
    if data.ndim == 1:
        data = data.reshape(1, -1)

    n_samples = data.shape[1]
    # nperseg must be <= n_samples; use min of 1 second or available data
    nperseg = min(n_samples, sample_rate)
    if nperseg < 4:
        return {band: 0.0 for band in BANDS}

    all_powers = {band: [] for band in BANDS}

    for ch in range(data.shape[0]):
        channel_data = data[ch]
        # Skip channels with NaN/Inf
        if not np.all(np.isfinite(channel_data)):
            continue

        freqs, psd = welch(channel_data, fs=sample_rate, nperseg=nperseg)

        for band, (low, high) in BANDS.items():
            all_powers[band].append(_band_power(freqs, psd, low, high))

    result = {}
    for band in BANDS:
        if all_powers[band]:
            result[band] = float(np.mean(all_powers[band]))
        else:
            result[band] = 0.0

    return result


def compute_attention(band_powers: dict[str, float]) -> float:
    """Compute attention score (0-1) from beta/theta ratio.

    Higher beta relative to theta indicates greater attentional engagement.
    """
    theta = band_powers.get("theta", 0.0)
    beta = band_powers.get("beta", 0.0)
    if theta <= 0:
        return 1.0 if beta > 0 else 0.5
    ratio = beta / theta
    # Normalize: ratio ~0.5-4.0 maps to 0-1
    score = (ratio - 0.5) / 3.5
    return float(np.clip(score, 0.0, 1.0))


def compute_relaxation(band_powers: dict[str, float]) -> float:
    """Compute relaxation score (0-1) from alpha power.

    Higher alpha relative to total power indicates relaxation.
    """
    alpha = band_powers.get("alpha", 0.0)
    total = sum(band_powers.values())
    if total <= 0:
        return 0.0
    ratio = alpha / total
    # Alpha typically 10-40% of total when relaxed; map 0.05-0.4 -> 0-1
    score = (ratio - 0.05) / 0.35
    return float(np.clip(score, 0.0, 1.0))


def _morlet_wavelet(
    freq_hz: float, sample_rate: int, n_cycles: float = 5.0, duration_s: float = 1.0
) -> np.ndarray:
    """Create a complex Morlet wavelet at the given centre frequency.

    A Morlet wavelet is a sinusoid windowed by a Gaussian envelope. The
    `n_cycles` parameter controls the trade-off between time and frequency
    resolution: more cycles = better frequency localisation, worse time
    localisation.

    Returns a complex numpy array sampled at `sample_rate` over
    `duration_s` seconds, centred on t=0.
    """
    t = np.arange(-duration_s / 2, duration_s / 2, 1 / sample_rate)
    sigma = n_cycles / (2 * np.pi * freq_hz)
    envelope = np.exp(-(t**2) / (2 * sigma**2))
    oscillation = np.exp(1j * 2 * np.pi * freq_hz * t)
    wavelet = envelope * oscillation
    # Normalise so the wavelet has unit L2 norm
    norm = np.sqrt(np.sum(np.abs(wavelet) ** 2))
    if norm > 0:
        wavelet = wavelet / norm
    return wavelet


def compute_band_powers_wavelet(
    data: np.ndarray, sample_rate: int = config.SAMPLE_RATE
) -> dict[str, float]:
    """Compute band powers via Morlet wavelet convolution.

    Alternative to `compute_band_powers` (Welch's method) with better
    temporal resolution for transient events. Uses a complex Morlet
    wavelet at the centre frequency of each band and averages the
    squared envelope across the signal. Per-channel results are averaged
    when given 2D input.

    Args:
        data: 1D array of samples or 2D array (channels, samples).
        sample_rate: Sampling rate in Hz.

    Returns:
        Dict with keys delta/theta/alpha/beta/gamma, values in uV^2.
    """
    if data.size == 0:
        return {band: 0.0 for band in BANDS}
    if data.ndim == 1:
        data = data.reshape(1, -1)

    result: dict[str, float] = {}
    for band, (low, high) in BANDS.items():
        center_freq = (low + high) / 2.0
        # Use a wavelet duration that comfortably holds 5 cycles of the
        # lowest in-band frequency.
        duration_s = max(1.0, 5.0 / low)
        wavelet = _morlet_wavelet(center_freq, sample_rate, duration_s=duration_s)

        powers: list[float] = []
        for ch in range(data.shape[0]):
            channel = data[ch]
            if not np.all(np.isfinite(channel)):
                continue
            if channel.size < 4:
                continue
            convolved = np.convolve(channel, wavelet, mode="same")
            power = float(np.mean(np.abs(convolved) ** 2))
            if np.isfinite(power):
                powers.append(power)

        result[band] = float(np.mean(powers)) if powers else 0.0

    return result


def compute_valence(
    band_powers: dict[str, float],
    channel_laterality: dict[str, float] | None = None,
) -> float:
    """Estimate emotional valence (-1 = negative, +1 = positive).

    Uses frontal alpha asymmetry when per-channel laterality data is
    available: more left-frontal alpha dominance indicates positive
    valence, more right-frontal alpha dominance indicates negative valence.

    Falls back to a degraded estimate based on overall alpha ratio when
    laterality is missing - in that case, higher alpha relative to total
    power is treated as slightly positive (relaxed/content), lower as
    slightly negative.

    Args:
        band_powers: Averaged band powers across channels.
        channel_laterality: Optional dict with at least
            `alpha_frontal_left` and `alpha_frontal_right`. When both
            keys are present and sum > 0, uses the classic alpha
            asymmetry index.

    Returns:
        Valence score in [-1, 1]. 0 means neutral or unknown.
    """
    total = sum(band_powers.values())
    if total <= 0:
        return 0.0

    if channel_laterality is not None:
        left = channel_laterality.get("alpha_frontal_left")
        right = channel_laterality.get("alpha_frontal_right")
        if left is not None and right is not None and (left + right) > 0:
            # Classic alpha asymmetry: (L - R) / (L + R)
            asymmetry = (left - right) / (left + right)
            return float(np.clip(asymmetry, -1.0, 1.0))

    # Degraded fallback: alpha ratio centered around a typical 0.2 baseline
    alpha = band_powers.get("alpha", 0.0)
    alpha_ratio = alpha / total
    # Map 0.0..0.4 -> -1..1, so the baseline (~0.2) lands near 0
    score = (alpha_ratio - 0.2) / 0.2
    return float(np.clip(score, -1.0, 1.0))


def compute_arousal(band_powers: dict[str, float]) -> float:
    """Estimate emotional arousal (0 = calm, 1 = excited).

    High theta + gamma power relative to the total spectrum indicates
    increased arousal. This is a coarse heuristic; richer arousal
    estimates would combine EEG with heart rate and skin conductance.

    Args:
        band_powers: Averaged band powers across channels.

    Returns:
        Arousal score in [0, 1].
    """
    total = sum(band_powers.values())
    if total <= 0:
        return 0.0
    theta = band_powers.get("theta", 0.0)
    gamma = band_powers.get("gamma", 0.0)
    ratio = (theta + gamma) / total
    # Map 0..0.5 -> 0..1 so typical ratios land in the middle of the range
    score = ratio / 0.5
    return float(np.clip(score, 0.0, 1.0))


def compute_cognitive_load(band_powers: dict[str, float]) -> float:
    """Compute cognitive load (0-1) from theta+alpha power.

    Higher frontal theta+alpha indicates greater cognitive load.
    """
    theta = band_powers.get("theta", 0.0)
    alpha = band_powers.get("alpha", 0.0)
    total = sum(band_powers.values())
    if total <= 0:
        return 0.0
    ratio = (theta + alpha) / total
    # Map 0.2-0.7 -> 0-1
    score = (ratio - 0.2) / 0.5
    return float(np.clip(score, 0.0, 1.0))


def estimate_artifact_probability(
    data: np.ndarray, threshold_uv: float = config.ARTIFACT_AMPLITUDE_UV
) -> float:
    """Estimate probability that the window contains artifacts.

    Uses amplitude threshold: samples exceeding threshold_uv are likely artifacts
    (eye blinks, jaw clenches, movement).

    Args:
        data: 1D or 2D array of EEG samples in microvolts.
        threshold_uv: Amplitude threshold in microvolts.

    Returns:
        Float 0-1 representing artifact probability.
    """
    if data.ndim == 1:
        data = data.reshape(1, -1)

    if not np.all(np.isfinite(data)):
        return 1.0

    total_samples = data.size
    if total_samples == 0:
        return 1.0

    artifact_samples = np.sum(np.abs(data) > threshold_uv)
    probability = float(artifact_samples / total_samples)
    return float(np.clip(probability, 0.0, 1.0))


def assess_signal_quality(data: np.ndarray) -> float:
    """Assess overall signal quality (0-1).

    Checks for:
    - NaN/Inf values (bad)
    - Flat-line (std near zero, bad)
    - Excessive amplitude (bad)
    - Reasonable variance (good)

    Args:
        data: 1D or 2D array of EEG samples.

    Returns:
        Float 0-1 where 1.0 is excellent quality.
    """
    if data.ndim == 1:
        data = data.reshape(1, -1)

    if data.size == 0:
        return 0.0

    scores = []
    for ch in range(data.shape[0]):
        channel = data[ch]

        # Check for NaN/Inf
        finite_mask = np.isfinite(channel)
        finite_ratio = np.mean(finite_mask)
        if finite_ratio < 0.5:
            scores.append(0.0)
            continue

        clean = channel[finite_mask]
        if len(clean) < 4:
            scores.append(0.0)
            continue

        # Flat-line check: std should be > 1 uV for real EEG
        std = np.std(clean)
        if std < 0.1:
            scores.append(0.1)
            continue

        # Amplitude check: most samples should be within reasonable range
        in_range = np.mean(np.abs(clean) < 150.0)

        # Combine: finite ratio * amplitude ratio
        ch_quality = finite_ratio * in_range
        # Bonus for having reasonable variance (5-50 uV std is typical for EEG)
        if 1.0 < std < 100.0:
            ch_quality *= 1.0
        else:
            ch_quality *= 0.5

        scores.append(float(np.clip(ch_quality, 0.0, 1.0)))

    if not scores:
        return 0.0

    return float(np.mean(scores))


def compute_high_gamma_power(data: np.ndarray, sample_rate: int = config.SAMPLE_RATE) -> float:
    """Compute power in the high-gamma band (30-100Hz).

    Used for jaw clench detection. Jaw clenches produce strong EMG artifacts
    that manifest as broadband high-frequency power.

    Args:
        data: 1D or 2D array of EEG samples. If 2D, shape is (channels, samples)
              and results are averaged across channels.
        sample_rate: Sampling rate in Hz.

    Returns:
        Average power in the 30-100Hz band (uV^2/Hz).
    """
    if data.ndim == 1:
        data = data.reshape(1, -1)

    n_samples = data.shape[1]
    nperseg = min(n_samples, sample_rate)
    if nperseg < 4:
        return 0.0

    powers = []
    for ch in range(data.shape[0]):
        channel_data = data[ch]
        if not np.all(np.isfinite(channel_data)):
            continue
        freqs, psd = welch(channel_data, fs=sample_rate, nperseg=nperseg)
        powers.append(_band_power(freqs, psd, 30.0, 100.0))

    if not powers:
        return 0.0
    return float(np.mean(powers))


def sanitize_data(data: np.ndarray) -> np.ndarray:
    """Replace NaN/Inf with 0.

    Args:
        data: numpy array, potentially containing NaN or Inf.

    Returns:
        Cleaned copy with NaN/Inf replaced by 0.
    """
    cleaned = np.copy(data)
    bad_mask = ~np.isfinite(cleaned)
    if np.any(bad_mask):
        cleaned[bad_mask] = 0.0
    return cleaned
