"""Preprocessing: artifact rejection and signal cleaning.

Two opt-in cleaning stages are provided:

- `ICADenoiser`: ICA-based artifact rejection. Fits independent
  components on a warm-up window, flags components with abnormal
  kurtosis as artifactual, and reconstructs the signal without them.
- `ASRDenoiser`: Artifact Subspace Reconstruction (future, issue #26).

Both are opt-in via env var toggles (`BCI_ENABLE_ICA`, `BCI_ENABLE_ASR`)
and sit in front of the existing DSP pipeline without changing default
behaviour.
"""

from .asr_denoise import ASRDenoiser
from .ica_denoise import ICADenoiser

__all__ = ["ASRDenoiser", "ICADenoiser"]
