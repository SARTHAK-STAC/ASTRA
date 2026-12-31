"""ASTRA signal processing package."""

from astra.signal.features import (
    SignalFeatures,
    extract_features,
    extract_spectral_features,
    extract_time_features,
)
from astra.signal.spectrogram import (
    SpectrogramResult,
    compute_spectrogram,
)
from astra.signal.spectrum import (
    PeakInfo,
    PSDResult,
    SpectrumResult,
    compute_fft_spectrum,
    compute_psd_welch,
    find_spectral_peaks,
)

__all__ = [
    "PeakInfo",
    "PSDResult",
    "SignalFeatures",
    "SpectrogramResult",
    "SpectrumResult",
    "compute_fft_spectrum",
    "compute_psd_welch",
    "compute_spectrogram",
    "extract_features",
    "extract_spectral_features",
    "extract_time_features",
    "find_spectral_peaks",
]
