"""Short-Time Fourier Transform (STFT) spectrogram analysis for ASTRA v0.1.

Uses ``scipy.signal.stft`` to produce time-frequency representations suitable
for numerical analysis and future interactive frontend visualizations.

Scientific conventions
----------------------
- **STFT scaling (``scaling='spectrum'``)**: matches SciPy's default STFT
  spectrum convention explicitly. Each frame is normalized by the window
  coherent gain (``sum(w)``) without the factor-of-2 doubling used in
  ASTRA's calibrated single-sided FFT amplitude spectrum. Consequently,
  ``magnitude = np.abs(stft_matrix)`` is NOT automatically equal to the
  peak amplitude reported by :func:`astra.signal.spectrum.compute_fft_spectrum`
  for an interior sinusoid.
- **Frequency resolution vs. bin spacing**: physical frequency resolution is
  governed by the segment length and window shape (nominal Rayleigh resolution
  ``delta_f = fs / nperseg``). Zero padding (``n_fft > nperseg``) only refines
  the FFT bin spacing (``fs / n_fft``).
- **Time resolution and hop size**: segment duration is ``nperseg / fs`` and
  consecutive frames are spaced by ``hop_size = nperseg - noverlap`` samples
  (``hop_size / fs`` seconds when ``sampling_rate_hz`` is known).

Boundary and padding behaviour
------------------------------
Defaults follow ``scipy.signal.stft``:
- ``boundary='zeros'``: pads the input signal symmetrically with zeros by
  ``nperseg // 2`` samples on each end so the first and last windows are
  centered on the start and end of the signal.
- ``padded=True``: pads the trailing edge with zeros if the remaining samples
  do not fill a complete final frame.

Set ``boundary=None`` and ``padded=False`` to analyze only complete,
unpadded segments strictly inside the observed signal interval.

Plotting is intentionally kept separate from numerical calculations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy import signal as sp_signal

from astra.signal.spectrum import (
    _resolve_window,
    _validate_int_param,
    _validate_optional_sampling_rate,
    _validate_real_1d_signal,
)

BoundaryMode = Literal["even", "odd", "constant", "zeros"] | None
VALID_BOUNDARIES: tuple[BoundaryMode, ...] = ("even", "odd", "constant", "zeros", None)
VALID_DETREND_STRINGS: tuple[str, ...] = ("constant", "linear")


@dataclass(frozen=True)
class SpectrogramResult:
    """Structured numerical STFT spectrogram result.

    Result arrays (``frequencies``, ``times``, ``magnitude``, and
    ``stft_matrix``) are marked read-only (``writeable=False``) without
    introducing unnecessary full-size copies.

    Attributes
    ----------
    frequencies : np.ndarray
        1D read-only float64 array of frequency coordinates of shape ``(n_freqs,)``.
        Units are ``'Hz'`` if ``sampling_rate_hz`` is known, else ``'cycles/sample'``.
    times : np.ndarray
        1D read-only float64 array of frame center coordinates of shape ``(n_times,)``.
        Units are ``'s'`` if ``sampling_rate_hz`` is known, else ``'samples'``.
    magnitude : np.ndarray
        2D read-only float64 STFT magnitude array of shape ``(n_freqs, n_times)``,
        computed as ``np.abs(stft_matrix)`` under explicit SciPy
        ``scaling='spectrum'`` normalization.
    stft_matrix : np.ndarray
        2D read-only complex128 STFT coefficients of shape ``(n_freqs, n_times)``.
    frequency_unit : str
        ``'Hz'`` or ``'cycles/sample'``.
    time_unit : str
        ``'s'`` or ``'samples'``.
    sampling_rate_hz : float | None
        Sampling rate in Hz, or ``None`` if unknown.
    n_samples : int
        Number of samples in the input signal.
    nperseg : int
        Segment (window) length in samples.
    noverlap : int
        Number of overlapping samples between consecutive frames.
    hop_size : int
        Step size between consecutive frames (``nperseg - noverlap``).
    n_fft : int
        FFT length per frame.
    window_name : str
        Name of the analysis window applied to each segment.
    boundary : str | None
        Boundary extension mode passed to ``scipy.signal.stft``.
    padded : bool
        Whether the trailing edge was zero-padded to complete the final frame.
    """

    frequencies: np.ndarray
    times: np.ndarray
    magnitude: np.ndarray
    stft_matrix: np.ndarray
    frequency_unit: str
    time_unit: str
    sampling_rate_hz: float | None
    n_samples: int
    nperseg: int
    noverlap: int
    hop_size: int
    n_fft: int
    window_name: str
    boundary: str | None
    padded: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary representation of the spectrogram.

        Note
        ----
        Serializing the entire 2D ``magnitude`` matrix to nested Python lists
        can consume substantial memory for large observations. Callers handling
        very large spectrograms should prefer binary array storage or explicit
        downsampling/slicing before serialization.
        """
        return {
            "frequencies": self.frequencies.tolist(),
            "times": self.times.tolist(),
            "magnitude": self.magnitude.tolist(),
            "frequency_unit": self.frequency_unit,
            "time_unit": self.time_unit,
            "sampling_rate_hz": self.sampling_rate_hz,
            "n_samples": self.n_samples,
            "nperseg": self.nperseg,
            "noverlap": self.noverlap,
            "hop_size": self.hop_size,
            "n_fft": self.n_fft,
            "window_name": self.window_name,
            "boundary": self.boundary,
            "padded": self.padded,
            "shape": list(self.magnitude.shape),
        }


def _validate_detrend(detrend: Any) -> str | Literal[False]:
    """Validate STFT ``detrend`` option (``False``, ``'constant'``, or ``'linear'``)."""
    if isinstance(detrend, bool):
        if detrend is not False:
            raise ValueError(
                f"Invalid detrend value {detrend!r}. Expected False, 'constant', or 'linear'."
            )
        return False
    if isinstance(detrend, str):
        if detrend not in VALID_DETREND_STRINGS:
            raise ValueError(
                f"Invalid detrend mode {detrend!r}. Expected False, 'constant', or 'linear'."
            )
        return detrend
    raise ValueError(
        f"Invalid detrend type {type(detrend).__name__}. Expected False, 'constant', or 'linear'."
    )


def _validate_boundary(boundary: Any) -> BoundaryMode:
    """Validate STFT ``boundary`` option strictly."""
    if boundary is None:
        return None
    if not isinstance(boundary, str) or boundary not in VALID_BOUNDARIES:
        raise ValueError(
            f"Invalid boundary mode {boundary!r}. Expected one of {VALID_BOUNDARIES}."
        )
    return boundary  # type: ignore[return-value]


def compute_spectrogram(
    samples: Any,
    sampling_rate_hz: float | None = None,
    *,
    window: str | tuple[Any, ...] | np.ndarray = "hann",
    nperseg: int | None = None,
    noverlap: int | None = None,
    n_fft: int | None = None,
    detrend: str | bool = False,
    boundary: BoundaryMode = "zeros",
    padded: bool = True,
) -> SpectrogramResult:
    """Compute an STFT magnitude spectrogram for a real-valued 1D signal.

    Uses ``scipy.signal.stft`` with explicit ``scaling='spectrum'`` convention
    (normalized by window coherent gain without single-sided interior doubling).

    Parameters
    ----------
    samples : array_like
        1D real-valued, finite input signal with at least 2 samples.
    sampling_rate_hz : float | None, optional
        Sampling rate in Hz. If ``None``, frequency coordinates are reported in
        ``cycles/sample`` and time coordinates in ``samples``.
    window : str | tuple | np.ndarray, default 'hann'
        Analysis window applied to each STFT frame.
    nperseg : int | None, optional
        Length of each segment in samples. Defaults to ``min(256, len(samples))``.
    noverlap : int | None, optional
        Number of overlapping samples between segments. Defaults to ``nperseg // 2``.
    n_fft : int | None, optional
        FFT length per frame (must be ``>= nperseg``).
    detrend : str | bool, default False
        Detrending mode: ``False``, ``'constant'``, or ``'linear'``.
    boundary : {'even', 'odd', 'constant', 'zeros'} or None, default 'zeros'
        Boundary extension mode passed to ``scipy.signal.stft``.
    padded : bool, default True
        Whether to zero-pad the end of the signal to complete the final frame.

    Returns
    -------
    SpectrogramResult
        Structured STFT result containing read-only frequency axis, time axis,
        magnitude matrix, complex STFT coefficients, and processing parameters.
    """
    data = _validate_real_1d_signal(samples, min_length=2)
    fs = _validate_optional_sampling_rate(sampling_rate_hz)

    if not isinstance(padded, bool):
        raise ValueError(
            f"padded must be a bool, got {padded!r} of type {type(padded).__name__}."
        )
    validated_boundary = _validate_boundary(boundary)
    validated_detrend = _validate_detrend(detrend)

    n_samples = int(data.size)
    if nperseg is None:
        seg_len = min(256, n_samples)
    else:
        validated_nperseg = _validate_int_param(nperseg, "nperseg", min_value=2)
        assert validated_nperseg is not None
        if validated_nperseg > n_samples:
            raise ValueError(
                f"nperseg ({validated_nperseg}) cannot exceed signal length ({n_samples}). "
                f"Choose a smaller window length."
            )
        seg_len = validated_nperseg

    if noverlap is None:
        overlap = seg_len // 2
    else:
        validated_noverlap = _validate_int_param(
            noverlap, "noverlap", min_value=0, max_value=seg_len - 1
        )
        assert validated_noverlap is not None
        overlap = validated_noverlap

    if n_fft is None:
        fft_len = seg_len
    else:
        validated_nfft = _validate_int_param(n_fft, "n_fft", min_value=seg_len)
        assert validated_nfft is not None
        fft_len = validated_nfft

    win_arr, win_name = _resolve_window(window, seg_len)
    coherent_gain = float(np.sum(win_arr))
    if not np.isfinite(coherent_gain) or coherent_gain == 0.0:
        raise ValueError(
            f"Window {win_name!r} has zero or non-finite coherent gain; "
            f"cannot normalize STFT spectrum."
        )

    effective_fs = fs if fs is not None else 1.0
    freq_unit = "Hz" if fs is not None else "cycles/sample"
    time_unit = "s" if fs is not None else "samples"

    freqs, times, zxx = sp_signal.stft(
        data,
        fs=effective_fs,
        window=win_arr,
        nperseg=seg_len,
        noverlap=overlap,
        nfft=fft_len,
        detrend=validated_detrend,
        return_onesided=True,
        boundary=validated_boundary,
        padded=padded,
        scaling="spectrum",
    )

    freq_arr = np.asarray(freqs, dtype=np.float64)
    time_arr = np.asarray(times, dtype=np.float64)
    stft_arr = np.asarray(zxx, dtype=np.complex128)
    magnitude = np.abs(stft_arr).astype(np.float64, copy=False)

    freq_arr.setflags(write=False)
    time_arr.setflags(write=False)
    stft_arr.setflags(write=False)
    magnitude.setflags(write=False)

    return SpectrogramResult(
        frequencies=freq_arr,
        times=time_arr,
        magnitude=magnitude,
        stft_matrix=stft_arr,
        frequency_unit=freq_unit,
        time_unit=time_unit,
        sampling_rate_hz=fs,
        n_samples=n_samples,
        nperseg=seg_len,
        noverlap=overlap,
        hop_size=seg_len - overlap,
        n_fft=fft_len,
        window_name=win_name,
        boundary=validated_boundary,
        padded=padded,
    )
