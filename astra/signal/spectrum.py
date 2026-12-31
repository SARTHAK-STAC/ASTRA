"""FFT amplitude spectrum and Welch PSD analysis for ASTRA v0.1.

Scientific conventions and definitions
--------------------------------------
1. Single-sided amplitude spectrum (``compute_fft_spectrum``)
   Given a real-valued discrete signal ``x[n]`` of length ``N``, an analysis
   window ``w[n]`` of length ``N`` (DFT-even / periodic for spectral analysis),
   and FFT length ``N_fft >= N``:

       X[k] = rfft(w * x, n=N_fft)
       coherent_gain = sum(w)
       A[k] = |X[k]| / coherent_gain

   Interior positive-frequency bins (excluding DC, and excluding Nyquist when
   ``N_fft`` is even) are multiplied by 2 to form a single-sided amplitude
   spectrum. Under this scaling, a pure sinusoid ``A * cos(2*pi*f0*t + phi)``
   aligned with an FFT bin has peak value ``A`` (in the input signal's units).

2. Frequency resolution vs. bin spacing
   Zero padding (``N_fft > N``) interpolates the Discrete-Time Fourier
   Transform onto a finer frequency grid (``bin_spacing = fs / N_fft``), but
   it does NOT improve the true physical frequency resolution, which is
   governed by the observation length and window shape
   (nominal Rayleigh resolution ``delta_f = fs / N``).

3. Window selection
   - ``'hann'`` (default): good general-purpose compromise between main-lobe
     width and sidelobe suppression for continuous-wave and mixed signals.
   - ``'hamming'``: slightly narrower main lobe than Hann, higher far sidelobes.
   - ``'blackman'`` / ``'blackmanharris'``: strong sidelobe rejection for
     detecting weak tones near strong tones, at the cost of a wider main lobe.
   - ``'boxcar'`` (rectangular): narrowest main lobe (highest resolution) but
     severe spectral leakage when tones are not bin-centered.

4. Power Spectral Density (``compute_psd_welch``)
   Uses Welch's averaged periodogram with ``scaling='density'``. Units are
   ``(signal_unit)^2 / Hz`` when ``sampling_rate_hz`` is known, or
   ``(signal_unit)^2 / (cycles/sample)`` when ``sampling_rate_hz`` is unknown.
   PSD must not be confused with the single-sided amplitude spectrum.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import signal as sp_signal


def _validate_real_1d_signal(samples: Any, *, min_length: int = 2) -> np.ndarray:
    """Validate that input is a finite, real-valued 1D signal with at least ``min_length`` samples."""
    arr = np.asarray(samples)
    if arr.ndim != 1:
        raise ValueError(
            f"Expected a 1D signal array, got {arr.ndim}D array with shape {arr.shape}."
        )
    if arr.size == 0:
        raise ValueError("Signal array is empty.")
    if arr.size < min_length:
        raise ValueError(
            f"Signal length ({arr.size}) is too short; at least {min_length} samples are required."
        )
    if np.issubdtype(arr.dtype, np.complexfloating):
        raise ValueError(
            f"Expected a real-valued signal, got complex dtype {arr.dtype}."
        )
    if not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"Expected a numeric signal array, got dtype {arr.dtype}.")

    data = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(data)):
        nan_count = int(np.isnan(data).sum())
        inf_count = int(np.isinf(data).sum())
        raise ValueError(
            f"Signal contains non-finite values ({nan_count} NaN, {inf_count} Inf)."
        )
    return data


def _validate_optional_sampling_rate(sampling_rate_hz: float | None) -> float | None:
    """Validate optional sampling rate in Hz."""
    if sampling_rate_hz is None:
        return None
    if isinstance(sampling_rate_hz, bool):
        raise ValueError("sampling_rate_hz must be a positive finite number, not bool.")
    try:
        fs = float(sampling_rate_hz)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"sampling_rate_hz must be a positive finite number, got {sampling_rate_hz!r}."
        ) from exc
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError(
            f"sampling_rate_hz must be strictly positive and finite, got {fs!r}."
        )
    return fs


def _validate_int_param(
    value: Any,
    name: str,
    *,
    min_value: int,
    max_value: int | None = None,
    allow_none: bool = False,
) -> int | None:
    """Strictly validate an integer parameter, rejecting booleans and floats."""
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must be an integer, not None.")
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(
            f"{name} must be an integer, got {value!r} of type {type(value).__name__}."
        )
    ival = int(value)
    if ival < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {ival}.")
    if max_value is not None and ival > max_value:
        raise ValueError(f"{name} ({ival}) must be <= {max_value}.")
    return ival


def _validate_non_negative_float(value: Any, name: str) -> float | None:
    """Validate an optional finite, non-negative real threshold."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative finite number, not bool.")
    try:
        fval = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be a non-negative finite number, got {value!r}."
        ) from exc
    if not np.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {fval!r}.")
    return fval


def _resolve_window(
    window: str | tuple[Any, ...] | np.ndarray | None,
    n_samples: int,
) -> tuple[np.ndarray, str]:
    """Build a validated 1D float64 analysis window of length ``n_samples``."""
    if window is None:
        return np.ones(n_samples, dtype=np.float64), "boxcar"

    if isinstance(window, str):
        if window == "boxcar":
            return np.ones(n_samples, dtype=np.float64), "boxcar"
        try:
            win = sp_signal.get_window(window, n_samples, fftbins=True)
        except Exception as exc:
            raise ValueError(f"Invalid window specification {window!r}: {exc}") from exc
        return np.asarray(win, dtype=np.float64), window

    if isinstance(window, tuple):
        if len(window) == 0:
            raise ValueError("Window specification tuple cannot be empty.")
        try:
            win = sp_signal.get_window(window, n_samples, fftbins=True)
        except Exception as exc:
            raise ValueError(f"Invalid window specification {window!r}: {exc}") from exc
        return np.asarray(win, dtype=np.float64), str(window[0])

    raw_arr = np.asarray(window)
    if np.issubdtype(raw_arr.dtype, np.complexfloating):
        raise ValueError(
            f"Custom window must be real-valued numeric, got complex dtype {raw_arr.dtype}."
        )
    if not np.issubdtype(raw_arr.dtype, np.number):
        raise ValueError(
            f"Custom window must be real-valued numeric, got dtype {raw_arr.dtype}."
        )
    win_arr = np.array(raw_arr, dtype=np.float64, copy=True)
    if win_arr.ndim != 1 or win_arr.size != n_samples:
        raise ValueError(
            f"Custom window must be a 1D array of length {n_samples}, got shape {win_arr.shape}."
        )
    if not np.all(np.isfinite(win_arr)):
        raise ValueError("Custom window contains non-finite values.")
    return win_arr, "custom"


@dataclass(frozen=True)
class PeakInfo:
    """Single detected spectral peak."""

    frequency: float
    amplitude: float
    bin_index: int
    frequency_unit: str


@dataclass(frozen=True)
class SpectrumResult:
    """Structured result of a single-sided real FFT amplitude spectrum.

    Attributes
    ----------
    frequencies : np.ndarray
        Frequency axis. Units are ``'Hz'`` when ``sampling_rate_hz`` is known,
        or ``'cycles/sample'`` (range ``[0, 0.5]``) when unknown.
    amplitudes : np.ndarray
        Single-sided amplitude spectrum corrected for window coherent gain.
    complex_spectrum : np.ndarray
        Raw unnormalized one-sided complex FFT coefficients ``rfft(w * x, n=n_fft)``.
    frequency_unit : str
        ``'Hz'`` if sampling rate is known, else ``'cycles/sample'``.
    amplitude_unit : str
        Amplitude unit label (defaults to ``'signal_unit'`` if unspecified).
    sampling_rate_hz : float | None
        Sampling rate in Hz, or ``None`` if unknown.
    n_samples : int
        Length of the input signal before zero padding.
    n_fft : int
        FFT transform length (``>= n_samples``).
    zero_padded : bool
        ``True`` if ``n_fft > n_samples``.
    window_name : str
        Name of the analysis window applied.
    coherent_gain : float
        Sum of window coefficients ``sum(w)``.
    frequency_resolution : float
        Nominal Rayleigh resolution (``fs / n_samples`` in Hz, or
        ``1 / n_samples`` in cycles/sample). Independent of zero padding.
    bin_spacing : float
        Spacing between adjacent FFT bins (``fs / n_fft`` in Hz, or
        ``1 / n_fft`` in cycles/sample).
    """

    frequencies: np.ndarray
    amplitudes: np.ndarray
    complex_spectrum: np.ndarray
    frequency_unit: str
    amplitude_unit: str
    sampling_rate_hz: float | None
    n_samples: int
    n_fft: int
    zero_padded: bool
    window_name: str
    coherent_gain: float
    frequency_resolution: float
    bin_spacing: float


@dataclass(frozen=True)
class PSDResult:
    """Structured result of Welch power spectral density estimation."""

    frequencies: np.ndarray
    psd: np.ndarray
    frequency_unit: str
    psd_unit: str
    sampling_rate_hz: float | None
    n_samples: int
    nperseg: int
    noverlap: int
    n_fft: int
    window_name: str


def compute_fft_spectrum(
    samples: Any,
    sampling_rate_hz: float | None = None,
    *,
    window: str | tuple[Any, ...] | np.ndarray | None = "hann",
    n_fft: int | None = None,
    remove_mean: bool = False,
    amplitude_unit: str | None = None,
) -> SpectrumResult:
    """Compute the single-sided amplitude spectrum of a real-valued 1D signal.

    Parameters
    ----------
    samples : array_like
        1D real-valued, finite input signal with at least 2 samples.
    sampling_rate_hz : float | None, optional
        Sampling frequency in Hz. If ``None``, frequencies are returned in
        normalized units of ``cycles/sample`` rather than fabricating Hz.
    window : str | tuple | np.ndarray | None, default 'hann'
        Analysis window applied before the FFT to reduce spectral leakage.
        Use ``'boxcar'`` or ``None`` for a rectangular window.
    n_fft : int | None, optional
        FFT length. Must be ``>= len(samples)``. Zero padding interpolates the
        output grid without improving actual frequency resolution.
    remove_mean : bool, default False
        If ``True``, subtract the signal mean prior to windowing.
    amplitude_unit : str | None, optional
        Optional label describing input signal amplitude units.

    Returns
    -------
    SpectrumResult
        Structured single-sided amplitude spectrum and metadata.
    """
    data = _validate_real_1d_signal(samples, min_length=2)
    fs = _validate_optional_sampling_rate(sampling_rate_hz)

    n_samples = int(data.size)
    if n_fft is None:
        fft_len = n_samples
    else:
        validated_nfft = _validate_int_param(n_fft, "n_fft", min_value=n_samples)
        assert validated_nfft is not None
        fft_len = validated_nfft

    if remove_mean:
        data = data - float(np.mean(data))

    win, win_name = _resolve_window(window, n_samples)
    coherent_gain = float(np.sum(win))
    if not np.isfinite(coherent_gain) or coherent_gain == 0.0:
        raise ValueError(
            f"Window {win_name!r} has zero or non-finite coherent gain; "
            f"cannot normalize amplitude spectrum."
        )

    windowed = data * win
    complex_spec = np.fft.rfft(windowed, n=fft_len)

    amplitudes = np.abs(complex_spec) / coherent_gain
    # Single-sided scaling: double interior positive frequencies only.
    if fft_len % 2 == 0:
        if amplitudes.size > 2:
            amplitudes[1:-1] *= 2.0
    else:
        if amplitudes.size > 1:
            amplitudes[1:] *= 2.0

    if fs is not None:
        frequencies = np.fft.rfftfreq(fft_len, d=1.0 / fs)
        freq_unit = "Hz"
        freq_resolution = float(fs / n_samples)
        bin_spacing = float(fs / fft_len)
    else:
        frequencies = np.fft.rfftfreq(fft_len, d=1.0)
        freq_unit = "cycles/sample"
        freq_resolution = float(1.0 / n_samples)
        bin_spacing = float(1.0 / fft_len)

    return SpectrumResult(
        frequencies=frequencies,
        amplitudes=amplitudes,
        complex_spectrum=complex_spec,
        frequency_unit=freq_unit,
        amplitude_unit=amplitude_unit if amplitude_unit else "signal_unit",
        sampling_rate_hz=fs,
        n_samples=n_samples,
        n_fft=fft_len,
        zero_padded=fft_len > n_samples,
        window_name=win_name,
        coherent_gain=coherent_gain,
        frequency_resolution=freq_resolution,
        bin_spacing=bin_spacing,
    )


def find_spectral_peaks(
    spectrum: SpectrumResult,
    *,
    max_peaks: int | None = 5,
    min_height: float | None = None,
    min_prominence: float | None = None,
    min_distance: int = 1,
    exclude_dc: bool = True,
) -> list[PeakInfo]:
    """Identify prominent local peaks in a single-sided amplitude spectrum.

    Handles interior local maxima as well as valid boundary peaks at DC (when
    ``exclude_dc=False``) and Nyquist. Candidates are deduplicated, filtered by
    ``min_height`` / ``min_prominence``, sorted descending by amplitude, and
    greedily selected to satisfy ``min_distance``.

    Parameters
    ----------
    spectrum : SpectrumResult
        Result returned by :func:`compute_fft_spectrum`.
    max_peaks : int | None, default 5
        Maximum number of peaks to return, sorted descending by amplitude.
        ``None`` returns all detected peaks.
    min_height : float | None, optional
        Minimum peak amplitude threshold (must be finite and >= 0).
    min_prominence : float | None, optional
        Minimum peak prominence threshold (must be finite and >= 0).
    min_distance : int, default 1
        Minimum separation between peaks, in FFT bins (must be >= 1).
    exclude_dc : bool, default True
        If ``True``, exclude bin 0 (DC component) from peak candidates.

    Returns
    -------
    list[PeakInfo]
        Detected peaks sorted by descending amplitude.
    """
    validated_max = _validate_int_param(
        max_peaks, "max_peaks", min_value=0, allow_none=True
    )
    validated_dist = _validate_int_param(min_distance, "min_distance", min_value=1)
    assert validated_dist is not None
    height_thresh = _validate_non_negative_float(min_height, "min_height")
    prom_thresh = _validate_non_negative_float(min_prominence, "min_prominence")

    if validated_max == 0:
        return []

    amps = np.asarray(spectrum.amplitudes, dtype=np.float64)
    freqs = np.asarray(spectrum.frequencies, dtype=np.float64)
    start_idx = 1 if exclude_dc else 0
    if start_idx >= amps.size:
        return []

    search_amps = amps[start_idx:]
    peak_kwargs: dict[str, Any] = {"distance": validated_dist}
    if height_thresh is not None:
        peak_kwargs["height"] = height_thresh
    if prom_thresh is not None:
        peak_kwargs["prominence"] = prom_thresh

    interior_indices, _ = sp_signal.find_peaks(search_amps, **peak_kwargs)
    candidate_set: set[int] = {int(idx + start_idx) for idx in interior_indices}

    def _passes_edge_thresholds(bin_idx: int, neighbor_slice: np.ndarray) -> bool:
        val = float(amps[bin_idx])
        if height_thresh is not None and val < height_thresh:
            return False
        if prom_thresh is not None:
            if neighbor_slice.size == 0:
                return False
            if val - float(np.min(neighbor_slice)) < prom_thresh:
                return False
        return True

    # Handle DC endpoint peak when exclude_dc=False
    if not exclude_dc and amps.size >= 2 and amps[0] > amps[1]:
        if _passes_edge_thresholds(0, search_amps[1:]):
            candidate_set.add(0)
    elif not exclude_dc and amps.size == 1:
        if (height_thresh is None or amps[0] >= height_thresh) and prom_thresh is None:
            candidate_set.add(0)

    # Handle Nyquist / upper endpoint peak
    last_idx = amps.size - 1
    if last_idx > start_idx and amps[last_idx] > amps[last_idx - 1]:
        if _passes_edge_thresholds(last_idx, search_amps[:-1]):
            candidate_set.add(last_idx)

    # Sort descending by amplitude (tie-break by bin_index ascending for determinism)
    sorted_candidates = sorted(
        candidate_set,
        key=lambda i: (-float(amps[i]), i),
    )

    selected: list[int] = []
    for idx in sorted_candidates:
        if all(abs(idx - kept) >= validated_dist for kept in selected):
            selected.append(idx)
            if validated_max is not None and len(selected) >= validated_max:
                break

    return [
        PeakInfo(
            frequency=float(freqs[idx]),
            amplitude=float(amps[idx]),
            bin_index=int(idx),
            frequency_unit=spectrum.frequency_unit,
        )
        for idx in selected
    ]


def compute_psd_welch(
    samples: Any,
    sampling_rate_hz: float | None = None,
    *,
    window: str | tuple[Any, ...] | np.ndarray = "hann",
    nperseg: int | None = None,
    noverlap: int | None = None,
    n_fft: int | None = None,
    detrend: str | bool = "constant",
    amplitude_unit: str | None = None,
) -> PSDResult:
    """Estimate one-sided Power Spectral Density using Welch's method.

    Parameters
    ----------
    samples : array_like
        1D real-valued, finite input signal.
    sampling_rate_hz : float | None, optional
        Sampling rate in Hz. If ``None``, normalized frequency
        (``cycles/sample``) is used instead of fabricating Hz.
    window : str | tuple | np.ndarray, default 'hann'
        Window applied to each segment.
    nperseg : int | None, optional
        Segment length in samples. Defaults to ``min(256, len(samples))``.
    noverlap : int | None, optional
        Overlap between adjacent segments. Defaults to ``nperseg // 2``.
    n_fft : int | None, optional
        FFT length per segment (must be ``>= nperseg``).
    detrend : str | bool, default 'constant'
        Detrend method passed to ``scipy.signal.welch``.
    amplitude_unit : str | None, optional
        Input signal unit label used to format ``psd_unit``.

    Returns
    -------
    PSDResult
        Structured power spectral density estimate (units: ``unit^2 / freq_unit``).
    """
    data = _validate_real_1d_signal(samples, min_length=2)
    fs = _validate_optional_sampling_rate(sampling_rate_hz)

    n_samples = int(data.size)
    if nperseg is None:
        seg_len = min(256, n_samples)
    else:
        validated_nperseg = _validate_int_param(
            nperseg, "nperseg", min_value=2, max_value=n_samples
        )
        assert validated_nperseg is not None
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
    if np.all(win_arr == 0.0):
        raise ValueError(f"Window {win_name!r} has zero energy (all zeros).")

    effective_fs = fs if fs is not None else 1.0
    freq_unit = "Hz" if fs is not None else "cycles/sample"
    base_unit = amplitude_unit if amplitude_unit else "signal_unit"
    psd_unit = f"({base_unit})^2/{freq_unit}"

    freqs, psd = sp_signal.welch(
        data,
        fs=effective_fs,
        window=win_arr,
        nperseg=seg_len,
        noverlap=overlap,
        nfft=fft_len,
        detrend=detrend,
        return_onesided=True,
        scaling="density",
    )

    return PSDResult(
        frequencies=np.asarray(freqs, dtype=np.float64),
        psd=np.asarray(psd, dtype=np.float64),
        frequency_unit=freq_unit,
        psd_unit=psd_unit,
        sampling_rate_hz=fs,
        n_samples=n_samples,
        nperseg=seg_len,
        noverlap=overlap,
        n_fft=fft_len,
        window_name=win_name,
    )
