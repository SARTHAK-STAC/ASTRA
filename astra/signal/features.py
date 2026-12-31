"""Independent time-domain and spectral feature extraction for ASTRA v0.1.

Mathematical definitions and conventions
----------------------------------------
Given a real-valued finite discrete signal ``x[n]`` of length ``N``:

Time-domain features
- ``sample_count``: ``N``
- ``duration_s``: sample-interval duration ``N / fs`` in seconds when
  ``sampling_rate_hz`` (``fs``) is known; ``None`` otherwise. Note that the
  elapsed span from the first sample to the last sample is ``(N - 1) / fs``.
- ``mean``: ``(1 / N) * sum(x[n])``
- ``median``: sample median of ``x``
- ``std``: population standard deviation (``ddof=0``),
  ``sqrt((1 / N) * sum((x[n] - mean)^2))``
- ``min`` / ``max``: minimum and maximum sample values
- ``rms``: root-mean-square amplitude, ``sqrt((1 / N) * sum(x[n]^2))``
  (computed with peak-amplitude scaling to prevent overflow and underflow)
- ``energy``: discrete-time signal energy, ``sum(x[n]^2)``
  (units: ``signal_unit^2 * sample``; NOT physical energy in Joules)
- ``peak_amplitude``: ``max(|x[n]|)``
- ``peak_to_rms_ratio`` (crest factor): ``peak_amplitude / rms``
  (``None`` when ``rms == 0``)

Spectral features
Computed from the single-sided FFT amplitude spectrum ``A[k]`` and power
``P[k] = A[k]^2`` at frequencies ``f[k]`` (in ``'Hz'`` when ``fs`` is known, or
``'cycles/sample'`` otherwise). By default, ``remove_mean=True`` and
``exclude_dc=True`` so DC offset does not dominate AC spectral descriptors.

- ``dominant_frequency``: ``f[k*]`` where ``k* = argmax(A[k])``
  (``None`` if total amplitude is 0)
- ``spectral_centroid``: ``sum(f[k] * A[k]) / sum(A[k])``
  (``None`` if total amplitude is 0)
- ``spectral_bandwidth``: ``sqrt(sum((f[k] - centroid)^2 * A[k]) / sum(A[k]))``
  (``None`` if total amplitude is 0)
- ``spectral_flatness`` (Wiener entropy): ``geom_mean(P) / arith_mean(P)`` in
  ``[0, 1]``. Computed with peak-amplitude normalization so very small and very
  large spectra remain numerically stable. Returns ``0.0`` when the spectrum is
  nonzero and contains at least one zero-power bin (the exact limit of the
  geometric mean), and ``None`` for an all-zero spectrum. Flatness depends on
  the selected frequency bins and is NOT, by itself, proof of astronomical
  noise or any physical emission mechanism.

All features are independent of any future ML/AI pipeline and never confuse
normalized quantities with physical units.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from astra.signal.spectrum import (
    SpectrumResult,
    _validate_optional_sampling_rate,
    _validate_real_1d_signal,
    compute_fft_spectrum,
)

SUPPORTED_FREQUENCY_UNITS: tuple[str, ...] = ("Hz", "cycles/sample")


@dataclass(frozen=True)
class SignalFeatures:
    """Complete set of time-domain and spectral features for a 1D signal."""

    sample_count: int
    duration_s: float | None
    mean: float
    median: float
    std: float
    min: float
    max: float
    rms: float
    energy: float
    peak_amplitude: float
    peak_to_rms_ratio: float | None
    dominant_frequency: float | None
    spectral_centroid: float | None
    spectral_bandwidth: float | None
    spectral_flatness: float | None
    frequency_unit: str | None
    sampling_rate_hz: float | None
    units: str | None

    def to_dict(self) -> dict[str, Any]:
        """Convert features to a JSON-serializable dictionary."""
        return asdict(self)


def _validate_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(
            f"{name} must be a bool, got {value!r} of type {type(value).__name__}."
        )
    return value


def _validate_optional_units(units: Any) -> str | None:
    if units is None:
        return None
    if not isinstance(units, str):
        raise ValueError(
            f"units must be a str or None, got {type(units).__name__}."
        )
    return units


def _validate_precomputed_spectrum(
    spectrum: Any,
    requested_fs: float | None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Validate a caller-supplied ``SpectrumResult`` and check metadata consistency."""
    if not isinstance(spectrum, SpectrumResult):
        raise ValueError(
            f"spectrum must be a SpectrumResult or None, got {type(spectrum).__name__}."
        )

    freqs_raw = np.asarray(spectrum.frequencies)
    amps_raw = np.asarray(spectrum.amplitudes)

    if freqs_raw.ndim != 1 or amps_raw.ndim != 1:
        raise ValueError(
            f"Spectrum frequencies and amplitudes must be 1D arrays, "
            f"got shapes {freqs_raw.shape} and {amps_raw.shape}."
        )
    if freqs_raw.size == 0 or amps_raw.size == 0:
        raise ValueError("Spectrum frequencies and amplitudes must be non-empty.")
    if freqs_raw.size != amps_raw.size:
        raise ValueError(
            f"Spectrum frequencies length ({freqs_raw.size}) does not match "
            f"amplitudes length ({amps_raw.size})."
        )
    if np.issubdtype(freqs_raw.dtype, np.complexfloating) or not np.issubdtype(freqs_raw.dtype, np.number):
        raise ValueError(
            f"Spectrum frequencies must be real-valued numeric, got dtype {freqs_raw.dtype}."
        )
    if np.issubdtype(amps_raw.dtype, np.complexfloating) or not np.issubdtype(amps_raw.dtype, np.number):
        raise ValueError(
            f"Spectrum amplitudes must be real-valued numeric, got dtype {amps_raw.dtype}."
        )

    freqs = np.asarray(freqs_raw, dtype=np.float64)
    amps = np.asarray(amps_raw, dtype=np.float64)

    if not np.all(np.isfinite(freqs)):
        raise ValueError("Spectrum frequencies contain non-finite values.")
    if freqs.size >= 2 and np.any(np.diff(freqs) <= 0.0):
        raise ValueError("Spectrum frequencies must be strictly increasing.")

    if not np.all(np.isfinite(amps)):
        raise ValueError("Spectrum amplitudes contain non-finite values.")
    if np.any(amps < 0.0):
        raise ValueError("Spectrum amplitudes must be non-negative.")

    freq_unit = spectrum.frequency_unit
    if not isinstance(freq_unit, str) or freq_unit not in SUPPORTED_FREQUENCY_UNITS:
        raise ValueError(
            f"Unsupported spectrum frequency_unit {freq_unit!r}. "
            f"Expected one of {SUPPORTED_FREQUENCY_UNITS}."
        )

    spec_fs = _validate_optional_sampling_rate(spectrum.sampling_rate_hz)
    if freq_unit == "Hz" and spec_fs is None:
        raise ValueError(
            "Inconsistent spectrum metadata: frequency_unit is 'Hz' but sampling_rate_hz is None."
        )
    if freq_unit == "cycles/sample" and spec_fs is not None:
        raise ValueError(
            "Inconsistent spectrum metadata: frequency_unit is 'cycles/sample' "
            "but sampling_rate_hz is set."
        )

    if requested_fs is not None:
        if spec_fs is None:
            raise ValueError(
                f"Requested sampling_rate_hz ({requested_fs}) conflicts with precomputed "
                f"spectrum sampling_rate_hz (None)."
            )
        if not np.isclose(requested_fs, spec_fs, rtol=1e-9, atol=0.0):
            raise ValueError(
                f"Requested sampling_rate_hz ({requested_fs}) conflicts with precomputed "
                f"spectrum sampling_rate_hz ({spec_fs})."
            )

    return freqs, amps, freq_unit


def extract_time_features(
    samples: Any,
    sampling_rate_hz: float | None = None,
) -> dict[str, Any]:
    """Extract time-domain summary statistics from a 1D real-valued signal.

    Uses peak-amplitude scaling for ``rms``, ``mean``, ``std``, and
    ``peak_to_rms_ratio`` to avoid float64 overflow and underflow on extreme
    amplitudes. Raises ``OverflowError`` if discrete-time ``energy = sum(x^2)``
    cannot be represented as a finite float64 value.
    """
    data = _validate_real_1d_signal(samples, min_length=1)
    fs = _validate_optional_sampling_rate(sampling_rate_hz)

    sample_count = int(data.size)
    duration_s = float(sample_count / fs) if fs is not None else None

    min_val = float(np.min(data))
    max_val = float(np.max(data))
    median_val = float(np.median(data))
    peak_amp = float(max(abs(min_val), abs(max_val)))

    if peak_amp == 0.0:
        return {
            "sample_count": sample_count,
            "duration_s": duration_s,
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "rms": 0.0,
            "energy": 0.0,
            "peak_amplitude": 0.0,
            "peak_to_rms_ratio": None,
        }

    # Scale by peak amplitude so intermediate sums/squares stay in [0, 1]
    scaled = data / peak_amp
    mean_val = float(peak_amp * float(np.mean(scaled)))
    centered = scaled - (mean_val / peak_amp)
    std_val = float(peak_amp * float(np.sqrt(float(np.mean(np.square(centered))))))

    scaled_energy = float(np.sum(np.square(scaled)))
    rms_val = float(peak_amp * float(np.sqrt(scaled_energy / sample_count)))
    peak_to_rms = float(np.sqrt(sample_count / scaled_energy)) if scaled_energy > 0.0 else None

    with np.errstate(over="ignore", under="ignore"):
        energy_val = float(np.sum(np.square(data)))
    if not np.isfinite(energy_val):
        raise OverflowError(
            "Discrete-time signal energy sum(x^2) overflows float64 and cannot be "
            "represented accurately."
        )

    return {
        "sample_count": sample_count,
        "duration_s": duration_s,
        "mean": mean_val,
        "median": median_val,
        "std": std_val,
        "min": min_val,
        "max": max_val,
        "rms": rms_val,
        "energy": energy_val,
        "peak_amplitude": peak_amp,
        "peak_to_rms_ratio": peak_to_rms,
    }


def extract_spectral_features(
    samples: Any,
    sampling_rate_hz: float | None = None,
    *,
    window: str | tuple[Any, ...] | np.ndarray | None = "hann",
    n_fft: int | None = None,
    remove_mean: bool = True,
    exclude_dc: bool = True,
    spectrum: SpectrumResult | None = None,
) -> dict[str, Any]:
    """Extract spectral descriptors from a 1D signal or precomputed spectrum.

    When a precomputed ``spectrum`` is supplied, it is authoritative for all
    spectral calculations; ``window``, ``n_fft``, and ``remove_mean`` do NOT
    recompute it, and conflicting ``sampling_rate_hz`` metadata is rejected.

    Parameters
    ----------
    samples : array_like
        1D real-valued finite signal (used when ``spectrum`` is ``None``).
    sampling_rate_hz : float | None, optional
        Sampling frequency in Hz. If ``None``, frequency features are expressed
        in ``cycles/sample``.
    window : str | tuple | np.ndarray | None, default 'hann'
        Window passed to :func:`compute_fft_spectrum` (ignored if ``spectrum`` is provided).
    n_fft : int | None, optional
        Optional FFT length (``>= len(samples)``; ignored if ``spectrum`` is provided).
    remove_mean : bool, default True
        If ``True``, subtract the mean before computing the FFT (does not
        recompute a precomputed ``spectrum``).
    exclude_dc : bool, default True
        If ``True``, exclude bin 0 (DC) when calculating dominant frequency,
        centroid, bandwidth, and flatness.
    spectrum : SpectrumResult | None, optional
        Optional precomputed spectrum to avoid redundant FFT calculation.
    """
    validated_remove_mean = _validate_bool(remove_mean, "remove_mean")
    validated_exclude_dc = _validate_bool(exclude_dc, "exclude_dc")
    requested_fs = _validate_optional_sampling_rate(sampling_rate_hz)

    if spectrum is None:
        spec = compute_fft_spectrum(
            samples,
            sampling_rate_hz=requested_fs,
            window=window,
            n_fft=n_fft,
            remove_mean=validated_remove_mean,
        )
        all_freqs = np.asarray(spec.frequencies, dtype=np.float64)
        all_amps = np.asarray(spec.amplitudes, dtype=np.float64)
        freq_unit = spec.frequency_unit
    else:
        all_freqs, all_amps, freq_unit = _validate_precomputed_spectrum(
            spectrum, requested_fs
        )

    # Exclude bin 0 only when requested and the first bin is actually DC (0.0)
    if validated_exclude_dc and all_freqs[0] == 0.0:
        freqs = all_freqs[1:]
        amps = all_amps[1:]
    else:
        freqs = all_freqs
        amps = all_amps

    if freqs.size == 0:
        return {
            "dominant_frequency": None,
            "spectral_centroid": None,
            "spectral_bandwidth": None,
            "spectral_flatness": None,
            "frequency_unit": freq_unit,
        }

    peak_amp = float(np.max(amps))
    if peak_amp <= 0.0:
        return {
            "dominant_frequency": None,
            "spectral_centroid": None,
            "spectral_bandwidth": None,
            "spectral_flatness": None,
            "frequency_unit": freq_unit,
        }

    dom_idx = int(np.argmax(amps))
    dominant_freq = float(freqs[dom_idx])

    # Normalize amplitudes by peak_amp to prevent overflow/underflow in moments & flatness
    norm_amps = amps / peak_amp
    norm_sum = float(np.sum(norm_amps))

    centroid = float(np.sum(freqs * norm_amps) / norm_sum)
    if not np.isfinite(centroid):
        raise OverflowError("Spectral centroid cannot be represented as a finite float64.")

    freq_dev = freqs - centroid
    max_dev = float(np.max(np.abs(freq_dev)))
    if max_dev == 0.0:
        bandwidth = 0.0
    else:
        scaled_var = float(np.sum(np.square(freq_dev / max_dev) * norm_amps) / norm_sum)
        bandwidth = float(max_dev * float(np.sqrt(max(scaled_var, 0.0))))
        if not np.isfinite(bandwidth):
            raise OverflowError("Spectral bandwidth cannot be represented as a finite float64.")

    if np.any(norm_amps <= 0.0):
        flatness: float | None = 0.0
    else:
        arith_mean_norm = float(np.mean(np.square(norm_amps)))
        if arith_mean_norm <= 0.0:
            flatness = None
        else:
            # log(norm_amp^2) = 2 * log(norm_amp) avoids underflow before taking mean
            log_geom_mean = float(2.0 * np.mean(np.log(norm_amps)))
            geom_mean_norm = float(np.exp(log_geom_mean))
            flatness = float(geom_mean_norm / arith_mean_norm)
            flatness = min(max(flatness, 0.0), 1.0)

    return {
        "dominant_frequency": dominant_freq,
        "spectral_centroid": centroid,
        "spectral_bandwidth": bandwidth,
        "spectral_flatness": flatness,
        "frequency_unit": freq_unit,
    }


def extract_features(
    samples: Any,
    sampling_rate_hz: float | None = None,
    *,
    window: str | tuple[Any, ...] | np.ndarray | None = "hann",
    n_fft: int | None = None,
    remove_mean: bool = True,
    exclude_dc: bool = True,
    units: str | None = None,
) -> SignalFeatures:
    """Extract combined time-domain and spectral features for a 1D signal.

    For signals with fewer than 2 samples, time-domain features are still
    returned and spectral features are set to ``None``.
    """
    validated_remove_mean = _validate_bool(remove_mean, "remove_mean")
    validated_exclude_dc = _validate_bool(exclude_dc, "exclude_dc")
    validated_units = _validate_optional_units(units)
    fs = _validate_optional_sampling_rate(sampling_rate_hz)

    time_feats = extract_time_features(samples, sampling_rate_hz=fs)

    if time_feats["sample_count"] < 2:
        spectral_feats: dict[str, Any] = {
            "dominant_frequency": None,
            "spectral_centroid": None,
            "spectral_bandwidth": None,
            "spectral_flatness": None,
            "frequency_unit": None,
        }
    else:
        spectral_feats = extract_spectral_features(
            samples,
            sampling_rate_hz=fs,
            window=window,
            n_fft=n_fft,
            remove_mean=validated_remove_mean,
            exclude_dc=validated_exclude_dc,
        )

    return SignalFeatures(
        sample_count=time_feats["sample_count"],
        duration_s=time_feats["duration_s"],
        mean=time_feats["mean"],
        median=time_feats["median"],
        std=time_feats["std"],
        min=time_feats["min"],
        max=time_feats["max"],
        rms=time_feats["rms"],
        energy=time_feats["energy"],
        peak_amplitude=time_feats["peak_amplitude"],
        peak_to_rms_ratio=time_feats["peak_to_rms_ratio"],
        dominant_frequency=spectral_feats["dominant_frequency"],
        spectral_centroid=spectral_feats["spectral_centroid"],
        spectral_bandwidth=spectral_feats["spectral_bandwidth"],
        spectral_flatness=spectral_feats["spectral_flatness"],
        frequency_unit=spectral_feats["frequency_unit"],
        sampling_rate_hz=fs,
        units=validated_units,
    )
