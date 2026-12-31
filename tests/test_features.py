"""Tests for signal feature extraction (astra.signal.features)."""

from __future__ import annotations

import numpy as np
import pytest

from astra.signal import SpectrumResult, compute_fft_spectrum, extract_features, extract_spectral_features


def test_features_pure_sinusoid_known_analytics() -> None:
    fs = 1000.0
    duration_s = 2.0
    n = int(fs * duration_s)
    t = np.arange(n) / fs
    amp = 2.0
    freq = 50.0
    sig = amp * np.sin(2.0 * np.pi * freq * t)

    feats = extract_features(sig, sampling_rate_hz=fs, units="V")

    assert feats.sample_count == n
    assert feats.duration_s == pytest.approx(duration_s)
    assert feats.mean == pytest.approx(0.0, abs=1e-12)
    assert feats.median == pytest.approx(0.0, abs=1e-12)
    assert feats.min == pytest.approx(-amp, abs=1e-6)
    assert feats.max == pytest.approx(amp, abs=1e-6)
    assert feats.peak_amplitude == pytest.approx(amp, abs=1e-6)
    # Analytical RMS of A * sin(...) over integer cycles is A / sqrt(2)
    expected_rms = amp / np.sqrt(2.0)
    assert feats.rms == pytest.approx(expected_rms, rel=1e-6)
    assert feats.std == pytest.approx(expected_rms, rel=1e-6)
    # Discrete-time energy sum(x^2) = N * rms^2
    assert feats.energy == pytest.approx(n * expected_rms**2, rel=1e-6)
    assert feats.peak_to_rms_ratio == pytest.approx(np.sqrt(2.0), rel=1e-5)
    assert feats.dominant_frequency == pytest.approx(freq, abs=0.5)
    assert feats.spectral_centroid == pytest.approx(freq, abs=1.0)
    assert feats.spectral_flatness is not None
    assert feats.spectral_flatness < 0.05
    assert feats.frequency_unit == "Hz"
    assert feats.units == "V"


def test_features_white_noise_has_high_spectral_flatness() -> None:
    rng = np.random.default_rng(99)
    noise = rng.normal(0.0, 1.0, size=4096)

    feats = extract_features(noise, sampling_rate_hz=1000.0)
    assert feats.spectral_flatness is not None
    assert feats.spectral_flatness > 0.45
    assert feats.spectral_bandwidth is not None
    assert feats.spectral_bandwidth > 100.0


def test_features_zero_signal_avoids_division_by_zero() -> None:
    zeros = np.zeros(128)
    feats = extract_features(zeros, sampling_rate_hz=100.0)

    assert feats.rms == 0.0
    assert feats.energy == 0.0
    assert feats.peak_amplitude == 0.0
    assert feats.peak_to_rms_ratio is None
    assert feats.dominant_frequency is None
    assert feats.spectral_centroid is None
    assert feats.spectral_bandwidth is None
    assert feats.spectral_flatness is None


def test_features_single_sample_and_invalid_inputs() -> None:
    single = extract_features(np.array([3.5]), sampling_rate_hz=10.0)
    assert single.sample_count == 1
    assert single.duration_s == pytest.approx(0.1)
    assert single.rms == pytest.approx(3.5)
    assert single.energy == pytest.approx(12.25)
    assert single.dominant_frequency is None
    assert single.frequency_unit is None

    with pytest.raises(ValueError, match="empty"):
        extract_features(np.array([]))

    with pytest.raises(ValueError, match="non-finite"):
        extract_features(np.array([1.0, np.inf, 2.0]))


def _make_spectrum(
    freqs: np.ndarray,
    amps: np.ndarray,
    *,
    fs: float | None = 100.0,
    unit: str = "Hz",
) -> SpectrumResult:
    return SpectrumResult(
        frequencies=freqs,
        amplitudes=amps,
        complex_spectrum=amps.astype(np.complex128),
        frequency_unit=unit,
        amplitude_unit="signal_unit",
        sampling_rate_hz=fs,
        n_samples=amps.size,
        n_fft=amps.size,
        zero_padded=False,
        window_name="custom",
        coherent_gain=1.0,
        frequency_resolution=1.0,
        bin_spacing=1.0,
    )


def test_features_constant_nonzero_signal() -> None:
    sig = np.full(64, 5.0)
    feats = extract_features(sig, sampling_rate_hz=64.0, remove_mean=True, exclude_dc=True)
    assert feats.mean == pytest.approx(5.0)
    assert feats.std == pytest.approx(0.0)
    assert feats.rms == pytest.approx(5.0)
    assert feats.energy == pytest.approx(64 * 25.0)
    assert feats.peak_to_rms_ratio == pytest.approx(1.0)
    assert feats.dominant_frequency is None
    assert feats.spectral_flatness is None

    # With remove_mean=False, exclude_dc=False, and boxcar window, only DC bin is nonzero
    feats_dc = extract_features(
        sig,
        sampling_rate_hz=64.0,
        window="boxcar",
        remove_mean=False,
        exclude_dc=False,
    )
    assert feats_dc.dominant_frequency == pytest.approx(0.0)
    assert feats_dc.spectral_centroid == pytest.approx(0.0, abs=1e-12)
    assert feats_dc.spectral_bandwidth == pytest.approx(0.0, abs=1e-12)


def test_features_extreme_small_large_and_overflow_energy() -> None:
    # Very small amplitudes: scaled RMS avoids underflowing to 0
    small_sig = 1e-200 * np.cos(2.0 * np.pi * 10.0 * np.arange(100) / 100.0)
    feats_small = extract_features(small_sig, sampling_rate_hz=100.0)
    assert feats_small.rms == pytest.approx(1e-200 / np.sqrt(2.0), rel=1e-6)
    assert feats_small.peak_to_rms_ratio == pytest.approx(np.sqrt(2.0), rel=1e-5)

    # Very large finite amplitudes where sum(x^2) overflows float64 must raise OverflowError
    huge_sig = np.array([1e200, -1e200, 1e200, -1e200])
    with pytest.raises(OverflowError, match="overflows float64"):
        extract_features(huge_sig, sampling_rate_hz=4.0)


def test_features_precomputed_spectrum_validation_and_conflicts() -> None:
    good_freqs = np.array([0.0, 10.0, 20.0, 30.0])
    good_amps = np.array([0.0, 1.0, 2.0, 1.0])
    good_spec = _make_spectrum(good_freqs, good_amps, fs=60.0, unit="Hz")

    # Authoritative precomputed spectrum works and matches manual analytical moments
    sf = extract_spectral_features(np.zeros(4), sampling_rate_hz=60.0, spectrum=good_spec)
    assert sf["dominant_frequency"] == pytest.approx(20.0)
    # With DC excluded: freqs=[10,20,30], amps=[1,2,1] -> centroid=20, bandwidth=sqrt(50)
    assert sf["spectral_centroid"] == pytest.approx(20.0)
    assert sf["spectral_bandwidth"] == pytest.approx(np.sqrt(50.0))

    # Conflicting requested sampling_rate_hz rejected
    with pytest.raises(ValueError, match="conflicts"):
        extract_spectral_features(np.zeros(4), sampling_rate_hz=120.0, spectrum=good_spec)

    # Mismatched shapes
    with pytest.raises(ValueError, match="length"):
        extract_spectral_features(
            np.zeros(4),
            spectrum=_make_spectrum(np.array([0.0, 10.0]), np.array([1.0]), fs=20.0),
        )

    # Non-1D arrays
    with pytest.raises(ValueError, match="1D"):
        extract_spectral_features(
            np.zeros(4),
            spectrum=_make_spectrum(good_freqs.reshape(2, 2), good_amps.reshape(2, 2), fs=60.0),
        )

    # Unsorted / non-strictly-increasing frequencies
    with pytest.raises(ValueError, match="strictly increasing"):
        extract_spectral_features(
            np.zeros(4),
            spectrum=_make_spectrum(np.array([0.0, 20.0, 10.0, 30.0]), good_amps, fs=60.0),
        )

    # Non-finite frequencies
    with pytest.raises(ValueError, match="non-finite"):
        extract_spectral_features(
            np.zeros(4),
            spectrum=_make_spectrum(np.array([0.0, np.nan, 20.0, 30.0]), good_amps, fs=60.0),
        )

    # Negative and non-finite amplitudes
    with pytest.raises(ValueError, match="non-negative"):
        extract_spectral_features(
            np.zeros(4),
            spectrum=_make_spectrum(good_freqs, np.array([0.0, -1.0, 2.0, 1.0]), fs=60.0),
        )
    with pytest.raises(ValueError, match="non-finite"):
        extract_spectral_features(
            np.zeros(4),
            spectrum=_make_spectrum(good_freqs, np.array([0.0, np.inf, 2.0, 1.0]), fs=60.0),
        )

    # Inconsistent unit / sampling_rate_hz metadata
    with pytest.raises(ValueError, match="Inconsistent spectrum metadata"):
        extract_spectral_features(
            np.zeros(4),
            spectrum=_make_spectrum(good_freqs, good_amps, fs=None, unit="Hz"),
        )
    with pytest.raises(ValueError, match="Inconsistent spectrum metadata"):
        extract_spectral_features(
            np.zeros(4),
            spectrum=_make_spectrum(np.array([0.0, 0.1, 0.2, 0.3]), good_amps, fs=60.0, unit="cycles/sample"),
        )


def test_features_dc_only_all_zero_and_tiny_spectral_powers() -> None:
    # DC-only spectrum with exclude_dc=True -> None
    dc_only = _make_spectrum(np.array([0.0]), np.array([5.0]), fs=10.0)
    sf_dc_excl = extract_spectral_features(np.zeros(2), spectrum=dc_only, exclude_dc=True)
    assert sf_dc_excl["dominant_frequency"] is None
    assert sf_dc_excl["spectral_flatness"] is None

    # All-zero spectrum -> None
    zero_spec = _make_spectrum(np.array([0.0, 10.0, 20.0]), np.array([0.0, 0.0, 0.0]), fs=40.0)
    sf_zero = extract_spectral_features(np.zeros(4), spectrum=zero_spec)
    assert sf_zero["dominant_frequency"] is None
    assert sf_zero["spectral_flatness"] is None

    # Very small spectral amplitudes: flatness stays exact (1.0 for flat spectrum)
    tiny_flat = _make_spectrum(
        np.array([0.0, 10.0, 20.0, 30.0]),
        np.array([0.0, 1e-200, 1e-200, 1e-200]),
        fs=60.0,
    )
    sf_tiny = extract_spectral_features(np.zeros(4), spectrum=tiny_flat)
    assert sf_tiny["spectral_flatness"] == pytest.approx(1.0, rel=1e-12)

    # Nonzero spectrum containing a zero-power bin -> flatness == 0.0
    has_zero = _make_spectrum(
        np.array([0.0, 10.0, 20.0, 30.0]),
        np.array([0.0, 1.0, 0.0, 1.0]),
        fs=60.0,
    )
    sf_has_zero = extract_spectral_features(np.zeros(4), spectrum=has_zero)
    assert sf_has_zero["spectral_flatness"] == 0.0


def test_features_parameter_types_and_normalized_frequency_unit() -> None:
    sig = np.sin(2.0 * np.pi * 0.1 * np.arange(256))
    feats = extract_features(sig, sampling_rate_hz=None)
    assert feats.frequency_unit == "cycles/sample"
    assert feats.duration_s is None
    assert feats.dominant_frequency == pytest.approx(0.1, abs=0.01)

    for bad_bool in (1, 0, "true", None):
        with pytest.raises(ValueError, match="remove_mean"):
            extract_features(sig, remove_mean=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="exclude_dc"):
            extract_features(sig, exclude_dc=bad_bool)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="units"):
        extract_features(sig, units=123)  # type: ignore[arg-type]

    # Invalid sampling rate rejected consistently
    with pytest.raises(ValueError, match="sampling_rate_hz"):
        extract_features(sig, sampling_rate_hz=-10.0)
