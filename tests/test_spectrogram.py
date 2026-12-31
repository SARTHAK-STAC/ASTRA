"""Tests for STFT spectrogram analysis (astra.signal.spectrogram)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal as sp_signal

from astra.signal import compute_spectrogram


def test_spectrogram_dimensions_and_axes_with_sampling_rate() -> None:
    fs = 1000.0
    n_samples = 2000
    nperseg = 256
    noverlap = 128
    t = np.arange(n_samples) / fs
    sig = sp_signal.chirp(t, f0=50.0, f1=250.0, t1=t[-1], method="linear")

    spec = compute_spectrogram(
        sig,
        sampling_rate_hz=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
    )

    assert spec.frequency_unit == "Hz"
    assert spec.time_unit == "s"
    assert spec.hop_size == nperseg - noverlap
    assert spec.frequencies.shape[0] == nperseg // 2 + 1
    assert spec.magnitude.shape == (spec.frequencies.size, spec.times.size)
    assert spec.stft_matrix.shape == spec.magnitude.shape
    assert spec.frequencies[0] == 0.0
    assert spec.frequencies[-1] == pytest.approx(fs / 2.0)
    assert spec.times[0] == pytest.approx(0.0)
    assert spec.times[-1] >= t[-1] - (nperseg / fs)
    assert np.all(np.diff(spec.times) == pytest.approx(spec.hop_size / fs))


def test_spectrogram_tracks_linear_chirp_frequency_over_time() -> None:
    fs = 1000.0
    t = np.arange(2000) / fs
    chirp = sp_signal.chirp(t, f0=50.0, f1=250.0, t1=t[-1], method="linear")

    spec = compute_spectrogram(chirp, sampling_rate_hz=fs, nperseg=256, noverlap=192)
    # Check ridge frequencies at t ~= 0.5 s (expected ~100 Hz) and t ~= 1.5 s (expected ~200 Hz)
    idx_early = int(np.argmin(np.abs(spec.times - 0.5)))
    idx_late = int(np.argmin(np.abs(spec.times - 1.5)))

    f_early = spec.frequencies[int(np.argmax(spec.magnitude[:, idx_early]))]
    f_late = spec.frequencies[int(np.argmax(spec.magnitude[:, idx_late]))]

    assert abs(f_early - 100.0) <= 10.0
    assert abs(f_late - 200.0) <= 10.0


def test_spectrogram_without_sampling_rate_uses_normalized_units() -> None:
    sig = np.sin(2.0 * np.pi * 0.1 * np.arange(512))
    spec = compute_spectrogram(sig, sampling_rate_hz=None, nperseg=128, noverlap=64)

    assert spec.frequency_unit == "cycles/sample"
    assert spec.time_unit == "samples"
    assert spec.frequencies[-1] == pytest.approx(0.5)


def test_spectrogram_boundary_none_and_unpadded() -> None:
    sig = np.zeros(256)
    spec = compute_spectrogram(
        sig,
        sampling_rate_hz=256.0,
        nperseg=64,
        noverlap=32,
        boundary=None,
        padded=False,
    )
    # With N=256, nperseg=64, hop=32, unpadded frames = (256 - 64) / 32 + 1 = 7
    assert spec.magnitude.shape == (33, 7)
    assert spec.boundary is None
    assert spec.padded is False


def test_spectrogram_serialization_dict() -> None:
    sig = np.sin(2.0 * np.pi * 50.0 * np.arange(256) / 1000.0)
    spec = compute_spectrogram(sig, sampling_rate_hz=1000.0, nperseg=64, noverlap=32)
    payload = spec.to_dict()
    assert payload["shape"] == list(spec.magnitude.shape)
    assert len(payload["frequencies"]) == spec.frequencies.size
    assert len(payload["times"]) == spec.times.size


def test_spectrogram_parameter_validation() -> None:
    sig = np.ones(64)

    with pytest.raises(ValueError, match="exceed signal length"):
        compute_spectrogram(sig, sampling_rate_hz=100.0, nperseg=128)

    with pytest.raises(ValueError, match="noverlap"):
        compute_spectrogram(sig, sampling_rate_hz=100.0, nperseg=32, noverlap=32)

    with pytest.raises(ValueError, match="n_fft"):
        compute_spectrogram(sig, sampling_rate_hz=100.0, nperseg=32, noverlap=16, n_fft=16)

    with pytest.raises(ValueError, match="boundary"):
        compute_spectrogram(sig, sampling_rate_hz=100.0, nperseg=32, boundary="invalid")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="non-finite"):
        bad = np.ones(64)
        bad[10] = np.nan
        compute_spectrogram(bad, sampling_rate_hz=100.0, nperseg=32)


def test_spectrogram_custom_window_and_invalid_windows() -> None:
    sig = np.sin(2.0 * np.pi * 50.0 * np.arange(256) / 1000.0)
    custom = np.hanning(64)
    spec = compute_spectrogram(sig, sampling_rate_hz=1000.0, window=custom, nperseg=64, noverlap=32)
    assert spec.window_name == "custom"
    assert spec.magnitude.shape[0] == 33

    # Complex custom window must be rejected
    with pytest.raises(ValueError, match="complex"):
        compute_spectrogram(sig, sampling_rate_hz=1000.0, window=np.ones(64, dtype=np.complex128), nperseg=64)

    # Wrong custom window dimensions
    with pytest.raises(ValueError, match="1D array of length 64"):
        compute_spectrogram(sig, sampling_rate_hz=1000.0, window=np.ones(32), nperseg=64)
    with pytest.raises(ValueError, match="1D array of length 64"):
        compute_spectrogram(sig, sampling_rate_hz=1000.0, window=np.ones((8, 8)), nperseg=64)

    # Non-finite custom window coefficients
    bad_win = np.ones(64)
    bad_win[5] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        compute_spectrogram(sig, sampling_rate_hz=1000.0, window=bad_win, nperseg=64)

    # Zero-sum custom window
    zero_sum = np.tile([1.0, -1.0], 32)
    with pytest.raises(ValueError, match="zero or non-finite coherent gain"):
        compute_spectrogram(sig, sampling_rate_hz=1000.0, window=zero_sum, nperseg=64)

    # Empty or invalid window tuple
    with pytest.raises(ValueError, match="empty"):
        compute_spectrogram(sig, sampling_rate_hz=1000.0, window=(), nperseg=64)
    with pytest.raises(ValueError, match="Invalid window specification"):
        compute_spectrogram(sig, sampling_rate_hz=1000.0, window=("not_a_window", 1.0), nperseg=64)


def test_spectrogram_strict_parameter_types() -> None:
    sig = np.ones(128)

    for bad_nperseg in (True, False, 32.0, 32.5, 1):
        with pytest.raises(ValueError, match="nperseg"):
            compute_spectrogram(sig, sampling_rate_hz=100.0, nperseg=bad_nperseg)  # type: ignore[arg-type]

    for bad_noverlap in (True, False, 16.0, -1):
        with pytest.raises(ValueError, match="noverlap"):
            compute_spectrogram(sig, sampling_rate_hz=100.0, nperseg=32, noverlap=bad_noverlap)  # type: ignore[arg-type]

    for bad_nfft in (True, False, 64.5, 16):
        with pytest.raises(ValueError, match="n_fft"):
            compute_spectrogram(sig, sampling_rate_hz=100.0, nperseg=32, n_fft=bad_nfft)  # type: ignore[arg-type]

    for bad_padded in (1, 0, "true", None):
        with pytest.raises(ValueError, match="padded"):
            compute_spectrogram(sig, sampling_rate_hz=100.0, nperseg=32, padded=bad_padded)  # type: ignore[arg-type]

    for bad_boundary in (123, True, "reflect"):
        with pytest.raises(ValueError, match="boundary"):
            compute_spectrogram(sig, sampling_rate_hz=100.0, nperseg=32, boundary=bad_boundary)  # type: ignore[arg-type]

    for bad_detrend in (True, 42, "quadratic"):
        with pytest.raises(ValueError, match="detrend"):
            compute_spectrogram(sig, sampling_rate_hz=100.0, nperseg=32, detrend=bad_detrend)  # type: ignore[arg-type]


def test_spectrogram_odd_and_even_nperseg_and_axes() -> None:
    fs = 1000.0
    sig = np.sin(2.0 * np.pi * 100.0 * np.arange(512) / fs)

    spec_even = compute_spectrogram(sig, sampling_rate_hz=fs, nperseg=128, noverlap=64)
    assert spec_even.frequencies.size == 128 // 2 + 1
    np.testing.assert_allclose(np.diff(spec_even.frequencies), fs / 128)
    np.testing.assert_allclose(np.diff(spec_even.times), 64 / fs)

    spec_odd = compute_spectrogram(sig, sampling_rate_hz=fs, nperseg=127, noverlap=63)
    assert spec_odd.frequencies.size == 127 // 2 + 1
    np.testing.assert_allclose(np.diff(spec_odd.frequencies), fs / 127)
    np.testing.assert_allclose(np.diff(spec_odd.times), 64 / fs)


def test_spectrogram_consistency_readonly_and_scipy_scaling() -> None:
    fs = 1000.0
    t = np.arange(1000) / fs
    freq = 125.0
    sig = 2.0 * np.sin(2.0 * np.pi * freq * t)

    spec = compute_spectrogram(
        sig,
        sampling_rate_hz=fs,
        window="hann",
        nperseg=256,
        noverlap=128,
        boundary="zeros",
        padded=True,
    )

    # Read-only arrays
    assert not spec.frequencies.flags.writeable
    assert not spec.times.flags.writeable
    assert not spec.magnitude.flags.writeable
    assert not spec.stft_matrix.flags.writeable

    # Magnitude and complex STFT consistency
    np.testing.assert_allclose(spec.magnitude, np.abs(spec.stft_matrix), rtol=0.0, atol=1e-15)

    # Peak frequency matches known sinusoid in interior frame
    mid_col = spec.times.size // 2
    peak_freq = spec.frequencies[int(np.argmax(spec.magnitude[:, mid_col]))]
    assert peak_freq == pytest.approx(freq, abs=fs / 256)

    # Exact match with explicit SciPy STFT scaling='spectrum'
    f_ref, t_ref, z_ref = sp_signal.stft(
        sig,
        fs=fs,
        window="hann",
        nperseg=256,
        noverlap=128,
        nfft=256,
        detrend=False,
        return_onesided=True,
        boundary="zeros",
        padded=True,
        scaling="spectrum",
    )
    np.testing.assert_allclose(spec.frequencies, f_ref)
    np.testing.assert_allclose(spec.times, t_ref)
    np.testing.assert_allclose(spec.stft_matrix, z_ref)
    np.testing.assert_allclose(spec.magnitude, np.abs(z_ref))
