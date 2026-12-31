"""Numerical correctness tests for FFT spectrum and Welch PSD analysis."""

from __future__ import annotations

import numpy as np
import pytest

from astra.signal import compute_fft_spectrum, compute_psd_welch, find_spectral_peaks


def test_fft_identifies_50hz_and_120hz_peaks() -> None:
    """Core milestone test: 2 s signal at 1000 Hz containing 50 Hz and 120 Hz."""
    fs = 1000.0
    duration_s = 2.0
    n_samples = int(fs * duration_s)
    t = np.arange(n_samples) / fs
    sig = 1.5 * np.sin(2.0 * np.pi * 50.0 * t) + 0.8 * np.sin(2.0 * np.pi * 120.0 * t)

    spec = compute_fft_spectrum(sig, sampling_rate_hz=fs, window="hann")
    assert spec.frequency_unit == "Hz"
    assert spec.frequency_resolution == pytest.approx(fs / n_samples)
    assert spec.bin_spacing == pytest.approx(fs / n_samples)
    assert spec.frequencies[0] == 0.0
    assert spec.frequencies[-1] == pytest.approx(fs / 2.0)

    peaks = find_spectral_peaks(spec, max_peaks=2, min_height=0.1)
    assert len(peaks) == 2

    detected_freqs = sorted(p.frequency for p in peaks)
    tol = spec.frequency_resolution
    assert abs(detected_freqs[0] - 50.0) <= tol
    assert abs(detected_freqs[1] - 120.0) <= tol

    # Verify recovered amplitudes match the true sinusoid amplitudes
    peak_map = {round(p.frequency): p.amplitude for p in peaks}
    assert peak_map[50] == pytest.approx(1.5, rel=1e-2)
    assert peak_map[120] == pytest.approx(0.8, rel=1e-2)


def test_fft_single_sided_scaling_exact_for_dc_interior_and_nyquist() -> None:
    fs = 100.0
    n = 100
    t = np.arange(n) / fs
    dc = 2.5
    amp_tone = 1.2
    amp_nyq = 0.7
    sig = dc + amp_tone * np.cos(2.0 * np.pi * 10.0 * t) + amp_nyq * np.cos(np.pi * np.arange(n))

    spec = compute_fft_spectrum(sig, sampling_rate_hz=fs, window="boxcar")
    assert spec.amplitudes[0] == pytest.approx(dc, abs=1e-12)
    assert spec.amplitudes[10] == pytest.approx(amp_tone, abs=1e-12)
    assert spec.amplitudes[-1] == pytest.approx(amp_nyq, abs=1e-12)


def test_fft_without_sampling_rate_uses_normalized_frequency() -> None:
    n = 256
    t = np.arange(n)
    sig = np.sin(2.0 * np.pi * 0.125 * t)

    spec = compute_fft_spectrum(sig, sampling_rate_hz=None, window="boxcar")
    assert spec.frequency_unit == "cycles/sample"
    assert spec.frequencies[-1] == pytest.approx(0.5)
    peaks = find_spectral_peaks(spec, max_peaks=1)
    assert peaks[0].frequency == pytest.approx(0.125, abs=1e-12)
    assert peaks[0].frequency_unit == "cycles/sample"


def test_zero_padding_refines_bin_spacing_not_physical_resolution() -> None:
    fs = 1000.0
    n = 500
    t = np.arange(n) / fs
    sig = np.sin(2.0 * np.pi * 75.5 * t)

    spec_unpadded = compute_fft_spectrum(sig, sampling_rate_hz=fs, window="hann")
    spec_padded = compute_fft_spectrum(sig, sampling_rate_hz=fs, window="hann", n_fft=4096)

    assert not spec_unpadded.zero_padded
    assert spec_padded.zero_padded
    assert spec_padded.frequency_resolution == pytest.approx(spec_unpadded.frequency_resolution)
    assert spec_padded.bin_spacing < spec_unpadded.bin_spacing
    assert spec_padded.bin_spacing == pytest.approx(fs / 4096)


def test_psd_welch_parseval_consistency_and_units() -> None:
    fs = 1000.0
    rng = np.random.default_rng(123)
    sigma = 2.0
    noise = rng.normal(0.0, sigma, size=20000)

    psd_res = compute_psd_welch(
        noise,
        sampling_rate_hz=fs,
        nperseg=1024,
        amplitude_unit="V",
    )
    assert psd_res.frequency_unit == "Hz"
    assert psd_res.psd_unit == "(V)^2/Hz"

    # Integral of one-sided PSD over [0, fs/2] approximates signal variance sigma^2
    df = psd_res.frequencies[1] - psd_res.frequencies[0]
    total_power = float(np.trapezoid(psd_res.psd, dx=df))
    assert total_power == pytest.approx(sigma**2, rel=0.1)


def test_fft_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="empty"):
        compute_fft_spectrum(np.array([]), sampling_rate_hz=100.0)

    with pytest.raises(ValueError, match="too short"):
        compute_fft_spectrum(np.array([1.0]), sampling_rate_hz=100.0)

    with pytest.raises(ValueError, match="non-finite"):
        compute_fft_spectrum(np.array([1.0, np.nan, 2.0, 3.0]), sampling_rate_hz=100.0)

    with pytest.raises(ValueError, match="sampling_rate_hz"):
        compute_fft_spectrum(np.ones(16), sampling_rate_hz=-10.0)

    with pytest.raises(ValueError, match="n_fft"):
        compute_fft_spectrum(np.ones(16), sampling_rate_hz=100.0, n_fft=8)

    with pytest.raises(ValueError, match="1D"):
        compute_fft_spectrum(np.ones((4, 4)), sampling_rate_hz=100.0)


def test_fft_robust_to_additive_gaussian_noise() -> None:
    fs = 1000.0
    t = np.arange(2000) / fs
    rng = np.random.default_rng(7)
    clean = np.sin(2.0 * np.pi * 50.0 * t) + 0.7 * np.sin(2.0 * np.pi * 120.0 * t)
    noisy = clean + rng.normal(0.0, 0.5, size=t.size)

    spec = compute_fft_spectrum(noisy, sampling_rate_hz=fs, window="hann")
    peaks = find_spectral_peaks(spec, max_peaks=2, min_prominence=0.2)
    detected = sorted(p.frequency for p in peaks)
    assert detected[0] == pytest.approx(50.0, abs=1.0)
    assert detected[1] == pytest.approx(120.0, abs=1.0)


def test_fft_custom_numpy_window_and_small_scale_window() -> None:
    fs = 100.0
    n = 100
    t = np.arange(n) / fs
    amp = 1.8
    sig = amp * np.cos(2.0 * np.pi * 12.0 * t)

    custom_win = np.hanning(n)
    spec = compute_fft_spectrum(sig, sampling_rate_hz=fs, window=custom_win)
    assert spec.window_name == "custom"
    assert spec.coherent_gain == pytest.approx(float(np.sum(custom_win)))
    peaks = find_spectral_peaks(spec, max_peaks=1)
    assert peaks[0].frequency == pytest.approx(12.0, abs=0.5)
    assert peaks[0].amplitude == pytest.approx(amp, rel=2e-2)

    # Very small but valid scaled window must NOT be rejected by isclose(..., 0.0)
    tiny_win = np.ones(n, dtype=np.float64) * 1e-12
    spec_tiny = compute_fft_spectrum(sig, sampling_rate_hz=fs, window=tiny_win)
    assert spec_tiny.window_name == "custom"
    assert spec_tiny.amplitudes[12] == pytest.approx(amp, rel=1e-6)


def test_fft_rejects_zero_sum_and_invalid_custom_windows() -> None:
    sig = np.ones(8)
    zero_sum = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    with pytest.raises(ValueError, match="zero or non-finite coherent gain"):
        compute_fft_spectrum(sig, sampling_rate_hz=10.0, window=zero_sum)

    with pytest.raises(ValueError, match="1D array of length 8"):
        compute_fft_spectrum(sig, sampling_rate_hz=10.0, window=np.ones(4))

    with pytest.raises(ValueError, match="non-finite"):
        bad_win = np.ones(8)
        bad_win[2] = np.nan
        compute_fft_spectrum(sig, sampling_rate_hz=10.0, window=bad_win)

    with pytest.raises(ValueError, match="complex"):
        compute_fft_spectrum(sig, sampling_rate_hz=10.0, window=np.ones(8, dtype=np.complex128))


def test_find_peaks_nyquist_endpoint_and_dc_behavior() -> None:
    fs = 100.0
    n = 100
    t = np.arange(n) / fs
    dc = 3.0
    nyq_amp = 1.4
    sig = dc + 0.6 * np.cos(2.0 * np.pi * 20.0 * t) + nyq_amp * np.cos(np.pi * np.arange(n))
    spec = compute_fft_spectrum(sig, sampling_rate_hz=fs, window="boxcar")

    # Exclude DC (default): Nyquist endpoint peak must still be detected as highest
    peaks_no_dc = find_spectral_peaks(spec, max_peaks=5, min_height=0.2, exclude_dc=True)
    assert len(peaks_no_dc) == 2
    assert peaks_no_dc[0].frequency == pytest.approx(50.0)
    assert peaks_no_dc[0].amplitude == pytest.approx(nyq_amp, abs=1e-12)
    assert peaks_no_dc[1].frequency == pytest.approx(20.0)

    # Include DC: DC peak should appear first with descending amplitude order, no duplicates
    peaks_with_dc = find_spectral_peaks(spec, max_peaks=5, min_height=0.2, exclude_dc=False)
    assert len(peaks_with_dc) == 3
    assert [p.bin_index for p in peaks_with_dc] == [0, 50, 20]
    assert len({p.bin_index for p in peaks_with_dc}) == len(peaks_with_dc)
    assert peaks_with_dc[0].amplitude == pytest.approx(dc, abs=1e-12)


def test_find_peaks_rejects_invalid_parameters() -> None:
    sig = np.sin(2.0 * np.pi * 10.0 * np.arange(100) / 100.0)
    spec = compute_fft_spectrum(sig, sampling_rate_hz=100.0)

    for bad_max in (True, False, 1.5, -1):
        with pytest.raises(ValueError, match="max_peaks"):
            find_spectral_peaks(spec, max_peaks=bad_max)  # type: ignore[arg-type]

    for bad_dist in (True, False, 1.5, 0, -2):
        with pytest.raises(ValueError, match="min_distance"):
            find_spectral_peaks(spec, min_distance=bad_dist)  # type: ignore[arg-type]

    for bad_thresh in (-0.1, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="min_height"):
            find_spectral_peaks(spec, min_height=bad_thresh)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="min_prominence"):
            find_spectral_peaks(spec, min_prominence=bad_thresh)  # type: ignore[arg-type]


def test_odd_and_even_fft_single_sided_scaling() -> None:
    # Even length: Nyquist bin is NOT doubled
    n_even = 64
    fs = 64.0
    t_even = np.arange(n_even) / fs
    sig_even = 1.5 + 0.9 * np.cos(2.0 * np.pi * 8.0 * t_even) + 0.5 * np.cos(np.pi * np.arange(n_even))
    spec_even = compute_fft_spectrum(sig_even, sampling_rate_hz=fs, window="boxcar")
    assert spec_even.amplitudes[0] == pytest.approx(1.5, abs=1e-12)
    assert spec_even.amplitudes[8] == pytest.approx(0.9, abs=1e-12)
    assert spec_even.amplitudes[-1] == pytest.approx(0.5, abs=1e-12)

    # Odd length: no Nyquist bin, ALL positive bins (index >= 1) ARE doubled
    n_odd = 65
    fs_odd = 65.0
    t_odd = np.arange(n_odd) / fs_odd
    sig_odd = 2.0 + 1.1 * np.cos(2.0 * np.pi * 32.0 * t_odd)
    spec_odd = compute_fft_spectrum(sig_odd, sampling_rate_hz=fs_odd, window="boxcar")
    assert spec_odd.amplitudes[0] == pytest.approx(2.0, abs=1e-12)
    assert spec_odd.amplitudes[-1] == pytest.approx(1.1, abs=1e-12)


def test_zero_padded_fft_frequency_axis_and_bin_spacing() -> None:
    fs = 200.0
    n = 100
    n_fft = 400
    sig = np.sin(2.0 * np.pi * 25.0 * np.arange(n) / fs)
    spec = compute_fft_spectrum(sig, sampling_rate_hz=fs, n_fft=n_fft)

    assert spec.frequencies.size == n_fft // 2 + 1
    assert spec.frequencies[0] == 0.0
    assert spec.frequencies[-1] == pytest.approx(fs / 2.0)
    assert spec.frequency_resolution == pytest.approx(fs / n)
    assert spec.bin_spacing == pytest.approx(fs / n_fft)
    np.testing.assert_allclose(np.diff(spec.frequencies), spec.bin_spacing)


def test_psd_welch_parameter_and_window_validation() -> None:
    sig = np.random.default_rng(0).normal(size=128)

    for bad_nperseg in (True, False, 32.5, 1, 256):
        with pytest.raises(ValueError, match="nperseg"):
            compute_psd_welch(sig, sampling_rate_hz=100.0, nperseg=bad_nperseg)  # type: ignore[arg-type]

    for bad_noverlap in (True, False, 16.5, -1, 32):
        with pytest.raises(ValueError, match="noverlap"):
            compute_psd_welch(sig, sampling_rate_hz=100.0, nperseg=32, noverlap=bad_noverlap)  # type: ignore[arg-type]

    for bad_nfft in (True, False, 64.5, 16):
        with pytest.raises(ValueError, match="n_fft"):
            compute_psd_welch(sig, sampling_rate_hz=100.0, nperseg=32, n_fft=bad_nfft)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="1D array of length 32"):
        compute_psd_welch(sig, sampling_rate_hz=100.0, nperseg=32, window=np.ones(16))

    with pytest.raises(ValueError, match="non-finite"):
        bad_win = np.ones(32)
        bad_win[0] = np.inf
        compute_psd_welch(sig, sampling_rate_hz=100.0, nperseg=32, window=bad_win)

    with pytest.raises(ValueError, match="zero energy"):
        compute_psd_welch(sig, sampling_rate_hz=100.0, nperseg=32, window=np.zeros(32))

    for bad_fs in (True, False, 0.0, -50.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="sampling_rate_hz"):
            compute_psd_welch(sig, sampling_rate_hz=bad_fs)  # type: ignore[arg-type]
