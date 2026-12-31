"""Integrated scientific validation tests for the complete ASTRA v0.1 pipeline.

Tests the real end-to-end flow using public APIs only:
    synthetic generation / loading
    -> SignalDataset
    -> compute_fft_spectrum (and find_spectral_peaks)
    -> compute_psd_welch
    -> compute_spectrogram
    -> extract_features (time-domain and spectral, including precomputed spectrum)

All signals generated or tested here are deterministic synthetic engineering
test waveforms, NOT real astronomical observations.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from astra.ingestion import InvalidSignalDataError, SignalDataset, load_signal
from astra.signal import (
    compute_fft_spectrum,
    compute_psd_welch,
    compute_spectrogram,
    extract_features,
    extract_spectral_features,
    find_spectral_peaks,
)
from scripts.generate_test_signal import generate_synthetic_signals, save_sample_datasets


def _run_full_pipeline(ds: SignalDataset, *, nperseg: int = 256) -> dict[str, object]:
    """Run all v0.1 processing stages on a single-channel SignalDataset."""
    assert ds.num_channels == 1
    samples = ds.samples
    fs = ds.sampling_rate_hz

    spec = compute_fft_spectrum(samples, sampling_rate_hz=fs, window="hann")
    peaks = find_spectral_peaks(spec, max_peaks=3, min_height=0.05)

    eff_nperseg = min(nperseg, ds.num_samples)
    psd = compute_psd_welch(samples, sampling_rate_hz=fs, nperseg=eff_nperseg)
    stft = compute_spectrogram(samples, sampling_rate_hz=fs, nperseg=eff_nperseg)
    feats = extract_features(samples, sampling_rate_hz=fs, window="hann", units=ds.units)
    feats_precomputed = extract_spectral_features(
        samples,
        sampling_rate_hz=fs,
        exclude_dc=True,
        spectrum=spec,
    )
    return {
        "spec": spec,
        "peaks": peaks,
        "psd": psd,
        "stft": stft,
        "feats": feats,
        "feats_precomputed": feats_precomputed,
    }


def test_complete_pipeline_all_synthetic_signals_from_npz(tmp_path: Path) -> None:
    """Validate all 6 deterministic synthetic signal classes through NPZ -> pipeline."""
    fs = 1000.0
    duration_s = 2.0
    save_sample_datasets(
        tmp_path,
        sampling_rate_hz=fs,
        duration_s=duration_s,
        amplitude=1.0,
        noise_std=0.3,
        seed=42,
    )
    npz_path = tmp_path / "synthetic_test_signals.npz"

    expected_keys = [
        "sine_50hz",
        "sine_120hz",
        "dual_tone_50_120hz",
        "noisy_dual_tone",
        "linear_chirp",
        "pulse_train",
    ]

    for key in expected_keys:
        ds = load_signal(npz_path, key=key)
        assert ds.sampling_rate_hz == pytest.approx(fs)
        assert ds.num_samples == int(fs * duration_s)
        assert ds.duration_s == pytest.approx(duration_s)

        out = _run_full_pipeline(ds, nperseg=256)
        spec = out["spec"]
        psd = out["psd"]
        stft = out["stft"]
        feats = out["feats"]

        # Consistency across stages
        assert spec.n_samples == ds.num_samples
        assert psd.n_samples == ds.num_samples
        assert stft.n_samples == ds.num_samples
        assert feats.sample_count == ds.num_samples
        assert spec.sampling_rate_hz == ds.sampling_rate_hz
        assert psd.sampling_rate_hz == ds.sampling_rate_hz
        assert stft.sampling_rate_hz == ds.sampling_rate_hz
        assert feats.sampling_rate_hz == ds.sampling_rate_hz

        assert spec.frequency_unit == "Hz"
        assert psd.frequency_unit == "Hz"
        assert stft.frequency_unit == "Hz"
        assert feats.frequency_unit == "Hz"
        assert stft.time_unit == "s"

        assert np.all(np.isfinite(spec.amplitudes))
        assert np.all(np.isfinite(psd.psd))
        assert np.all(np.isfinite(stft.magnitude))
        assert stft.magnitude.shape == (stft.frequencies.size, stft.times.size)

        # Frequency axis agrees with numpy rfftfreq convention
        np.testing.assert_allclose(
            spec.frequencies,
            np.fft.rfftfreq(spec.n_fft, d=1.0 / fs),
        )


def test_single_and_dual_tone_cross_method_frequency_consistency() -> None:
    """FFT, Welch PSD, STFT, and feature extraction agree on known injected tones."""
    fs = 1000.0
    duration_s = 2.0
    t, signals, _ = generate_synthetic_signals(
        sampling_rate_hz=fs,
        duration_s=duration_s,
        amplitude=1.0,
        noise_std=0.25,
        seed=123,
    )

    # 1. Single-frequency sinusoid (50 Hz)
    ds_50 = SignalDataset.from_array(signals["sine_50hz"], sampling_rate_hz=fs)
    out_50 = _run_full_pipeline(ds_50, nperseg=512)
    spec_50 = out_50["spec"]
    psd_50 = out_50["psd"]
    stft_50 = out_50["stft"]
    feats_50 = out_50["feats"]

    fft_peak_50 = out_50["peaks"][0].frequency
    psd_peak_50 = float(psd_50.frequencies[int(np.argmax(psd_50.psd))])
    mid_col = stft_50.times.size // 2
    stft_peak_50 = float(stft_50.frequencies[int(np.argmax(stft_50.magnitude[:, mid_col]))])

    assert abs(fft_peak_50 - 50.0) <= spec_50.frequency_resolution
    assert abs(psd_peak_50 - 50.0) <= (fs / psd_50.nperseg)
    assert abs(stft_peak_50 - 50.0) <= (fs / stft_50.nperseg)
    assert abs(feats_50.dominant_frequency - 50.0) <= spec_50.frequency_resolution
    assert feats_50.rms == pytest.approx(1.0 / np.sqrt(2.0), rel=1e-4)
    assert feats_50.energy == pytest.approx(t.size * 0.5, rel=1e-4)
    assert feats_50.spectral_flatness is not None and feats_50.spectral_flatness < 0.05

    # 2. Clean and noisy dual-tone (50 Hz and 120 Hz)
    for key, tol_hz in (("dual_tone_50_120hz", 0.5), ("noisy_dual_tone", 1.0)):
        ds = SignalDataset.from_array(signals[key], sampling_rate_hz=fs)
        out = _run_full_pipeline(ds, nperseg=512)
        peaks = out["peaks"]
        top2 = sorted(p.frequency for p in peaks[:2])
        assert abs(top2[0] - 50.0) <= tol_hz
        assert abs(top2[1] - 120.0) <= tol_hz

        # Welch PSD also shows strong peaks near 50 Hz and 120 Hz
        psd = out["psd"]
        idx_50 = int(np.argmin(np.abs(psd.frequencies - 50.0)))
        idx_120 = int(np.argmin(np.abs(psd.frequencies - 120.0)))
        median_psd = float(np.median(psd.psd))
        assert psd.psd[idx_50] > 10.0 * median_psd
        assert psd.psd[idx_120] > 5.0 * median_psd


def test_linear_chirp_stft_tracks_frequency_progression() -> None:
    fs = 1000.0
    duration_s = 2.0
    _, signals, _ = generate_synthetic_signals(
        sampling_rate_hz=fs,
        duration_s=duration_s,
        amplitude=1.0,
        noise_std=0.0,
        seed=42,
    )
    ds = SignalDataset.from_array(signals["linear_chirp"], sampling_rate_hz=fs)
    stft = compute_spectrogram(ds.samples, sampling_rate_hz=fs, nperseg=256, noverlap=192)

    # Expected chirp sweeps linearly from 20 Hz to 250 Hz over [0, 2 s)
    check_times = [0.4, 1.0, 1.6]
    measured_freqs = []
    for t_target in check_times:
        col = int(np.argmin(np.abs(stft.times - t_target)))
        measured_freqs.append(float(stft.frequencies[int(np.argmax(stft.magnitude[:, col]))]))

    assert measured_freqs[0] < measured_freqs[1] < measured_freqs[2]
    for t_target, f_meas in zip(check_times, measured_freqs):
        f_expected = 20.0 + (250.0 - 20.0) * (t_target / duration_s)
        assert abs(f_meas - f_expected) <= 15.0


def test_pulse_train_and_white_noise_characteristics() -> None:
    fs = 1000.0
    duration_s = 2.0
    _, signals, _ = generate_synthetic_signals(
        sampling_rate_hz=fs,
        duration_s=duration_s,
        amplitude=1.0,
        noise_std=0.0,
        seed=42,
    )

    # Periodic pulse train: high crest factor (peak-to-RMS ratio)
    ds_pulse = SignalDataset.from_array(signals["pulse_train"], sampling_rate_hz=fs)
    feats_pulse = extract_features(ds_pulse.samples, sampling_rate_hz=fs)
    assert feats_pulse.peak_to_rms_ratio is not None
    assert feats_pulse.peak_to_rms_ratio > 2.5
    assert feats_pulse.peak_amplitude == pytest.approx(1.0, rel=1e-2)

    # White Gaussian noise: no predetermined dominant frequency; verify flatness & PSD variance
    rng = np.random.default_rng(2026)
    sigma = 1.5
    noise = rng.normal(0.0, sigma, size=16384)
    ds_noise = SignalDataset.from_array(noise, sampling_rate_hz=fs)
    out_noise = _run_full_pipeline(ds_noise, nperseg=1024)
    psd_noise = out_noise["psd"]
    feats_noise = out_noise["feats"]

    assert feats_noise.mean == pytest.approx(0.0, abs=0.1)
    assert feats_noise.std == pytest.approx(sigma, rel=0.05)
    assert feats_noise.spectral_flatness is not None
    assert feats_noise.spectral_flatness > 0.45

    df = float(psd_noise.frequencies[1] - psd_noise.frequencies[0])
    integrated_power = float(np.trapezoid(psd_noise.psd, dx=df))
    assert integrated_power == pytest.approx(sigma**2, rel=0.1)


def test_zero_signal_and_constant_dc_pipeline_integration() -> None:
    fs = 500.0
    ds_zero = SignalDataset.from_array(np.zeros(512), sampling_rate_hz=fs)
    out_zero = _run_full_pipeline(ds_zero, nperseg=128)
    assert out_zero["peaks"] == []
    assert out_zero["feats"].rms == 0.0
    assert out_zero["feats"].energy == 0.0
    assert out_zero["feats"].peak_to_rms_ratio is None
    assert out_zero["feats"].dominant_frequency is None
    assert out_zero["feats"].spectral_flatness is None
    assert np.all(out_zero["stft"].magnitude == 0.0)

    # Constant DC signal with remove_mean=True, exclude_dc=True yields no AC peaks
    ds_dc = SignalDataset.from_array(np.full(256, 3.25), sampling_rate_hz=fs)
    feats_dc = extract_features(ds_dc.samples, sampling_rate_hz=fs, remove_mean=True, exclude_dc=True)
    assert feats_dc.mean == pytest.approx(3.25)
    assert feats_dc.std == pytest.approx(0.0)
    assert feats_dc.peak_to_rms_ratio == pytest.approx(1.0)
    assert feats_dc.dominant_frequency is None


def test_zero_padding_bin_spacing_vs_physical_resolution() -> None:
    fs = 1000.0
    n = 500
    t = np.arange(n) / fs
    sig = np.sin(2.0 * np.pi * 80.25 * t)

    spec_base = compute_fft_spectrum(sig, sampling_rate_hz=fs, window="hann")
    spec_pad = compute_fft_spectrum(sig, sampling_rate_hz=fs, window="hann", n_fft=4096)

    assert spec_pad.frequency_resolution == pytest.approx(spec_base.frequency_resolution)
    assert spec_pad.bin_spacing == pytest.approx(fs / 4096)
    assert spec_pad.bin_spacing < spec_base.bin_spacing


def test_pipeline_unknown_sampling_rate_never_invents_hz() -> None:
    sig = np.sin(2.0 * np.pi * 0.1 * np.arange(512))
    ds = SignalDataset.from_array(sig, sampling_rate_hz=None)
    assert ds.sampling_rate_hz is None
    assert ds.duration_s is None

    out = _run_full_pipeline(ds, nperseg=128)
    assert out["spec"].frequency_unit == "cycles/sample"
    assert out["psd"].frequency_unit == "cycles/sample"
    assert out["stft"].frequency_unit == "cycles/sample"
    assert out["stft"].time_unit == "samples"
    assert out["feats"].frequency_unit == "cycles/sample"
    assert out["feats"].duration_s is None


def test_edge_cases_short_odd_non_power_of_two_and_multiple_sample_rates() -> None:
    # Very short valid signal (length 2)
    ds_short = SignalDataset.from_array([1.0, -1.0], sampling_rate_hz=10.0)
    out_short = _run_full_pipeline(ds_short, nperseg=2)
    assert out_short["spec"].frequencies.size == 2
    assert out_short["feats"].sample_count == 2

    # Non-power-of-two odd length & different sample rates
    for fs in (250.0, 44100.0):
        n = 333
        t = np.arange(n) / fs
        f0 = fs / 10.0
        sig = np.cos(2.0 * np.pi * f0 * t)
        ds = SignalDataset.from_array(sig, sampling_rate_hz=fs)
        out = _run_full_pipeline(ds, nperseg=111)
        assert abs(out["feats"].dominant_frequency - f0) <= (fs / n)

    # Small and large finite amplitudes
    small_sig = 1e-12 * np.cos(2.0 * np.pi * 20.0 * np.arange(200) / 200.0)
    feats_small = extract_features(small_sig, sampling_rate_hz=200.0)
    assert feats_small.rms == pytest.approx(1e-12 / np.sqrt(2.0), rel=1e-5)

    large_sig = 1e6 * np.cos(2.0 * np.pi * 20.0 * np.arange(200) / 200.0)
    feats_large = extract_features(large_sig, sampling_rate_hz=200.0)
    assert feats_large.rms == pytest.approx(1e6 / np.sqrt(2.0), rel=1e-5)


def test_integration_error_propagation_on_invalid_inputs(tmp_path: Path) -> None:
    # Non-finite values rejected by loader and signal functions
    bad_path = tmp_path / "bad.npy"
    np.save(bad_path, np.array([1.0, np.nan, 2.0, 3.0]))
    with pytest.raises(InvalidSignalDataError, match="non-finite"):
        load_signal(bad_path)

    # Allowed NaN stays explicit and fails cleanly when passed to FFT
    ds_nan = load_signal(bad_path, nan_policy="allow")
    with pytest.raises(ValueError, match="non-finite"):
        compute_fft_spectrum(ds_nan.samples, sampling_rate_hz=100.0)

    # Invalid channel selection
    ds_multi = SignalDataset.from_array(np.ones((2, 16)), sampling_rate_hz=16.0)
    with pytest.raises(InvalidSignalDataError):
        ds_multi.select_channel(True)  # type: ignore[arg-type]

    # Incompatible precomputed spectrum metadata
    spec = compute_fft_spectrum(np.sin(np.arange(32)), sampling_rate_hz=100.0)
    with pytest.raises(ValueError, match="conflicts"):
        extract_spectral_features(np.zeros(32), sampling_rate_hz=200.0, spectrum=spec)
