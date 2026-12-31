"""End-to-end integration and reproducibility tests for ASTRA v0.1."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from astra.ingestion import load_signal
from astra.signal import (
    compute_fft_spectrum,
    compute_spectrogram,
    extract_features,
    find_spectral_peaks,
)
from scripts.generate_test_signal import generate_synthetic_signals, save_sample_datasets


def test_generator_is_deterministic_with_fixed_seed() -> None:
    t1, sigs1, _ = generate_synthetic_signals(
        sampling_rate_hz=1000.0,
        duration_s=2.0,
        amplitude=1.0,
        noise_std=0.3,
        seed=42,
    )
    t2, sigs2, _ = generate_synthetic_signals(
        sampling_rate_hz=1000.0,
        duration_s=2.0,
        amplitude=1.0,
        noise_std=0.3,
        seed=42,
    )
    np.testing.assert_array_equal(t1, t2)
    assert set(sigs1.keys()) == set(sigs2.keys())
    for name in sigs1:
        np.testing.assert_array_equal(sigs1[name], sigs2[name])


def test_end_to_end_pipeline_across_saved_formats(tmp_path: Path) -> None:
    save_sample_datasets(tmp_path, sampling_rate_hz=1000.0, duration_s=2.0, seed=42)

    # NPZ -> FFT peak detection (50 Hz and 120 Hz)
    npz_ds = load_signal(tmp_path / "synthetic_test_signals.npz", key="dual_tone_50_120hz")
    assert npz_ds.sampling_rate_hz == pytest.approx(1000.0)
    spec = compute_fft_spectrum(npz_ds.samples, sampling_rate_hz=npz_ds.sampling_rate_hz)
    peaks = find_spectral_peaks(spec, max_peaks=2, min_height=0.2)
    freqs = sorted(p.frequency for p in peaks)
    assert freqs[0] == pytest.approx(50.0, abs=0.5)
    assert freqs[1] == pytest.approx(120.0, abs=0.5)

    # CSV -> Features
    csv_ds = load_signal(
        tmp_path / "synthetic_dual_tone.csv",
        signal_columns="dual_tone_50_120hz",
        time_column="time_s",
    )
    feats = extract_features(csv_ds.samples, sampling_rate_hz=csv_ds.sampling_rate_hz)
    assert feats.dominant_frequency == pytest.approx(50.0, abs=0.5)

    # NPY -> Spectrogram (caller supplies sampling rate because NPY has none)
    npy_ds = load_signal(tmp_path / "synthetic_chirp.npy", sampling_rate_hz=1000.0)
    stft = compute_spectrogram(npy_ds.samples, sampling_rate_hz=npy_ds.sampling_rate_hz)
    assert stft.magnitude.shape[0] == 129
    assert stft.magnitude.shape[1] > 1

    # HDF5 -> Feature extraction
    h5_ds = load_signal(tmp_path / "synthetic_pulse_train.h5", dataset_path="signal")
    assert h5_ds.sampling_rate_hz == pytest.approx(1000.0)
    h5_feats = extract_features(h5_ds.samples, sampling_rate_hz=h5_ds.sampling_rate_hz)
    assert h5_feats.peak_to_rms_ratio is not None
    assert h5_feats.peak_to_rms_ratio > 2.5

    # FITS -> FFT peak detection on noisy dual tone
    fits_ds = load_signal(tmp_path / "synthetic_noisy_dual_tone.fits")
    assert fits_ds.sampling_rate_hz == pytest.approx(1000.0)
    fits_spec = compute_fft_spectrum(fits_ds.samples, sampling_rate_hz=fits_ds.sampling_rate_hz)
    fits_peaks = find_spectral_peaks(fits_spec, max_peaks=2, min_height=0.2)
    fits_freqs = sorted(p.frequency for p in fits_peaks)
    assert fits_freqs[0] == pytest.approx(50.0, abs=1.0)
    assert fits_freqs[1] == pytest.approx(120.0, abs=1.0)
