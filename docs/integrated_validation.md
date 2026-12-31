# Integrated Scientific Validation

This document describes the end-to-end validation suite in [tests/test_pipeline_integration.py](file:///c:/projects/ASTRA/tests/test_pipeline_integration.py) for ASTRA v0.1.

## 1. Pipeline under test

All integration tests exercise the real public API without mocks:

```text
Synthetic generation / file loading
  -> SignalDataset
  -> compute_fft_spectrum() / find_spectral_peaks()
  -> compute_psd_welch()
  -> compute_spectrogram()
  -> extract_features() / extract_spectral_features(spectrum=...)
```

> [!NOTE]
> All test waveforms are deterministic **synthetic engineering test signals** generated with fixed seeds. They are **not** real astronomical observations.

## 2. Synthetic signal scenarios

| Signal | Parameters | Verified properties |
| --- | --- | --- |
| Single-frequency sinusoid | 50 Hz, amplitude 1.0, 2 s @ 1000 Hz | FFT, PSD, STFT, and feature dominant frequency match 50 Hz; RMS ≈ `1/sqrt(2)`; discrete energy ≈ `N * 0.5`; spectral flatness < 0.05 |
| Dual-tone (clean & noisy) | 50 Hz (1.0) + 120 Hz (0.7), Gaussian noise σ=0.25 | FFT detects both peaks; Welch PSD exceeds 10× / 5× median floor at 50 Hz / 120 Hz |
| Linear chirp | 20 Hz → 250 Hz over 2 s | STFT ridge frequency increases monotonically and tracks expected instantaneous frequency within ±15 Hz |
| Periodic pulse train | Gaussian pulses, period 0.4 s | High crest factor (`peak_to_rms_ratio > 2.5`) and peak amplitude ≈ 1.0 |
| White Gaussian noise | σ = 1.5, 16,384 samples | Mean ≈ 0, std ≈ σ, high spectral flatness (> 0.45), integrated Welch PSD ≈ σ² (no predetermined dominant frequency asserted) |
| Zero-valued signal | 512 zeros | Empty peaks list, zero RMS/energy, `None` for crest factor and spectral descriptors, zero STFT matrix |
| Constant DC signal | 256 samples of 3.25 | Mean = 3.25, std = 0, crest factor = 1.0, no AC peaks when `remove_mean=True, exclude_dc=True` |

## 3. Cross-method distinctions and tolerances

- **FFT amplitude spectrum** (`compute_fft_spectrum`): single-sided coherent-gain scaling (`1 / sum(w)`, interior positive bins doubled). Peak tolerance for bin-aligned tones is one Rayleigh bin (`fs / N`).
- **Welch PSD** (`compute_psd_welch`): density scaling (`unit^2 / Hz` or `unit^2 / (cycles/sample)`). Peak tolerance is one segment bin (`fs / nperseg`). Integrating PSD over `[0, fs/2]` approximates signal variance for broadband noise (tolerance ±10% due to finite-sample variance).
- **STFT spectrogram** (`compute_spectrogram`): explicit SciPy `scaling="spectrum"` without single-sided interior doubling. Frame magnitudes are therefore **not** assumed equal to calibrated single-sided FFT peak amplitudes.
- **Zero padding**: refines `bin_spacing = fs / n_fft` while leaving physical Rayleigh resolution `frequency_resolution = fs / n_samples` unchanged.

## 4. Known limitations

- Real-valued 1D/2D arrays only (no complex I/Q streams yet).
- No automated astrophysical unit calibration or real observatory ingestion yet.
