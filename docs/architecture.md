# ASTRA v0.1 Architecture

ASTRA v0.1 separates file I/O, numerical computation, synthetic test generation, and verification tests so that the engine can be integrated cleanly into a future FastAPI backend or research notebook without coupling.

## Module responsibilities

| Layer | Module | Responsibility |
| --- | --- | --- |
| Ingestion | `astra/ingestion/loader.py` | Load CSV, NPY, NPZ, HDF5, and FITS files into immutable `SignalDataset` objects with explicit metadata extraction and validation. |
| Spectrum | `astra/signal/spectrum.py` | Single-sided real FFT amplitude spectrum, peak identification, and Welch power spectral density estimation. |
| Spectrogram | `astra/signal/spectrogram.py` | Short-Time Fourier Transform (STFT) returning time/frequency axes, magnitude matrix, and complex coefficients. |
| Features | `astra/signal/features.py` | Independent time-domain and spectral feature extraction with explicit discrete-time conventions. |
| Test data | `scripts/generate_test_signal.py` | Deterministic synthetic test waveforms for engineering verification. |

## Data flow

```mermaid
flowchart LR
    File["Input File (CSV/NPY/NPZ/HDF5/FITS)"] --> Loader["load_signal()"]
    Loader --> Dataset["SignalDataset (immutable float64)"]
    Dataset --> Channel["select_channel()"]
    Channel --> FFT["compute_fft_spectrum() / compute_psd_welch()"]
    Channel --> STFT["compute_spectrogram()"]
    Channel --> Features["extract_features()"]
```

## Reserved packages

The following directories are created as placeholders for future milestones and intentionally contain no stub APIs or fake outputs in v0.1:

- `astra/astronomy/`
- `astra/intelligence/`
- `astra/sonification/`
- `astra/visualization/`
