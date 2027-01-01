# ASTRA — Scientific Signal Processing Engine (v0.1)

**ASTRA (Autonomous Signal Tracking and Research Observatory)** is a software-only astronomical research platform designed to analyze radio-frequency and time-series signals with strict scientific reproducibility.

## Current development stage

**Milestone: v0.2 — Stage 2 Scientific Analysis API**

ASTRA now includes the modular v0.1 scientific signal-processing engine (`astra/`) and the v0.2 FastAPI backend (`backend/app/`) with dataset management, analysis endpoints (preview, FFT, peaks, Welch PSD, STFT, features), resource limits, and persistent analysis provenance. It does **not** yet include a React frontend, ML inference, pulsar dedispersion/folding, PSRFITS/filterbank ingestion, or hardware integration.

> [!NOTE]
> All files in `datasets/samples/` are deterministic **synthetic engineering test signals**. They are **not** real astronomical observations and must never be presented as detections or discoveries.

## Project architecture

```text
ASTRA/
├── astra/
│   ├── __init__.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   └── loader.py          # Scientific data loader (CSV, NPY, NPZ, HDF5, FITS)
│   ├── signal/
│   │   ├── __init__.py
│   │   ├── spectrum.py        # Single-sided FFT amplitude spectrum & Welch PSD
│   │   ├── spectrogram.py     # STFT time-frequency analysis
│   │   └── features.py        # Time-domain and spectral feature extraction
│   ├── astronomy/             # Reserved for future astronomical modules
│   ├── intelligence/          # Reserved for future ML/AI modules
│   ├── sonification/          # Reserved for future audio sonification modules
│   └── visualization/         # Reserved for future plotting helpers
├── datasets/
│   ├── raw/
│   ├── processed/
│   └── samples/               # Generated synthetic test waveforms
├── docs/
│   ├── architecture.md
│   ├── signal_processing.md
│   └── supported_formats.md
├── experiments/
├── research/
│   └── notebooks/
├── scripts/
│   └── generate_test_signal.py
├── tests/
│   ├── test_loader.py
│   ├── test_spectrum.py
│   ├── test_spectrogram.py
│   ├── test_features.py
│   └── test_signal.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Installation (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Usage

### 1. Generate synthetic test signals

```powershell
.\.venv\Scripts\python.exe scripts/generate_test_signal.py --fs 1000 --duration 2.0 --amplitude 1.0 --noise-std 0.3 --seed 42
```

This creates deterministic synthetic files under `datasets/samples/` (`synthetic_test_signals.npz`, `synthetic_dual_tone.csv`, `synthetic_chirp.npy`, `synthetic_pulse_train.h5`, `synthetic_noisy_dual_tone.fits`, and `manifest.json`).

### 2. Load a signal and run FFT analysis

```python
from astra.ingestion import load_signal
from astra.signal import compute_fft_spectrum, compute_psd_welch, find_spectral_peaks

ds = load_signal("datasets/samples/synthetic_test_signals.npz", key="dual_tone_50_120hz")
spec = compute_fft_spectrum(ds.samples, sampling_rate_hz=ds.sampling_rate_hz, window="hann")
peaks = find_spectral_peaks(spec, max_peaks=2, min_height=0.2)

for peak in peaks:
    print(f"{peak.frequency:.2f} {peak.frequency_unit}: amplitude={peak.amplitude:.3f}")

psd = compute_psd_welch(ds.samples, sampling_rate_hz=ds.sampling_rate_hz, nperseg=512)
print(f"PSD unit: {psd.psd_unit}")
```

### 3. Generate a spectrogram (STFT)

```python
from astra.ingestion import load_signal
from astra.signal import compute_spectrogram

ds = load_signal("datasets/samples/synthetic_chirp.npy", sampling_rate_hz=1000.0)
stft = compute_spectrogram(ds.samples, sampling_rate_hz=ds.sampling_rate_hz, nperseg=256, noverlap=128)
print(stft.magnitude.shape, stft.frequency_unit, stft.time_unit)
```

### 4. Extract signal features

```python
from astra.ingestion import load_signal
from astra.signal import extract_features

ds = load_signal("datasets/samples/synthetic_dual_tone.csv", signal_columns="dual_tone_50_120hz", time_column="time_s")
features = extract_features(ds.samples, sampling_rate_hz=ds.sampling_rate_hz)
print(features.to_dict())
```

### 5. Run automated tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### 6. Start the FastAPI scientific analysis server

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:create_app --factory --app-dir backend --host 127.0.0.1
```

## Documentation

- [API reference & provenance](docs/api.md)
- [Architecture overview](docs/architecture.md)
- [Signal processing mathematics](docs/signal_processing.md)
- [Supported file formats](docs/supported_formats.md)
- [Integrated validation](docs/integrated_validation.md)
- [Benchmarking](docs/benchmarking.md)

## Current limitations

- Only real-valued 1D/2D numerical arrays are supported (complex I/Q baseband streams are deferred to a future milestone).
- FITS table HDUs (`BinTableHDU` / `TableHDU`) are rejected in v0.1; only numeric image/array HDUs are loaded.
- Signals with non-uniform sampling intervals cannot be analyzed directly with FFT/STFT without prior resampling.
- Non-finite values (`NaN`, `Inf`) raise validation errors by default; imputation or masking is left explicit to the caller.
- No web API, frontend UI, ML inference, or real-time streaming is implemented yet.
