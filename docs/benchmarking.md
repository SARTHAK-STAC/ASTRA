# Pipeline Benchmarking

ASTRA includes a reproducible benchmark script at [scripts/benchmark_signal_pipeline.py](file:///c:/projects/ASTRA/scripts/benchmark_signal_pipeline.py).

## Running benchmarks

```powershell
.\.venv\Scripts\python.exe scripts/benchmark_signal_pipeline.py
```

Optional flags:

```powershell
.\.venv\Scripts\python.exe scripts/benchmark_signal_pipeline.py --sizes 10000 100000 1000000 --fs 1000 --seed 42 --nperseg 1024 --access-repeats 20 --json-out experiments/benchmark_v01.json
```

## Measured stages

For each configured signal size, the script times and records peak Python-traced memory (`tracemalloc`) for:

1. `dataset_creation` — `SignalDataset.from_array()`
2. `samples_property_access_total` — repeated `ds.samples` reads (quantifies defensive-copy overhead)
3. `fft_spectrum` — `compute_fft_spectrum()`
4. `welch_psd` — `compute_psd_welch()`
5. `stft_spectrogram` — `compute_spectrogram()`
6. `feature_extraction` — `extract_features()`
7. `full_pipeline` — sequential execution of all stages from a fresh `SignalDataset`

## Methodology & interpretation

- Memory figures use Python's stdlib `tracemalloc`, which tracks Python-managed allocations (including NumPy array buffers allocated through Python) and may under-report transient allocations performed inside compiled C/Fortran routines.
- Benchmark timings are **hardware-, OS-, BLAS-, and Python-version-dependent**. They are recorded for regression tracking and architectural evaluation only, never as universal performance guarantees.
- No arbitrary machine-dependent performance thresholds are enforced in normal CI tests.

## Defensive-copy behavior of `SignalDataset.samples`

Because `SignalDataset.samples` returns a fresh read-only copy on every property access to prevent callers from mutating internal state via `setflags(write=True)`, calling `ds.samples` repeatedly on very large arrays (e.g., 1,000,000 float64 samples ≈ 7.63 MiB) allocates a new buffer on each access.

**Recommendation for callers**: bind `x = ds.samples` once per analysis pass (as `_full_pipeline()` does) rather than re-reading `ds.samples` inside tight loops.

**Potential future improvement (deferred)**: expose an explicitly named read-only view or immutable memory-backed buffer for trusted internal callers when zero-copy multi-stage analysis on multi-gigabyte datasets becomes necessary.
