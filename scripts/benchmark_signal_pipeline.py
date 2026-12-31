"""Reproducible performance and memory benchmark for the ASTRA v0.1 signal pipeline.

Measures each stage independently across configurable signal sizes:
- SignalDataset creation (from_array)
- Repeated SignalDataset.samples property access (defensive-copy overhead)
- FFT single-sided amplitude spectrum
- Welch PSD estimation
- STFT spectrogram
- Feature extraction (time-domain + spectral)
- Complete end-to-end pipeline

Memory usage is measured via Python's stdlib ``tracemalloc`` (tracks Python/NumPy
allocations managed via Python's allocator; C-level FFT buffers allocated
outside tracemalloc may not be fully captured).

Results are hardware- and runtime-dependent and must NOT be treated as
universal performance guarantees.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import scipy

# Ensure repository root is importable when executed directly as a script
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from astra.ingestion import SignalDataset
from astra.signal import (
    compute_fft_spectrum,
    compute_psd_welch,
    compute_spectrogram,
    extract_features,
)

DEFAULT_SIZES: tuple[int, ...] = (10_000, 100_000, 1_000_000)


def _measure_stage(fn: Any) -> tuple[float, int, Any]:
    """Measure wall-clock time (ms) and tracemalloc peak bytes for a single callable."""
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        result = fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return elapsed_ms, int(peak_bytes), result


def benchmark_size(
    n_samples: int,
    *,
    sampling_rate_hz: float = 1000.0,
    seed: int = 42,
    sample_access_repeats: int = 20,
    nperseg: int = 1024,
) -> dict[str, Any]:
    """Benchmark the ASTRA v0.1 pipeline for a single deterministic signal size."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float64) / sampling_rate_hz
    raw = (
        np.sin(2.0 * np.pi * 50.0 * t)
        + 0.7 * np.sin(2.0 * np.pi * 120.0 * t)
        + rng.normal(0.0, 0.3, size=n_samples)
    )

    eff_nperseg = min(nperseg, n_samples)

    stages: dict[str, dict[str, float]] = {}

    t_ds, mem_ds, ds = _measure_stage(
        lambda: SignalDataset.from_array(raw, sampling_rate_hz=sampling_rate_hz)
    )
    stages["dataset_creation"] = {"time_ms": round(t_ds, 3), "peak_mib": round(mem_ds / (1024**2), 3)}

    def _repeated_access() -> float:
        checksum = 0.0
        for _ in range(sample_access_repeats):
            arr = ds.samples
            checksum += float(arr[0])
        return checksum

    t_access, mem_access, _ = _measure_stage(_repeated_access)
    stages["samples_property_access_total"] = {
        "time_ms": round(t_access, 3),
        "per_access_ms": round(t_access / sample_access_repeats, 4),
        "peak_mib": round(mem_access / (1024**2), 3),
        "repeats": float(sample_access_repeats),
    }

    t_fft, mem_fft, _ = _measure_stage(
        lambda: compute_fft_spectrum(ds.samples, sampling_rate_hz=sampling_rate_hz, window="hann")
    )
    stages["fft_spectrum"] = {"time_ms": round(t_fft, 3), "peak_mib": round(mem_fft / (1024**2), 3)}

    t_psd, mem_psd, _ = _measure_stage(
        lambda: compute_psd_welch(ds.samples, sampling_rate_hz=sampling_rate_hz, nperseg=eff_nperseg)
    )
    stages["welch_psd"] = {"time_ms": round(t_psd, 3), "peak_mib": round(mem_psd / (1024**2), 3)}

    t_stft, mem_stft, _ = _measure_stage(
        lambda: compute_spectrogram(ds.samples, sampling_rate_hz=sampling_rate_hz, nperseg=eff_nperseg)
    )
    stages["stft_spectrogram"] = {"time_ms": round(t_stft, 3), "peak_mib": round(mem_stft / (1024**2), 3)}

    t_feat, mem_feat, _ = _measure_stage(
        lambda: extract_features(ds.samples, sampling_rate_hz=sampling_rate_hz, window="hann")
    )
    stages["feature_extraction"] = {"time_ms": round(t_feat, 3), "peak_mib": round(mem_feat / (1024**2), 3)}

    def _full_pipeline() -> None:
        s = SignalDataset.from_array(raw, sampling_rate_hz=sampling_rate_hz)
        x = s.samples
        compute_fft_spectrum(x, sampling_rate_hz=sampling_rate_hz, window="hann")
        compute_psd_welch(x, sampling_rate_hz=sampling_rate_hz, nperseg=eff_nperseg)
        compute_spectrogram(x, sampling_rate_hz=sampling_rate_hz, nperseg=eff_nperseg)
        extract_features(x, sampling_rate_hz=sampling_rate_hz, window="hann")

    t_full, mem_full, _ = _measure_stage(_full_pipeline)
    stages["full_pipeline"] = {"time_ms": round(t_full, 3), "peak_mib": round(mem_full / (1024**2), 3)}

    return {
        "n_samples": int(n_samples),
        "raw_array_mib": round(raw.nbytes / (1024**2), 3),
        "sampling_rate_hz": float(sampling_rate_hz),
        "nperseg": int(eff_nperseg),
        "stages": stages,
    }


def run_benchmarks(
    sizes: tuple[int, ...] = DEFAULT_SIZES,
    *,
    sampling_rate_hz: float = 1000.0,
    seed: int = 42,
    sample_access_repeats: int = 20,
    nperseg: int = 1024,
) -> dict[str, Any]:
    """Run benchmarks across all configured sizes and collect environment metadata."""
    results = [
        benchmark_size(
            size,
            sampling_rate_hz=sampling_rate_hz,
            seed=seed,
            sample_access_repeats=sample_access_repeats,
            nperseg=nperseg,
        )
        for size in sizes
    ]
    return {
        "environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "platform": platform.platform(),
        },
        "config": {
            "seed": int(seed),
            "sampling_rate_hz": float(sampling_rate_hz),
            "nperseg": int(nperseg),
            "sample_access_repeats": int(sample_access_repeats),
            "memory_methodology": "stdlib tracemalloc (peak Python-traced allocations)",
        },
        "results": results,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark the ASTRA v0.1 scientific signal pipeline."
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_SIZES),
        help="Signal lengths (sample counts) to benchmark.",
    )
    parser.add_argument("--fs", type=float, default=1000.0, help="Sampling rate in Hz.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--nperseg", type=int, default=1024, help="Segment length for Welch/STFT.")
    parser.add_argument(
        "--access-repeats",
        type=int,
        default=20,
        help="Repeated SignalDataset.samples accesses to measure defensive-copy overhead.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write full benchmark JSON report.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report = run_benchmarks(
        tuple(args.sizes),
        sampling_rate_hz=args.fs,
        seed=args.seed,
        sample_access_repeats=args.access_repeats,
        nperseg=args.nperseg,
    )

    env = report["environment"]
    print(
        f"Environment: Python {env['python_version']} | NumPy {env['numpy_version']} | "
        f"SciPy {env['scipy_version']} | {env['platform']}"
    )
    print(f"Memory method: {report['config']['memory_methodology']}\n")

    for entry in report["results"]:
        print(f"--- n_samples={entry['n_samples']:,} ({entry['raw_array_mib']:.3f} MiB float64) ---")
        for stage_name, metrics in entry["stages"].items():
            extra = ""
            if "per_access_ms" in metrics:
                extra = f" ({metrics['per_access_ms']:.4f} ms/access x {int(metrics['repeats'])})"
            print(f"  {stage_name:<30} {metrics['time_ms']:>9.3f} ms | peak {metrics['peak_mib']:>8.3f} MiB{extra}")
        print()

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
