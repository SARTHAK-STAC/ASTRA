# ASTRA v0.4 — Folding Differential Validation

## Reference Environment
- **Reference package**: `sigpyproc==2.0.0` (WSL Ubuntu 24.04, Python 3.12.3, `~/astra-validation/.venv`)
- **Reference source inspected**: `sigpyproc.kernels.folding.fold`
- **Other tools**: PSRCHIVE is not installed in the validation environment.
- **ASTRA module validated**: `astra/astronomy/folding.py` (`compute_pulse_phase`, `compute_phase_bins`, `fold_product`)

## Mathematical Conventions Comparison

| Property | ASTRA v0.4 | `sigpyproc 2.0.0` (`kernels.folding.fold`) | Compatibility |
|---|---|---|---|
| Phase origin / rounding | `floor(phase * n_bin)` | `abs(int(phase * n_bin + 0.5)) % n_bin` | Equivalent with `+0.5 * P / n_bin` offset |
| Phase precision | `float64` | `float32` (`f4`) Numba signature | Exact off bin boundaries; may differ on exact half-bin edges |
| Spin-down parameter | `p_dot` (`nu_dot = -p_dot / P^2`) | `accel` (line-of-sight acceleration, m/s²) | Not directly equivalent |
| Weighting | Independent `S`, `W`, `C` accumulators | Equal-weight sum + integer count | Compared with `normalization="sum"` and unit weights |
| Empty bins | `NaN` with `valid_mask=False` | `0.0` with `count=0` | Documented difference |

## Differential Results (`p_dot = 0`, `accel = 0`, unit weights, `normalization = "sum"`)

| Case | Shape (ASTRA vs `sigpyproc`) | Total Count Diff | Max Sum Error | Notes |
|---|---|---:|---:|---|
| `p0.05_nb16_single` | `(1, 16)` vs `(1, 16)` | `0 / 1000` | `0.000e+00` | Exact match |
| `p0.037_nb32_single` | `(1, 32)` vs `(1, 32)` | `0 / 2000` | `0.000e+00` | Exact match |
| `p0.023_nb10_sub4` | `(4, 10)` vs `(4, 10)` | `0 / 400` | `0.000e+00` | Exact match |
| `p0.02_nb10_sub4` | `(4, 10)` vs `(4, 10)` | `54 / 400` | `2.750e+02` | Degenerate exact half-bin boundary (`tsamp/P * n_bin = 0.5`): `float32` vs `float64` rounding flip |

## Limitations & Verdicts
- **Constant-period folding (`p_dot = 0`, `accel = 0`, non-degenerate bin boundaries)**: **PASS** (exact `0.000e+00` error and `0` count discrepancy across single and multi-subint cases).
- **Half-bin degenerate boundaries**: **PARTIAL** — documented precision difference between ASTRA (`float64`) and `sigpyproc.kernels.folding.fold` (`float32`).
- **Nonzero `p_dot`, arbitrary `weight_sum`, `NaN` empty bins, and `zero_mean_unit_peak` normalization**: **NOT VALIDATED** against an external reference (no mathematically equivalent implementation installed in the validation environment). Verified only against ASTRA's deterministic unit tests.
