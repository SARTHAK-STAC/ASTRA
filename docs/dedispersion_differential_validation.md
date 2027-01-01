# ASTRA v0.4 — Dedispersion Differential Validation

## Reference Environment
- **Reference package**: `sigpyproc==2.0.0` (WSL Ubuntu 24.04, Python 3.12.3, `~/astra-validation/.venv`)
- **Reference source files inspected**:
  - `sigpyproc.core.dispersion` (`DM_CONSTANT_LK`, `compute_dmdelays`, `align_delays`)
  - `sigpyproc.kernels.dedispersion` (`dedisperse`, `dedisperse_many`)
- **ASTRA modules validated**:
  - `astra/astronomy/dedispersion.py` (`compute_dispersion_delays_s`, `compute_integer_shifts`, `dedisperse_array`, `dedisperse_observation`)

## Mathematical Conventions Comparison

| Property | ASTRA v0.4 | `sigpyproc 2.0.0` | Status |
|---|---|---|---|
| Dispersion constant | `4148.808` (`DEFAULT_DISPERSION_CONSTANT`) | `4148.808` (`DM_CONSTANT_LK`) | Exact match |
| Delay equation | `K_DM * DM * (f^-2 - f_ref^-2)` | `DM * DM_CONSTANT_LK * (f^-2 - f_ref^-2)` | Exact match |
| Rounding rule | `np.rint(delays / tsamp).astype(int64)` | `np.rint(delays / tsamp).astype(int32)` | Exact match |
| Infinite `ref_freq` | Supported explicitly (`float("inf")`) | Not supported (`ref_freq` must be finite) | Documented extension |
| Channel reduction | Weighted mean `sum(w_c * x_c) / sum(w_c)` (`float64`) | Unweighted raw sum (`float64` acc → `float32` out) | Matched as `ASTRA * n_chan` |
| Static 2D `DAT_WTS` | Collapses identical rows; rejects time-varying rows | Optional weight multiplication | Preserved separately |

## Synthetic Differential Results

| Case | Channel Shift Max Diff | Output Shape (ASTRA vs `sigpyproc`) | Max Abs Error (`ASTRA*n_chan` vs `sigpyproc`) | Verdict |
|---|---:|---|---:|---|
| `desc_8ch_dm0` | 0 | `(128,)` vs `(128,)` | `3.278e-07` | PASS |
| `desc_8ch_dm2.64` | 0 | `(128,)` vs `(128,)` | `2.384e-07` | PASS |
| `asc_16ch_dm10` | 0 | `(128,)` vs `(128,)` | `4.739e-07` | PASS |
| `desc_32ch_dm25_parkes_tsamp` | 0 | `(128,)` vs `(128,)` | `4.387e-07` | PASS |
| `desc_16ch_midref_neg_pos` | 0 | `(128,)` vs `(128,)` | `4.321e-07` | PASS |
| `asc_16ch_midref_neg_pos` | 0 | `(128,)` vs `(128,)` | `4.321e-07` | PASS |

*Note*: Observed absolute differences (`<= 4.739e-07`) match `float32` output quantization of `sigpyproc.kernels.dedispersion.dedisperse`.

## Real Parkes Observation (`PDFB4_Search_J0437-4715.sf`)
- **Archive**: NASA HEASARC FITS Support Office PSRFITS Registry
- **SHA-256**: `b3534d8d2dc522636e27b90126517ee564a1fb98752a19ba7b65b38c25f8c11d` (verified before use)
- **Header DM**: `None` (missing in file — never assumed zero)
- **Trial DM**: `2.64476 pc cm^-3` (explicitly supplied trial parameter)
- **SUBINT 0 comparison (`4096` samples, `512` channels)**:
  - Shape: `4073` vs `4073` (exact match, `23` tail samples trimmed for dispersion delay)
  - Max abs error: `6.248e-02` on summed values `~1.58e6`
  - **Max relative error**: `3.947e-08` (`float32` precision floor)
  - **Verdict**: **PASS**

## Production Fix Found During Validation
- `PDFB4_Search_J0437-4715.sf` stores `DAT_WTS` as a `(40, 512)` array where all 40 rows are identical (`1.0`).
- Updated `dedisperse_observation()` in `astra/astronomy/dedispersion.py` to collapse 2D `channel_weights` to `w[0]` only when every row is identical, while continuing to reject genuinely time-varying 2D weights with `StructuralValidationError`.
- Added regression test `test_dedisperse_observation_constant_2d_weights_vs_varying` in `tests/test_astronomy_dedispersion.py`.

## Overall Verdict
- **PASS** for integer-sample incoherent dedispersion (ascending/descending grids, positive/zero/negative shifts, finite highest-channel and mid-band references, real Parkes SUBINT 0).
- **NOT VALIDATED** against an external reference for infinite-frequency reference and non-unit weighted reductions (no equivalent in `sigpyproc.kernels.dedispersion.dedisperse`).
