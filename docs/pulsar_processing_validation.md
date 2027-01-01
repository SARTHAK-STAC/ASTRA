# ASTRA v0.4 — Pulsar Processing Validation Plan

> **Status:** Design only (no validation results fabricated).

## 1. Synthetic validation suite (deterministic, CPU-only)

| Test case | Parameters | Expected verification |
| --- | --- | --- |
| Dispersed pulse injection | Single Gaussian pulse injected with known `DM`, `fch1`, `foff`, `tsamp` | Peak aligns across all channels after incoherent dedispersion within `±0.5` sample (integer rounding limit); peak SNR maximizes at injected `DM` |
| Ascending vs. descending frequencies | Same pulse with `foff > 0` and `foff < 0` | Identical dedispersed time series after accounting for channel index order |
| Zero DM (`DM = 0.0`) | Arbitrary pulse train | Dedispersion is an exact identity (`max_abs_err = 0.0`) |
| Known pulsar period folding | Periodic pulse train with known `P`, `t0`, `n_bin` | Folded profile recovers pulse at exact expected phase bin; `mean` normalization preserves true peak amplitude |
| Non-unit `DAT_WTS` + RFI channels | Weights `{0.0, 0.5, 2.0, 5.0}` + NaN/high-amplitude RFI in zero-weight channel | Zero-weight channel has zero effect on dedispersed/folded output; weighted mean matches exact manual calculation |
| Empty / under-sampled bins | Short observation with fewer samples than `n_bin` | Empty bins reported as `NaN` with `valid_mask=False`, zero division-by-zero errors |
| Streaming invariance | Full single-pass vs. chunked overlap-buffered dedispersion | Identical output (`max_abs_err == 0.0` for `float64` accumulation) |
| Boundary & invalid inputs | Negative `DM`, `P <= 0`, `n_bin < 2`, `tsamp = None`, fold-mode passed to dedispersion | Raises structured `ProcessingCompatibilityError` / `MetadataValidationError` |

## 2. Independent reference validation (WSL `~/astra-validation/.venv`)

- **Dedispersion**: Compare ASTRA's `dedisperse()` against **`sigpyproc 2.0.0`** (`Filterbank.dedisperse()` / `kernels.dedispersion`) on:
  1. Synthetic dispersed filterbank fixtures.
  2. Real Parkes **`PDFB4_Search_J0437-4715.sf`** (`DM = 2.64476 pc cm^-3` known catalog DM for PSR J0437-4715).
  - Account explicitly for dispersion constant choice (`4148.808` vs `1 / 2.41e-4 = 4149.3776`) when comparing sample shifts!
- **Folding**: Compare ASTRA's `fold()` against **`sigpyproc 2.0.0`** (`kernels.folding`) on deterministic periodic time series and on the dedispersed real Parkes J0437-4715 observation (`P ≈ 5.75745 ms`).
- **PSRCHIVE**: If later installed, cross-check folded subintegration profiles and timestamps against `vap`/`pdv`.

## 3. Metrics recorded

- Per-channel delay error (samples).
- Peak alignment offset (samples / phase bins).
- `max_abs_err` and `mean_abs_err` vs. reference implementation.
- Memory footprint (`tracemalloc` peak) and runtime across streaming block sizes.
