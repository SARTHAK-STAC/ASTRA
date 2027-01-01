# ASTRA v0.3 — Stage 4C: Real Observatory Data Validation

## 1. Real observation provenance

| Field | Value |
| --- | --- |
| **Archive** | NASA HEASARC / FITS Support Office PSRFITS Registry |
| **Official URL** | `https://fits.gsfc.nasa.gov/registry/psrfits/PDFB4_Search_J0437-4715.sf` |
| **Metadata note URL** | `https://fits.gsfc.nasa.gov/registry/psrfits/PDFB4_Search_J0437-4715.txt` |
| **Original filename** | `PDFB4_Search_J0437-4715.sf` |
| **File size** | `21,415,680` bytes (~20.4 MiB) |
| **SHA-256** | `b3534d8d2dc522636e27b90126517ee564a1fb98752a19ba7b65b38c25f8c11d` |
| **Target pulsar** | `J0437-4715` |
| **Telescope / Receiver / Backend** | `PARKES` / `MULTI` / `PDFB4` (`PROJID='P456'`, `BECONFIG='srch_256_512'`) |
| **Observation date** | `2014-03-14T05:42:39` (`STT_IMJD=56730`, `STT_SMJD=20569`, `STT_OFFS=0.999999995343387`) |
| **Format & mode** | PSRFITS `HDRVER=5.3`, `OBS_MODE='SEARCH'`, `NBITS=2`, `POL_TYPE='AA+BB'` |
| **Storage location** | `~/astra-validation/real_data/PDFB4_Search_J0437-4715.sf` (NOT committed to Git) |

## 2. Production defect caught by real data (and fixed)

- **`astra/astronomy/models.py` (`ObservationDataset.__post_init__`)**:
  - *Defect*: Validated `subint_durations_s.size == self.shape[0]` in **both** search and fold modes. For `PDFB4_Search_J0437-4715.sf`, `n_subint = 40` while search-mode `shape[0] = n_time = 40 * 4096 = 163,840`, causing a false `StructuralValidationError`.
  - *Fix*: Restrict `d.size == self.shape[0]` strictly to `ObservationMode.FOLD`; in `SEARCH` mode require a non-empty 1D array.
  - *Regression test*: Added `test_search_mode_accepts_subint_durations_shorter_than_ntime` in [tests/test_astronomy_model.py](file:///c:/projects/ASTRA/tests/test_astronomy_model.py).

## 3. Header & metadata comparison (ASTRA vs. `sigpyproc 2.0.0`)

| Quantity | ASTRA `PsrfitsReader` | `sigpyproc 2.0.0` `PFITSReader` | Agreement |
| --- | --- | --- | :---: |
| `n_samples` (`n_time`) | `163840` | `163840` | Exact |
| `n_chan` | `512` | `512` | Exact |
| `n_if` / `n_pol` | `1` / `1` (`AA+BB`) | `nifs=1` | Exact |
| `nbits` | `2` | `2` | Exact |
| `tstart` (MJD) | `56730.238078703704` | `56730.238078703704` | Exact |
| `tsamp` (s) | `9.6e-05` | `9.6e-05` | Exact |
| Freq first / last (MHz) | `1496.5` / `1241.0` (descending) | `1496.5` / `1241.0` (`foff=-0.5`) | Exact |

*Notes*: `SUBINT["DM"]` in the file is `'*'` (non-numeric placeholder); ASTRA left `dispersion_measure=None` without fabricating a value. `ZERO_OFF=1.5` was correctly ignored for 2-bit data. `DAT_WTS` was uniformly `1.0`. `time_scale` was left `None` with diagnostic `missing_time_scale`.

## 4. Numerical block comparison (decoded & scaled values)

| Block | Sample range | `max_abs_err` | `mean_abs_err` | Result |
| --- | --- | ---: | ---: | :---: |
| `block_start` | `0..2048` | `0.000e+00` | `0.000e+00` | Exact match |
| `block_mid` (cross-SUBINT) | `3500..5548` | `0.000e+00` | `0.000e+00` | Exact match |
| `block_end` | `163328..163840` | `0.000e+00` | `0.000e+00` | Exact match |

## 5. Scientific sanity checks (`block_start`, 2048 × 512)

- **All finite**: `True` (no `NaN`/`Inf`).
- **Canonical shape / axes**: `(163840, 1, 1, 512)` with `('time', 'if', 'pol', 'chan')`.
- **Frequency order**: strictly descending `1496.5 MHz → 1241.0 MHz` (`subint_dep=False`).
- **Descriptive statistics**: `min = -14263.85`, `max = 16434.44`, `mean = 2783.23`, `std = 1010.20` (physically scaled via `DAT_SCL`/`DAT_OFFS`). No pulsar detection or discovery claim is made here.

## 6. Remaining limitations & unvalidated cases

- Real **SIGPROC `.fil`** public observation validation has not yet been performed.
- Real **PSRFITS fold-mode (`OBS_MODE='PSR'`)** validation against `PSRCHIVE` has not yet been performed.
- Multi-IF (`nifs > 1`) and full-Stokes (`IQUV`) real observations remain unvalidated.

## 7. Reproduction command

```powershell
wsl bash -lc "mkdir -p ~/astra-validation/real_data && cd ~/astra-validation/real_data && curl -sSL -O 'https://fits.gsfc.nasa.gov/registry/psrfits/PDFB4_Search_J0437-4715.sf' && sha256sum PDFB4_Search_J0437-4715.sf"
```
