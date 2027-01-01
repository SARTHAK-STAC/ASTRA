# ASTRA v0.3 — Scientific Reference Validation Report (Stage 4)

> **Validation honesty notice:** This environment has no external network access and does not have `PSRCHIVE`, `SIGPROC`, `PRESTO`, `sigpyproc`, `blimpy`, or `your` installed. **Full independent cross-tool validation against real public telescope observations has NOT yet been completed in this environment.** This document records exactly what was checked locally, the verified defect discovered and fixed, scientific findings on `DAT_WTS` / timing / packing, and reproducible commands for external cross-validation.

## 1. Reference software availability

| Tool | Status in `.venv` / `PATH` | Version |
| --- | --- | --- |
| `astropy` | Installed | `8.0.3` |
| `numpy` | Installed | `2.6.0` |
| `scipy` | Installed | `1.18.1` |
| `PSRCHIVE` (`vap`, `pdv`, `psredit`) | **Not installed** | — |
| `SIGPROC` (`header`, `readfile`) | **Not installed** | — |
| `PRESTO` (`prepfold`) | **Not installed** | — |
| `sigpyproc` | **Not installed** | — |
| `blimpy` | **Not installed** | — |
| `your` | **Not installed** | — |

## 2. Recommended public datasets for external cross-validation

Because this environment is offline and large observational datasets are not committed to Git, run external cross-validation against small public archive files such as:

1. **SIGPROC `.fil`**: Breakthrough Listen / GBT public test filterbank files (or `sigpyproc` / `your` sample filterbank test files).
2. **PSRFITS search-mode**: Parkes / GBT / FAST public search-mode test files (e.g., `your` / PSRFITS standard examples).
3. **PSRFITS fold-mode**: Parkes / ATNF pulsar timing archives (e.g., `J0437-4715` public example archives from PSRCHIVE / Parkes Data Access Portal).

When running externally, record for each file: archive URL, telescope, observation ID, original filename, byte size, SHA-256 (`compute_file_sha256()`), and exact reference tool version.

## 3. External reproduction commands

Once reference tools are installed in a separate validation environment (do **not** add them as mandatory ASTRA runtime dependencies):

```powershell
# SIGPROC comparison (Linux/WSL/conda)
header <observation.fil>
python -c "import blimpy; wf = blimpy.Waterfall('<observation.fil>'); print(wf.header, wf.data.shape)"

# PSRFITS fold-mode comparison (PSRCHIVE)
vap -c "name,freq,bw,nchan,npol,nbin,nsub,dm,mjd,length" <archive.fits>
pdv -t -K <archive.fits> | head -n 40
```

Compare against ASTRA:

```powershell
.\.venv\Scripts\python.exe -c "
from astra.astronomy import SigprocFilterbankReader, PsrfitsReader
# Replace with SigprocFilterbankReader or PsrfitsReader as appropriate
with PsrfitsReader('<archive.fits>') as r:
    ds = r.inspect()
    print(ds.mode, ds.shape, ds.tstart_mjd, ds.freq_axis.order, ds.polarization)
"
```

## 4. Audit & findings from local inspection

### A. Verified defect fixed — `DM=0.0` falsy fallback (`psrfits.py`)
- **Problem**: `PsrfitsReader.inspect()` used `_header_float(sub_hdr, "DM") or _header_float(primary, "DM")`. Because `0.0` is falsy in Python, a legitimate `SUBINT["DM"] = 0.0` was silently overwritten by a nonzero `PRIMARY["DM"]`.
- **Fix**: Replaced with explicit `sub_dm if sub_dm is not None else pri_dm`.
- **Regression test**: `test_psrfits_preserves_explicit_zero_dm` in [tests/test_psrfits_reader.py](file:///c:/projects/ASTRA/tests/test_psrfits_reader.py).

### B. Special investigation: `DAT_WTS` semantics
In the PSRFITS specification (Hotan, van Straten & Manchester 2004):
1. **Stored values** (`DATA`): raw integers/floats encoded in `SUBINT`.
2. **Physical values**: `x_phys = DATA * DAT_SCL + DAT_OFFS`.
3. **Statistical channel weights** (`DAT_WTS`): non-negative weights (often `0.0` for RFI-zapped channels and `1.0` for valid channels, or inverse-variance weights) intended for **weighted averaging/summation** (`sum(w_c * x_c) / sum(w_c)`).

**Finalized `DAT_WTS` contract**: `PsrfitsReader.read_block()` keeps `DAT_WTS` strictly separate from physical sample amplitudes (`x_phys = DATA * DAT_SCL + DAT_OFFS`). Passing `apply_weights=True` now raises `ProcessingCompatibilityError` so arbitrary statistical weights can never silently distort physical units. Both fold-mode and search-mode `ObservationBlock` objects expose `block.weights` and `block.valid_mask = np.isfinite(weights) & (weights > 0.0)` so downstream reductions compute explicit weighted averages (`sum(w_c * x_c) / sum(w_c)`).

### C. Special investigation: `OFFS_SUB` and timing reconstruction
- Base epoch: `MJD_0 = STT_IMJD + (STT_SMJD + STT_OFFS) / 86400.0` (preserved as split components without assuming UTC).
- `OFFS_SUB[i]`: offset in seconds from `MJD_0` to the **center** of subintegration `i` (NOT start time).
- `TSUBINT[i]`: duration of subintegration `i` in seconds.
- ASTRA preserves `STT_*` split, `TSUBINT` in `subint_durations_s`, and documents `OFFS_SUB` as subintegration center offset. Exact epoch alignment against PSRCHIVE `vap`/`pdv` remains **pending** external tool execution.

### D. Special investigation: packed data
- SIGPROC 1/2/4-bit default is MSB-first (`bitorder="big"`) with explicit `bitorder="little"` override. Cross-byte-boundary block reads are verified mathematically with deterministic fixtures (`0xB0`, `0xE4`, `0xA3`, and `nbits=1, nchans=3`).
- SIGPROC 8-bit `signed` flag is never applied to 16-bit unsigned `<u2` data.
- PSRFITS search-mode packed 1-, 2-, and 4-bit rows now validate `len(raw_bytes) >= (n_values * nbits + 7) // 8` before decoding and raise `TruncatedPayloadError` with exact expected/actual byte counts.

## 5. Validation status matrix

| Area | Internally tested | Independently reference-tested (`sigpyproc 2.0.0` / `PSRCHIVE`) | Real observation validated | Status |
| --- | :---: | :---: | :---: | --- |
| PSRFITS 16-bit signed (`TFORM='I'`) negative/zero/positive | Yes | Not yet (`sigpyproc` missing in env) | No | Pending ref check |
| PSRFITS `ZERO_OFF` subtraction (1/4/8-bit vs 2/16-bit) | Not implemented | Not yet (`sigpyproc` missing in env) | No | Pending source verification |
| PSRFITS 2-bit amplitude mapping (`{0,1,2,3}` vs `{-2,-0.5,0.5,2}`) | Raw `{0,1,2,3}` only | Not yet (`sigpyproc` missing in env) | No | Pending source verification |
| PSRFITS 1/2/4-bit MSB-first unpacking & truncation | Yes | Not yet (`sigpyproc` missing in env) | No | Pending ref check |
| PSRFITS `DAT_SCL`/`DAT_OFFS` scaling | Yes | Not yet | No | Pending ref check |
| PSRFITS `DAT_WTS` separation (`apply_weights=True` rejected) | Yes | N/A (ASTRA design policy) | No | Finalized |
| PSRFITS fold mode (`OBS_MODE='PSR'`) | Yes | Not yet (unsupported or unavailable) | No | Unvalidated externally |
| SIGPROC `.fil` reader (1/2/4/8/16/32-bit) | Yes | Not yet | No | Pending ref check |

## 6. Remaining limitations & unresolved scientific questions

1. **`sigpyproc 2.0.0` is NOT installed** in `C:\projects\ASTRA\.venv` or system Python (`ModuleNotFoundError`). No live differential tests against `sigpyproc` source could be executed in this sandbox. Per ASTRA's integrity policy, `ZERO_OFF` and 2-bit level mapping were **not** changed speculatively without inspecting the actual installed reference source.
2. External cross-tool numerical comparison tables (`PSRCHIVE`, `blimpy`, `sigpyproc`, `your`) against real public `.fil`/`.fits` observations must be executed once those tools and sample files are installed in this environment.
3. Confirm exact `OFFS_SUB` convention on real observatory archives (midpoint vs. edge on legacy backends).
4. Confirm whether any target SIGPROC 8-bit archives are signed without setting `signed=1`.
5. Confirm sub-byte bit ordering (`big` vs. `little`) on real packed search-mode PSRFITS/SIGPROC files from target telescopes.
