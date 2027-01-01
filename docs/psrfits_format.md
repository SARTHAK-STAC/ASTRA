# ASTRA v0.3 — PSRFITS (`.fits`) Reader Specification (Design)

> **Status:** Design only. Complements [astronomy_ingestion_design.md](astronomy_ingestion_design.md) and [observation_data_model.md](observation_data_model.md).

## 1. Identifying PSRFITS vs. generic FITS

ASTRA **must never** treat an arbitrary FITS file as PSRFITS.

`PsrfitsReader.can_read(path)` checks (header-only, no payload read):
1. File is a valid FITS file (`astropy.io.fits.open(..., memmap=True)`).
2. `PRIMARY` header contains `FITSTYPE == "PSRFITS"` (case-insensitive, stripped).
3. A `SUBINT` binary table extension HDU exists.

Non-PSRFITS FITS files are rejected by `PsrfitsReader` with `UnsupportedObservationFormatError` and continue to be served by v0.1 `astra.ingestion.loader.load_signal()`.

## 2. Relevant HDUs

| HDU | Required? | Purpose |
| --- | --- | --- |
| `PRIMARY` | Yes | Telescope, receiver, backend, `OBS_MODE`, `SRC_NAME`, `RA`/`DEC`, `STT_IMJD`, `STT_SMJD`, `STT_OFFS`, `OBSFREQ`, `OBSBW`, `OBSNCHAN` |
| `SUBINT` | Yes | Subintegration binary table containing `DATA`, `DAT_FREQ`, `DAT_WTS`, `DAT_OFFS`, `DAT_SCL`, `TSUBINT`, `OFFS_SUB` |
| `HISTORY` | Optional | Processing provenance history (preserved as metadata when present) |
| `PSRPARAM` / `POLYCO` / `T2PREDICT` | Optional | Ephemeris / timing predictors (stored as raw metadata, not executed in v0.3) |
| `BANDPASS` / `CAL_INFO` | Optional | Ignored gracefully in v0.3 with metadata note |

## 3. Search-mode vs. fold-mode detection

Inspect `PRIMARY["OBS_MODE"]` (trimmed, uppercased):
- `"SEARCH"` → `ObservationMode.SEARCH`
- `"PSR"` → `ObservationMode.FOLD`
- `"CAL"` / `"PCM"` / other → raise `UnsupportedObservationFormatError` in v0.3 (explicitly unsupported rather than silently misclassified).

Cross-check against `SUBINT` header (`NBIN`, `NSBLK`, `DATA` TDIM):
- In `SEARCH` mode, `NSBLK >= 1` represents time samples per subint; `NBIN` is absent or `1`.
- In `FOLD` mode, `NBIN > 1` represents pulse-phase bins per subint; `NSBLK == 1`.
- Contradictions between `OBS_MODE` and `SUBINT` geometry raise `MetadataConflictError` (or `StructuralValidationError`).

## 4. `SUBINT` `DATA` dimensions and canonical mapping

PSRFITS stores `DATA` as a column inside the `SUBINT` binary table. Per row (subintegration `i`):

- **Search mode** (`OBS_MODE="SEARCH"`):
  - Standard FITS `TDIM` (Fortran order): `(NCHAN, NPOL, NSBLK)` → NumPy row shape `(NSBLK, NPOL, NCHAN)` (or 2D `(NSBLK, NCHAN)` when `NPOL == 1`).
  - Flattened across rows `start_subint..end_subint` and mapped to canonical shape **`(n_time, 1, n_pol, n_chan)`**.
  - Note: packed sub-byte search data (`NBITS < 8`) uses `NSAMP`/`NBITS` unpacking matching `sigproc_format.md` rules.
- **Fold mode** (`OBS_MODE="PSR"`):
  - Standard FITS `TDIM` (Fortran order): `(NBIN, NCHAN, NPOL)` → NumPy row shape `(NPOL, NCHAN, NBIN)`.
  - Mapped to canonical shape **`(n_subint, 1, n_pol, n_chan, n_bin)`**.

Verify `DATA` shape against `SUBINT` keywords (`NCHAN`, `NPOL`, `NSBLK`, `NBIN`) before decoding any row.

## 5. `DAT_FREQ`, `DAT_WTS`, `DAT_OFFS`, and `DAT_SCL` semantics

| Column | Per-row shape | Semantics |
| --- | --- | --- |
| `DAT_FREQ` | `(NCHAN,)` | Center frequency of each channel in MHz. May be ascending, descending, or nonuniform; may vary across subints. |
| `DAT_WTS` | `(NCHAN,)` | Per-channel statistical weight (`>= 0`). Weight `0` marks masked/RFI-zapped channels. Negative or non-finite weights fail validation. |
| `DAT_OFFS` | `(NPOL * NCHAN,)` | Additive offset per `(pol, chan)` pair. |
| `DAT_SCL` | `(NPOL * NCHAN,)` | Multiplicative scale per `(pol, chan)` pair. |

**Exact PSRFITS scaling formula** (applied when `apply_scaling=True`, default):

$$
x_{\text{phys}}[s, p, c, b] = x_{\text{raw}}[s, p, c, b] \times \text{DAT\_SCL}[s, p, c] + \text{DAT\_OFFS}[s, p, c]
$$

- When `DAT_SCL` or `DAT_OFFS` is missing, do not fabricate arbitrary factors — keep raw data and record `scale_applied = False` in `CalibrationMetadata`.
- When `apply_weights=True`, multiply each channel by `DAT_WTS[s, c]` (and expose `valid_mask = DAT_WTS > 0`).
- Validate `DAT_SCL`/`DAT_OFFS` shapes against `(NPOL, NCHAN)` and check finiteness.

## 6. `POL_TYPE` interpretation

Map `SUBINT["POL_TYPE"]` (trimmed, uppercased) explicitly:
- `"I"` or `"AA+BB"` → `PolarizationType.INTENSITY`, labels `("I",)` or `("AA+BB",)`
- `"AABB"` / `"XXYY"` → `PolarizationType.DUAL_LIN`
- `"AABBCRCI"` / `"XXYYCRCI"` → `PolarizationType.COHERENCY`
- `"IQUV"` / `"STOKES"` → `PolarizationType.STOKES`, labels `("I", "Q", "U", "V")`
- Other / missing → `PolarizationType.UNKNOWN` with raw value preserved in `raw_header` (never assumed to be Stokes I).

## 7. `NSBLK`, `TBIN`, and start-time reconstruction

- **Base epoch** from `PRIMARY`:
  $$\text{MJD}_0 = \text{STT\_IMJD} + \frac{\text{STT\_SMJD} + \text{STT\_OFFS}}{86400.0}$$
  Keep `(STT_IMJD, STT_SMJD, STT_OFFS)` split for sub-nanosecond precision.
- **Time scale**: only populated if declared explicitly in the header; otherwise `None` with validation warning.
- **Subintegration epoch**: `MJD_0 + OFFS_SUB[i] / 86400.0` (where `OFFS_SUB` is seconds from `MJD_0`, typically subintegration midpoint in PSRFITS — confirm exact convention against PSRCHIVE `vap`/`pdv` during Stage 4 reference validation!).
- **Sample interval**: `TBIN` (seconds, strictly positive). Total duration in search mode is `sum(NSBLK) * TBIN` (or `n_subint * NSBLK * TBIN` for uniform `NSBLK`).
- **Fold-mode phase bins**: dimensionless phase centers `(np.arange(NBIN) + 0.5) / NBIN` in `[0, 1)`.

## 8. Bounded-memory reading

- Open with `astropy.io.fits.open(path, memmap=True, do_not_scale_image_data=True)`.
- Read `SUBINT` rows in bounded slices `subint_data[start_row:end_row]` matching `max_block_bytes`.
- For search mode, translate requested sample range `[start, start + count)` into the covering subintegration row range `[r0, r1)` and slice only the needed samples inside boundary rows.
