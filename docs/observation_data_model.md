# ASTRA v0.3 — ObservationDataset Data Model Specification (Design)

> **Status:** Design only. Complements [astronomy_ingestion_design.md](astronomy_ingestion_design.md).

## 1. Why a separate model from `SignalDataset`?

`SignalDataset` (v0.1) represents generic real-valued 1D/2D time-series signals with `(n_samples,)` or `(n_channels, n_samples)` layout. Radio-astronomy observations carry multi-dimensional axes (subint, time/phase, IF, polarization, frequency channel), astronomical epochs (MJD + time scale), sky coordinates, per-channel RFI weights, and affine calibration scaling (`DAT_SCL`, `DAT_OFFS`). Overloading `SignalDataset` would break v0.1 simplicity and invite semantic bugs (such as confusing pulse-phase bins with time samples).

## 2. Core enumerations

```python
class ObservationMode(StrEnum):
    SEARCH = "search"          # Continuous time-frequency-pol data
    FOLD = "fold"              # Pulse-phase-folded profiles per subintegration
    UNKNOWN = "unknown"

class PolarizationType(StrEnum):
    INTENSITY = "intensity"    # Single detected intensity (e.g., AA+BB / Stokes I)
    DUAL_LIN = "dual_lin"      # AA, BB (or XX, YY)
    COHERENCY = "coherency"    # AA, BB, CR, CI (coherency / cross products)
    STOKES = "stokes"          # I, Q, U, V
    CUSTOM = "custom"
    UNKNOWN = "unknown"

class FrequencyOrder(StrEnum):
    ASCENDING = "ascending"
    DESCENDING = "descending"
    NONUNIFORM = "nonuniform"
    SINGLE = "single"
    UNKNOWN = "unknown"
```

## 3. Canonical axis ordering

Every decoded block returned by `ObservationReader.read_block()` conforms to a **single canonical axis order** per observation mode:

| Mode | Canonical shape | Axis definitions |
| --- | --- | --- |
| **Search mode** | `(n_time, n_if, n_pol, n_chan)` | `n_time`: time samples; `n_if`: independent IF bands (1 for standard SIGPROC/PSRFITS); `n_pol`: polarization products; `n_chan`: frequency channels |
| **Fold mode** | `(n_subint, n_if, n_pol, n_chan, n_bin)` | `n_subint`: subintegrations; `n_if`: IF bands; `n_pol`: polarization products; `n_chan`: frequency channels; `n_bin`: pulse-phase bins |

Rules:
- **Never** conflate `n_time` (search-mode time samples) with `n_bin` (fold-mode pulse-phase bins).
- **Never** conflate `n_if` (intermediate frequency sub-bands) with `n_pol` (polarization products).
- Explicit axis names (`axis_names: tuple[str, ...]`) are always attached to every `ObservationBlock`.

## 4. `ObservationDataset` schema

All fields are immutable (`frozen=True` dataclass). Unknown or absent fields are strictly `None`.

| Group | Field | Type | Notes |
| --- | --- | --- | --- |
| Identity | `observation_id` | `str` | UUID assigned at registration/ingestion |
| | `data_format` | `Literal["sigproc_fil", "psrfits"]` | Canonical format ID |
| | `mode` | `ObservationMode` | `search` vs. `fold` |
| Source & sky | `source_name` | `str \| None` | Target name (`SRC_NAME` / `SOURCE`) |
| | `coordinates` | `SkyCoordinates \| None` | `ra_deg`, `dec_deg`, `frame` (default `ICRS` only when declared) |
| Facility | `telescope` | `str \| None` | Telescope name or ID |
| | `receiver` | `str \| None` | Frontend receiver (`FRONTEND`) |
| | `backend` | `str \| None` | Backend instrument (`BACKEND`) |
| Time | `tstart_mjd` | `TimeEpoch \| None` | `imjd`, `smjd`, `offs`, `mjd_float`, `time_scale` (`"utc"`, `"tai"`, etc., or `None` if unspecified) |
| | `tsamp_s` | `float \| None` | Sampling interval in seconds (`tsamp` / `TBIN`); strictly positive when known |
| | `subint_durations_s` | `np.ndarray \| None` | Optional per-subint duration (`TSUBINT`) for fold mode |
| Frequency | `freq_axis` | `FrequencyAxis` | Lazy uniform definition (`fch1_mhz`, `foff_mhz`, `n_chan`) or explicit `centers_mhz` array |
| | `channel_bandwidth_mhz` | `float \| None` | `abs(foff)` or `abs(CHAN_BW)` |
| | `freq_order` | `FrequencyOrder` | `ascending`, `descending`, `nonuniform`, `single`, `unknown` |
| Polarization / IF | `n_if` | `int` | Number of IFs (`>= 1`) |
| | `n_pol` | `int` | Number of polarization products (`>= 1`) |
| | `pol_type` | `PolarizationType` | Interpretation enum |
| | `pol_labels` | `tuple[str, ...] \| None` | Explicit labels (e.g., `("I", "Q", "U", "V")`) |
| Data shape | `shape` | `tuple[int, ...]` | Canonical shape matching mode |
| | `axis_names` | `tuple[str, ...]` | Explicit axis labels |
| | `data_units` | `str \| None` | Physical unit if declared (never fabricated) |
| | `data_dtype` | `str` | On-disk storage dtype / bit depth descriptor |
| Pulsar params | `dispersion_measure` | `float \| None` | `pc cm^-3` when present (`refdm` / `DM`) |
| Quality & cal | `channel_weights` | `np.ndarray \| None` | Optional weights (`DAT_WTS`) — read-only |
| | `valid_mask` | `np.ndarray \| None` | Boolean mask marking invalid/dropped/zero-weighted data |
| | `calibration` | `CalibrationMetadata` | `is_calibrated`, `scale_applied`, `has_dat_scl_offs`, `pol_calibrated`, `notes` |
| Provenance | `source_file` | `SourceFileIdentity` | `filename`, `size_bytes`, `sha256` |
| | `provenance` | `IngestionProvenance` | `ingested_at_utc`, `reader_name`, `reader_version`, `raw_header`, `warnings` |

## 5. Time and frequency coordinate semantics

### Time (MJD & time scale)
- Store split high-precision components (`imjd: int`, `smjd: float`, `offs: float`) alongside convenience `mjd_float: float` to avoid precision loss in standard IEEE-754 float64 (~1 µs precision around MJD 60000).
- Never assume `"utc"` if the file does not declare a time scale — store `time_scale = None` and emit a validation warning.
- Time coordinate generation (lazy): `t[i] = i * tsamp_s` (seconds relative to `tstart_mjd`) or MJD via `astropy.time.Time` offset when requested.
- For fold mode, subintegration start/mid epochs come from `tstart_mjd + OFFS_SUB[i]`; phase bins are dimensionless in `[0, 1)` (`(np.arange(n_bin) + 0.5) / n_bin` for bin centers).

### Frequency
- Canonical unit inside `ObservationDataset`: **MHz** (`fch1_mhz`, `foff_mhz`, `centers_mhz`, `channel_bandwidth_mhz`).
- **Descending channels** (`foff_mhz < 0`, very common in radio astronomy) are **preserved as-is** in metadata (`freq_order = DESCENDING`). Readers do not silently flip arrays unless the caller explicitly requests ascending order.
- **Nonuniform channels** (e.g., PSRFITS `DAT_FREQ` varying or unequally spaced) store explicit `centers_mhz` per subint or globally with `freq_order = NONUNIFORM`.
- Uniform channels store only `(fch1_mhz, foff_mhz, n_chan)` and materialize `fch1 + np.arange(n_chan) * foff` lazily.

## 6. Unknown / missing metadata representation

| Situation | Representation |
| --- | --- |
| Field absent from header | `None` |
| Field present but invalid/corrupt | `None` + raw value preserved in `provenance.raw_header` + warning recorded in `provenance.warnings` |
| Conflicting embedded fields | `None` (unless caller explicitly overrides) + conflict warning (or `MetadataConflictError` in strict mode) |
| Unsupported unit | Stored verbatim as raw string in `raw_header`; normalized field left `None` |
