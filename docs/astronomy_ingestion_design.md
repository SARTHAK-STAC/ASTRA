# ASTRA v0.3 — Scientific Observation Ingestion Architecture (Design)

> **Status:** Design only (awaiting approval before Stage 1 implementation).  
> **Scope:** Radio-telescope observation ingestion for **SIGPROC filterbank (`.fil`)** and **PSRFITS (`.fits`)** while preserving all v0.1 general-purpose signal-processing APIs, `SignalDataset`, and v0.2 backend endpoints unchanged.

## 1. Purpose and design principles

ASTRA currently provides:
- **v0.1 (`astra/ingestion/`, `astra/signal/`)**: general-purpose, real-valued 1D/2D `SignalDataset` loading (CSV, NPY, NPZ, HDF5, FITS image HDUs) and FFT / Welch PSD / STFT / feature extraction.
- **v0.2 (`backend/app/`)**: FastAPI dataset management, analysis endpoints, resource limits, TrustedHostMiddleware, cumulative storage quota, and persistent JSON provenance under `datasets/raw/analyses/`.

Real radio-astronomy observations carry domain-specific structure (time/frequency/polarization/IF axes, MJD epochs, telescope coordinates, per-channel weights, `DAT_SCL`/`DAT_OFFS` affine scaling, packed sub-byte samples, and search-mode vs. fold-mode semantics) that **must not** be overloaded onto `SignalDataset`.

v0.3 introduces a dedicated **`astra/astronomy/`** observation-ingestion layer with strict separation between:
1. File inspection / format identification.
2. Metadata extraction & scientific validation.
3. Bounded-memory block decoding.
4. Observation data storage & provenance.
5. Backend API integration.

## 2. Architecture diagram

```mermaid
flowchart TB
    File["Observation File (.fil / .fits)"] --> Detect["Format Detector (magic/header inspection)"]
    Detect -->|SIGPROC .fil| FilReader["SigprocFilterbankReader"]
    Detect -->|PSRFITS .fits| PsrReader["PsrfitsReader"]
    Detect -->|Generic FITS / CSV / NPY / NPZ / HDF5| Legacy["v0.1 load_signal() -> SignalDataset (unchanged)"]

    FilReader --> Base["ObservationReader Protocol"]
    PsrReader --> Base

    Base --> Validate["validation.py (Structural / Scientific / Processing checks)"]
    Validate --> Model["ObservationDataset (metadata + lazy block access)"]
    Model --> Prov["provenance.py (file SHA-256 + ingestion record)"]

    Model -.->|"explicit future bridge (1D/2D slice)"| Bridge["Optional SignalDataset adapter (deferred)"]
    Model --> API["v0.2 Backend (new /api/v1/observations endpoints)"]
    Prov --> APIStore["datasets/raw/observations/ + existing analyses/"]
```

## 3. Proposed module structure

All new scientific code lives inside the already-reserved `astra/astronomy/` package:

```text
astra/astronomy/
├── __init__.py          # Public exports: ObservationDataset, open_observation, errors
├── errors.py            # ObservationFormatError, StructuralValidationError, MetadataValidationError, etc.
├── models.py            # ObservationDataset, ObservationMode, PolarizationType, metadata dataclasses
├── metadata.py          # Missing-value policy, provenance/precedence helpers, coordinate parsing
├── axes.py              # Lazy time, frequency, and phase-bin axis builders
├── validation.py        # Three-tier validator (structural, scientific, processing compatibility)
├── provenance.py        # File SHA-256 streaming hash & IngestionProvenance record
└── readers/
    ├── __init__.py
    ├── base.py          # ObservationReader ABC/Protocol + FormatRegistry
    ├── sigproc.py       # SIGPROC .fil header parser & bounded-memory block decoder
    └── psrfits.py       # PSRFITS .fits detector, SUBINT reader & scaling decoder
```

### Reader interface (`readers/base.py`)

```python
class ObservationReader(Protocol):
    format_name: str

    @classmethod
    def can_read(cls, path: Path) -> bool:
        """Inspect header/magic bytes only. Never loads full payload."""

    def inspect(self) -> ObservationDataset:
        """Parse metadata, validate structure, and return lazy ObservationDataset."""

    def read_block(
        self,
        *,
        start: int,
        count: int,
        apply_scaling: bool = True,
        apply_weights: bool = False,
        freq_slice: slice | None = None,
        pol_indices: tuple[int, ...] | None = None,
    ) -> ObservationBlock:
        """Decode a bounded contiguous slice along the primary axis (time or subint)."""

    def close(self) -> None: ...
```

Design boundary:
- **Inspection** reads only headers (and minimal index tables for PSRFITS), never allocating the full `DATA` cube.
- **Validation** runs on metadata + header geometry before returning `ObservationDataset`.
- **Decoding** operates per block (`read_block()`), preventing OOM on multi-gigabyte observations.
- **Storage & API** remain outside `astra/astronomy/` inside `backend/app/`.

## 4. Metadata precedence and missing-value policy

1. **No fabrication**: unknown or missing scientific metadata is represented as `None` (never defaulted to `0.0`, `1.0`, `"UTC"`, or `"Stokes I"`).
2. **Precedence order** (highest to lowest):
   1. Explicit caller override (recorded as an override with conflict diagnostics if it disagrees with embedded metadata).
   2. Embedded format-standard metadata (e.g., PSRFITS `SUBINT` columns / `PRIMARY` header; SIGPROC binary header keys).
   3. Derived exact values when mathematically unambiguous (e.g., `fch1 + np.arange(nchans) * foff` in SIGPROC).
   4. `None` when absent, invalid, or conflicting.
3. **Conflicts** between embedded fields or between caller overrides and headers are recorded in `validation_warnings` (or raise `MetadataConflictError` when `strict=True`).

## 5. Validation rules (three distinct tiers)

| Tier | Checks | Typical action |
| --- | --- | --- |
| **1. Structural** | File readable, header terminated (`HEADER_END` in SIGPROC; `PSRFITS` keyword in FITS), binary payload size matches geometry (no truncation), supported `nbits`, valid array shapes, finite table lengths | Hard error (`StructuralValidationError` / `UnsupportedObservationError`) |
| **2. Scientific metadata** | Valid MJD / time scale, strictly positive `tsamp`/`TBIN`, finite/monotonic frequency axis (ascending or descending), valid `POL_TYPE`, finite/non-negative `DAT_WTS`, finite `DAT_SCL`/`DAT_OFFS`, valid coordinates | Error in strict mode or recorded `ValidationWarning` when optional |
| **3. Processing compatibility** | Uniform vs. nonuniform channel spacing, descending vs. ascending frequency ordering, presence of valid sampling interval, search-mode vs. fold-mode eligibility for downstream ops (e.g., dedispersion requires search/time-freq data) | Checked explicitly before downstream analysis |

## 6. Error taxonomy

All astronomy errors inherit from a single base (`ObservationError(ValueError)`) so callers can catch broadly or precisely without disturbing v0.1 `loader.py` exceptions:

- `ObservationError`
  - `UnsupportedObservationFormatError` — unrecognized file, non-PSRFITS `.fits`, unsupported `OBS_MODE`
  - `UnsupportedBitDepthError` — unsupported `nbits` or packing scheme
  - `TruncatedPayloadError` — binary payload shorter than expected header geometry
  - `InvalidObservationHeaderError` — malformed header, missing `HEADER_END`, invalid key/type
  - `MetadataValidationError` — invalid MJD, non-positive `tsamp`/`TBIN`, bad `DAT_WTS`/`DAT_SCL`/`DAT_OFFS`
  - `MetadataConflictError` — contradictory embedded metadata under strict validation
  - `ProcessingCompatibilityError` — requested operation incompatible with observation mode or axes

## 7. Memory and performance strategy

- **Header-first inspection**: `inspect()` parses headers and computes geometry without loading payloads.
- **Bounded-memory block reading**: `read_block(start, count)` enforces a configurable `max_block_bytes` ceiling (default e.g. 64 MiB) and seeks directly to byte offsets (SIGPROC) or row slices (PSRFITS `memmap=True` / section access).
- **Streaming SHA-256**: hashes raw files in 4 MiB chunks instead of reading the entire file into RAM.
- **Lazy coordinate axes**: `time_axis` and `freq_axis` are derived on demand for uniform grids; explicit arrays are stored only when nonuniform (e.g., PSRFITS `DAT_FREQ` varying per subint).
- **No unnecessary `float64` upcasting**: decoded data uses `float32` by default for large spectral cubes (`float64` optional), halving memory footprint.

## 8. Test matrix and independent reference validation

| Category | Test scenarios |
| --- | --- |
| Deterministic fixtures | Minimal valid SIGPROC `.fil` and PSRFITS `.fits` generated in tests |
| Bit depths & packing | SIGPROC 1-bit, 2-bit, 4-bit, 8-bit, 16-bit, 32-bit float; signed vs. unsigned conventions |
| Frequency layouts | Ascending (`foff > 0`), descending (`foff < 0`), nonuniform PSRFITS `DAT_FREQ` |
| Modes | Search-mode intensity (`I`), search-mode full-Stokes (`IQUV`), fold-mode (`SUBINT` with `NBIN`) |
| Weights & scaling | `DAT_WTS`, `DAT_OFFS`, `DAT_SCL`, zero-weighted RFI channels, `apply_scaling=False` |
| Fault injection | Truncated payload, missing `HEADER_END`, non-PSRFITS FITS file, invalid `nbits`, negative `TBIN`, conflicting headers |
| Block reading | Multi-block iteration equals single full read within floating-point tolerance |
| **Independent reference validation** | Compare decoded headers, axes, and sample blocks against **SIGPROC tools (`header`/`reader`)**, **blimpy**, **your**, or **PSRCHIVE (`vap`/`pdv`)** on real public telescope observations (e.g., small public GBT/Parkes/FAST test files — never committed directly into Git if large). |

## 9. Backend integration and provenance coexistence (v0.2 compatibility)

Do **not** break any existing `/api/v1/datasets` or `/api/v1/analyses` endpoints. Add a separate namespace:

- `POST /api/v1/observations` — Register/upload an observation (with streaming bounded size check and quota accounting).
- `GET /api/v1/observations` — List observations.
- `GET /api/v1/observations/{observation_id}` — Return `ObservationDataset` metadata summary (no bulk payload).
- `GET /api/v1/observations/{observation_id}/block?start=0&count=128&...` — Bounded block/waterfall preview.
- `GET /api/v1/observations/{observation_id}/provenance` — Ingestion provenance record.
- `DELETE /api/v1/observations/{observation_id}` — Delete source file & metadata while preserving ingestion provenance (`source_observation_deleted=true`).

Storage layout (coexisting cleanly beside existing `datasets/raw/`):
```text
datasets/raw/
├── uploads/         # Existing v0.2 SignalDataset uploads (unchanged)
├── metadata/        # Existing v0.2 dataset metadata (unchanged)
├── analyses/        # Existing v0.2 analysis provenance (unchanged)
└── observations/    # New v0.3 observation metadata & ingestion provenance
    ├── files/
    ├── metadata/
    └── provenance/
```

Note on `.fits` disambiguation: v0.2 `POST /api/v1/datasets` continues to treat `.fits` via v0.1 `load_signal()` (image/array HDUs only). `POST /api/v1/observations` explicitly invokes `PsrfitsReader.can_read()` and rejects non-PSRFITS FITS files with `415`/`422`.

## 10. Dependencies and compatibility analysis

| Package | Status | Purpose / Reason |
| --- | --- | --- |
| `numpy` | Already installed (`2.6.0`) | Array math, bit unpacking, canonical cubes |
| `astropy` | Already installed (`8.0.3`) | PSRFITS FITS/BinTable reading, `Time` (MJD scales), `SkyCoord` |
| `scipy` | Already installed (`1.18.1`) | Optional downstream signal interop (unchanged) |
| **No new mandatory dependencies required** | — | Both SIGPROC `.fil` and PSRFITS `.fits` can be read cleanly with stdlib `struct` + `numpy` + `astropy.io.fits`. Optional dev/reference cross-check tools (`blimpy`, `your`, PSRCHIVE) are external validation tools only, never runtime dependencies. |

Compatibility:
- Existing `astra/ingestion/loader.py`, `astra/signal/*`, `SignalDataset`, and `backend/app/` remain 100% preserved.
- Existing 84 tests stay untouched.

## 11. Risks and unresolved scientific questions

1. **SIGPROC bit-order ambiguity for 1/2/4-bit packed data**: different telescope backends historically use MSB-first vs. LSB-first packing. Needs explicit configuration/header verification against real reference files.
2. **SIGPROC signedness for 8-bit/16-bit**: SIGPROC headers rarely declare `signed` explicitly (some legacy backends write signed `int8`, most write unsigned `uint8`). Defaulting to unsigned with an explicit caller override + diagnostic flag is safest.
3. **SIGPROC `data_type` variants**: focus v0.3 on `data_type=1` (filterbank). Defer time-series (`data_type=2`), dedispersed subbands, etc., until explicitly requested.
4. **PSRFITS `TBIN` / `SUBINT` zero-offset edge cases**: confirm exact epoch convention (start of first sample vs. center of first sample) against PSRCHIVE reference outputs.
5. **PSRFITS `DAT_SCL` / `DAT_OFFS` polarization-varying vs. channel-varying shapes**: real archives use `(npol, nchan)` packed flat as `npol * nchan` per row; handle explicitly with shape validation.
6. **Non-uniform / multi-IF / dropped-subint observations**: determine whether v0.3 drops or flags missing subints with `valid_mask` (recommended: preserve original indices and mark invalid via mask).

## 12. Stage-by-stage implementation plan

- **Stage 1 — Core model & validation**: `errors.py`, `models.py`, `metadata.py`, `axes.py`, `validation.py`, `provenance.py`, `readers/base.py` + unit tests.
- **Stage 2 — SIGPROC `.fil` reader**: header parser, payload validation, 8/16/32-bit then packed 1/2/4-bit decoding, block reader + fixture tests.
- **Stage 3 — PSRFITS `.fits` reader**: identification, `PRIMARY` + `SUBINT` search-mode and fold-mode support, `DAT_FREQ`/`DAT_WTS`/`DAT_OFFS`/`DAT_SCL`, time reconstruction + fixture tests.
- **Stage 4 — Reference validation & documentation**: cross-check against independent SIGPROC/PSRCHIVE outputs on small public datasets.
- **Stage 5 — Backend integration**: `/api/v1/observations` endpoints, quota & provenance integration, end-to-end API tests.

## Supporting design documents

- [docs/observation_data_model.md](observation_data_model.md)
- [docs/sigproc_format.md](sigproc_format.md)
- [docs/psrfits_format.md](psrfits_format.md)
