# ASTRA v0.3 — Astronomy Observation API

The `/api/v1/observations` API exposes ASTRA's validated SIGPROC (`.fil`) and PSRFITS (`.fits`) readers alongside the existing v0.2 `/api/v1/datasets` and `/api/v1/analyses` endpoints.

> [!NOTE]
> Format detection is **content-based** via `ReaderRegistry` (`HEADER_START` for SIGPROC; `FITSTYPE="PSRFITS"` + `SUBINT` BinTableHDU for PSRFITS), not by filename extension alone.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/api/v1/observations` | Upload & ingest a `.fil` or PSRFITS file (multipart `file`) |
| `GET` | `/api/v1/observations` | List registered observations |
| `GET` | `/api/v1/observations/{observation_id}` | Fetch summary & metadata |
| `GET` | `/api/v1/observations/{observation_id}/metadata` | Alias for full metadata summary |
| `GET` | `/api/v1/observations/{observation_id}/diagnostics` | Return structured validation diagnostics |
| `GET` | `/api/v1/observations/{observation_id}/provenance` | Return ingestion provenance & SHA-256 (preserved after deletion) |
| `GET` | `/api/v1/observations/{observation_id}/blocks` | Return a bounded slice (`start`, `count`, `freq_start`, `freq_stop`, `pol`, `apply_scaling`) |
| `DELETE` | `/api/v1/observations/{observation_id}` | Delete source file & metadata while preserving provenance (`source_observation_deleted=true`) |

## Block serialization

`GET /api/v1/observations/{observation_id}/blocks` returns JSON containing `shape`, `axis_names`, `mode`, `start_index`, `data_units`, `scale_applied`, `data` (bounded nested float list), and optional `weights` / `valid_mask`. Requests exceeding `ASTRA_MAX_OBSERVATION_BLOCK_ELEMENTS` are rejected with HTTP `413`.

## Configurable limits

| Env var | Default | Purpose |
| --- | ---: | --- |
| `ASTRA_MAX_OBSERVATION_UPLOAD_BYTES` | `268435456` (256 MiB) | Maximum single observation upload size |
| `ASTRA_MAX_OBSERVATION_STORAGE_BYTES` | `2147483648` (2 GiB) | Cumulative observation storage quota |
| `ASTRA_MAX_OBSERVATION_BLOCK_ELEMENTS` | `65536` | Maximum float elements returned per block request |

## Scientific & security guarantees

- Missing metadata (e.g., `time_scale`, `DM`, `data_units`) remains `null`; UTC is never assumed.
- `DAT_WTS` is kept separate from physical amplitudes (`apply_weights=False`).
- Server-generated UUID filenames, strict UUID validation (no path traversal), bounded chunked upload reads, and sanitized error messages with no internal filesystem paths.
- No dedispersion, folding, periodicity search, or ML inference is performed in Stage 5.
