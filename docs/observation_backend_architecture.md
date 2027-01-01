# ASTRA v0.3 — Observation Backend Architecture

## Storage layout

Observation storage is isolated from general v0.2 signal datasets:

```text
datasets/raw/
├── uploads/                 # v0.2 SignalDataset uploads (unchanged)
├── metadata/                # v0.2 SignalDataset metadata (unchanged)
├── analyses/                # v0.2 analysis provenance (unchanged)
└── observations/            # v0.3 astronomy observations
    ├── files/               # Server-generated {uuid}{ext} raw observation files
    ├── metadata/            # Atomic {uuid}.json ObservationRecord files
    └── provenance/          # Atomic {uuid}.json ObservationProvenanceRecord files
```

## Layering

- **`backend/app/api/routes_observations.py`**: HTTP routing, query parameter validation, bounded chunked upload reading (reusing `_read_upload_bounded`).
- **`backend/app/services/observation_service.py`**: Content-based `ReaderRegistry` dispatch (`SigprocFilterbankReader`, `PsrfitsReader`), metadata/provenance mapping, bounded block slicing, cleanup on failure.
- **`backend/app/storage/observations.py`**: Thread-safe (`RLock`) atomic file/metadata/provenance storage reusing `atomic_write_bytes` and `validate_uuid`, cumulative quota enforcement, and provenance-preserving deletion.
- **`backend/app/schemas/observations.py`**: Pydantic request/response contracts.
