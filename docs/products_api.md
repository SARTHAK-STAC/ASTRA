# ASTRA v0.4 — Processing Products API Reference

Exposes ASTRA's existing `dedisperse_observation()` and `fold_product()` engines synchronously via FastAPI with strict resource limits, uncompressed `.npz` persistence (`allow_pickle=False`), SHA-256 integrity checks, and immutable lineage provenance.

## Endpoints

| Method | Path | Description | Status |
|---|---|---|---|
| `POST` | `/api/v1/observations/{observation_id}/processing/dedisperse` | Incoherently dedisperse a search-mode observation (`timeseries` or `cube`, default `float64`) | `201` |
| `POST` | `/api/v1/products/{product_id}/fold` | Fold a stored `dedispersed_timeseries` or `dedispersed_cube` at a known/trial period | `201` |
| `GET` | `/api/v1/products` | List stored product metadata (optional filters: `product_type`, `source_observation_id`) | `200` |
| `GET` | `/api/v1/products/{product_id}` | Retrieve product metadata summary (no bulk arrays) | `200` |
| `GET` | `/api/v1/products/{product_id}/data` | Retrieve bounded JSON slice (`start`, `count`); non-finite values serialize as `null` with `valid_mask` | `200` |
| `GET` | `/api/v1/products/{product_id}/provenance` | Retrieve provenance & lineage (deletion flags derived dynamically without rewriting child records) | `200` |
| `DELETE` | `/api/v1/products/{product_id}` | Delete payload & metadata, releasing quota while retaining provenance and child products | `200` |

## Example Workflow

```bash
# Start backend
.\.venv\Scripts\python.exe -m uvicorn app.main:create_app --factory --app-dir backend --host 127.0.0.1 --port 8000

# 1. Upload observation
curl -F "file=@obs.fil" http://127.0.0.1:8000/api/v1/observations

# 2. Dedisperse
curl -X POST http://127.0.0.1:8000/api/v1/observations/<obs_id>/processing/dedisperse \
  -H "Content-Type: application/json" \
  -d '{"dm_pc_cm3": 2.64476, "output_mode": "timeseries"}'

# 3. Fold
curl -X POST http://127.0.0.1:8000/api/v1/products/<dd_id>/fold \
  -H "Content-Type: application/json" \
  -d '{"period_s": 0.005757451907, "n_bin": 64, "normalization": "mean"}'

# 4. Retrieve bounded data & provenance
curl "http://127.0.0.1:8000/api/v1/products/<fold_id>/data?start=0&count=1"
curl "http://127.0.0.1:8000/api/v1/products/<fold_id>/provenance"
```

## Resource Limits (env-configurable)
- `ASTRA_MAX_STORED_PRODUCTS` (default `1000`)
- `ASTRA_MAX_PRODUCT_BYTES` (default `256 MiB`)
- `ASTRA_MAX_PRODUCT_STORAGE_BYTES` (default `2 GiB`)
- `ASTRA_MAX_PRODUCT_ELEMENTS` (default `33,554,432`)
- `ASTRA_MAX_PRODUCT_RESPONSE_ELEMENTS` (default `65,536`)
- `ASTRA_MAX_FOLD_BINS` (default `4,096`)
- `ASTRA_MAX_RESPONSE_BYTES` (default `16 MiB`)

## Error Envelope
All errors use `{"error": {"code": "...", "message": "...", "details": {...}}}` with status codes `404` (`observation_not_found`, `product_not_found`), `409` (`resource_conflict`), `413` (`resource_limit_exceeded`), `422` (`invalid_analysis_request`, `processing_incompatible`, `validation_error`), and `500` (`corrupted_record`).
