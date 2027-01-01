# ASTRA v0.2 — Scientific Analysis API

The ASTRA FastAPI backend exposes the existing `astra` v0.1 signal-processing engine over HTTP with strict validation, configurable resource limits, and persistent scientific analysis provenance.

> [!NOTE]
> All mathematical computations delegate directly to `astra.ingestion` and `astra.signal`. The API never reimplements FFT, Welch PSD, STFT, peak detection, or feature extraction, and never fabricates sampling rates or physical units.

## Starting the server (Windows PowerShell)

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:create_app --factory --app-dir backend --host 127.0.0.1
```

Interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.

## Endpoints

### Health

- **`GET /api/v1/health`** — Returns API/engine versions, supported upload extensions, and active resource limits.

### Datasets (Stage 1 foundation)

- **`POST /api/v1/datasets`** — Multipart upload (`file` + optional JSON string `load_options`). Validates format, size, and ingests via `astra.ingestion.load_signal()`.
- **`GET /api/v1/datasets`** — List persisted dataset metadata records.
- **`GET /api/v1/datasets/{dataset_id}`** — Fetch metadata for one dataset.
- **`DELETE /api/v1/datasets/{dataset_id}`** — Delete the uploaded source file and dataset metadata record while preserving associated analysis provenance records (`source_dataset_deleted=true`).

### Scientific Analysis (Stage 2)

- **`GET /api/v1/datasets/{dataset_id}/preview?channel=0&offset=0&limit=1000`**
  Returns a bounded slice of samples with `total_samples`, `returned_samples`, `sampling_rate_hz`, `time_unit`, and `non_finite_indices` (encoding `NaN`/`Inf` as JSON `null`).
- **`POST /api/v1/datasets/{dataset_id}/analysis/fft`**
  Body: `{ "channel": 0, "window": "hann", "n_fft": null, "remove_mean": false }`
  Returns single-sided coherent-gain-normalized `frequencies` and `amplitudes`, `frequency_resolution` (`fs / N`), `bin_spacing` (`fs / n_fft`), and `analysis_id`.
- **`POST /api/v1/datasets/{dataset_id}/analysis/peaks`**
  Body: `{ "channel": 0, "window": "hann", "n_fft": null, "remove_mean": false, "max_peaks": 5, "min_height": null, "min_prominence": null, "min_distance": 1, "exclude_dc": true }`
  Returns descending-amplitude spectral peaks (empty list when none meet thresholds) and `analysis_id`.
- **`POST /api/v1/datasets/{dataset_id}/analysis/welch`**
  Body: `{ "channel": 0, "window": "hann", "nperseg": null, "noverlap": null, "n_fft": null, "detrend": "constant" }`
  Returns Welch PSD (`scaling="density"`, units `unit^2 / freq_unit`) and `analysis_id`.
- **`POST /api/v1/datasets/{dataset_id}/analysis/stft`**
  Body: `{ "channel": 0, "window": "hann", "nperseg": null, "noverlap": null, "n_fft": null, "detrend": false, "boundary": "zeros", "padded": true }`
  Returns `frequencies`, `times`, `magnitude`, `shape`, and explicit `scaling: "spectrum"`.
- **`POST /api/v1/datasets/{dataset_id}/analysis/features`**
  Body: `{ "channel": 0, "window": "hann", "n_fft": null, "remove_mean": true, "exclude_dc": true }`
  Returns time-domain and spectral features (discrete-time energy `sum(x^2)`, `duration_s = N / fs` or `null` if unknown).

### Provenance

- **`GET /api/v1/analyses/{analysis_id}`** — Returns the persistent provenance record stored at `datasets/raw/analyses/{analysis_uuid}.json`:
  - `analysis_id`, `dataset_id`, `dataset_sha256`, `analysis_type`
  - `effective_parameters`, `load_options`, `engine_version`, `created_at_utc`
  - `status` (`"succeeded"` or `"failed"`), `result_sha256` (canonical SHA-256 of scientific result), `error` (sanitized), `source_dataset_deleted`
  - Full large signal/frequency arrays are **never** embedded inside provenance records.

## Configurable resource limits

All limits are read from environment variables with safe defaults for ordinary scientific datasets:

| Env var | Default | Purpose |
| --- | ---: | --- |
| `ASTRA_DATA_ROOT` | `datasets/raw` | Root directory for `uploads/`, `metadata/`, `analyses/` |
| `ASTRA_ALLOWED_HOSTS` | `127.0.0.1,localhost` | Comma-separated allowed `Host` headers (`TrustedHostMiddleware`) |
| `ASTRA_MAX_UPLOAD_BYTES` | `52428800` (50 MiB) | Maximum raw upload size per file |
| `ASTRA_MAX_TOTAL_STORAGE_BYTES` | `1073741824` (1 GiB) | Maximum cumulative dataset upload storage quota |
| `ASTRA_MAX_PREVIEW_SAMPLES` | `10000` | Maximum samples per preview request |
| `ASTRA_MAX_FFT_SIZE` | `1048576` ($2^{20}$) | Maximum FFT length |
| `ASTRA_MAX_RESPONSE_BINS` | `262144` | Maximum 1D spectrum/PSD bin count |
| `ASTRA_MAX_STFT_CELLS` | `250000` | Maximum `n_freqs * n_times` STFT cells |
| `ASTRA_MAX_STFT_NPERSEG` | `16384` | Maximum STFT segment length |
| `ASTRA_MAX_STFT_NFFT` | `32768` | Maximum STFT FFT length |
| `ASTRA_MAX_WELCH_NPERSEG` | `65536` | Maximum Welch segment length |
| `ASTRA_MAX_WELCH_NFFT` | `65536` | Maximum Welch FFT length |
| `ASTRA_MAX_PEAKS_LIMIT` | `200` | Maximum returned spectral peaks |
| `ASTRA_MAX_RESPONSE_BYTES` | `16777216` (16 MiB) | Estimated maximum JSON response size |

## Error envelope

All errors return a consistent JSON structure without leaking internal server paths:

```json
{
  "error": {
    "code": "dataset_not_found",
    "message": "Dataset '...' was not found.",
    "details": {}
  }
}
```
