# Supported File Formats

`astra.ingestion.load_signal()` supports the following scientific file formats in v0.1:

| Format | Extensions | Sampling Rate Auto-Detection | Units Auto-Detection | Explicit Configuration Required |
| --- | --- | --- | --- | --- |
| CSV | `.csv` | Only if `time_column` is explicitly given and uniformly sampled | None (pass `units=...`) | `signal_columns` is **required** |
| NPY | `.npy` | None (pass `sampling_rate_hz=...`) | None (pass `units=...`) | `channel_axis` optional for 2D arrays |
| NPZ | `.npz` | Unambiguous `sampling_rate_hz`, `sample_rate_hz`, or `fs_hz` scalar array | `units` scalar array | `key` required when archive has multiple arrays |
| HDF5 | `.h5`, `.hdf5` | Unambiguous `sampling_rate_hz`, `sample_rate_hz`, or `fs_hz` attribute | `units` attribute | `dataset_path` required when file has multiple datasets |
| FITS | `.fits`, `.fit`, `.fts` | `SRATE_HZ`, `FS_HZ`, or `1 / CDELT1` when `CTYPE1='TIME'` and `CUNIT1` is seconds | `BUNIT` header keyword | `hdu` optional (defaults to first HDU with data) |

## Data validation policy

- **Empty datasets** raise `InvalidSignalDataError`.
- **Dimensions** must be 1D `(n_samples,)` or 2D `(n_channels, n_samples)` (or `(n_samples, n_channels)` with `channel_axis=1`).
- **Complex or non-numeric dtypes** raise `InvalidSignalDataError`.
- **Non-finite values (`NaN`, `Inf`)** raise `InvalidSignalDataError` under the default `nan_policy="raise"`, or are preserved with exact counts recorded in `metadata["data_quality"]` under `nan_policy="allow"`.
- **Unsupported extensions** raise `UnsupportedFormatError`.
- **Immutability**: loaded arrays are defensive read-only copies (`writeable=False`).
