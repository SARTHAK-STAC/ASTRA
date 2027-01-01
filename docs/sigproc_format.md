# ASTRA v0.3 — SIGPROC Filterbank (`.fil`) Reader Specification (Design)

> **Status:** Design only. Complements [astronomy_ingestion_design.md](astronomy_ingestion_design.md) and [observation_data_model.md](observation_data_model.md).

## 1. Binary layout overview

A SIGPROC filterbank (`.fil`) file consists of:
1. A sequential binary header starting with `HEADER_START` and terminated by `HEADER_END`.
2. Immediately following `HEADER_END`, a tightly packed raw binary payload of time-major spectral samples.

All strings are length-prefixed (`<int32 len><ascii bytes>`). Numeric header fields are little-endian IEEE/int primitives (`int32` or `float64`).

## 2. Header parsing and boundary detection

1. Read first length-prefixed string; require exact match `b"HEADER_START"`.
2. Loop reading keyword strings (with hard safety limits: `max_key_len=64`, `max_header_bytes=1 MiB`) until `b"HEADER_END"`.
3. If EOF occurs before `HEADER_END`, or header exceeds safety limit, raise `InvalidObservationHeaderError`.
4. Record `header_byte_length = file.tell()` — payload starts strictly at this offset.
5. **Unknown header keys**: because SIGPROC is self-describing by keyword name rather than fixed struct layout, **do not** guess the byte size of an unknown keyword. Raise `InvalidObservationHeaderError` (or allow explicit caller schema extensions in a future version). Preserve all parsed keys verbatim in `provenance.raw_header`.

## 3. Supported header fields

| Keyword | Type | Meaning / Mapping |
| --- | --- | --- |
| `telescope_id` | `int32` | Mapped to telescope name via documented table when known; raw ID always kept |
| `machine_id` | `int32` | Backend instrument ID |
| `data_type` | `int32` | v0.3 supports `1` (filterbank). Other values raise `UnsupportedObservationFormatError` |
| `source_name` | `str` | Target source name |
| `src_raj`, `src_dej` | `float64` | SIGPROC `HHMMSS.S` / `DDMMSS.S` sexagesimal-packed coords (parsed carefully with sign!) |
| `fch1` | `float64` | Center frequency of first channel (MHz) |
| `foff` | `float64` | Channel spacing in MHz (often negative = descending) |
| `nchans` | `int32` | Number of frequency channels (`>= 1`) |
| `nifs` | `int32` | Number of IFs / polarization streams (`>= 1`) |
| `nbits` | `int32` | Bits per sample |
| `tstart` | `float64` | MJD start time of first sample (time scale usually undeclared -> `None`) |
| `tsamp` | `float64` | Sampling interval in seconds (`> 0`) |
| `refdm` | `float64` | Reference dispersion measure (`pc cm^-3`, optional) |
| `rawdatafile`, `az_start`, `za_start`, `barycentric`, `pulsarcentric`, `nbeams`, `ibeam`, `signed` | mixed | Preserved in `raw_header` |

## 4. Supported bit depths, signedness, and packing

| `nbits` | Storage layout | Decoded dtype | Notes |
| --- | --- | --- | --- |
| `32` | Little-endian IEEE-754 `float32` | `float32` | Direct read |
| `16` | Little-endian `uint16` (or `int16` if signed declared/requested) | `float32` | Direct read |
| `8` | `uint8` (default) or `int8` (if `signed=1` or explicit caller override) | `float32` | Emit warning if signedness assumed |
| `4` | 2 samples per byte | `float32` | Unpacked via bit shifts & masks |
| `2` | 4 samples per byte | `float32` | Unpacked via bit shifts & masks |
| `1` | 8 samples per byte | `float32` | Unpacked via `np.unpackbits` |
| Other | — | — | Raise `UnsupportedBitDepthError` |

> **Sub-byte packing order**: default `bitorder="big"` (MSB-first, standard SIGPROC convention) with explicit caller option `bitorder="little"` for legacy backends. Always record the chosen `bitorder` in provenance.

## 5. Payload-size validation and IF/axis layout

- Expected samples per time step: `samples_per_step = nifs * nchans`.
- Expected bits per time step: `bits_per_step = samples_per_step * nbits`.
- Require `payload_bytes = file_size - header_byte_length >= 0`.
- Reject partial/truncated rows if `payload_bytes * 8 < bits_per_step` (zero complete samples) or if `payload_bytes % bytes_per_step != 0` when `strict=True` (in non-strict mode, record a truncation warning and expose only complete samples).
- Exact on-disk order per time step: `[time][if][chan]`.
- Canonical `ObservationBlock` shape for search-mode SIGPROC: `(n_time, n_if, 1, n_chan)` (when `nifs` represents IFs). If a header explicitly maps `nifs=4` to Stokes `IQUV`, polarization interpretation is only applied when explicitly configured by the caller — never guessed.

## 6. Bounded-memory block reading

`read_block(start, count)`:
1. Validate `0 <= start < n_time` and `count >= 1`.
2. Compute exact byte offset `header_byte_length + start * bytes_per_step` and seek directly.
3. Enforce `count * bytes_per_step <= max_block_bytes` before allocating.
4. Read raw bytes, unpack sub-byte samples if `nbits < 8`, reshape to `(actual_count, n_if, 1, n_chan)`, convert to `float32` (or `float64` if requested).
5. Preserve descending channel order (`foff < 0`) unchanged.
