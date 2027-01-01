# ASTRA v0.3 — SIGPROC Differential Validation Report (`sigpyproc 2.0.0`)

## 1. Reference environment

- **Environment**: WSL isolated venv `~/astra-validation/.venv/bin/python`
- **Python**: `3.12.3`
- **sigpyproc**: `2.0.0`
- **Inspected source files**:
  - `sigpyproc/io/sigproc.py` (`SIGPROC_SCHEMA`, `_UINT`, `_DOUBLE`, `_BYTE`)
  - `sigpyproc/io/bits.py` (`unpack`)
  - `sigpyproc/kernels/bitpacking.py` (`unpack1_8_*`, `unpack2_8_*`, `unpack4_8_*`)
  - `sigpyproc/readers.py` (`FilReader`)

`sigpyproc` is **not** a production dependency of ASTRA.

## 2. Verified defect found and fixed

- **`signed` header keyword binary width (`astra/astronomy/readers/sigproc.py`)**:
  - *Defect*: ASTRA initially registered `"signed": "int"` (4-byte `<i`). When `sigpyproc.readers.FilReader` parsed our generated `.fil` header, it threw `ValueError: Implausible string length 167772160` because `SIGPROC_SCHEMA["signed"]` uses a **1-byte signed char** (`_BYTE = struct.Struct("b")`).
  - *Fix*: Added `"byte"` type to `SIGPROC_HEADER_TYPES` (`"signed": "byte"`) and unpacked 1 byte via `struct.unpack("<b", raw_byte)`.

## 3. Live differential comparison results (WSL vs. `sigpyproc 2.0.0`)

| Test case | Shape | `max_abs_err` vs. `sigpyproc 2.0.0` | Result |
| --- | --- | ---: | :---: |
| 1-bit `bitorder="big"` | `(4, 1, 1, 8)` | `0.000e+00` | PASS |
| 1-bit `bitorder="little"` | `(4, 1, 1, 8)` | `0.000e+00` | PASS |
| 2-bit `bitorder="big"` | `(4, 1, 1, 4)` | `0.000e+00` | PASS |
| 2-bit `bitorder="little"` | `(4, 1, 1, 4)` | `0.000e+00` | PASS |
| 4-bit `bitorder="big"` | `(4, 1, 1, 2)` | `0.000e+00` | PASS |
| 4-bit `bitorder="little"` | `(4, 1, 1, 2)` | `0.000e+00` | PASS |
| 8-bit unsigned (`signed=0`) | `(32, 4)` | `0.000e+00` | PASS |
| 8-bit signed (`signed=1`) | `(8, 4)` | `0.000e+00` | PASS |
| 16-bit unsigned (`signed=1` ignored) | `(8, 4)` | `0.000e+00` | PASS |
| 32-bit float32 | `(8, 4)` | `0.000e+00` | PASS |

All header-derived `nsamples`, `fch1`, and `foff` (including descending `foff = -1.5 MHz`) matched `sigpyproc.readers.FilReader` exactly.

## 4. Expected format-specific behavior & unresolved conventions

- **Axis orientation**: `sigpyproc.readers.FilReader.read_block().data` returns `(nchans, nsamps)` while ASTRA returns canonical `(n_time, n_if, n_pol, n_chan)`. Transposing matches bit-for-bit.
- **2-bit levels**: SIGPROC `.fil` retains raw `{0, 1, 2, 3}` integers (unlike PSRFITS 2-bit dspsr lookup levels `{-2.0, -0.5, 0.5, 2.0}`).
- **16-bit signedness**: Confirmed `sigpyproc` does **not** apply the 8-bit `signed` flag to 16-bit unsigned samples.
- **Multi-IF (`nifs > 1`) & real observations**: Not yet cross-checked against real public `.fil` telescope observations in this task.
