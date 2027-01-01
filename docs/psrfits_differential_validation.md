# ASTRA v0.3 — PSRFITS Differential Validation Report (`sigpyproc 2.0.0`)

## 1. Reference environment

- **Environment**: WSL isolated venv `~/astra-validation/.venv/bin/python`
- **Python**: `3.12.3`
- **sigpyproc**: `2.0.0`
- **Inspected source files**:
  - `sigpyproc/io/pfits.py` (`_calibration_flags`, `_expand_subbyte`, `unpack`)
  - `sigpyproc/kernels/pfits.py` (`_TWO_BIT`, `_digit`, `_calibrated`, `decode_cube`, `decode_intensity`)

`sigpyproc` is **not** a production dependency of ASTRA.

## 2. Exact conventions established from `sigpyproc 2.0.0` source

1. **2-bit PSRFITS lookup levels** (`_TWO_BIT`):
   - `code 0 -> -2.0`
   - `code 1 -> -0.5`
   - `code 2 ->  0.5`
   - `code 3 ->  2.0`
   - Distinct from raw SIGPROC `.fil` `decode_2bit()` (which remains `{0, 1, 2, 3}`).
2. **`ZERO_OFF` calibration rule** (`_calibration_flags(nbits, scloffs)`):
   - Read from `SUBINT` header (`float(sub_hdr.get("ZERO_OFF", 0.0))`).
   - Subtracted **only** when `apply_scaling=True`, `DAT_SCL`/`DAT_OFFS` are present, and `nbits not in {2, 16}` (i.e., applied for **1-, 4-, and 8-bit**; **not** applied for **2-bit** or **16-bit**).
   - Operation order: `((digit - zero_off) * DAT_SCL) + DAT_OFFS`.
3. **8-bit signedness (`SIGNINT`)**:
   - When `SUBINT["SIGNINT"] == 1`, 8-bit values `>= 128` are interpreted as signed two's complement (`sample - 256`).
4. **16-bit signedness**:
   - Big-endian signed `int16` (`TFORM='I'`). `ZERO_OFF` is **not** subtracted.
5. **Packed bit order**:
   - MSB-first (`bitorder="big"`) for 1-, 2-, and 4-bit search-mode samples.
6. **`DAT_WTS` policy (intentional ASTRA distinction)**:
   - `sigpyproc` optionally multiplies amplitudes by `weights[ichan]`. ASTRA intentionally keeps `DAT_WTS` strictly separate in `block.weights` / `block.valid_mask` and rejects `apply_weights=True` with `ProcessingCompatibilityError`.

## 3. Differential comparison results (live WSL run)

| Test case | Shape `(nsamp, npol, nchan)` | `max_abs_err` vs. `sigpyproc 2.0.0` | Result |
| --- | --- | ---: | :---: |
| 1-bit + `ZERO_OFF=1.0` + `scloffs` | `(2, 1, 8)` | `0.000e+00` | PASS |
| 2-bit (all 4 codes `0..3`) + `ZERO_OFF=5.0` ignored | `(2, 2, 4)` | `0.000e+00` | PASS |
| 4-bit + `ZERO_OFF=3.5` + `scloffs` | `(2, 2, 4)` | `4.768e-07` | PASS |
| 8-bit unsigned + `ZERO_OFF=10.0` + `scloffs` | `(2, 2, 4)` | `1.192e-07` | PASS |
| 8-bit signed (`SIGNINT=1`) + `ZERO_OFF=2.0` + `scloffs` | `(2, 2, 4)` | `0.000e+00` | PASS |
| 16-bit signed + `ZERO_OFF=99.0` ignored | `(2, 2, 4)` | `4.768e-07` | PASS |

*(Tiny `~1e-7` differences on 4/8/16-bit are single-ULP `float32` rounding differences between Numba `fastmath=True` and NumPy.)*

## 4. Corrections applied to `astra/astronomy/readers/psrfits.py`

- Added `_PSRFITS_TWO_BIT_LUT = np.array([-2.0, -0.5, 0.5, 2.0], dtype=np.float32)` for PSRFITS 2-bit search-mode decoding (leaving `sigproc.py` unchanged).
- Read `SUBINT["ZERO_OFF"]` and `SUBINT["SIGNINT"]`, preserving both in `provenance` `raw_header["scaling_metadata"]`.
- Subtracted `ZERO_OFF` before `row * scl + off` for `nbits not in (2, 16)` when `apply_scaling=True` and `DAT_SCL`/`DAT_OFFS` exist.
- Decoded 8-bit search-mode rows as signed `int8` when `SIGNINT == 1`.

## 5. Confirmed vs. unresolved conventions

- **Independently reference-tested (synthetic fixtures)**: PSRFITS search-mode 1-, 2-, 4-, 8-bit (signed & unsigned), and 16-bit signed decoding, `ZERO_OFF` rules, `DAT_SCL`/`DAT_OFFS` ordering, MSB-first packing.
- **Not yet validated against real observations**: No real public `.fits`/`.fil` archive files were present locally.
- **Fold-mode PSRFITS (`OBS_MODE='PSR'`)**: **Not independently validated** by `sigpyproc` (which is a search-mode reader). Requires future cross-check against `PSRCHIVE` (`vap`/`pdv`).
