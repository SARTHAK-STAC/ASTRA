"""SIGPROC filterbank (``.fil``) reader for ASTRA v0.3.

Implements the Stage 1 ``ObservationReader`` protocol with:
- Safe binary header parsing (strict ``HEADER_START``/``HEADER_END`` framing,
  length bounds, explicit typed keyword registry, no guessing unknown keys).
- Separate, independently testable decoders for 1-, 2-, 4-, 8-, 16-, and 32-bit
  samples.
- Direct-seek bounded-memory block reading with exact handling of sub-byte
  packed boundaries.
- Streaming SHA-256 provenance without leaking local absolute paths.

Supports ``data_type == 1`` (filterbank) only.
"""

from __future__ import annotations

import struct
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np

from astra.astronomy.axes import FrequencyAxis, TimeAxis
from astra.astronomy.errors import (
    InvalidObservationHeaderError,
    ObservationError,
    StructuralValidationError,
    TruncatedPayloadError,
    UnsupportedBitDepthError,
    UnsupportedObservationFormatError,
)
from astra.astronomy.metadata import (
    CalibrationMetadata,
    ObservationMode,
    PolarizationMetadata,
    PolarizationType,
    SkyCoordinates,
    TimeEpoch,
    ValidationDiagnostic,
    ValidationSeverity,
)
from astra.astronomy.models import SEARCH_AXIS_NAMES, ObservationBlock, ObservationDataset
from astra.astronomy.provenance import IngestionProvenance, SourceFileIdentity
from astra.astronomy.validation import validate_observation

PARSER_NAME = "astra.sigproc"
PARSER_VERSION = "0.3.0"

MAX_KEY_LEN = 64
MAX_STRING_LEN = 4096
MAX_HEADER_BYTES = 1024 * 1024  # 1 MiB
MAX_DIM = 1_000_000_000
DEFAULT_MAX_BLOCK_BYTES = 64 * 1024 * 1024  # 64 MiB

SUPPORTED_NBITS: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
BitOrder = Literal["big", "little"]
NonFinitePolicy = Literal["raise", "allow"]

# Explicit registry of recognized SIGPROC header keywords and their binary types.
SIGPROC_HEADER_TYPES: dict[str, Literal["str", "int", "float", "byte"]] = {
    # Strings
    "rawdatafile": "str",
    "source_name": "str",
    # 32-bit integers
    "machine_id": "int",
    "telescope_id": "int",
    "data_type": "int",
    "nchans": "int",
    "nbeams": "int",
    "ibeam": "int",
    "nbits": "int",
    "nifs": "int",
    "barycentric": "int",
    "pulsarcentric": "int",
    "nsamples": "int",
    "nfiles": "int",
    # 1-byte signed char (verified against sigpyproc 2.0.0 SIGPROC_SCHEMA)
    "signed": "byte",
    # 64-bit IEEE-754 floats
    "az_start": "float",
    "za_start": "float",
    "src_raj": "float",
    "src_dej": "float",
    "tstart": "float",
    "tsamp": "float",
    "fch1": "float",
    "foff": "float",
    "refdm": "float",
    "period": "float",
    "fcentral": "float",
    "foffset": "float",
}

# Standard SIGPROC telescope ID table (aliases.c); unknown IDs remain None.
TELESCOPE_IDS: dict[int, str] = {
    0: "Fake",
    1: "Arecibo",
    2: "Ooty",
    3: "Nancay",
    4: "Parkes",
    5: "Jodrell",
    6: "GBT",
    7: "GMRT",
    8: "Effelsberg",
    9: "140ft",
    10: "SRT",
    11: "LOFAR",
    64: "MeerKAT",
}


def _read_exact(handle: Any, n_bytes: int, context: str) -> bytes:
    data = handle.read(n_bytes)
    if len(data) != n_bytes:
        raise InvalidObservationHeaderError(
            f"Truncated SIGPROC header while reading {context}: "
            f"expected {n_bytes} bytes, got {len(data)}."
        )
    return data


def _read_string(handle: Any, *, max_len: int, context: str) -> str:
    raw_len = _read_exact(handle, 4, f"{context} length")
    (length,) = struct.unpack("<i", raw_len)
    if length < 0 or length > max_len:
        raise InvalidObservationHeaderError(
            f"Invalid SIGPROC string length ({length}) for {context}; allowed [0, {max_len}]."
        )
    raw_bytes = _read_exact(handle, length, f"{context} value")
    try:
        return raw_bytes.decode("ascii")
    except UnicodeDecodeError as exc:
        raise InvalidObservationHeaderError(
            f"SIGPROC header {context} contains non-ASCII bytes."
        ) from exc


def parse_sigproc_header(path: str | Path) -> tuple[dict[str, Any], int]:
    """Parse a SIGPROC binary header without reading the payload.

    Returns ``(header_dict, header_byte_length)``.
    """
    file_path = Path(path)
    header: dict[str, Any] = {}
    with file_path.open("rb") as handle:
        start_token = _read_string(handle, max_len=MAX_KEY_LEN, context="HEADER_START")
        if start_token != "HEADER_START":
            raise InvalidObservationHeaderError(
                f"Expected 'HEADER_START' at start of SIGPROC header, got {start_token!r}."
            )

        while True:
            if handle.tell() > MAX_HEADER_BYTES:
                raise InvalidObservationHeaderError(
                    f"SIGPROC header exceeded maximum allowed size ({MAX_HEADER_BYTES} bytes) "
                    f"without encountering 'HEADER_END'."
                )
            key = _read_string(handle, max_len=MAX_KEY_LEN, context="keyword")
            if key == "HEADER_END":
                break
            if key not in SIGPROC_HEADER_TYPES:
                raise InvalidObservationHeaderError(
                    f"Unknown SIGPROC header keyword {key!r}; refusing to guess its binary type."
                )

            field_type = SIGPROC_HEADER_TYPES[key]
            if field_type == "str":
                header[key] = _read_string(handle, max_len=MAX_STRING_LEN, context=key)
            elif field_type == "byte":
                raw_byte = _read_exact(handle, 1, key)
                (header[key],) = struct.unpack("<b", raw_byte)
            elif field_type == "int":
                raw_int = _read_exact(handle, 4, key)
                (header[key],) = struct.unpack("<i", raw_int)
            else:
                raw_flt = _read_exact(handle, 8, key)
                (header[key],) = struct.unpack("<d", raw_flt)

        header_end = int(handle.tell())
    return header, header_end


def _parse_sigproc_raj(value: float) -> float:
    """Convert SIGPROC ``HHMMSS.S`` RA to decimal degrees in ``[0, 360)``."""
    sign = -1.0 if value < 0 else 1.0
    v = abs(float(value))
    hh = int(v // 10000)
    mm = int((v - hh * 10000) // 100)
    ss = v - hh * 10000 - mm * 100
    hours = sign * (hh + mm / 60.0 + ss / 3600.0)
    return float((hours * 15.0) % 360.0)


def _parse_sigproc_dej(value: float) -> float:
    """Convert SIGPROC ``±DDMMSS.S`` Dec to decimal degrees in ``[-90, 90]``."""
    sign = -1.0 if value < 0 else 1.0
    v = abs(float(value))
    dd = int(v // 10000)
    mm = int((v - dd * 10000) // 100)
    ss = v - dd * 10000 - mm * 100
    return float(sign * (dd + mm / 60.0 + ss / 3600.0))


def decode_1bit(raw: bytes, *, n_values: int, bit_offset: int = 0, bitorder: BitOrder = "big") -> np.ndarray:
    """Decode packed 1-bit samples into float32."""
    buf = np.frombuffer(raw, dtype=np.uint8)
    unpacked = np.unpackbits(buf, bitorder=bitorder)
    return unpacked[bit_offset : bit_offset + n_values].astype(np.float32)


def decode_2bit(raw: bytes, *, n_values: int, sample_offset: int = 0, bitorder: BitOrder = "big") -> np.ndarray:
    """Decode packed 2-bit samples (4 samples/byte) into float32."""
    buf = np.frombuffer(raw, dtype=np.uint8)
    shifts = (6, 4, 2, 0) if bitorder == "big" else (0, 2, 4, 6)
    unpacked = np.empty(buf.size * 4, dtype=np.uint8)
    for idx, shift in enumerate(shifts):
        unpacked[idx::4] = (buf >> shift) & 0x03
    return unpacked[sample_offset : sample_offset + n_values].astype(np.float32)


def decode_4bit(raw: bytes, *, n_values: int, sample_offset: int = 0, bitorder: BitOrder = "big") -> np.ndarray:
    """Decode packed 4-bit samples (2 samples/byte) into float32."""
    buf = np.frombuffer(raw, dtype=np.uint8)
    shifts = (4, 0) if bitorder == "big" else (0, 4)
    unpacked = np.empty(buf.size * 2, dtype=np.uint8)
    for idx, shift in enumerate(shifts):
        unpacked[idx::2] = (buf >> shift) & 0x0F
    return unpacked[sample_offset : sample_offset + n_values].astype(np.float32)


def decode_8bit(raw: bytes, *, signed: bool) -> np.ndarray:
    """Decode 8-bit integer samples (respecting signedness) into float32."""
    dtype = np.dtype("<i1") if signed else np.dtype("<u1")
    return np.frombuffer(raw, dtype=dtype).astype(np.float32)


def decode_16bit(raw: bytes) -> np.ndarray:
    """Decode little-endian unsigned 16-bit SIGPROC samples into float32.

    The 8-bit SIGPROC ``signed`` header flag is intentionally NOT applied here.
    """
    return np.frombuffer(raw, dtype=np.dtype("<u2")).astype(np.float32)


def decode_32bit(raw: bytes, *, non_finite_policy: NonFinitePolicy = "allow") -> np.ndarray:
    """Decode little-endian IEEE-754 float32 SIGPROC samples."""
    arr = np.frombuffer(raw, dtype=np.dtype("<f4")).copy()
    if non_finite_policy == "raise" and not np.all(np.isfinite(arr)):
        n_bad = int((~np.isfinite(arr)).sum())
        raise StructuralValidationError(
            f"32-bit SIGPROC payload block contains {n_bad} non-finite sample(s)."
        )
    return arr


def _decode_samples(
    raw: bytes,
    *,
    nbits: int,
    n_values: int,
    bit_offset: int,
    bitorder: BitOrder,
    signed_8bit: bool,
    non_finite_policy: NonFinitePolicy,
) -> np.ndarray:
    if nbits == 1:
        return decode_1bit(raw, n_values=n_values, bit_offset=bit_offset, bitorder=bitorder)
    if nbits == 2:
        return decode_2bit(raw, n_values=n_values, sample_offset=bit_offset // 2, bitorder=bitorder)
    if nbits == 4:
        return decode_4bit(raw, n_values=n_values, sample_offset=bit_offset // 4, bitorder=bitorder)
    if nbits == 8:
        return decode_8bit(raw, signed=signed_8bit)
    if nbits == 16:
        return decode_16bit(raw)
    if nbits == 32:
        return decode_32bit(raw, non_finite_policy=non_finite_policy)
    raise UnsupportedBitDepthError(f"Unsupported SIGPROC bit depth nbits={nbits}.")


class SigprocFilterbankReader:
    """Bounded-memory reader for SIGPROC filterbank (``.fil``, ``data_type=1``) files."""

    format_name: str = "sigproc_fil"

    def __init__(
        self,
        path: str | Path,
        *,
        bitorder: BitOrder = "big",
        signed_8bit: bool | None = None,
        strict: bool = True,
        max_block_bytes: int = DEFAULT_MAX_BLOCK_BYTES,
        non_finite_policy: NonFinitePolicy = "allow",
    ) -> None:
        if bitorder not in ("big", "little"):
            raise ValueError(f"bitorder must be 'big' or 'little', got {bitorder!r}.")
        if non_finite_policy not in ("raise", "allow"):
            raise ValueError(
                f"non_finite_policy must be 'raise' or 'allow', got {non_finite_policy!r}."
            )
        if isinstance(max_block_bytes, bool) or max_block_bytes < 1:
            raise ValueError(f"max_block_bytes must be a positive integer, got {max_block_bytes!r}.")

        self._path = Path(path)
        self._bitorder: BitOrder = bitorder
        self._signed_8bit_override = signed_8bit
        self._strict = strict
        self._max_block_bytes = int(max_block_bytes)
        self._non_finite_policy: NonFinitePolicy = non_finite_policy
        self._handle: Any | None = None
        self._header: dict[str, Any] | None = None
        self._header_len: int = 0
        self._n_time: int = 0
        self._n_if: int = 0
        self._n_chan: int = 0
        self._nbits: int = 0
        self._bits_per_step: int = 0
        self._signed_8bit_effective: bool = False
        self._dataset: ObservationDataset | None = None

    @classmethod
    def can_read(cls, path: Path) -> bool:
        """Return True if ``path`` begins with a SIGPROC ``HEADER_START`` marker."""
        target = Path(path)
        if not target.is_file():
            return False
        try:
            with target.open("rb") as handle:
                token = _read_string(handle, max_len=MAX_KEY_LEN, context="HEADER_START")
                return token == "HEADER_START"
        except (OSError, ObservationError):
            return False

    def inspect(self) -> ObservationDataset:
        """Parse and validate header metadata without loading the binary payload."""
        header, header_len = parse_sigproc_header(self._path)
        diagnostics: list[ValidationDiagnostic] = []

        # Validate required structural keys
        for req_key in ("data_type", "nchans", "nifs", "nbits"):
            if req_key not in header:
                raise InvalidObservationHeaderError(
                    f"SIGPROC header missing required keyword {req_key!r}."
                )

        data_type = int(header["data_type"])
        if data_type != 1:
            raise UnsupportedObservationFormatError(
                f"Unsupported SIGPROC data_type={data_type}; only data_type=1 (filterbank) is supported."
            )

        nbits = int(header["nbits"])
        if nbits not in SUPPORTED_NBITS:
            raise UnsupportedBitDepthError(
                f"Unsupported SIGPROC bit depth nbits={nbits}; supported: {SUPPORTED_NBITS}."
            )

        n_chan = int(header["nchans"])
        n_if = int(header["nifs"])
        if n_chan < 1 or n_chan > MAX_DIM:
            raise InvalidObservationHeaderError(f"Invalid SIGPROC nchans={n_chan}.")
        if n_if < 1 or n_if > MAX_DIM:
            raise InvalidObservationHeaderError(f"Invalid SIGPROC nifs={n_if}.")

        # Resolve 8-bit signedness explicitly
        if nbits == 8:
            if self._signed_8bit_override is not None:
                signed_8bit = bool(self._signed_8bit_override)
                if "signed" in header and bool(header["signed"]) != signed_8bit:
                    diagnostics.append(
                        ValidationDiagnostic(
                            layer="metadata",
                            severity=ValidationSeverity.WARNING,
                            field="signed",
                            code="signedness_override_conflict",
                            message=(
                                f"Caller signed_8bit={signed_8bit} overrides header "
                                f"signed={header['signed']}."
                            ),
                        )
                    )
            elif "signed" in header:
                signed_8bit = bool(header["signed"])
            else:
                signed_8bit = False
                diagnostics.append(
                    ValidationDiagnostic(
                        layer="metadata",
                        severity=ValidationSeverity.WARNING,
                        field="signed",
                        code="assumed_unsigned_8bit",
                        message=(
                            "Header lacks 'signed' keyword for 8-bit data; defaulting to "
                            "unsigned uint8. Pass signed_8bit explicitly if needed."
                        ),
                    )
                )
        else:
            signed_8bit = False

        # Compute payload geometry without reading payload bytes
        file_identity = SourceFileIdentity.from_path(self._path)
        payload_bytes = file_identity.size_bytes - header_len
        if payload_bytes < 0:
            raise TruncatedPayloadError("SIGPROC payload size is negative.")

        bits_per_step = n_if * n_chan * nbits
        total_bits = payload_bytes * 8
        n_time = total_bits // bits_per_step
        remainder_bits = total_bits % bits_per_step

        if n_time == 0:
            raise TruncatedPayloadError(
                f"SIGPROC payload ({payload_bytes} bytes) contains zero complete time samples."
            )
        if remainder_bits != 0:
            msg = (
                f"SIGPROC payload has {remainder_bits} trailing partial bit(s) "
                f"(expected multiple of {bits_per_step} bits/sample)."
            )
            if self._strict:
                raise TruncatedPayloadError(msg)
            diagnostics.append(
                ValidationDiagnostic(
                    layer="structural",
                    severity=ValidationSeverity.WARNING,
                    field="payload",
                    code="trailing_partial_sample",
                    message=msg,
                )
            )

        # Build axes & metadata without fabricating missing fields
        tsamp_val = float(header["tsamp"]) if "tsamp" in header else None
        if tsamp_val is not None and (not np.isfinite(tsamp_val) or tsamp_val <= 0.0):
            diagnostics.append(
                ValidationDiagnostic(
                    layer="metadata",
                    severity=ValidationSeverity.WARNING,
                    field="tsamp",
                    code="invalid_sampling_interval",
                    message=f"Invalid tsamp={tsamp_val!r} treated as missing.",
                )
            )
            tsamp_val = None
        time_axis = TimeAxis(n_samples=n_time, tsamp_s=tsamp_val)

        fch1 = float(header["fch1"]) if "fch1" in header else None
        foff = float(header["foff"]) if "foff" in header else None
        freq_axis = FrequencyAxis(n_chan=n_chan, fch1_mhz=fch1, foff_mhz=foff)

        tstart_epoch: TimeEpoch | None = None
        if "tstart" in header:
            tstart_val = float(header["tstart"])
            if np.isfinite(tstart_val):
                tstart_epoch = TimeEpoch(
                    mjd_float=tstart_val,
                    time_scale=None,  # SIGPROC does not declare UTC vs TAI
                    timestamp_convention="start_of_sample",
                    source="sigproc_header.tstart",
                )

        coords: SkyCoordinates | None = None
        if "src_raj" in header and "src_dej" in header:
            try:
                ra_deg = _parse_sigproc_raj(float(header["src_raj"]))
                dec_deg = _parse_sigproc_dej(float(header["src_dej"]))
                coords = SkyCoordinates(ra_deg=ra_deg, dec_deg=dec_deg, frame=None)
            except ObservationError:
                diagnostics.append(
                    ValidationDiagnostic(
                        layer="metadata",
                        severity=ValidationSeverity.WARNING,
                        field="coordinates",
                        code="invalid_coordinates",
                        message="Could not parse src_raj/src_dej into valid sky coordinates.",
                    )
                )

        tel_id = header.get("telescope_id")
        telescope_name = TELESCOPE_IDS.get(int(tel_id)) if tel_id is not None else None
        backend = f"machine_id={header['machine_id']}" if "machine_id" in header else None
        refdm = float(header["refdm"]) if "refdm" in header else None

        provenance_header = dict(header)
        provenance_header["_decoder_config"] = {
            "nbits": nbits,
            "bitorder": self._bitorder if nbits < 8 else None,
            "signed_8bit": signed_8bit if nbits == 8 else None,
            "strict": self._strict,
            "non_finite_policy": self._non_finite_policy,
        }

        obs_draft = ObservationDataset(
            observation_id=str(uuid.uuid4()),
            data_format=self.format_name,
            mode=ObservationMode.SEARCH,
            shape=(n_time, n_if, 1, n_chan),
            axis_names=SEARCH_AXIS_NAMES,
            n_if=n_if,
            polarization=PolarizationMetadata(n_pol=1, pol_type=PolarizationType.UNKNOWN),
            freq_axis=freq_axis,
            time_axis=time_axis,
            tstart_mjd=tstart_epoch,
            source_name=str(header["source_name"]) if "source_name" in header else None,
            coordinates=coords,
            telescope=telescope_name,
            backend=backend,
            data_units=None,
            data_dtype=f"sigproc_{nbits}bit",
            dispersion_measure=refdm,
            calibration=CalibrationMetadata(is_calibrated=None, scale_applied=False),
            source_file=file_identity,
            diagnostics=tuple(diagnostics),
        )
        all_diags = tuple(diagnostics) + validate_observation(obs_draft)
        provenance = IngestionProvenance(
            data_format=self.format_name,
            parser_name=PARSER_NAME,
            parser_version=PARSER_VERSION,
            ingested_at_utc=datetime.now(timezone.utc).isoformat(),
            source_file=file_identity,
            raw_header=provenance_header,
            diagnostics=all_diags,
        )
        dataset = ObservationDataset(
            observation_id=obs_draft.observation_id,
            data_format=obs_draft.data_format,
            mode=obs_draft.mode,
            shape=obs_draft.shape,
            axis_names=obs_draft.axis_names,
            n_if=obs_draft.n_if,
            polarization=obs_draft.polarization,
            freq_axis=obs_draft.freq_axis,
            time_axis=obs_draft.time_axis,
            tstart_mjd=obs_draft.tstart_mjd,
            source_name=obs_draft.source_name,
            coordinates=obs_draft.coordinates,
            telescope=obs_draft.telescope,
            backend=obs_draft.backend,
            data_units=obs_draft.data_units,
            data_dtype=obs_draft.data_dtype,
            dispersion_measure=obs_draft.dispersion_measure,
            calibration=obs_draft.calibration,
            source_file=obs_draft.source_file,
            provenance=provenance,
            diagnostics=all_diags,
        )

        self._header = header
        self._header_len = header_len
        self._n_time = n_time
        self._n_if = n_if
        self._n_chan = n_chan
        self._nbits = nbits
        self._bits_per_step = bits_per_step
        self._signed_8bit_effective = signed_8bit
        self._dataset = dataset
        return dataset

    def validate(self) -> tuple[ValidationDiagnostic, ...]:
        """Return validation diagnostics for the inspected observation."""
        ds = self._dataset if self._dataset is not None else self.inspect()
        return ds.diagnostics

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
        """Read a bounded contiguous time block via direct byte seeking."""
        if self._dataset is None:
            self.inspect()

        if isinstance(start, bool) or not isinstance(start, int) or start < 0 or start >= self._n_time:
            raise StructuralValidationError(
                f"start ({start}) must be an integer in [0, {self._n_time})."
            )
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise StructuralValidationError(f"count ({count}) must be a positive integer.")

        actual_count = min(count, self._n_time - start)
        start_bit = start * self._bits_per_step
        total_bits = actual_count * self._bits_per_step

        first_byte = start_bit // 8
        bit_offset = start_bit % 8
        end_byte = (start_bit + total_bits + 7) // 8
        bytes_to_read = end_byte - first_byte

        if bytes_to_read > self._max_block_bytes:
            raise StructuralValidationError(
                f"Requested block ({bytes_to_read} bytes) exceeds max_block_bytes "
                f"({self._max_block_bytes})."
            )

        if self._handle is None or self._handle.closed:
            self._handle = self._path.open("rb")

        self._handle.seek(self._header_len + first_byte)
        raw = self._handle.read(bytes_to_read)
        if len(raw) != bytes_to_read:
            raise TruncatedPayloadError(
                f"Unexpected EOF while reading SIGPROC block: expected {bytes_to_read} bytes, got {len(raw)}."
            )

        n_values = actual_count * self._n_if * self._n_chan
        decoded = _decode_samples(
            raw,
            nbits=self._nbits,
            n_values=n_values,
            bit_offset=bit_offset,
            bitorder=self._bitorder,
            signed_8bit=self._signed_8bit_effective,
            non_finite_policy=self._non_finite_policy,
        )
        cube = decoded.reshape((actual_count, self._n_if, 1, self._n_chan))

        if freq_slice is not None:
            cube = cube[:, :, :, freq_slice]
        if pol_indices is not None:
            cube = cube[:, :, list(pol_indices), :]

        return ObservationBlock(
            data=cube,
            mode=ObservationMode.SEARCH,
            axis_names=SEARCH_AXIS_NAMES,
            start_index=start,
            data_units=None,
            scale_applied=False,
        )

    def close(self) -> None:
        if self._handle is not None and not self._handle.closed:
            self._handle.close()
        self._handle = None
