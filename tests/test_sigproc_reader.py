"""Comprehensive unit tests for the ASTRA v0.3 SIGPROC (.fil) reader."""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from astra.astronomy import (
    SEARCH_AXIS_NAMES,
    FrequencyOrder,
    InvalidObservationHeaderError,
    ObservationMode,
    ObservationReader,
    ReaderRegistry,
    SigprocFilterbankReader,
    StructuralValidationError,
    TruncatedPayloadError,
    UnsupportedBitDepthError,
    UnsupportedObservationFormatError,
)
from astra.astronomy.readers.sigproc import (
    SIGPROC_HEADER_TYPES,
    decode_1bit,
    decode_2bit,
    decode_4bit,
    decode_8bit,
    decode_16bit,
    decode_32bit,
)


def _pack_str(s: str) -> bytes:
    encoded = s.encode("ascii")
    return struct.pack("<i", len(encoded)) + encoded


def _build_sigproc_header(fields: dict[str, Any]) -> bytes:
    parts = [_pack_str("HEADER_START")]
    for key, val in fields.items():
        parts.append(_pack_str(key))
        ftype = SIGPROC_HEADER_TYPES[key]
        if ftype == "str":
            parts.append(_pack_str(str(val)))
        elif ftype == "byte":
            parts.append(struct.pack("<b", int(val)))
        elif ftype == "int":
            parts.append(struct.pack("<i", int(val)))
        else:
            parts.append(struct.pack("<d", float(val)))
    parts.append(_pack_str("HEADER_END"))
    return b"".join(parts)


def _write_fil(path: Path, fields: dict[str, Any], payload: bytes) -> Path:
    path.write_bytes(_build_sigproc_header(fields) + payload)
    return path


def _base_header(**overrides: Any) -> dict[str, Any]:
    hdr: dict[str, Any] = {
        "telescope_id": 6,  # GBT
        "machine_id": 10,
        "data_type": 1,
        "source_name": "TEST_SRC",
        "src_raj": 53431.97,  # 05:34:31.97
        "src_dej": 220052.1,  # +22:00:52.1
        "fch1": 1500.0,
        "foff": -1.5,
        "nchans": 4,
        "nifs": 2,
        "nbits": 8,
        "tstart": 60000.5,
        "tsamp": 6.4e-5,
        "refdm": 26.76,
    }
    hdr.update(overrides)
    return hdr


def test_sigproc_reader_protocol_and_registry(tmp_path: Path) -> None:
    fil = _write_fil(tmp_path / "ok.fil", _base_header(), bytes(range(8 * 4)))
    reader = SigprocFilterbankReader(fil)
    assert isinstance(reader, ObservationReader)
    assert SigprocFilterbankReader.can_read(fil) is True

    not_fil = tmp_path / "other.bin"
    not_fil.write_bytes(b"NOT_SIGPROC_DATA")
    assert SigprocFilterbankReader.can_read(not_fil) is False

    reg = ReaderRegistry()
    reg.register(SigprocFilterbankReader)
    assert reg.resolve(fil) is SigprocFilterbankReader
    reader.close()


def test_packed_bit_order_distinguishes_msb_and_lsb() -> None:
    # 1-bit: 0b10110000 = 0xB0
    raw1 = bytes([0xB0])
    np.testing.assert_array_equal(decode_1bit(raw1, n_values=8, bitorder="big"), [1, 0, 1, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(decode_1bit(raw1, n_values=8, bitorder="little"), [0, 0, 0, 0, 1, 1, 0, 1])

    # 2-bit: 0b11_10_01_00 = 0xE4
    raw2 = bytes([0xE4])
    np.testing.assert_array_equal(decode_2bit(raw2, n_values=4, bitorder="big"), [3, 2, 1, 0])
    np.testing.assert_array_equal(decode_2bit(raw2, n_values=4, bitorder="little"), [0, 1, 2, 3])

    # 4-bit: 0xA3 -> high=10, low=3
    raw4 = bytes([0xA3])
    np.testing.assert_array_equal(decode_4bit(raw4, n_values=2, bitorder="big"), [10, 3])
    np.testing.assert_array_equal(decode_4bit(raw4, n_values=2, bitorder="little"), [3, 10])


def test_8bit_signedness_16bit_unsigned_and_32bit_float(tmp_path: Path) -> None:
    # 8-bit unsigned vs signed
    raw8 = bytes([0, 127, 128, 255])
    np.testing.assert_array_equal(decode_8bit(raw8, signed=False), [0, 127, 128, 255])
    np.testing.assert_array_equal(decode_8bit(raw8, signed=True), [0, 127, -128, -1])

    # 8-bit missing 'signed' header emits warning and defaults to uint8
    fil8 = _write_fil(tmp_path / "u8.fil", _base_header(nchans=2, nifs=1, nbits=8), raw8)
    r8 = SigprocFilterbankReader(fil8)
    ds8 = r8.inspect()
    codes = {d.code for d in ds8.diagnostics}
    assert "assumed_unsigned_8bit" in codes
    assert r8.read_block(start=0, count=2).data.ravel().tolist() == [0, 127, 128, 255]
    r8.close()

    # 16-bit: 8-bit 'signed=1' flag must NOT change 16-bit unsigned interpretation
    vals16 = np.array([0, 1000, 40000, 65535], dtype="<u2")
    np.testing.assert_array_equal(decode_16bit(vals16.tobytes()), [0, 1000, 40000, 65535])
    fil16 = _write_fil(
        tmp_path / "u16.fil",
        _base_header(nchans=2, nifs=1, nbits=16, signed=1),
        vals16.tobytes(),
    )
    r16 = SigprocFilterbankReader(fil16)
    assert r16.read_block(start=0, count=2).data.ravel().tolist() == [0, 1000, 40000, 65535]
    r16.close()

    # 32-bit float including non-finite handling
    vals32 = np.array([1.25, -3.5, np.nan, np.inf], dtype="<f4")
    arr32 = decode_32bit(vals32.tobytes(), non_finite_policy="allow")
    assert np.isnan(arr32[2]) and np.isinf(arr32[3])
    with pytest.raises(StructuralValidationError, match="non-finite"):
        decode_32bit(vals32.tobytes(), non_finite_policy="raise")


def test_packed_block_reads_cross_byte_boundaries(tmp_path: Path) -> None:
    # 1-bit, nifs=1, nchans=3 -> 3 bits per time step (crosses byte boundaries!)
    n_time, n_if, n_chan = 8, 1, 3
    truth = np.array(
        [
            [1, 0, 1],
            [0, 1, 0],
            [1, 1, 0],
            [0, 0, 1],
            [1, 1, 1],
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 1],
        ],
        dtype=np.uint8,
    )
    packed = np.packbits(truth.ravel(), bitorder="big").tobytes()  # 24 bits = 3 bytes exact
    fil = _write_fil(
        tmp_path / "packed1.fil",
        _base_header(nchans=n_chan, nifs=n_if, nbits=1),
        packed,
    )
    reader = SigprocFilterbankReader(fil, bitorder="big")
    ds = reader.inspect()
    assert ds.shape == (n_time, n_if, 1, n_chan)
    assert ds.axis_names == SEARCH_AXIS_NAMES
    assert ds.mode == ObservationMode.SEARCH
    assert ds.freq_axis.order == FrequencyOrder.DESCENDING
    assert ds.tstart_mjd is not None and ds.tstart_mjd.time_scale is None

    # Read blocks starting inside packed byte boundaries (start=1, 3, 6)
    b1 = reader.read_block(start=1, count=2)
    np.testing.assert_array_equal(b1.data[:, 0, 0, :], truth[1:3])
    b2 = reader.read_block(start=3, count=3)
    np.testing.assert_array_equal(b2.data[:, 0, 0, :], truth[3:6])
    # Final partial block (request count=10 when only 2 remain)
    b3 = reader.read_block(start=6, count=10)
    assert b3.data.shape == (2, 1, 1, 3)
    np.testing.assert_array_equal(b3.data[:, 0, 0, :], truth[6:8])
    # Repeated reads are identical
    np.testing.assert_array_equal(reader.read_block(start=1, count=2).data, b1.data)
    reader.close()


def test_sigproc_metadata_provenance_and_error_cases(tmp_path: Path) -> None:
    payload = np.arange(32, dtype="<f4").tobytes()
    fil = _write_fil(
        tmp_path / "prov.fil",
        _base_header(nchans=4, nifs=2, nbits=32),
        payload,
    )
    reader = SigprocFilterbankReader(fil, max_block_bytes=16)
    ds = reader.inspect()
    assert ds.telescope == "GBT"
    assert ds.source_name == "TEST_SRC"
    assert ds.coordinates is not None
    assert ds.dispersion_measure == pytest.approx(26.76)
    assert ds.source_file is not None
    assert ds.source_file.sha256 == hashlib.sha256(fil.read_bytes()).hexdigest()
    assert ds.provenance is not None
    assert str(tmp_path) not in ds.provenance.canonical_json()

    # Oversized block request rejected
    with pytest.raises(StructuralValidationError, match="max_block_bytes"):
        reader.read_block(start=0, count=2)
    reader.close()

    # Unsupported data_type
    bad_dt = _write_fil(tmp_path / "dt2.fil", _base_header(data_type=2), payload)
    with pytest.raises(UnsupportedObservationFormatError, match="data_type"):
        SigprocFilterbankReader(bad_dt).inspect()

    # Unsupported nbits
    bad_nb = _write_fil(tmp_path / "nb3.fil", _base_header(nbits=3), payload)
    with pytest.raises(UnsupportedBitDepthError, match="nbits=3"):
        SigprocFilterbankReader(bad_nb).inspect()

    # Unknown header key rejected (never guesses binary type)
    unk_path = tmp_path / "unk.fil"
    unk_path.write_bytes(
        _pack_str("HEADER_START") + _pack_str("mystery_key") + struct.pack("<i", 1) + _pack_str("HEADER_END") + payload
    )
    with pytest.raises(InvalidObservationHeaderError, match="Unknown SIGPROC header keyword"):
        SigprocFilterbankReader(unk_path).inspect()

    # Missing HEADER_END
    trunc_hdr = tmp_path / "trunc_hdr.fil"
    trunc_hdr.write_bytes(_pack_str("HEADER_START") + _pack_str("nchans") + struct.pack("<i", 4))
    with pytest.raises(InvalidObservationHeaderError):
        SigprocFilterbankReader(trunc_hdr).inspect()

    # Truncated payload rejected in strict mode
    trunc_pay = _write_fil(tmp_path / "trunc_pay.fil", _base_header(nchans=4, nifs=2, nbits=8), b"\x01\x02\x03")
    with pytest.raises(TruncatedPayloadError):
        SigprocFilterbankReader(trunc_pay, strict=True).inspect()


def test_sigproc_signed_header_is_single_byte(tmp_path: Path) -> None:
    """Regression test: SIGPROC 'signed' header keyword is 1 byte (<b), matching sigpyproc 2.0.0."""
    assert SIGPROC_HEADER_TYPES["signed"] == "byte"
    hdr_bytes = _build_sigproc_header(_base_header(nchans=2, nifs=1, nbits=8, signed=1))
    hdr_no_signed = _build_sigproc_header(_base_header(nchans=2, nifs=1, nbits=8))
    # Length difference = len(int32 len) + len("signed") + 1 byte value = 4 + 6 + 1 = 11 bytes
    assert len(hdr_bytes) - len(hdr_no_signed) == 11

    fil = tmp_path / "signed_byte.fil"
    fil.write_bytes(hdr_bytes + bytes([0, 127, 128, 255]))
    reader = SigprocFilterbankReader(fil)
    try:
        ds = reader.inspect()
        assert ds.shape == (2, 1, 1, 2)
        np.testing.assert_array_equal(reader.read_block(start=0, count=2).data.ravel(), [0, 127, -128, -1])
    finally:
        reader.close()

