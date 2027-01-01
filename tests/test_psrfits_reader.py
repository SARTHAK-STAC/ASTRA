"""Comprehensive unit tests for the ASTRA v0.3 PSRFITS (.fits) reader."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astra.astronomy import (
    FOLD_AXIS_NAMES,
    SEARCH_AXIS_NAMES,
    MetadataConflictError,
    ObservationMode,
    ObservationReader,
    PolarizationType,
    ProcessingCompatibilityError,
    PsrfitsReader,
    ReaderRegistry,
    StructuralValidationError,
    TruncatedPayloadError,
    UnsupportedObservationFormatError,
)
from astra.ingestion import load_signal


def _build_fold_psrfits(
    path: Path,
    *,
    n_subint: int = 2,
    n_pol: int = 4,
    n_chan: int = 4,
    n_bin: int = 8,
    pol_type: str = "IQUV",
    varying_freq: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw_data = np.arange(n_subint * n_pol * n_chan * n_bin, dtype=np.int16).reshape(
        n_subint, n_pol, n_chan, n_bin
    )
    dat_freq = np.vstack(
        [
            np.linspace(1400.0, 1430.0, n_chan) + (i * 0.5 if varying_freq else 0.0)
            for i in range(n_subint)
        ]
    ).astype(np.float64)
    dat_wts = np.ones((n_subint, n_chan), dtype=np.float32)
    dat_wts[1, 2] = 0.0  # RFI-zapped channel
    dat_scl = np.full((n_subint, n_pol * n_chan), 2.0, dtype=np.float32)
    dat_offs = np.full((n_subint, n_pol * n_chan), 10.0, dtype=np.float32)
    tsubint = np.full(n_subint, 10.0, dtype=np.float64)
    offs_sub = np.array([5.0 + 10.0 * i for i in range(n_subint)], dtype=np.float64)

    pri = fits.Header()
    pri["FITSTYPE"] = "PSRFITS"
    pri["OBS_MODE"] = "PSR"
    pri["TELESCOP"] = "Parkes"
    pri["SRC_NAME"] = "J0437-4715"
    pri["RA"] = "04:37:15.88"
    pri["DEC"] = "-47:15:09.1"
    pri["FRONTEND"] = "MULTI"
    pri["BACKEND"] = "PDFB4"
    pri["STT_IMJD"] = 59000
    pri["STT_SMJD"] = 3600
    pri["STT_OFFS"] = 0.25

    cols = fits.ColDefs(
        [
            fits.Column(name="TSUBINT", format="1D", array=tsubint),
            fits.Column(name="OFFS_SUB", format="1D", array=offs_sub),
            fits.Column(name="DAT_FREQ", format=f"{n_chan}D", array=dat_freq),
            fits.Column(name="DAT_WTS", format=f"{n_chan}E", array=dat_wts),
            fits.Column(name="DAT_SCL", format=f"{n_pol * n_chan}E", array=dat_scl),
            fits.Column(name="DAT_OFFS", format=f"{n_pol * n_chan}E", array=dat_offs),
            fits.Column(
                name="DATA",
                format=f"{n_pol * n_chan * n_bin}I",
                dim=f"({n_bin},{n_chan},{n_pol})",
                array=raw_data,
            ),
        ]
    )
    subint = fits.BinTableHDU.from_columns(cols, name="SUBINT")
    subint.header["NCHAN"] = n_chan
    subint.header["NPOL"] = n_pol
    subint.header["NBIN"] = n_bin
    subint.header["NSBLK"] = 1
    subint.header["NBITS"] = 16
    subint.header["POL_TYPE"] = pol_type
    subint.header["INT_UNIT"] = "Jy"
    subint.header["DM"] = 2.64

    fits.HDUList([fits.PrimaryHDU(header=pri), subint]).writeto(path, overwrite=True)
    return raw_data, dat_freq, dat_wts, dat_scl, dat_offs


def _build_search_psrfits(
    path: Path,
    *,
    n_subint: int = 2,
    nsblk: int = 4,
    n_pol: int = 2,
    n_chan: int = 3,
    obs_mode: str = "SEARCH",
    nbin_override: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw_data = np.arange(n_subint * nsblk * n_pol * n_chan, dtype=np.uint8).reshape(
        n_subint, nsblk, n_pol, n_chan
    )
    dat_freq = np.tile(np.linspace(1500.0, 1480.0, n_chan), (n_subint, 1)).astype(np.float64)
    dat_wts = np.ones((n_subint, n_chan), dtype=np.float32)
    dat_scl = np.full((n_subint, n_pol * n_chan), 0.5, dtype=np.float32)
    dat_offs = np.full((n_subint, n_pol * n_chan), -1.0, dtype=np.float32)

    pri = fits.Header()
    pri["FITSTYPE"] = "PSRFITS"
    pri["OBS_MODE"] = obs_mode
    pri["TELESCOP"] = "GBT"
    pri["STT_IMJD"] = 60100
    pri["STT_SMJD"] = 100
    pri["STT_OFFS"] = 0.0

    cols = fits.ColDefs(
        [
            fits.Column(name="DAT_FREQ", format=f"{n_chan}D", array=dat_freq),
            fits.Column(name="DAT_WTS", format=f"{n_chan}E", array=dat_wts),
            fits.Column(name="DAT_SCL", format=f"{n_pol * n_chan}E", array=dat_scl),
            fits.Column(name="DAT_OFFS", format=f"{n_pol * n_chan}E", array=dat_offs),
            fits.Column(
                name="DATA",
                format=f"{nsblk * n_pol * n_chan}B",
                dim=f"({n_chan},{n_pol},{nsblk})",
                array=raw_data,
            ),
        ]
    )
    subint = fits.BinTableHDU.from_columns(cols, name="SUBINT")
    subint.header["NCHAN"] = n_chan
    subint.header["NPOL"] = n_pol
    subint.header["NSBLK"] = nsblk
    subint.header["NBITS"] = 8
    subint.header["TBIN"] = 6.4e-5
    subint.header["POL_TYPE"] = "AABB"
    if nbin_override is not None:
        subint.header["NBIN"] = nbin_override

    fits.HDUList([fits.PrimaryHDU(header=pri), subint]).writeto(path, overwrite=True)
    return raw_data, dat_scl, dat_offs


def test_generic_fits_not_classified_as_psrfits(tmp_path: Path) -> None:
    generic = tmp_path / "generic.fits"
    hdr = fits.Header()
    hdr["SRATE_HZ"] = 100.0
    fits.PrimaryHDU(data=np.ones(32), header=hdr).writeto(generic)

    assert PsrfitsReader.can_read(generic) is False
    with pytest.raises(UnsupportedObservationFormatError):
        with PsrfitsReader(generic) as reader:
            reader.inspect()

    # v0.1 generic FITS loader remains completely unaffected
    ds = load_signal(generic)
    assert ds.data_format == "fits"
    assert ds.num_samples == 32


def test_fold_mode_psrfits_scaling_weights_and_subint_freqs(tmp_path: Path) -> None:
    fits_path = tmp_path / "fold.fits"
    raw, dat_freq, dat_wts, dat_scl, dat_offs = _build_fold_psrfits(fits_path)

    with PsrfitsReader(fits_path) as reader:
        assert isinstance(reader, ObservationReader)
        assert PsrfitsReader.can_read(fits_path) is True
        ds = reader.inspect()

        assert ds.mode == ObservationMode.FOLD
        assert ds.shape == (2, 1, 4, 4, 8)
        assert ds.axis_names == FOLD_AXIS_NAMES
        assert ds.polarization.pol_type == PolarizationType.STOKES
        assert ds.polarization.labels == ("I", "Q", "U", "V")
        assert ds.freq_axis.is_subint_dependent is True
        np.testing.assert_allclose(ds.freq_axis.get_centers(1), dat_freq[1])
        assert ds.tstart_mjd is not None
        assert ds.tstart_mjd.time_scale is None
        assert ds.tstart_mjd.mjd_float == pytest.approx(59000.0 + 3600.25 / 86400.0)
        assert ds.dispersion_measure == pytest.approx(2.64)
        assert ds.source_file is not None
        assert ds.source_file.sha256 == hashlib.sha256(fits_path.read_bytes()).hexdigest()
        assert ds.provenance is not None
        assert str(tmp_path) not in ds.provenance.canonical_json()

        # Scaled block check: raw * 2.0 + 10.0
        blk_scaled = reader.read_block(start=0, count=2, apply_scaling=True)
        expected = raw.astype(np.float32) * 2.0 + 10.0
        np.testing.assert_allclose(blk_scaled.data[:, 0, :, :, :], expected)
        assert blk_scaled.scale_applied is True
        assert blk_scaled.valid_mask is not None
        assert bool(blk_scaled.valid_mask[1, 2]) is False  # zero-weighted channel

        # apply_weights=True is rejected so statistical weights never distort physical amplitudes
        with pytest.raises(ProcessingCompatibilityError, match="DAT_WTS"):
            reader.read_block(start=1, count=1, apply_scaling=True, apply_weights=True)

        # Unscaled raw block matches raw values
        blk_raw = reader.read_block(start=0, count=1, apply_scaling=False)
        np.testing.assert_allclose(blk_raw.data[0, 0], raw[0].astype(np.float32))
        assert blk_raw.scale_applied is False


def test_search_mode_psrfits_cross_row_block_read(tmp_path: Path) -> None:
    fits_path = tmp_path / "search.fits"
    raw, _, _ = _build_search_psrfits(fits_path, n_subint=2, nsblk=4, n_pol=2, n_chan=3)

    reg = ReaderRegistry()
    reg.register(PsrfitsReader)
    assert reg.resolve(fits_path) is PsrfitsReader

    with PsrfitsReader(fits_path) as reader:
        ds = reader.inspect()
        assert ds.mode == ObservationMode.SEARCH
        assert ds.shape == (8, 1, 2, 3)
        assert ds.axis_names == SEARCH_AXIS_NAMES
        assert ds.polarization.pol_type == PolarizationType.DUAL_LIN
        assert ds.time_axis is not None and ds.time_axis.tsamp_s == pytest.approx(6.4e-5)

        # Read across SUBINT row boundary (samples 2..5 span row 0 and row 1)
        blk = reader.read_block(start=2, count=4, apply_scaling=True)
        flat_raw = raw.reshape(8, 2, 3).astype(np.float32)
        expected = flat_raw[2:6] * 0.5 - 1.0
        assert blk.data.shape == (4, 1, 2, 3)
        np.testing.assert_allclose(blk.data[:, 0, :, :], expected)


def test_psrfits_conflicts_unsupported_modes_and_limits(tmp_path: Path) -> None:
    # Unsupported OBS_MODE
    cal_path = tmp_path / "cal.fits"
    _build_search_psrfits(cal_path, obs_mode="CAL")
    with pytest.raises(UnsupportedObservationFormatError, match="CAL"):
        with PsrfitsReader(cal_path) as reader:
            reader.inspect()

    # Conflicting OBS_MODE='SEARCH' with NBIN=8
    conflict_path = tmp_path / "conflict.fits"
    _build_search_psrfits(conflict_path, obs_mode="SEARCH", nbin_override=8)
    with pytest.raises(MetadataConflictError, match="NBIN"):
        with PsrfitsReader(conflict_path) as reader:
            reader.inspect()

    # Unsupported POL_TYPE emits warning and leaves UNKNOWN
    unk_pol = tmp_path / "unk_pol.fits"
    _build_fold_psrfits(unk_pol, pol_type="CUSTOM_XY")
    with PsrfitsReader(unk_pol) as reader:
        ds = reader.inspect()
        assert ds.polarization.pol_type == PolarizationType.UNKNOWN
        assert "unsupported_pol_type" in {d.code for d in ds.diagnostics}

    # Oversized block request rejected
    with PsrfitsReader(unk_pol, max_block_bytes=16) as reader:
        with pytest.raises(StructuralValidationError, match="max_block_bytes"):
            reader.read_block(start=0, count=1)


def test_psrfits_preserves_explicit_zero_dm(tmp_path: Path) -> None:
    """Regression test: SUBINT DM=0.0 must not be replaced by a nonzero PRIMARY DM."""
    fits_path = tmp_path / "zero_dm.fits"
    _build_fold_psrfits(fits_path)
    with fits.open(fits_path, mode="update") as hdul:
        hdul[0].header["DM"] = 99.9
        hdul["SUBINT"].header["DM"] = 0.0
    with PsrfitsReader(fits_path) as reader:
        ds = reader.inspect()
        assert ds.dispersion_measure == 0.0


def test_psrfits_non_unit_weights_do_not_alter_physical_amplitudes(tmp_path: Path) -> None:
    fits_path = tmp_path / "non_unit_wts.fits"
    raw, _, _, _, _ = _build_fold_psrfits(fits_path)
    with fits.open(fits_path, mode="update") as hdul:
        hdul["SUBINT"].data["DAT_WTS"][0, :] = np.array([0.0, 2.5, 10.0, 0.25], dtype=np.float32)

    with PsrfitsReader(fits_path) as reader:
        blk = reader.read_block(start=0, count=1, apply_scaling=True, apply_weights=False)
        expected_phys = raw[0].astype(np.float32) * 2.0 + 10.0
        np.testing.assert_allclose(blk.data[0, 0], expected_phys)
        assert blk.weights is not None
        np.testing.assert_allclose(blk.weights[0], [0.0, 2.5, 10.0, 0.25])
        assert blk.valid_mask is not None
        assert blk.valid_mask[0].tolist() == [False, True, True, True]


@pytest.mark.parametrize("nbits", [1, 2, 4])
def test_psrfits_truncated_packed_search_rows_raise(tmp_path: Path, nbits: int) -> None:
    fits_path = tmp_path / f"trunc_{nbits}bit.fits"
    nsblk, n_pol, n_chan = 8, 2, 4  # 64 samples total
    n_values = nsblk * n_pol * n_chan
    expected_bytes = (n_values * nbits + 7) // 8
    short_bytes = np.zeros(expected_bytes - 1, dtype=np.uint8)

    pri = fits.Header()
    pri["FITSTYPE"] = "PSRFITS"
    pri["OBS_MODE"] = "SEARCH"
    cols = fits.ColDefs(
        [
            fits.Column(name="DATA", format=f"{short_bytes.size}B", array=np.array([short_bytes])),
        ]
    )
    subint = fits.BinTableHDU.from_columns(cols, name="SUBINT")
    subint.header["NCHAN"] = n_chan
    subint.header["NPOL"] = n_pol
    subint.header["NSBLK"] = nsblk
    subint.header["NBITS"] = nbits
    fits.HDUList([fits.PrimaryHDU(header=pri), subint]).writeto(fits_path, overwrite=True)

    with PsrfitsReader(fits_path) as reader:
        reader.inspect()
        with pytest.raises(TruncatedPayloadError, match=f"{nbits}-bit"):
            reader.read_block(start=0, count=4)


def test_psrfits_16bit_signed_values_preserved(tmp_path: Path) -> None:
    """Confirm FITS signed 16-bit (TFORM='I') negative/zero/positive values are preserved."""
    fits_path = tmp_path / "signed16.fits"
    raw = np.array([[[[-32768, -1, 0, 32767]]]], dtype=np.int16)  # (1, 1, 1, 4)

    pri = fits.Header()
    pri["FITSTYPE"] = "PSRFITS"
    pri["OBS_MODE"] = "PSR"
    cols = fits.ColDefs(
        [
            fits.Column(name="DATA", format="4I", dim="(4,1,1)", array=raw),
        ]
    )
    subint = fits.BinTableHDU.from_columns(cols, name="SUBINT")
    subint.header["NCHAN"] = 1
    subint.header["NPOL"] = 1
    subint.header["NBIN"] = 4
    subint.header["NSBLK"] = 1
    subint.header["NBITS"] = 16
    fits.HDUList([fits.PrimaryHDU(header=pri), subint]).writeto(fits_path, overwrite=True)

    with PsrfitsReader(fits_path) as reader:
        blk = reader.read_block(start=0, count=1, apply_scaling=False)
        np.testing.assert_array_equal(blk.data[0, 0, 0, 0], [-32768.0, -1.0, 0.0, 32767.0])


def test_psrfits_2bit_lut_and_zero_off_ignored(tmp_path: Path) -> None:
    """Verify dspsr/sigpyproc 2-bit levels {-2, -0.5, 0.5, 2} and ZERO_OFF ignored."""
    fits_path = tmp_path / "twobit.fits"
    # Byte 0x1B = 0b00_01_10_11 -> codes [0, 1, 2, 3] (MSB-first)
    raw = np.array([[0x1B]], dtype=np.uint8)
    pri = fits.Header()
    pri["FITSTYPE"] = "PSRFITS"
    pri["OBS_MODE"] = "SEARCH"
    cols = fits.ColDefs(
        [
            fits.Column(name="DAT_SCL", format="4E", array=np.array([[2.0, 2.0, 2.0, 2.0]], dtype=np.float32)),
            fits.Column(name="DAT_OFFS", format="4E", array=np.array([[1.0, 1.0, 1.0, 1.0]], dtype=np.float32)),
            fits.Column(name="DATA", format="1B", array=raw),
        ]
    )
    subint = fits.BinTableHDU.from_columns(cols, name="SUBINT")
    subint.header["NCHAN"] = 4
    subint.header["NPOL"] = 1
    subint.header["NSBLK"] = 1
    subint.header["NBITS"] = 2
    subint.header["ZERO_OFF"] = 99.0  # Must be ignored for 2-bit
    fits.HDUList([fits.PrimaryHDU(header=pri), subint]).writeto(fits_path, overwrite=True)

    with PsrfitsReader(fits_path) as reader:
        blk_raw = reader.read_block(start=0, count=1, apply_scaling=False)
        np.testing.assert_array_equal(blk_raw.data[0, 0, 0], [-2.0, -0.5, 0.5, 2.0])
        blk_scaled = reader.read_block(start=0, count=1, apply_scaling=True)
        np.testing.assert_allclose(blk_scaled.data[0, 0, 0], [-3.0, 0.0, 2.0, 5.0])


def test_psrfits_zero_off_and_signint_for_8bit(tmp_path: Path) -> None:
    """Verify SIGNINT=1 signed 8-bit decoding and ZERO_OFF subtracted before scloffs."""
    fits_path = tmp_path / "signed8_zerooff.fits"
    raw = np.array([[0, 127, 128, 255]], dtype=np.uint8)
    pri = fits.Header()
    pri["FITSTYPE"] = "PSRFITS"
    pri["OBS_MODE"] = "SEARCH"
    cols = fits.ColDefs(
        [
            fits.Column(name="DAT_SCL", format="4E", array=np.array([[2.0, 2.0, 2.0, 2.0]], dtype=np.float32)),
            fits.Column(name="DAT_OFFS", format="4E", array=np.array([[10.0, 10.0, 10.0, 10.0]], dtype=np.float32)),
            fits.Column(name="DATA", format="4B", array=raw),
        ]
    )
    subint = fits.BinTableHDU.from_columns(cols, name="SUBINT")
    subint.header["NCHAN"] = 4
    subint.header["NPOL"] = 1
    subint.header["NSBLK"] = 1
    subint.header["NBITS"] = 8
    subint.header["SIGNINT"] = 1
    subint.header["ZERO_OFF"] = 5.0
    fits.HDUList([fits.PrimaryHDU(header=pri), subint]).writeto(fits_path, overwrite=True)

    with PsrfitsReader(fits_path) as reader:
        blk_raw = reader.read_block(start=0, count=1, apply_scaling=False)
        np.testing.assert_array_equal(blk_raw.data[0, 0, 0], [0.0, 127.0, -128.0, -1.0])
        blk_scaled = reader.read_block(start=0, count=1, apply_scaling=True)
        expected = (np.array([0.0, 127.0, -128.0, -1.0]) - 5.0) * 2.0 + 10.0
        np.testing.assert_allclose(blk_scaled.data[0, 0, 0], expected)




