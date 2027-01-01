"""PSRFITS (``.fits``) observation reader for ASTRA v0.3.

Supports both:
- Search mode (``OBS_MODE='SEARCH'``): canonical shape ``(n_time, 1, n_pol, n_chan)``
- Fold mode   (``OBS_MODE='PSR'``):    canonical shape ``(n_subint, 1, n_pol, n_chan, n_bin)``

Strict identification: requires ``PRIMARY["FITSTYPE"] == "PSRFITS"`` AND a
``SUBINT`` binary-table extension HDU. Generic FITS files are rejected and
continue to be served by v0.1 ``astra.ingestion.loader.load_signal()``.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy import units as u

from astra.astronomy.axes import FrequencyAxis, TimeAxis
from astra.astronomy.errors import (
    InvalidObservationHeaderError,
    MetadataConflictError,
    MetadataValidationError,
    ObservationError,
    ProcessingCompatibilityError,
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
from astra.astronomy.models import (
    FOLD_AXIS_NAMES,
    SEARCH_AXIS_NAMES,
    ObservationBlock,
    ObservationDataset,
)
from astra.astronomy.provenance import IngestionProvenance, SourceFileIdentity
from astra.astronomy.readers.sigproc import BitOrder, decode_1bit, decode_2bit, decode_4bit
from astra.astronomy.validation import validate_observation

PARSER_NAME = "astra.psrfits"
PARSER_VERSION = "0.3.0"
DEFAULT_MAX_BLOCK_BYTES = 64 * 1024 * 1024  # 64 MiB

OPTIONAL_EXTENSIONS: tuple[str, ...] = (
    "HISTORY",
    "PSRPARAM",
    "POLYCO",
    "T2PREDICT",
    "BANDPASS",
    "CAL_INFO",
)

# dspsr / sigpyproc 2.0.0 PSRFITS 2-bit search-mode lookup levels.
_PSRFITS_TWO_BIT_LUT = np.array([-2.0, -0.5, 0.5, 2.0], dtype=np.float32)

POL_TYPE_MAP: dict[str, tuple[PolarizationType, tuple[str, ...] | None]] = {
    "I": (PolarizationType.INTENSITY, ("I",)),
    "AA+BB": (PolarizationType.INTENSITY, ("AA+BB",)),
    "XX+YY": (PolarizationType.INTENSITY, ("XX+YY",)),
    "AABB": (PolarizationType.DUAL_LIN, ("AA", "BB")),
    "XXYY": (PolarizationType.DUAL_LIN, ("XX", "YY")),
    "AABBCRCI": (PolarizationType.COHERENCY, ("AA", "BB", "CR", "CI")),
    "XXYYCRCI": (PolarizationType.COHERENCY, ("XX", "YY", "CR", "CI")),
    "IQUV": (PolarizationType.STOKES, ("I", "Q", "U", "V")),
    "STOKES": (PolarizationType.STOKES, ("I", "Q", "U", "V")),
}


def _header_str(header: fits.Header, key: str) -> str | None:
    if key not in header:
        return None
    val = str(header[key]).strip()
    return val if val else None


def _header_float(header: fits.Header, key: str) -> float | None:
    if key not in header:
        return None
    try:
        val = float(header[key])
    except (TypeError, ValueError):
        return None
    return val if np.isfinite(val) else None


def _header_int(header: fits.Header, key: str) -> int | None:
    if key not in header:
        return None
    val = header[key]
    if isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _parse_psrfits_coords(primary: fits.Header) -> SkyCoordinates | None:
    ra_raw = _header_str(primary, "RA")
    dec_raw = _header_str(primary, "DEC")
    if ra_raw is None or dec_raw is None:
        return None
    try:
        coord = SkyCoord(ra_raw, dec_raw, unit=(u.hourangle, u.deg))
        return SkyCoordinates(
            ra_deg=float(coord.ra.deg),
            dec_deg=float(coord.dec.deg),
            frame=_header_str(primary, "EQUINOX") or None,
        )
    except Exception:
        return None


def _parse_pol_metadata(subint_hdr: fits.Header, n_pol: int) -> tuple[PolarizationMetadata, list[ValidationDiagnostic]]:
    diags: list[ValidationDiagnostic] = []
    raw_pol = _header_str(subint_hdr, "POL_TYPE")
    if raw_pol is None:
        return PolarizationMetadata(n_pol=n_pol, pol_type=PolarizationType.UNKNOWN), diags

    key = raw_pol.upper()
    if key not in POL_TYPE_MAP:
        diags.append(
            ValidationDiagnostic(
                layer="metadata",
                severity=ValidationSeverity.WARNING,
                field="POL_TYPE",
                code="unsupported_pol_type",
                message=f"Unrecognized PSRFITS POL_TYPE={raw_pol!r}; polarization type left UNKNOWN.",
            )
        )
        return PolarizationMetadata(n_pol=n_pol, pol_type=PolarizationType.UNKNOWN), diags

    pol_type, default_labels = POL_TYPE_MAP[key]
    if default_labels is not None and len(default_labels) == n_pol:
        return PolarizationMetadata(n_pol=n_pol, pol_type=pol_type, labels=default_labels), diags

    diags.append(
        ValidationDiagnostic(
            layer="metadata",
            severity=ValidationSeverity.WARNING,
            field="POL_TYPE",
            code="pol_type_npol_mismatch",
            message=f"POL_TYPE={raw_pol!r} expects {len(default_labels or ())} products, got NPOL={n_pol}.",
        )
    )
    return PolarizationMetadata(n_pol=n_pol, pol_type=pol_type, labels=None), diags


class PsrfitsReader:
    """Bounded-memory reader for PSRFITS search-mode and fold-mode observations."""

    format_name: str = "psrfits"

    def __init__(
        self,
        path: str | Path,
        *,
        bitorder: BitOrder = "big",
        max_block_bytes: int = DEFAULT_MAX_BLOCK_BYTES,
    ) -> None:
        if bitorder not in ("big", "little"):
            raise ValueError(f"bitorder must be 'big' or 'little', got {bitorder!r}.")
        if isinstance(max_block_bytes, bool) or max_block_bytes < 1:
            raise ValueError(f"max_block_bytes must be a positive integer, got {max_block_bytes!r}.")

        self._path = Path(path)
        self._bitorder: BitOrder = bitorder
        self._max_block_bytes = int(max_block_bytes)
        self._hdul: fits.HDUList | None = None
        self._subint_hdu: fits.BinTableHDU | None = None
        self._dataset: ObservationDataset | None = None
        self._mode: ObservationMode = ObservationMode.UNKNOWN
        self._n_subint: int = 0
        self._nsblk: int = 1
        self._nbin: int = 1
        self._n_pol: int = 1
        self._n_chan: int = 1
        self._nbits: int = 32
        self._has_dat_scl: bool = False
        self._has_dat_offs: bool = False
        self._has_dat_wts: bool = False
        self._zero_off: float = 0.0
        self._signint: bool = False

    def __enter__(self) -> PsrfitsReader:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    @classmethod
    def can_read(cls, path: Path) -> bool:
        """Header-only PSRFITS detection requiring ``FITSTYPE='PSRFITS'`` + ``SUBINT`` BinTable."""
        target = Path(path)
        if not target.is_file():
            return False
        try:
            with fits.open(target, memmap=True, do_not_scale_image_data=True) as hdul:
                if len(hdul) < 2:
                    return False
                fitstype = _header_str(hdul[0].header, "FITSTYPE")
                if fitstype is None or fitstype.upper() != "PSRFITS":
                    return False
                return any(
                    entry.name.upper() == "SUBINT" and isinstance(entry, fits.BinTableHDU)
                    for entry in hdul[1:]
                )
        except Exception:
            return False

    def _open(self) -> fits.HDUList:
        if self._hdul is None:
            try:
                self._hdul = fits.open(
                    self._path, memmap=True, do_not_scale_image_data=True
                )
            except Exception as exc:
                raise InvalidObservationHeaderError(
                    f"Failed to open FITS file: {exc}"
                ) from exc
        return self._hdul

    def inspect(self) -> ObservationDataset:
        """Parse headers and SUBINT geometry without loading the ``DATA`` payload."""
        hdul = self._open()
        if len(hdul) < 2:
            raise UnsupportedObservationFormatError(
                "FITS file lacks a PSRFITS SUBINT binary table extension."
            )

        primary = hdul[0].header
        fitstype = _header_str(primary, "FITSTYPE")
        if fitstype is None or fitstype.upper() != "PSRFITS":
            raise UnsupportedObservationFormatError(
                f"FITS file is not PSRFITS (FITSTYPE={fitstype!r})."
            )

        if "SUBINT" not in hdul or not isinstance(hdul["SUBINT"], fits.BinTableHDU):
            raise UnsupportedObservationFormatError(
                "PSRFITS file is missing a valid SUBINT BinTableHDU extension."
            )

        subint_hdu: fits.BinTableHDU = hdul["SUBINT"]
        sub_hdr = subint_hdu.header
        col_names = {name.upper() for name in subint_hdu.columns.names}
        if "DATA" not in col_names:
            raise InvalidObservationHeaderError("SUBINT table is missing required 'DATA' column.")

        # Observation mode detection + structural cross-check
        obs_mode_raw = _header_str(primary, "OBS_MODE")
        obs_mode_key = obs_mode_raw.upper() if obs_mode_raw else ""
        n_subint = _header_int(sub_hdr, "NAXIS2") or 0
        if n_subint < 1:
            raise StructuralValidationError("SUBINT table contains zero rows (NAXIS2 < 1).")

        n_chan = _header_int(sub_hdr, "NCHAN")
        n_pol = _header_int(sub_hdr, "NPOL")
        nsblk = _header_int(sub_hdr, "NSBLK")
        nbin = _header_int(sub_hdr, "NBIN")
        nbits = _header_int(sub_hdr, "NBITS")

        if n_chan is None or n_chan < 1:
            raise InvalidObservationHeaderError(f"Invalid or missing SUBINT NCHAN={n_chan!r}.")
        if n_pol is None or n_pol < 1:
            raise InvalidObservationHeaderError(f"Invalid or missing SUBINT NPOL={n_pol!r}.")

        if obs_mode_key == "SEARCH":
            mode = ObservationMode.SEARCH
            if nsblk is None or nsblk < 1:
                raise InvalidObservationHeaderError("SEARCH mode requires SUBINT NSBLK >= 1.")
            if nbin is not None and nbin > 1:
                raise MetadataConflictError(
                    f"OBS_MODE='SEARCH' conflicts with SUBINT NBIN={nbin} (> 1)."
                )
            eff_nsblk = nsblk
            eff_nbin = 1
            eff_nbits = nbits if nbits is not None else 32
            if eff_nbits not in (1, 2, 4, 8, 16, 32):
                raise UnsupportedBitDepthError(f"Unsupported PSRFITS search NBITS={eff_nbits}.")
            n_time = n_subint * eff_nsblk
            shape: tuple[int, ...] = (n_time, 1, n_pol, n_chan)
            axis_names = SEARCH_AXIS_NAMES
        elif obs_mode_key == "PSR":
            mode = ObservationMode.FOLD
            if nbin is None or nbin < 2:
                raise InvalidObservationHeaderError("Fold mode (OBS_MODE='PSR') requires NBIN > 1.")
            if nsblk is not None and nsblk != 1:
                raise MetadataConflictError(
                    f"OBS_MODE='PSR' conflicts with SUBINT NSBLK={nsblk} (expected 1)."
                )
            eff_nsblk = 1
            eff_nbin = nbin
            eff_nbits = nbits if nbits is not None else 16
            shape = (n_subint, 1, n_pol, n_chan, eff_nbin)
            axis_names = FOLD_AXIS_NAMES
        else:
            raise UnsupportedObservationFormatError(
                f"Unsupported PSRFITS OBS_MODE={obs_mode_raw!r}. Supported: 'SEARCH', 'PSR'."
            )

        diagnostics: list[ValidationDiagnostic] = []
        pol_meta, pol_diags = _parse_pol_metadata(sub_hdr, n_pol)
        diagnostics.extend(pol_diags)

        # Time epoch reconstruction (split MJD; never assumes UTC)
        imjd = _header_int(primary, "STT_IMJD")
        smjd = _header_float(primary, "STT_SMJD")
        offs = _header_float(primary, "STT_OFFS") or 0.0
        tstart_epoch: TimeEpoch | None = None
        if imjd is not None and smjd is not None:
            tstart_epoch = TimeEpoch(
                imjd=imjd,
                smjd=smjd,
                offs=offs,
                time_scale=None,
                timestamp_convention="start_of_sample" if mode == ObservationMode.SEARCH else "subint_midpoint",
                source="psrfits_primary.STT_*",
            )

        tbin = _header_float(sub_hdr, "TBIN")
        time_axis: TimeAxis | None = None
        if mode == ObservationMode.SEARCH:
            if tbin is not None and tbin <= 0.0:
                diagnostics.append(
                    ValidationDiagnostic(
                        layer="metadata",
                        severity=ValidationSeverity.WARNING,
                        field="TBIN",
                        code="invalid_sampling_interval",
                        message=f"Invalid TBIN={tbin!r} treated as missing.",
                    )
                )
                tbin = None
            time_axis = TimeAxis(n_samples=shape[0], tsamp_s=tbin)

        # Read lightweight per-row metadata columns (DAT_FREQ, DAT_WTS, TSUBINT, OFFS_SUB)
        sub_data = subint_hdu.data
        freq_axis: FrequencyAxis
        if "DAT_FREQ" in col_names:
            raw_freq = np.asarray(sub_data["DAT_FREQ"], dtype=np.float64)
            if raw_freq.ndim == 1 and n_subint == 1 and raw_freq.size == n_chan:
                freq_axis = FrequencyAxis(n_chan=n_chan, centers_mhz=raw_freq)
            elif raw_freq.ndim == 2 and raw_freq.shape == (n_subint, n_chan):
                if np.allclose(raw_freq, raw_freq[0:1, :], rtol=0.0, atol=0.0):
                    freq_axis = FrequencyAxis(n_chan=n_chan, centers_mhz=raw_freq[0])
                else:
                    freq_axis = FrequencyAxis(n_chan=n_chan, centers_mhz=raw_freq)
            else:
                raise StructuralValidationError(
                    f"DAT_FREQ shape {raw_freq.shape} incompatible with (n_subint={n_subint}, n_chan={n_chan})."
                )
        else:
            freq_axis = FrequencyAxis(n_chan=n_chan)

        channel_weights: np.ndarray | None = None
        valid_mask: np.ndarray | None = None
        has_dat_wts = "DAT_WTS" in col_names
        if has_dat_wts:
            raw_wts = np.asarray(sub_data["DAT_WTS"], dtype=np.float64)
            if raw_wts.ndim == 1 and n_subint == 1 and raw_wts.size == n_chan:
                raw_wts = raw_wts.reshape(1, n_chan)
            if raw_wts.shape == (n_subint, n_chan):
                channel_weights = raw_wts
                valid_mask = np.isfinite(raw_wts) & (raw_wts > 0.0)
            else:
                raise StructuralValidationError(
                    f"DAT_WTS shape {raw_wts.shape} incompatible with (n_subint={n_subint}, n_chan={n_chan})."
                )

        subint_durations: np.ndarray | None = None
        if "TSUBINT" in col_names:
            raw_tsub = np.asarray(sub_data["TSUBINT"], dtype=np.float64).ravel()
            if raw_tsub.size == n_subint:
                subint_durations = raw_tsub

        has_dat_scl = "DAT_SCL" in col_names
        has_dat_offs = "DAT_OFFS" in col_names
        has_dat_wts = "DAT_WTS" in col_names
        offs_sub_present = "OFFS_SUB" in col_names
        raw_zero_off = _header_float(sub_hdr, "ZERO_OFF")
        zero_off = raw_zero_off if raw_zero_off is not None else 0.0
        signint = bool(_header_int(sub_hdr, "SIGNINT") or 0)

        present_ext = [
            entry.name.upper() for entry in hdul[1:] if entry.name.upper() in OPTIONAL_EXTENSIONS
        ]
        raw_header: dict[str, Any] = {
            "primary": {k: primary[k] for k in primary.keys() if k not in ("COMMENT", "HISTORY", "")},
            "subint": {k: sub_hdr[k] for k in sub_hdr.keys() if k not in ("COMMENT", "HISTORY", "")},
            "optional_extensions": present_ext,
            "time_reconstruction": {
                "has_offs_sub": offs_sub_present,
                "offs_sub_meaning": "subintegration center offset in seconds from STT_MJD (not start time)",
                "tbin_s": tbin,
            },
            "scaling_metadata": {
                "has_dat_scl": has_dat_scl,
                "has_dat_offs": has_dat_offs,
                "has_dat_wts": has_dat_wts,
                "zero_off": zero_off,
                "zero_off_present": raw_zero_off is not None,
                "zero_off_rule": "subtracted for nbits not in {2, 16} when apply_scaling=True and DAT_SCL/DAT_OFFS present",
                "signint": signint,
            },
        }
        file_identity = SourceFileIdentity.from_path(self._path)

        sub_dm = _header_float(sub_hdr, "DM")
        pri_dm = _header_float(primary, "DM")
        resolved_dm = sub_dm if sub_dm is not None else pri_dm

        obs_draft = ObservationDataset(
            observation_id=str(uuid.uuid4()),
            data_format=self.format_name,
            mode=mode,
            shape=shape,
            axis_names=axis_names,
            n_if=1,
            polarization=pol_meta,
            freq_axis=freq_axis,
            time_axis=time_axis,
            tstart_mjd=tstart_epoch,
            subint_durations_s=subint_durations,
            source_name=_header_str(primary, "SRC_NAME"),
            coordinates=_parse_psrfits_coords(primary),
            telescope=_header_str(primary, "TELESCOP"),
            receiver=_header_str(primary, "FRONTEND"),
            backend=_header_str(primary, "BACKEND"),
            data_units=_header_str(sub_hdr, "INT_UNIT"),
            data_dtype=f"psrfits_{eff_nbits}bit",
            dispersion_measure=resolved_dm,
            channel_weights=channel_weights,
            valid_mask=valid_mask,
            calibration=CalibrationMetadata(
                is_calibrated=None,
                scale_applied=False,
                has_dat_scl_offs=has_dat_scl and has_dat_offs,
            ),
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
            raw_header=raw_header,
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
            subint_durations_s=obs_draft.subint_durations_s,
            source_name=obs_draft.source_name,
            coordinates=obs_draft.coordinates,
            telescope=obs_draft.telescope,
            receiver=obs_draft.receiver,
            backend=obs_draft.backend,
            data_units=obs_draft.data_units,
            data_dtype=obs_draft.data_dtype,
            dispersion_measure=obs_draft.dispersion_measure,
            channel_weights=obs_draft.channel_weights,
            valid_mask=obs_draft.valid_mask,
            calibration=obs_draft.calibration,
            source_file=obs_draft.source_file,
            provenance=provenance,
            diagnostics=all_diags,
        )

        self._subint_hdu = subint_hdu
        self._dataset = dataset
        self._mode = mode
        self._n_subint = n_subint
        self._nsblk = eff_nsblk
        self._nbin = eff_nbin
        self._n_pol = n_pol
        self._n_chan = n_chan
        self._nbits = eff_nbits
        self._has_dat_scl = has_dat_scl
        self._has_dat_offs = has_dat_offs
        self._has_dat_wts = has_dat_wts
        self._zero_off = zero_off
        self._signint = signint
        return dataset

    def validate(self) -> tuple[ValidationDiagnostic, ...]:
        ds = self._dataset if self._dataset is not None else self.inspect()
        return ds.diagnostics

    def _decode_row_data(self, row_raw: Any) -> np.ndarray:
        """Decode one SUBINT row into float32 matching mode layout."""
        if self._mode == ObservationMode.FOLD:
            arr = np.asarray(row_raw, dtype=np.float32)
            expected = (self._n_pol, self._n_chan, self._nbin)
            if arr.shape == expected:
                return arr
            if self._n_pol == 1 and arr.shape == (self._n_chan, self._n_bin):
                return arr.reshape(expected)
            raise StructuralValidationError(
                f"PSRFITS fold-mode DATA row shape {arr.shape} incompatible with {expected}."
            )

        # Search mode
        if self._nbits < 8:
            raw_bytes = np.asarray(row_raw, dtype=np.uint8).tobytes()
            n_values = self._nsblk * self._n_pol * self._n_chan
            expected_bytes = (n_values * self._nbits + 7) // 8
            if len(raw_bytes) < expected_bytes:
                raise TruncatedPayloadError(
                    f"Truncated PSRFITS {self._nbits}-bit search-mode DATA row: "
                    f"expected at least {expected_bytes} bytes for {n_values} samples "
                    f"(nsblk={self._nsblk}, n_pol={self._n_pol}, n_chan={self._n_chan}), "
                    f"got {len(raw_bytes)} bytes."
                )
            if self._nbits == 1:
                decoded = decode_1bit(raw_bytes, n_values=n_values, bitorder=self._bitorder)
            elif self._nbits == 2:
                raw_codes = decode_2bit(raw_bytes, n_values=n_values, bitorder=self._bitorder).astype(np.uint8)
                decoded = _PSRFITS_TWO_BIT_LUT[raw_codes]
            else:
                decoded = decode_4bit(raw_bytes, n_values=n_values, bitorder=self._bitorder)
            return decoded.reshape((self._nsblk, self._n_pol, self._n_chan))

        if self._nbits == 8 and self._signint:
            raw_u8 = np.asarray(row_raw, dtype=np.uint8)
            arr = raw_u8.astype(np.int8).astype(np.float32)
        else:
            arr = np.asarray(row_raw, dtype=np.float32)
        expected = (self._nsblk, self._n_pol, self._n_chan)
        if arr.shape == expected:
            return arr
        if self._n_pol == 1 and arr.shape == (self._nsblk, self._n_chan):
            return arr.reshape(expected)
        if arr.size == self._nsblk * self._n_pol * self._n_chan:
            return arr.reshape(expected)
        raise StructuralValidationError(
            f"PSRFITS search-mode DATA row shape {arr.shape} incompatible with {expected}."
        )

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
        """Read a bounded slice along the primary axis (time for search, subint for fold)."""
        if self._dataset is None or self._subint_hdu is None:
            self.inspect()
        assert self._subint_hdu is not None

        total_primary = self._dataset.shape[0]  # type: ignore[union-attr]
        if isinstance(start, bool) or not isinstance(start, int) or start < 0 or start >= total_primary:
            raise StructuralValidationError(
                f"start ({start}) must be an integer in [0, {total_primary})."
            )
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise StructuralValidationError(f"count ({count}) must be a positive integer.")

        if apply_weights:
            raise ProcessingCompatibilityError(
                "DAT_WTS are statistical channel weights, not physical amplitude multipliers. "
                "Keep apply_weights=False and consume block.weights / block.valid_mask "
                "explicitly in downstream weighted reductions (e.g., sum(w * x) / sum(w))."
            )

        actual_count = min(count, total_primary - start)
        sub_data = self._subint_hdu.data

        if self._mode == ObservationMode.FOLD:
            est_bytes = actual_count * self._n_pol * self._n_chan * self._nbin * 4
            if est_bytes > self._max_block_bytes:
                raise StructuralValidationError(
                    f"Requested fold block ({est_bytes} bytes) exceeds max_block_bytes "
                    f"({self._max_block_bytes})."
                )
            rows = []
            wts_rows = []
            scale_applied = False
            for r_idx in range(start, start + actual_count):
                row = self._decode_row_data(sub_data["DATA"][r_idx]).copy()
                if apply_scaling and self._has_dat_scl and self._has_dat_offs:
                    if self._nbits not in (2, 16) and self._zero_off != 0.0:
                        row = row - np.float32(self._zero_off)
                    scl = np.asarray(sub_data["DAT_SCL"][r_idx], dtype=np.float32).reshape(
                        self._n_pol, self._n_chan, 1
                    )
                    off = np.asarray(sub_data["DAT_OFFS"][r_idx], dtype=np.float32).reshape(
                        self._n_pol, self._n_chan, 1
                    )
                    row = row * scl + off
                    scale_applied = True
                if self._has_dat_wts:
                    w = np.asarray(sub_data["DAT_WTS"][r_idx], dtype=np.float64).reshape(self._n_chan)
                    wts_rows.append(w)
                rows.append(row)

            cube = np.stack(rows, axis=0)[:, np.newaxis, :, :, :]  # (n_subint, 1, n_pol, n_chan, n_bin)
            weights_arr = np.stack(wts_rows, axis=0) if wts_rows else None
            valid_mask = (
                (np.isfinite(weights_arr) & (weights_arr > 0.0)) if weights_arr is not None else None
            )
            if freq_slice is not None:
                cube = cube[:, :, :, freq_slice, :]
                if weights_arr is not None:
                    weights_arr = weights_arr[:, freq_slice]
                if valid_mask is not None:
                    valid_mask = valid_mask[:, freq_slice]
            if pol_indices is not None:
                cube = cube[:, :, list(pol_indices), :, :]

            return ObservationBlock(
                data=cube,
                mode=ObservationMode.FOLD,
                axis_names=FOLD_AXIS_NAMES,
                start_index=start,
                weights=weights_arr,
                valid_mask=valid_mask,
                data_units=self._dataset.data_units,  # type: ignore[union-attr]
                scale_applied=scale_applied,
            )

        # Search mode
        est_bytes = actual_count * self._n_pol * self._n_chan * 4
        if est_bytes > self._max_block_bytes:
            raise StructuralValidationError(
                f"Requested search block ({est_bytes} bytes) exceeds max_block_bytes "
                f"({self._max_block_bytes})."
            )

        first_row = start // self._nsblk
        last_row = (start + actual_count - 1) // self._nsblk
        chunks = []
        wts_rows = []
        scale_applied = False
        for r_idx in range(first_row, last_row + 1):
            row = self._decode_row_data(sub_data["DATA"][r_idx]).copy()
            if apply_scaling and self._has_dat_scl and self._has_dat_offs:
                if self._nbits not in (2, 16) and self._zero_off != 0.0:
                    row = row - np.float32(self._zero_off)
                scl = np.asarray(sub_data["DAT_SCL"][r_idx], dtype=np.float32).reshape(
                    1, self._n_pol, self._n_chan
                )
                off = np.asarray(sub_data["DAT_OFFS"][r_idx], dtype=np.float32).reshape(
                    1, self._n_pol, self._n_chan
                )
                row = row * scl + off
                scale_applied = True
            if self._has_dat_wts:
                wts_rows.append(
                    np.asarray(sub_data["DAT_WTS"][r_idx], dtype=np.float64).reshape(self._n_chan)
                )
            row_start_sample = r_idx * self._nsblk
            lo = max(0, start - row_start_sample)
            hi = min(self._nsblk, start + actual_count - row_start_sample)
            chunks.append(row[lo:hi])

        merged = np.concatenate(chunks, axis=0)[:, np.newaxis, :, :]  # (n_time, 1, n_pol, n_chan)
        weights_arr = np.stack(wts_rows, axis=0) if wts_rows else None
        valid_mask = (
            (np.isfinite(weights_arr) & (weights_arr > 0.0)) if weights_arr is not None else None
        )
        if freq_slice is not None:
            merged = merged[:, :, :, freq_slice]
            if weights_arr is not None:
                weights_arr = weights_arr[:, freq_slice]
            if valid_mask is not None:
                valid_mask = valid_mask[:, freq_slice]
        if pol_indices is not None:
            merged = merged[:, :, list(pol_indices), :]

        return ObservationBlock(
            data=merged,
            mode=ObservationMode.SEARCH,
            axis_names=SEARCH_AXIS_NAMES,
            start_index=start,
            weights=weights_arr,
            valid_mask=valid_mask,
            data_units=self._dataset.data_units,  # type: ignore[union-attr]
            scale_applied=scale_applied,
        )

    def close(self) -> None:
        if self._hdul is not None:
            self._hdul.close()
        self._hdul = None
        self._subint_hdu = None
