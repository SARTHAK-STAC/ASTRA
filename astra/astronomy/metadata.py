"""Typed observation metadata and immutability helpers for ASTRA v0.3."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any

import numpy as np

from astra.astronomy.errors import MetadataValidationError

VALID_TIME_SCALES: frozenset[str] = frozenset(
    {"utc", "tai", "tt", "tdb", "tcg", "tcb", "ut1", "local"}
)
VALID_TIMESTAMP_CONVENTIONS: frozenset[str] = frozenset(
    {"start_of_sample", "center_of_sample", "subint_start", "subint_midpoint", "unknown"}
)


class ObservationMode(StrEnum):
    SEARCH = "search"
    FOLD = "fold"
    UNKNOWN = "unknown"


class PolarizationType(StrEnum):
    INTENSITY = "intensity"
    DUAL_LIN = "dual_lin"
    COHERENCY = "coherency"
    STOKES = "stokes"
    CUSTOM = "custom"
    UNKNOWN = "unknown"


class FrequencyOrder(StrEnum):
    ASCENDING = "ascending"
    DESCENDING = "descending"
    NONUNIFORM = "nonuniform"
    SINGLE = "single"
    UNKNOWN = "unknown"


class ValidationSeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True)
class ValidationDiagnostic:
    """Structured diagnostic emitted during observation validation."""

    layer: str  # "structural" | "metadata" | "compatibility"
    severity: ValidationSeverity
    field: str
    code: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {
            "layer": self.layer,
            "severity": str(self.severity),
            "field": self.field,
            "code": self.code,
            "message": self.message,
        }


@dataclass(frozen=True)
class SkyCoordinates:
    """Sky coordinates in degrees; frame is preserved explicitly."""

    ra_deg: float
    dec_deg: float
    frame: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.ra_deg, bool) or not np.isfinite(self.ra_deg):
            raise MetadataValidationError(f"ra_deg must be finite, got {self.ra_deg!r}.")
        if isinstance(self.dec_deg, bool) or not np.isfinite(self.dec_deg):
            raise MetadataValidationError(f"dec_deg must be finite, got {self.dec_deg!r}.")
        if not (0.0 <= float(self.ra_deg) < 360.0):
            raise MetadataValidationError(f"ra_deg must be in [0, 360), got {self.ra_deg!r}.")
        if not (-90.0 <= float(self.dec_deg) <= 90.0):
            raise MetadataValidationError(f"dec_deg must be in [-90, 90], got {self.dec_deg!r}.")


@dataclass(frozen=True)
class TimeEpoch:
    """High-precision split MJD epoch without assuming UTC."""

    imjd: int | None = None
    smjd: float | None = None
    offs: float = 0.0
    mjd_float: float | None = None
    time_scale: str | None = None
    reference_frame: str | None = None
    timestamp_convention: str = "unknown"
    source: str | None = None

    def __post_init__(self) -> None:
        if self.imjd is not None and (isinstance(self.imjd, bool) or not isinstance(self.imjd, int)):
            raise MetadataValidationError(f"imjd must be an integer or None, got {self.imjd!r}.")
        if self.smjd is not None and (isinstance(self.smjd, bool) or not np.isfinite(self.smjd)):
            raise MetadataValidationError(f"smjd must be finite or None, got {self.smjd!r}.")
        if isinstance(self.offs, bool) or not np.isfinite(self.offs):
            raise MetadataValidationError(f"offs must be finite, got {self.offs!r}.")
        if self.mjd_float is not None and (
            isinstance(self.mjd_float, bool) or not np.isfinite(self.mjd_float)
        ):
            raise MetadataValidationError(
                f"mjd_float must be finite or None, got {self.mjd_float!r}."
            )
        if self.time_scale is not None:
            normalized = self.time_scale.strip().lower()
            if normalized not in VALID_TIME_SCALES:
                raise MetadataValidationError(
                    f"Unsupported time_scale {self.time_scale!r}. Expected one of {sorted(VALID_TIME_SCALES)}."
                )
            object.__setattr__(self, "time_scale", normalized)
        if self.timestamp_convention not in VALID_TIMESTAMP_CONVENTIONS:
            raise MetadataValidationError(
                f"Unsupported timestamp_convention {self.timestamp_convention!r}."
            )
        if self.mjd_float is None and self.imjd is not None and self.smjd is not None:
            computed = float(self.imjd) + (float(self.smjd) + float(self.offs)) / 86400.0
            object.__setattr__(self, "mjd_float", computed)


@dataclass(frozen=True)
class PolarizationMetadata:
    """Explicit polarization product description (distinct from IF count)."""

    n_pol: int
    pol_type: PolarizationType = PolarizationType.UNKNOWN
    labels: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.n_pol, bool) or not isinstance(self.n_pol, int) or self.n_pol < 1:
            raise MetadataValidationError(f"n_pol must be a positive integer, got {self.n_pol!r}.")
        if self.labels is not None:
            if isinstance(self.labels, (str, bytes)):
                raise MetadataValidationError("labels must be a tuple of strings, not a single str.")
            labels_tuple = tuple(self.labels)
            if len(labels_tuple) != self.n_pol:
                raise MetadataValidationError(
                    f"len(labels) ({len(labels_tuple)}) must match n_pol ({self.n_pol})."
                )
            if len(set(labels_tuple)) != len(labels_tuple):
                raise MetadataValidationError(f"Polarization labels must be unique: {labels_tuple}.")
            object.__setattr__(self, "labels", labels_tuple)


@dataclass(frozen=True)
class CalibrationMetadata:
    """Scaling and calibration state (no fabricated scale factors)."""

    is_calibrated: bool | None = None
    scale_applied: bool = False
    has_dat_scl_offs: bool = False
    pol_calibrated: bool | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)


def freeze_metadata(value: Any) -> Any:
    """Recursively copy and freeze nested metadata containers."""
    if isinstance(value, Mapping):
        return MappingProxyType({str(k): freeze_metadata(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(freeze_metadata(item) for item in value)
    if isinstance(value, tuple):
        return tuple(freeze_metadata(item) for item in value)
    if isinstance(value, set):
        return frozenset(freeze_metadata(item) for item in value)
    if isinstance(value, np.ndarray):
        arr = np.array(value, copy=True)
        arr.setflags(write=False)
        return arr
    return value


def thaw_metadata(value: Any) -> Any:
    """Convert frozen metadata containers into plain JSON-serializable structures."""
    if isinstance(value, Mapping):
        return {str(k): thaw_metadata(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [thaw_metadata(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [thaw_metadata(item) for item in sorted(value, key=str)]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value
