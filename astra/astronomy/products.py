"""Immutable scientific processing result models for ASTRA v0.4.

Defines distinct result containers for future dedispersion and pulsar folding:
- ``DedispersedTimeSeries``: ``(n_time_out, n_if, n_pol)``
- ``DedispersedCube``:       ``(n_time_out, n_if, n_pol, n_chan)``
- ``FoldedProfile``:         ``(n_subint, n_if, n_pol, n_chan, n_bin)``
                             or ``(n_subint, n_if, n_pol, n_bin)``

No dedispersion, folding, or periodicity-search algorithms live in this module.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from astra.astronomy.axes import FrequencyAxis, TimeAxis
from astra.astronomy.errors import MetadataValidationError, StructuralValidationError
from astra.astronomy.metadata import (
    PolarizationMetadata,
    TimeEpoch,
    ValidationDiagnostic,
    freeze_metadata,
)

# Standard pulsar dispersion constant (MHz^2 pc^-1 cm^3 s).
DEFAULT_DISPERSION_CONSTANT: float = 4148.808

NormalizationMode = Literal["mean", "sum", "zero_mean_unit_peak"]
VALID_NORMALIZATIONS: frozenset[str] = frozenset({"mean", "sum", "zero_mean_unit_peak"})

DEDISPERSED_TS_AXIS_NAMES: tuple[str, ...] = ("time", "if", "pol")
DEDISPERSED_CUBE_AXIS_NAMES: tuple[str, ...] = ("time", "if", "pol", "chan")
FOLDED_4D_AXIS_NAMES: tuple[str, ...] = ("subint", "if", "pol", "bin")
FOLDED_5D_AXIS_NAMES: tuple[str, ...] = ("subint", "if", "pol", "chan", "bin")


def _to_immutable_array(arr: np.ndarray) -> np.ndarray:
    """Return a read-only NumPy view backed by immutable Python ``bytes``.

    Unlike ``arr.setflags(write=False)`` on a mutable NumPy buffer, callers
    cannot re-enable write access with ``view.setflags(write=True)``.
    """
    raw_bytes = arr.tobytes(order="C")
    return np.frombuffer(raw_bytes, dtype=arr.dtype).reshape(arr.shape)


def _freeze_numeric_array(raw: Any, field_name: str, *, allow_nan: bool = False) -> np.ndarray:
    arr = np.asarray(raw)
    if arr.size == 0:
        raise StructuralValidationError(f"{field_name} must not be empty.")
    if np.issubdtype(arr.dtype, np.complexfloating) or not np.issubdtype(arr.dtype, np.number):
        raise StructuralValidationError(
            f"{field_name} must be real-valued numeric, got dtype {arr.dtype}."
        )
    if not allow_nan and not np.all(np.isfinite(arr)):
        raise StructuralValidationError(
            f"{field_name} must contain only finite values (no NaN or Inf)."
        )
    if allow_nan and np.any(np.isinf(arr)):
        raise StructuralValidationError(f"{field_name} must not contain Inf values.")
    return _to_immutable_array(arr)


def _freeze_bool_array(raw: Any, field_name: str) -> np.ndarray:
    arr = np.asarray(raw)
    if arr.size == 0:
        raise StructuralValidationError(f"{field_name} must not be empty.")
    if arr.dtype != np.bool_:
        raise StructuralValidationError(f"{field_name} must have bool dtype, got {arr.dtype}.")
    return _to_immutable_array(arr)


def _validate_positive_finite(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise MetadataValidationError(f"{field_name} must be a positive finite number, not bool.")
    try:
        fval = float(value)
    except (TypeError, ValueError) as exc:
        raise MetadataValidationError(
            f"{field_name} must be a positive finite number, got {value!r}."
        ) from exc
    if not np.isfinite(fval) or fval <= 0.0:
        raise MetadataValidationError(
            f"{field_name} must be strictly positive and finite, got {value!r}."
        )
    return fval


def _validate_ref_freq_mhz(value: Any, field_name: str = "ref_freq_mhz") -> float:
    if isinstance(value, bool):
        raise MetadataValidationError(
            f"{field_name} must be a positive finite number or +inf, not bool."
        )
    try:
        fval = float(value)
    except (TypeError, ValueError) as exc:
        raise MetadataValidationError(
            f"{field_name} must be a positive finite number or +inf, got {value!r}."
        ) from exc
    if np.isnan(fval) or fval <= 0.0:
        raise MetadataValidationError(
            f"{field_name} must be strictly positive (finite or +inf), got {value!r}."
        )
    return fval


def _validate_non_negative_finite(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise MetadataValidationError(
            f"{field_name} must be a non-negative finite number, not bool."
        )
    try:
        fval = float(value)
    except (TypeError, ValueError) as exc:
        raise MetadataValidationError(
            f"{field_name} must be a non-negative finite number, got {value!r}."
        ) from exc
    if not np.isfinite(fval) or fval < 0.0:
        raise MetadataValidationError(
            f"{field_name} must be finite and >= 0, got {value!r}."
        )
    return fval


@dataclass(frozen=True)
class ProcessingProvenance:
    """Immutable provenance linking a processing product back to its source observation."""

    operation: str
    algorithm_version: str
    created_at_utc: str
    source_observation_id: str | None = None
    source_sha256: str | None = None
    effective_parameters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.operation, str) or not self.operation.strip():
            raise MetadataValidationError("operation must be a non-empty string.")
        if not isinstance(self.algorithm_version, str) or not self.algorithm_version.strip():
            raise MetadataValidationError("algorithm_version must be a non-empty string.")
        if not isinstance(self.created_at_utc, str) or not self.created_at_utc.strip():
            raise MetadataValidationError("created_at_utc must be a non-empty string.")
        object.__setattr__(
            self, "effective_parameters", freeze_metadata(self.effective_parameters)
        )


@dataclass(frozen=True)
class DedispersedTimeSeries:
    """Immutable channel-collapsed dedispersed time series.

    Canonical shape: ``(n_time_out, n_if, n_pol)``.
    """

    data: np.ndarray
    time_axis: TimeAxis
    dm_pc_cm3: float
    ref_freq_mhz: float
    polarization: PolarizationMetadata
    dispersion_constant: float = DEFAULT_DISPERSION_CONSTANT
    tstart_mjd: TimeEpoch | None = None
    weight_sum: np.ndarray | None = None
    valid_mask: np.ndarray | None = None
    data_units: str | None = None
    provenance: ProcessingProvenance | None = None
    diagnostics: tuple[ValidationDiagnostic, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        data_arr = _freeze_numeric_array(self.data, "data", allow_nan=True)
        if data_arr.ndim != 3:
            raise StructuralValidationError(
                f"DedispersedTimeSeries.data must be 3D (n_time_out, n_if, n_pol), "
                f"got {data_arr.ndim}D with shape {data_arr.shape}."
            )
        if self.time_axis.tsamp_s is None:
            raise MetadataValidationError(
                "DedispersedTimeSeries requires a strictly positive time_axis.tsamp_s."
            )
        if self.time_axis.n_samples != data_arr.shape[0]:
            raise StructuralValidationError(
                f"time_axis.n_samples ({self.time_axis.n_samples}) must match "
                f"data.shape[0] ({data_arr.shape[0]})."
            )
        if self.polarization.n_pol != data_arr.shape[2]:
            raise StructuralValidationError(
                f"polarization.n_pol ({self.polarization.n_pol}) must match "
                f"data.shape[2] ({data_arr.shape[2]})."
            )

        dm = _validate_non_negative_finite(self.dm_pc_cm3, "dm_pc_cm3")
        ref_freq = _validate_ref_freq_mhz(self.ref_freq_mhz, "ref_freq_mhz")
        dconst = _validate_positive_finite(self.dispersion_constant, "dispersion_constant")

        if self.weight_sum is not None:
            w = _freeze_numeric_array(self.weight_sum, "weight_sum", allow_nan=False)
            if w.shape not in (data_arr.shape, (data_arr.shape[0],)):
                raise StructuralValidationError(
                    f"weight_sum shape {w.shape} must match data shape {data_arr.shape} "
                    f"or ({data_arr.shape[0]},)."
                )
            if np.any(w < 0.0):
                raise StructuralValidationError("weight_sum must be non-negative.")
            object.__setattr__(self, "weight_sum", w)

        if self.valid_mask is not None:
            m = _freeze_bool_array(self.valid_mask, "valid_mask")
            if m.shape not in (data_arr.shape, (data_arr.shape[0],)):
                raise StructuralValidationError(
                    f"valid_mask shape {m.shape} must match data shape {data_arr.shape} "
                    f"or ({data_arr.shape[0]},)."
                )
            object.__setattr__(self, "valid_mask", m)

        object.__setattr__(self, "data", data_arr)
        object.__setattr__(self, "dm_pc_cm3", dm)
        object.__setattr__(self, "ref_freq_mhz", ref_freq)
        object.__setattr__(self, "dispersion_constant", dconst)
        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))

    @property
    def axis_names(self) -> tuple[str, ...]:
        return DEDISPERSED_TS_AXIS_NAMES

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(d) for d in self.data.shape)


@dataclass(frozen=True)
class DedispersedCube:
    """Immutable frequency-resolved dedispersed observation.

    Canonical shape: ``(n_time_out, n_if, n_pol, n_chan)``.
    Preserves actual frequency channel ordering (including descending grids).
    """

    data: np.ndarray
    time_axis: TimeAxis
    freq_axis: FrequencyAxis
    dm_pc_cm3: float
    ref_freq_mhz: float
    polarization: PolarizationMetadata
    dispersion_constant: float = DEFAULT_DISPERSION_CONSTANT
    tstart_mjd: TimeEpoch | None = None
    channel_weights: np.ndarray | None = None
    valid_mask: np.ndarray | None = None
    data_units: str | None = None
    provenance: ProcessingProvenance | None = None
    diagnostics: tuple[ValidationDiagnostic, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        data_arr = _freeze_numeric_array(self.data, "data", allow_nan=True)
        if data_arr.ndim != 4:
            raise StructuralValidationError(
                f"DedispersedCube.data must be 4D (n_time_out, n_if, n_pol, n_chan), "
                f"got {data_arr.ndim}D with shape {data_arr.shape}."
            )
        if self.time_axis.tsamp_s is None:
            raise MetadataValidationError(
                "DedispersedCube requires a strictly positive time_axis.tsamp_s."
            )
        if self.time_axis.n_samples != data_arr.shape[0]:
            raise StructuralValidationError(
                f"time_axis.n_samples ({self.time_axis.n_samples}) must match "
                f"data.shape[0] ({data_arr.shape[0]})."
            )
        if self.polarization.n_pol != data_arr.shape[2]:
            raise StructuralValidationError(
                f"polarization.n_pol ({self.polarization.n_pol}) must match "
                f"data.shape[2] ({data_arr.shape[2]})."
            )
        if not self.freq_axis.is_known:
            raise MetadataValidationError(
                "DedispersedCube requires known frequency channel coordinates."
            )
        if self.freq_axis.is_subint_dependent:
            raise MetadataValidationError(
                "Subintegration-dependent frequency grids are unsupported in v0.4.0."
            )
        if self.freq_axis.n_chan != data_arr.shape[3]:
            raise StructuralValidationError(
                f"freq_axis.n_chan ({self.freq_axis.n_chan}) must match "
                f"data.shape[3] ({data_arr.shape[3]})."
            )

        dm = _validate_non_negative_finite(self.dm_pc_cm3, "dm_pc_cm3")
        ref_freq = _validate_ref_freq_mhz(self.ref_freq_mhz, "ref_freq_mhz")
        dconst = _validate_positive_finite(self.dispersion_constant, "dispersion_constant")

        if self.channel_weights is not None:
            w = _freeze_numeric_array(self.channel_weights, "channel_weights", allow_nan=False)
            if w.shape != (data_arr.shape[3],):
                raise StructuralValidationError(
                    f"channel_weights shape {w.shape} must match (n_chan={data_arr.shape[3]},)."
                )
            if np.any(w < 0.0):
                raise StructuralValidationError("channel_weights must be non-negative.")
            object.__setattr__(self, "channel_weights", w)

        if self.valid_mask is not None:
            m = _freeze_bool_array(self.valid_mask, "valid_mask")
            if m.shape not in (data_arr.shape, (data_arr.shape[3],)):
                raise StructuralValidationError(
                    f"valid_mask shape {m.shape} must match data shape {data_arr.shape} "
                    f"or ({data_arr.shape[3]},)."
                )
            object.__setattr__(self, "valid_mask", m)

        object.__setattr__(self, "data", data_arr)
        object.__setattr__(self, "dm_pc_cm3", dm)
        object.__setattr__(self, "ref_freq_mhz", ref_freq)
        object.__setattr__(self, "dispersion_constant", dconst)
        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))

    @property
    def axis_names(self) -> tuple[str, ...]:
        return DEDISPERSED_CUBE_AXIS_NAMES

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(d) for d in self.data.shape)


@dataclass(frozen=True)
class FoldedProfile:
    """Immutable epoch-folded pulsar profile.

    Supported canonical shapes:
    - 5D frequency-resolved: ``(n_subint, n_if, n_pol, n_chan, n_bin)``
    - 4D frequency-scrunched: ``(n_subint, n_if, n_pol, n_bin)``

    Empty phase bins may be represented as ``NaN`` with ``valid_mask == False``.
    """

    data: np.ndarray
    period_s: float
    n_bin: int
    p_dot: float = 0.0
    reference_epoch: TimeEpoch | None = None
    subint_durations_s: np.ndarray | None = None
    normalization: NormalizationMode = "mean"
    weight_sum: np.ndarray | None = None
    counts: np.ndarray | None = None
    valid_mask: np.ndarray | None = None
    dm_pc_cm3: float | None = None
    freq_axis: FrequencyAxis | None = None
    polarization: PolarizationMetadata | None = None
    phase_centers: np.ndarray | None = None
    data_units: str | None = None
    provenance: ProcessingProvenance | None = None
    diagnostics: tuple[ValidationDiagnostic, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        data_arr = _freeze_numeric_array(self.data, "data", allow_nan=True)
        if data_arr.ndim not in (4, 5):
            raise StructuralValidationError(
                f"FoldedProfile.data must be 4D (subint, if, pol, bin) or "
                f"5D (subint, if, pol, chan, bin), got {data_arr.ndim}D with shape {data_arr.shape}."
            )
        if isinstance(self.n_bin, bool) or not isinstance(self.n_bin, int) or self.n_bin < 2:
            raise MetadataValidationError(f"n_bin must be an integer >= 2, got {self.n_bin!r}.")
        if data_arr.shape[-1] != self.n_bin:
            raise StructuralValidationError(
                f"data.shape[-1] ({data_arr.shape[-1]}) must match n_bin ({self.n_bin})."
            )

        period = _validate_positive_finite(self.period_s, "period_s")
        if isinstance(self.p_dot, bool) or not np.isfinite(self.p_dot):
            raise MetadataValidationError(f"p_dot must be finite, got {self.p_dot!r}.")
        if not isinstance(self.normalization, str) or self.normalization not in VALID_NORMALIZATIONS:
            raise MetadataValidationError(
                f"Unsupported normalization {self.normalization!r}. "
                f"Expected one of {sorted(VALID_NORMALIZATIONS)}."
            )

        if self.dm_pc_cm3 is not None:
            dm = _validate_non_negative_finite(self.dm_pc_cm3, "dm_pc_cm3")
            object.__setattr__(self, "dm_pc_cm3", dm)

        if self.polarization is not None and self.polarization.n_pol != data_arr.shape[2]:
            raise StructuralValidationError(
                f"polarization.n_pol ({self.polarization.n_pol}) must match "
                f"data.shape[2] ({data_arr.shape[2]})."
            )

        if data_arr.ndim == 5 and self.freq_axis is not None:
            if self.freq_axis.is_subint_dependent:
                raise MetadataValidationError(
                    "Subintegration-dependent frequency grids are unsupported in v0.4.0."
                )
            if self.freq_axis.n_chan != data_arr.shape[3]:
                raise StructuralValidationError(
                    f"freq_axis.n_chan ({self.freq_axis.n_chan}) must match "
                    f"data.shape[3] ({data_arr.shape[3]})."
                )

        if self.subint_durations_s is not None:
            d = _freeze_numeric_array(self.subint_durations_s, "subint_durations_s")
            if d.ndim != 1 or d.size != data_arr.shape[0]:
                raise StructuralValidationError(
                    f"subint_durations_s shape {d.shape} must be 1D with length {data_arr.shape[0]}."
                )
            if np.any(d <= 0.0):
                raise StructuralValidationError(
                    "subint_durations_s must contain strictly positive values (> 0)."
                )
            object.__setattr__(self, "subint_durations_s", d)

        if self.weight_sum is not None:
            w = _freeze_numeric_array(self.weight_sum, "weight_sum")
            if w.shape != data_arr.shape:
                raise StructuralValidationError(
                    f"weight_sum shape {w.shape} must match data shape {data_arr.shape}."
                )
            if np.any(w < 0.0):
                raise StructuralValidationError("weight_sum must be non-negative.")
            object.__setattr__(self, "weight_sum", w)

        if self.counts is not None:
            c = _freeze_numeric_array(self.counts, "counts")
            if c.shape != data_arr.shape:
                raise StructuralValidationError(
                    f"counts shape {c.shape} must match data shape {data_arr.shape}."
                )
            if not np.issubdtype(c.dtype, np.integer):
                raise StructuralValidationError(
                    f"counts must have integer dtype, got {c.dtype}."
                )
            if np.any(c < 0):
                raise StructuralValidationError("counts must be non-negative.")
            object.__setattr__(self, "counts", c)

        if self.valid_mask is not None:
            m = _freeze_bool_array(self.valid_mask, "valid_mask")
            if m.shape != data_arr.shape:
                raise StructuralValidationError(
                    f"valid_mask shape {m.shape} must match data shape {data_arr.shape}."
                )
            object.__setattr__(self, "valid_mask", m)

        if self.phase_centers is not None:
            p = _freeze_numeric_array(self.phase_centers, "phase_centers")
            if p.shape != (self.n_bin,):
                raise StructuralValidationError(
                    f"phase_centers shape {p.shape} must match (n_bin={self.n_bin},)."
                )
            if np.any((p < 0.0) | (p >= 1.0)):
                raise MetadataValidationError("phase_centers values must lie in [0, 1).")
            object.__setattr__(self, "phase_centers", p)

        object.__setattr__(self, "data", data_arr)
        object.__setattr__(self, "period_s", period)
        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))

    @property
    def axis_names(self) -> tuple[str, ...]:
        return FOLDED_5D_AXIS_NAMES if self.data.ndim == 5 else FOLDED_4D_AXIS_NAMES

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(d) for d in self.data.shape)
