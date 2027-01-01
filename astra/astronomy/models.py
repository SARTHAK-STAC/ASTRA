"""Core ``ObservationDataset`` and ``ObservationBlock`` models for ASTRA v0.3."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from astra.astronomy.axes import FrequencyAxis, TimeAxis
from astra.astronomy.errors import StructuralValidationError
from astra.astronomy.metadata import (
    CalibrationMetadata,
    ObservationMode,
    PolarizationMetadata,
    SkyCoordinates,
    TimeEpoch,
    ValidationDiagnostic,
)
from astra.astronomy.provenance import IngestionProvenance, SourceFileIdentity

SEARCH_AXIS_NAMES: tuple[str, ...] = ("time", "if", "pol", "chan")
FOLD_AXIS_NAMES: tuple[str, ...] = ("subint", "if", "pol", "chan", "bin")


def expected_axis_names(mode: ObservationMode) -> tuple[str, ...]:
    if mode == ObservationMode.SEARCH:
        return SEARCH_AXIS_NAMES
    if mode == ObservationMode.FOLD:
        return FOLD_AXIS_NAMES
    raise StructuralValidationError(
        f"Cannot determine canonical axis names for observation mode {mode!r}."
    )


def _freeze_optional_array(arr: np.ndarray | None, *, dtype: Any | None = None) -> np.ndarray | None:
    if arr is None:
        return None
    copy = np.array(arr, dtype=dtype, copy=True) if dtype is not None else np.array(arr, copy=True)
    copy.setflags(write=False)
    return copy


@dataclass(frozen=True)
class ObservationBlock:
    """Bounded decoded slice of astronomical observation data.

    Canonical shapes:
    - Search mode: ``(n_time, n_if, n_pol, n_chan)``
    - Fold mode:   ``(n_subint, n_if, n_pol, n_chan, n_bin)``
    """

    data: np.ndarray
    mode: ObservationMode
    axis_names: tuple[str, ...]
    start_index: int
    weights: np.ndarray | None = None
    valid_mask: np.ndarray | None = None
    data_units: str | None = None
    scale_applied: bool = False

    def __post_init__(self) -> None:
        expected_axes = expected_axis_names(self.mode)
        if self.axis_names != expected_axes:
            raise StructuralValidationError(
                f"Invalid axis_names {self.axis_names} for mode {self.mode!r}; "
                f"expected {expected_axes}."
            )
        raw = np.asarray(self.data)
        if raw.ndim != len(expected_axes):
            raise StructuralValidationError(
                f"ObservationBlock data must be {len(expected_axes)}D for mode {self.mode!r}, "
                f"got {raw.ndim}D with shape {raw.shape}."
            )
        if any(dim <= 0 for dim in raw.shape):
            raise StructuralValidationError(
                f"ObservationBlock data axes must be positive, got shape {raw.shape}."
            )
        frozen_data = np.array(raw, copy=True)
        frozen_data.setflags(write=False)
        object.__setattr__(self, "data", frozen_data)

        if self.weights is not None:
            w = np.asarray(self.weights)
            if w.ndim not in (1, 2) or w.shape[-1] != raw.shape[3]:
                raise StructuralValidationError(
                    f"weights shape {w.shape} is incompatible with n_chan={raw.shape[3]}."
                )
            object.__setattr__(self, "weights", _freeze_optional_array(w, dtype=np.float64))

        if self.valid_mask is not None:
            m = np.asarray(self.valid_mask)
            if m.dtype != np.bool_:
                raise StructuralValidationError(
                    f"valid_mask must have bool dtype, got {m.dtype}."
                )
            if m.ndim not in (1, 2) or m.shape[-1] != raw.shape[3]:
                raise StructuralValidationError(
                    f"valid_mask shape {m.shape} is incompatible with n_chan={raw.shape[3]}."
                )
            object.__setattr__(self, "valid_mask", _freeze_optional_array(m))


@dataclass(frozen=True)
class ObservationDataset:
    """Format-independent astronomical observation container (metadata + lazy geometry).

    Unlike v0.1 ``SignalDataset``, this model represents multi-dimensional
    radio-telescope observations without overloading generic time-series
    semantics. Unknown metadata fields remain strictly ``None``.
    """

    observation_id: str
    data_format: str
    mode: ObservationMode
    shape: tuple[int, ...]
    axis_names: tuple[str, ...]
    n_if: int
    polarization: PolarizationMetadata
    freq_axis: FrequencyAxis
    time_axis: TimeAxis | None = None
    tstart_mjd: TimeEpoch | None = None
    subint_durations_s: np.ndarray | None = None
    source_name: str | None = None
    coordinates: SkyCoordinates | None = None
    telescope: str | None = None
    receiver: str | None = None
    backend: str | None = None
    data_units: str | None = None
    data_dtype: str | None = None
    dispersion_measure: float | None = None
    channel_weights: np.ndarray | None = None
    valid_mask: np.ndarray | None = None
    calibration: CalibrationMetadata = field(default_factory=CalibrationMetadata)
    source_file: SourceFileIdentity | None = None
    provenance: IngestionProvenance | None = None
    diagnostics: tuple[ValidationDiagnostic, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        expected_axes = expected_axis_names(self.mode)
        if self.axis_names != expected_axes:
            raise StructuralValidationError(
                f"axis_names {self.axis_names} do not match canonical axes {expected_axes} "
                f"for mode {self.mode!r}."
            )
        if len(self.shape) != len(expected_axes):
            raise StructuralValidationError(
                f"shape {self.shape} must have {len(expected_axes)} dimensions for mode {self.mode!r}."
            )
        if any(isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in self.shape):
            raise StructuralValidationError(
                f"All shape dimensions must be positive integers, got {self.shape}."
            )
        if isinstance(self.n_if, bool) or not isinstance(self.n_if, int) or self.n_if < 1:
            raise StructuralValidationError(f"n_if must be a positive integer, got {self.n_if!r}.")

        if self.shape[1] != self.n_if:
            raise StructuralValidationError(
                f"shape[1] ({self.shape[1]}) must match n_if ({self.n_if})."
            )
        if self.shape[2] != self.polarization.n_pol:
            raise StructuralValidationError(
                f"shape[2] ({self.shape[2]}) must match polarization.n_pol ({self.polarization.n_pol})."
            )
        if self.shape[3] != self.freq_axis.n_chan:
            raise StructuralValidationError(
                f"shape[3] ({self.shape[3]}) must match freq_axis.n_chan ({self.freq_axis.n_chan})."
            )
        if self.time_axis is not None and self.mode == ObservationMode.SEARCH:
            if self.time_axis.n_samples != self.shape[0]:
                raise StructuralValidationError(
                    f"time_axis.n_samples ({self.time_axis.n_samples}) must match "
                    f"search-mode shape[0] ({self.shape[0]})."
                )
        if self.freq_axis.is_subint_dependent and self.freq_axis.centers_mhz is not None:
            if self.mode == ObservationMode.FOLD and self.freq_axis.centers_mhz.shape[0] != self.shape[0]:
                raise StructuralValidationError(
                    f"Subint-dependent freq_axis rows ({self.freq_axis.centers_mhz.shape[0]}) "
                    f"must match n_subint ({self.shape[0]})."
                )

        if self.channel_weights is not None:
            w = np.asarray(self.channel_weights, dtype=np.float64)
            if w.ndim not in (1, 2) or w.shape[-1] != self.freq_axis.n_chan:
                raise StructuralValidationError(
                    f"channel_weights shape {w.shape} incompatible with n_chan={self.freq_axis.n_chan}."
                )
            object.__setattr__(self, "channel_weights", _freeze_optional_array(w))

        if self.valid_mask is not None:
            m = np.asarray(self.valid_mask)
            if m.dtype != np.bool_ or m.ndim not in (1, 2) or m.shape[-1] != self.freq_axis.n_chan:
                raise StructuralValidationError(
                    f"valid_mask must be bool 1D/2D matching n_chan={self.freq_axis.n_chan}, "
                    f"got dtype={m.dtype}, shape={m.shape}."
                )
            object.__setattr__(self, "valid_mask", _freeze_optional_array(m))

        if self.subint_durations_s is not None:
            raw_d = np.asarray(self.subint_durations_s)
            if np.issubdtype(raw_d.dtype, np.complexfloating) or not np.issubdtype(
                raw_d.dtype, np.number
            ):
                raise StructuralValidationError(
                    f"subint_durations_s must be real-valued numeric, got dtype {raw_d.dtype}."
                )
            d = np.asarray(raw_d, dtype=np.float64)
            if d.ndim != 1 or d.size < 1:
                raise StructuralValidationError(
                    f"subint_durations_s shape {d.shape} must be a non-empty 1D array."
                )
            if self.mode == ObservationMode.FOLD and d.size != self.shape[0]:
                raise StructuralValidationError(
                    f"subint_durations_s shape {d.shape} must be 1D with length {self.shape[0]}."
                )
            if not np.all(np.isfinite(d)):
                raise StructuralValidationError(
                    "subint_durations_s must contain only finite values (no NaN or Inf)."
                )
            if np.any(d <= 0.0):
                raise StructuralValidationError(
                    "subint_durations_s must contain strictly positive values (> 0)."
                )
            object.__setattr__(self, "subint_durations_s", _freeze_optional_array(d))

        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))
