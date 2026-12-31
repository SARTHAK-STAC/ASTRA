"""Scientific data loader for ASTRA v0.1.

Supports loading numerical time-series signals from:
- CSV  (.csv)
- NPY  (.npy)
- NPZ  (.npz)
- HDF5 (.h5, .hdf5)
- FITS (.fits, .fit, .fts)

Design principles:
- Never fabricate scientific metadata (such as sampling rate or physical units).
- Require explicit configuration when a format is ambiguous (e.g., CSV columns,
  multi-array NPZ archives, multi-dataset HDF5 files).
- Validate array dimensions, emptiness, channel configuration, and finite values
  explicitly.
- Preserve loaded data and metadata immutably via defensive copies and
  read-only mappings.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import h5py
import numpy as np
import pandas as pd
from astropy.io import fits

SUPPORTED_FORMATS: dict[str, str] = {
    ".csv": "csv",
    ".npy": "npy",
    ".npz": "npz",
    ".h5": "hdf5",
    ".hdf5": "hdf5",
    ".fits": "fits",
    ".fit": "fits",
    ".fts": "fits",
}

NonFinitePolicy = Literal["raise", "allow"]
VALID_NAN_POLICIES: tuple[NonFinitePolicy, ...] = ("raise", "allow")


class DataFormatError(ValueError):
    """Raised when a dataset cannot be parsed or lacks required format configuration."""


class UnsupportedFormatError(DataFormatError):
    """Raised when a file extension is not supported by the loader."""


class InvalidSignalDataError(ValueError):
    """Raised when signal data or metadata fails scientific validation."""


def _validate_nan_policy(nan_policy: Any) -> NonFinitePolicy:
    """Validate ``nan_policy`` upfront, regardless of data contents."""
    if not isinstance(nan_policy, str) or nan_policy not in VALID_NAN_POLICIES:
        raise InvalidSignalDataError(
            f"Unsupported nan_policy {nan_policy!r}. Expected 'raise' or 'allow'."
        )
    return nan_policy  # type: ignore[return-value]


def _validate_channel_axis(channel_axis: Any) -> int:
    """Validate ``channel_axis`` as an integer equal to 0 or 1."""
    if isinstance(channel_axis, bool) or not isinstance(channel_axis, (int, np.integer)):
        raise InvalidSignalDataError(
            f"channel_axis must be an integer (0 or 1), got {channel_axis!r} "
            f"of type {type(channel_axis).__name__}."
        )
    axis = int(channel_axis)
    if axis not in (0, 1):
        raise InvalidSignalDataError(
            f"channel_axis must be 0 or 1 for 2D data, got {axis}."
        )
    return axis


def _validate_channel_names(
    channel_names: Any,
    num_channels: int,
) -> tuple[str, ...] | None:
    """Validate optional channel names, rejecting strings and duplicates."""
    if channel_names is None:
        return None
    if isinstance(channel_names, (str, bytes)):
        raise InvalidSignalDataError(
            "channel_names must be a sequence of channel name strings, not a single str/bytes."
        )
    if not isinstance(channel_names, Sequence):
        raise InvalidSignalDataError(
            f"channel_names must be a sequence of strings, got {type(channel_names).__name__}."
        )

    names: list[str] = []
    for name in channel_names:
        if not isinstance(name, str):
            raise InvalidSignalDataError(
                f"Each entry in channel_names must be a str, got {name!r} "
                f"of type {type(name).__name__}."
            )
        names.append(name)

    if len(names) != num_channels:
        raise InvalidSignalDataError(
            f"Length of channel_names ({len(names)}) does not match "
            f"number of channels ({num_channels})."
        )
    if len(set(names)) != len(names):
        raise InvalidSignalDataError(
            f"channel_names must be unique; got duplicate names in {tuple(names)}."
        )
    return tuple(names)


def _validate_sampling_rate(sampling_rate_hz: Any) -> float | None:
    """Validate an optional sampling rate in Hz."""
    if sampling_rate_hz is None:
        return None
    if isinstance(sampling_rate_hz, bool):
        raise InvalidSignalDataError("sampling_rate_hz must be a positive finite number, not bool.")
    try:
        fs = float(sampling_rate_hz)
    except (TypeError, ValueError) as exc:
        raise InvalidSignalDataError(
            f"sampling_rate_hz must be a positive finite number, got {sampling_rate_hz!r}."
        ) from exc
    if not np.isfinite(fs) or fs <= 0.0:
        raise InvalidSignalDataError(
            f"sampling_rate_hz must be strictly positive and finite, got {fs!r}."
        )
    return fs


def _freeze_value(value: Any) -> Any:
    """Recursively copy and freeze metadata containers to prevent accidental mutation."""
    if isinstance(value, MappingProxyType):
        return MappingProxyType({k: _freeze_value(v) for k, v in value.items()})
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_value(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, set):
        return frozenset(_freeze_value(item) for item in value)
    if isinstance(value, np.ndarray):
        arr = np.array(value, copy=True)
        arr.setflags(write=False)
        return arr
    return value


def _thaw_metadata(value: Any) -> Any:
    """Convert frozen metadata containers back into plain mutable dicts/lists."""
    if isinstance(value, Mapping):
        return {k: _thaw_metadata(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_thaw_metadata(item) for item in value]
    if isinstance(value, frozenset):
        return set(_thaw_metadata(item) for item in value)
    if isinstance(value, np.ndarray):
        return np.array(value, copy=True)
    return value


def _compute_data_quality(
    samples: np.ndarray,
    *,
    original_shape: tuple[int, ...] | None = None,
    original_dtype: str | None = None,
) -> dict[str, Any]:
    nan_count = int(np.isnan(samples).sum())
    inf_count = int(np.isinf(samples).sum())
    non_finite_count = nan_count + inf_count
    return {
        "original_shape": (
            original_shape
            if original_shape is not None
            else tuple(int(dim) for dim in samples.shape)
        ),
        "original_dtype": original_dtype if original_dtype is not None else str(samples.dtype),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "has_non_finite": non_finite_count > 0,
    }


def _validate_and_normalize_samples(
    raw: Any,
    *,
    channel_axis: int = 0,
    nan_policy: NonFinitePolicy = "raise",
) -> tuple[np.ndarray, int, int, dict[str, Any]]:
    """Validate raw numerical array and normalize layout.

    Returns
    -------
    samples : np.ndarray
        Read-only float64 copy with shape ``(n_samples,)`` for 1D single-channel
        data or ``(n_channels, n_samples)`` for 2D multi-channel data.
    num_channels : int
        Number of channels (1 for 1D arrays).
    num_samples : int
        Number of samples per channel.
    quality : dict[str, Any]
        Data quality summary including original shape, dtype, and non-finite counts.
    """
    policy = _validate_nan_policy(nan_policy)
    axis = _validate_channel_axis(channel_axis)

    arr = np.asarray(raw)

    if arr.size == 0:
        raise InvalidSignalDataError("Signal dataset is empty (contains zero samples).")

    if arr.ndim == 0:
        raise InvalidSignalDataError("Signal data must be 1D or 2D, got a 0D scalar.")

    if arr.ndim > 2:
        raise InvalidSignalDataError(
            f"Signal data must be 1D (samples,) or 2D (channels, samples), "
            f"got {arr.ndim}D array with shape {arr.shape}."
        )

    if not (np.issubdtype(arr.dtype, np.number) and not np.issubdtype(arr.dtype, np.complexfloating)):
        raise InvalidSignalDataError(
            f"Signal data must be real-valued numeric, got dtype {arr.dtype}."
        )

    original_shape = tuple(int(dim) for dim in arr.shape)
    original_dtype = str(arr.dtype)

    if arr.ndim == 2:
        normalized = np.array(arr if axis == 0 else arr.T, dtype=np.float64, copy=True)
        num_channels, num_samples = normalized.shape
        if num_channels == 0 or num_samples == 0:
            raise InvalidSignalDataError(
                f"Signal dataset has an empty axis with shape {original_shape}."
            )
    else:
        normalized = np.array(arr, dtype=np.float64, copy=True)
        num_channels = 1
        num_samples = int(normalized.shape[0])

    quality = _compute_data_quality(
        normalized,
        original_shape=original_shape,
        original_dtype=original_dtype,
    )
    non_finite_count = quality["nan_count"] + quality["inf_count"]

    if non_finite_count > 0 and policy == "raise":
        raise InvalidSignalDataError(
            f"Signal data contains {non_finite_count} non-finite value(s) "
            f"({quality['nan_count']} NaN, {quality['inf_count']} Inf). "
            f"Handle missing/invalid values explicitly or pass nan_policy='allow'."
        )

    normalized.setflags(write=False)
    return normalized, num_channels, num_samples, quality


@dataclass(frozen=True)
class SignalDataset:
    """Validated internal representation of a loaded numerical signal.

    Attributes
    ----------
    samples : np.ndarray
        Read-only real-valued float64 array. Shape is ``(n_samples,)`` for
        single-channel data or ``(n_channels, n_samples)`` for multi-channel data.
        Accessing ``dataset.samples`` always returns a fresh read-only copy so
        callers cannot mutate the underlying buffer even via ``setflags(write=True)``.
    sampling_rate_hz : float | None
        Sampling frequency in Hz, if known from explicit metadata or caller input.
        ``None`` when unknown; never fabricated.
    num_samples : int
        Number of samples per channel.
    duration_s : float | None
        Total duration in seconds (``num_samples / sampling_rate_hz``) when
        ``sampling_rate_hz`` is known; ``None`` otherwise.
    num_channels : int
        Number of channels in the dataset.
    data_format : str
        Normalized source format identifier (``'csv'``, ``'npy'``, ``'npz'``,
        ``'hdf5'``, ``'fits'``, or ``'array'``).
    metadata : Mapping[str, Any]
        Read-only extracted source metadata and data-quality diagnostics.
    units : str | None
        Physical units of the signal amplitude, if known; ``None`` otherwise.
    channel_names : tuple[str, ...] | None
        Optional unique names identifying each channel in order.
    source_path : str | None
        Source file path string, if loaded from disk.
    """

    samples: np.ndarray
    sampling_rate_hz: float | None
    num_samples: int
    duration_s: float | None
    num_channels: int
    data_format: str
    metadata: Mapping[str, Any] = field(default_factory=dict)
    units: str | None = None
    channel_names: tuple[str, ...] | None = None
    source_path: str | None = None

    def __post_init__(self) -> None:
        arr = np.asarray(self.samples)
        if arr.size == 0:
            raise InvalidSignalDataError("Signal dataset is empty (contains zero samples).")
        if arr.ndim not in (1, 2):
            raise InvalidSignalDataError(
                f"SignalDataset.samples must be 1D or 2D, got {arr.ndim}D with shape {arr.shape}."
            )
        if not (np.issubdtype(arr.dtype, np.number) and not np.issubdtype(arr.dtype, np.complexfloating)):
            raise InvalidSignalDataError(
                f"SignalDataset.samples must be real-valued numeric, got dtype {arr.dtype}."
            )

        samples_copy = np.array(arr, dtype=np.float64, copy=True)
        samples_copy.setflags(write=False)

        expected_channels = 1 if samples_copy.ndim == 1 else int(samples_copy.shape[0])
        expected_samples = int(samples_copy.shape[-1])

        if isinstance(self.num_channels, bool) or not isinstance(self.num_channels, (int, np.integer)):
            raise InvalidSignalDataError(
                f"num_channels must be an integer, got {self.num_channels!r}."
            )
        if int(self.num_channels) != expected_channels:
            raise InvalidSignalDataError(
                f"num_channels ({self.num_channels}) does not match samples shape "
                f"{samples_copy.shape} (expected {expected_channels})."
            )

        if isinstance(self.num_samples, bool) or not isinstance(self.num_samples, (int, np.integer)):
            raise InvalidSignalDataError(
                f"num_samples must be an integer, got {self.num_samples!r}."
            )
        if int(self.num_samples) != expected_samples:
            raise InvalidSignalDataError(
                f"num_samples ({self.num_samples}) does not match samples shape "
                f"{samples_copy.shape} (expected {expected_samples})."
            )

        fs = _validate_sampling_rate(self.sampling_rate_hz)
        if fs is None:
            if self.duration_s is not None:
                raise InvalidSignalDataError(
                    "duration_s must be None when sampling_rate_hz is None."
                )
            duration_s: float | None = None
        else:
            expected_duration = float(expected_samples / fs)
            if self.duration_s is None:
                raise InvalidSignalDataError(
                    "duration_s cannot be None when sampling_rate_hz is provided."
                )
            if isinstance(self.duration_s, bool):
                raise InvalidSignalDataError("duration_s must be a positive finite float, not bool.")
            duration_s = float(self.duration_s)
            if not np.isfinite(duration_s) or not np.isclose(duration_s, expected_duration, rtol=1e-9, atol=0.0):
                raise InvalidSignalDataError(
                    f"duration_s ({duration_s}) is inconsistent with "
                    f"num_samples / sampling_rate_hz ({expected_duration})."
                )

        if not isinstance(self.data_format, str) or not self.data_format.strip():
            raise InvalidSignalDataError(
                f"data_format must be a non-empty string, got {self.data_format!r}."
            )
        if self.units is not None and not isinstance(self.units, str):
            raise InvalidSignalDataError(
                f"units must be a str or None, got {type(self.units).__name__}."
            )
        if self.source_path is not None and not isinstance(self.source_path, str):
            raise InvalidSignalDataError(
                f"source_path must be a str or None, got {type(self.source_path).__name__}."
            )

        validated_names = _validate_channel_names(self.channel_names, expected_channels)

        if not isinstance(self.metadata, Mapping):
            raise InvalidSignalDataError(
                f"metadata must be a mapping, got {type(self.metadata).__name__}."
            )
        meta_dict = _thaw_metadata(self.metadata)
        if "data_quality" not in meta_dict:
            meta_dict["data_quality"] = _compute_data_quality(
                samples_copy,
                original_shape=tuple(int(d) for d in arr.shape),
                original_dtype=str(arr.dtype),
            )
        frozen_meta = _freeze_value(meta_dict)

        object.__setattr__(self, "samples", samples_copy)
        object.__setattr__(self, "sampling_rate_hz", fs)
        object.__setattr__(self, "num_samples", expected_samples)
        object.__setattr__(self, "duration_s", duration_s)
        object.__setattr__(self, "num_channels", expected_channels)
        object.__setattr__(self, "channel_names", validated_names)
        object.__setattr__(self, "metadata", frozen_meta)

    def __getattribute__(self, name: str) -> Any:
        if name == "samples":
            backing = object.__getattribute__(self, "samples")
            defensive_copy = backing.copy()
            defensive_copy.setflags(write=False)
            return defensive_copy
        return object.__getattribute__(self, name)

    @classmethod
    def from_array(
        cls,
        data: Any,
        *,
        sampling_rate_hz: float | None = None,
        data_format: str = "array",
        metadata: Mapping[str, Any] | None = None,
        units: str | None = None,
        channel_names: Sequence[str] | None = None,
        channel_axis: int = 0,
        source_path: str | None = None,
        nan_policy: NonFinitePolicy = "raise",
    ) -> SignalDataset:
        """Construct a validated ``SignalDataset`` from an array-like object."""
        policy = _validate_nan_policy(nan_policy)
        axis = _validate_channel_axis(channel_axis)
        fs = _validate_sampling_rate(sampling_rate_hz)
        samples, num_channels, num_samples, quality = _validate_and_normalize_samples(
            data,
            channel_axis=axis,
            nan_policy=policy,
        )

        validated_names = _validate_channel_names(channel_names, num_channels)
        duration_s = float(num_samples / fs) if fs is not None else None
        if metadata is not None and not isinstance(metadata, Mapping):
            raise InvalidSignalDataError(
                f"metadata must be a mapping or None, got {type(metadata).__name__}."
            )
        merged_metadata: dict[str, Any] = _thaw_metadata(metadata) if metadata else {}
        merged_metadata["data_quality"] = quality

        return cls(
            samples=samples,
            sampling_rate_hz=fs,
            num_samples=num_samples,
            duration_s=duration_s,
            num_channels=num_channels,
            data_format=data_format,
            metadata=merged_metadata,
            units=units,
            channel_names=validated_names,
            source_path=source_path,
        )

    def _resolve_channel_index(self, channel: int | str) -> tuple[int, str]:
        """Validate and resolve a channel selector to ``(index, name)``."""
        if isinstance(channel, str):
            if self.channel_names is None:
                raise InvalidSignalDataError(
                    f"Cannot select channel by name {channel!r}: dataset has no channel_names."
                )
            try:
                index = self.channel_names.index(channel)
            except ValueError as exc:
                raise InvalidSignalDataError(
                    f"Channel {channel!r} not found. Available channels: {self.channel_names}."
                ) from exc
            return index, channel

        if isinstance(channel, bool) or not isinstance(channel, (int, np.integer)):
            raise InvalidSignalDataError(
                f"Channel selector must be an integer index or channel name string, "
                f"got {channel!r} of type {type(channel).__name__}."
            )

        index = int(channel)
        if index < 0 or index >= self.num_channels:
            raise InvalidSignalDataError(
                f"Channel index {index} out of range for dataset with "
                f"{self.num_channels} channel(s)."
            )
        name = self.channel_names[index] if self.channel_names else f"channel_{index}"
        return index, name

    def select_channel(self, channel: int | str = 0) -> np.ndarray:
        """Explicitly select a single 1D channel array.

        Parameters
        ----------
        channel : int | str, default 0
            Zero-based integer channel index (booleans and floats are rejected),
            or channel name if ``channel_names`` is set.

        Returns
        -------
        np.ndarray
            Defensive read-only 1D copy of shape ``(num_samples,)``.
        """
        index, _ = self._resolve_channel_index(channel)
        backing = object.__getattribute__(self, "samples")
        selected = backing.copy() if backing.ndim == 1 else backing[index].copy()
        selected.setflags(write=False)
        return selected

    def get_channel_dataset(self, channel: int | str = 0) -> SignalDataset:
        """Return a new single-channel ``SignalDataset`` for the chosen channel."""
        index, name = self._resolve_channel_index(channel)
        selected = self.select_channel(index)

        meta = _thaw_metadata(self.metadata)
        meta["selected_channel_index"] = index
        meta["selected_channel_name"] = name

        return SignalDataset(
            samples=selected,
            sampling_rate_hz=self.sampling_rate_hz,
            num_samples=self.num_samples,
            duration_s=self.duration_s,
            num_channels=1,
            data_format=self.data_format,
            metadata=meta,
            units=self.units,
            channel_names=(name,),
            source_path=self.source_path,
        )


def _infer_sampling_rate_from_time_column(
    time_values: np.ndarray,
    *,
    rtol: float = 1e-3,
    atol: float = 0.0,
) -> float:
    """Infer sampling rate in Hz from a strictly increasing, uniformly sampled time column.

    Uses relative tolerance by default (``atol=0.0``) so that high-rate signals
    with very small sampling intervals (e.g., nanoseconds) are not falsely
    classified as uniform.
    """
    arr = np.asarray(time_values, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise InvalidSignalDataError(
            "Cannot infer sampling rate from a time column with fewer than 2 samples."
        )
    if not np.all(np.isfinite(arr)):
        raise InvalidSignalDataError("Time column contains non-finite values.")
    if not np.isfinite(rtol) or rtol < 0.0:
        raise InvalidSignalDataError(f"rtol must be non-negative and finite, got {rtol!r}.")
    if not np.isfinite(atol) or atol < 0.0:
        raise InvalidSignalDataError(f"atol must be non-negative and finite, got {atol!r}.")

    diffs = np.diff(arr)
    if np.any(diffs <= 0.0):
        raise InvalidSignalDataError("Time column must be strictly increasing.")
    median_dt = float(np.median(diffs))
    if not np.allclose(diffs, median_dt, rtol=rtol, atol=atol):
        raise InvalidSignalDataError(
            "Time column is not uniformly sampled; cannot infer a single sampling rate."
        )
    return float(1.0 / median_dt)


def _resolve_sampling_rate(
    explicit_fs: float | None,
    embedded_fs: float | None,
    diagnostics: dict[str, Any],
) -> tuple[float | None, dict[str, Any]]:
    """Combine explicit and embedded sampling rates, recording any conflict."""
    result_diag = dict(diagnostics)
    result_diag["explicit_sampling_rate_hz"] = explicit_fs
    result_diag["embedded_sampling_rate_hz"] = embedded_fs
    result_diag["conflict"] = False

    if explicit_fs is not None and embedded_fs is not None:
        if not np.isclose(explicit_fs, embedded_fs, rtol=1e-9, atol=0.0):
            result_diag["conflict"] = True
            result_diag["resolution"] = "explicit_override"
        else:
            result_diag["resolution"] = "agreed"
        return explicit_fs, result_diag

    if explicit_fs is not None:
        if result_diag.get("embedded_conflict"):
            result_diag["conflict"] = True
            result_diag["resolution"] = "explicit_override"
        else:
            result_diag["resolution"] = "explicit"
        return explicit_fs, result_diag

    if embedded_fs is not None:
        result_diag["resolution"] = "embedded"
        return embedded_fs, result_diag

    if result_diag.get("embedded_conflict"):
        result_diag["conflict"] = True
        result_diag["resolution"] = "unresolved_embedded_conflict"
    else:
        result_diag["resolution"] = "unknown"
    return None, result_diag


def _extract_unambiguous_fs(attrs: Mapping[str, Any]) -> tuple[float | None, dict[str, Any]]:
    """Extract sampling rate from unambiguous Hz-labeled keys with diagnostics.

    Continues inspecting alternative supported keys if an earlier key is invalid,
    preserves invalid values for diagnostics, and refuses to pick silently when
    multiple valid keys disagree.
    """
    valid_fields: dict[str, float] = {}
    invalid_fields: dict[str, dict[str, Any]] = {}

    for key in ("sampling_rate_hz", "sample_rate_hz", "fs_hz"):
        if key not in attrs:
            continue
        raw_val = attrs[key]
        try:
            scalar = np.asarray(raw_val).item()
            parsed = _validate_sampling_rate(scalar)
        except (TypeError, ValueError, InvalidSignalDataError) as exc:
            invalid_fields[key] = {"value": _scalarize_attr(raw_val), "error": str(exc)}
            continue
        if parsed is not None:
            valid_fields[key] = parsed

    diagnostics: dict[str, Any] = {
        "valid_fields": valid_fields,
        "invalid_fields": invalid_fields,
        "embedded_conflict": False,
    }

    if not valid_fields:
        return None, diagnostics

    values = list(valid_fields.values())
    first = values[0]
    if any(not np.isclose(v, first, rtol=1e-9, atol=0.0) for v in values[1:]):
        diagnostics["embedded_conflict"] = True
        return None, diagnostics

    return first, diagnostics


def _scalarize_attr(value: Any) -> Any:
    """Convert numpy/bytes attribute values into plain Python types for metadata."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray) and value.size == 1:
        return value.item()
    return value


def _load_csv(
    path: Path,
    *,
    signal_columns: str | Sequence[str] | None,
    time_column: str | None,
    sampling_rate_hz: float | None,
    units: str | None,
    nan_policy: NonFinitePolicy,
) -> SignalDataset:
    if signal_columns is None:
        raise DataFormatError(
            "Loading CSV files requires explicit 'signal_columns' configuration "
            "to avoid assuming arbitrary columns represent a scientific signal."
        )

    columns = (signal_columns,) if isinstance(signal_columns, str) else tuple(signal_columns)
    if len(columns) == 0:
        raise DataFormatError("signal_columns must contain at least one column name.")
    if len(set(columns)) != len(columns):
        raise DataFormatError(f"signal_columns must be unique; got duplicate names in {columns}.")

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise InvalidSignalDataError(f"CSV file '{path}' is empty.") from exc
    except Exception as exc:
        raise DataFormatError(f"Failed to read CSV file '{path}': {exc}") from exc

    if df.empty:
        raise InvalidSignalDataError(f"CSV file '{path}' contains no data rows.")

    missing_cols = [col for col in columns if col not in df.columns]
    if missing_cols:
        raise DataFormatError(
            f"Requested signal column(s) {missing_cols} not found in CSV '{path}'. "
            f"Available columns: {list(df.columns)}."
        )

    explicit_fs = _validate_sampling_rate(sampling_rate_hz)
    metadata: dict[str, Any] = {
        "columns": list(df.columns),
        "signal_columns": list(columns),
    }

    inferred_fs: float | None = None
    fs_diag: dict[str, Any] = {
        "valid_fields": {},
        "invalid_fields": {},
        "embedded_conflict": False,
    }

    if time_column is not None:
        if time_column not in df.columns:
            raise DataFormatError(
                f"Requested time_column {time_column!r} not found in CSV '{path}'. "
                f"Available columns: {list(df.columns)}."
            )
        time_series = pd.to_numeric(df[time_column], errors="coerce").to_numpy(dtype=np.float64)
        inferred_fs = _infer_sampling_rate_from_time_column(time_series)
        metadata["time_column"] = time_column
        metadata["inferred_sampling_rate_hz"] = inferred_fs
        fs_diag["valid_fields"] = {f"time_column:{time_column}": inferred_fs}

    fs, resolved_diag = _resolve_sampling_rate(explicit_fs, inferred_fs, fs_diag)
    metadata["sampling_rate_diagnostics"] = resolved_diag

    numeric_columns: list[np.ndarray] = []
    for col in columns:
        series = df[col]
        if not pd.api.types.is_numeric_dtype(series):
            raise InvalidSignalDataError(
                f"CSV signal column {col!r} has non-numeric dtype {series.dtype}."
            )
        numeric_columns.append(series.to_numpy(dtype=np.float64))

    if len(numeric_columns) == 1:
        data = numeric_columns[0]
    else:
        data = np.vstack(numeric_columns)

    return SignalDataset.from_array(
        data,
        sampling_rate_hz=fs,
        data_format="csv",
        metadata=metadata,
        units=units,
        channel_names=columns,
        channel_axis=0,
        source_path=str(path),
        nan_policy=nan_policy,
    )


def _load_npy(
    path: Path,
    *,
    sampling_rate_hz: float | None,
    units: str | None,
    channel_axis: int,
    channel_names: Sequence[str] | None,
    nan_policy: NonFinitePolicy,
) -> SignalDataset:
    try:
        arr = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise DataFormatError(f"Failed to load NPY file '{path}': {exc}") from exc

    return SignalDataset.from_array(
        arr,
        sampling_rate_hz=sampling_rate_hz,
        data_format="npy",
        metadata={"note": "NPY format has no embedded sampling-rate metadata."},
        units=units,
        channel_names=channel_names,
        channel_axis=channel_axis,
        source_path=str(path),
        nan_policy=nan_policy,
    )


def _load_npz(
    path: Path,
    *,
    key: str | None,
    sampling_rate_hz: float | None,
    units: str | None,
    channel_axis: int,
    channel_names: Sequence[str] | None,
    nan_policy: NonFinitePolicy,
) -> SignalDataset:
    try:
        with np.load(path, allow_pickle=False) as archive:
            keys = list(archive.files)
            if not keys:
                raise InvalidSignalDataError(f"NPZ archive '{path}' contains no arrays.")

            if key is None:
                if len(keys) == 1:
                    selected_key = keys[0]
                else:
                    raise DataFormatError(
                        f"NPZ archive '{path}' contains multiple arrays {keys}. "
                        f"Specify 'key' explicitly."
                    )
            else:
                if key not in keys:
                    raise DataFormatError(
                        f"Requested key {key!r} not found in NPZ archive '{path}'. "
                        f"Available keys: {keys}."
                    )
                selected_key = key

            arr = archive[selected_key]
            metadata: dict[str, Any] = {
                "available_keys": keys,
                "selected_key": selected_key,
            }

            extracted_attrs: dict[str, Any] = {}
            for meta_key in ("sampling_rate_hz", "sample_rate_hz", "fs_hz", "units"):
                if meta_key != selected_key and meta_key in archive.files:
                    val = archive[meta_key]
                    if val.size == 1:
                        extracted_attrs[meta_key] = _scalarize_attr(val)
            if extracted_attrs:
                metadata["embedded_metadata"] = extracted_attrs

    except (DataFormatError, InvalidSignalDataError):
        raise
    except Exception as exc:
        raise DataFormatError(f"Failed to load NPZ file '{path}': {exc}") from exc

    explicit_fs = _validate_sampling_rate(sampling_rate_hz)
    embedded_fs, fs_diag = _extract_unambiguous_fs(extracted_attrs)
    fs, resolved_diag = _resolve_sampling_rate(explicit_fs, embedded_fs, fs_diag)
    metadata["sampling_rate_diagnostics"] = resolved_diag

    resolved_units = units
    if resolved_units is None and "units" in extracted_attrs:
        resolved_units = str(extracted_attrs["units"])

    return SignalDataset.from_array(
        arr,
        sampling_rate_hz=fs,
        data_format="npz",
        metadata=metadata,
        units=resolved_units,
        channel_names=channel_names,
        channel_axis=channel_axis,
        source_path=str(path),
        nan_policy=nan_policy,
    )


def _list_hdf5_datasets(h5_file: h5py.File) -> list[str]:
    datasets: list[str] = []

    def visitor(name: str, obj: Any) -> None:
        if isinstance(obj, h5py.Dataset):
            datasets.append(name)

    h5_file.visititems(visitor)
    return datasets


def _load_hdf5(
    path: Path,
    *,
    dataset_path: str | None,
    sampling_rate_hz: float | None,
    units: str | None,
    channel_axis: int,
    channel_names: Sequence[str] | None,
    nan_policy: NonFinitePolicy,
) -> SignalDataset:
    try:
        with h5py.File(path, "r") as handle:
            datasets = _list_hdf5_datasets(handle)
            if not datasets:
                raise InvalidSignalDataError(f"HDF5 file '{path}' contains no datasets.")

            if dataset_path is None:
                if len(datasets) == 1:
                    selected = datasets[0]
                else:
                    raise DataFormatError(
                        f"HDF5 file '{path}' contains multiple datasets {datasets}. "
                        f"Specify 'dataset_path' explicitly."
                    )
            else:
                normalized_req = dataset_path.lstrip("/")
                if normalized_req not in datasets:
                    raise DataFormatError(
                        f"Requested dataset_path {dataset_path!r} not found in HDF5 file '{path}'. "
                        f"Available datasets: {datasets}."
                    )
                selected = normalized_req

            ds = handle[selected]
            arr = ds[()]

            file_attrs = {k: _scalarize_attr(v) for k, v in handle.attrs.items()}
            ds_attrs = {k: _scalarize_attr(v) for k, v in ds.attrs.items()}
            combined_attrs = {**file_attrs, **ds_attrs}

            metadata: dict[str, Any] = {
                "available_datasets": datasets,
                "selected_dataset": selected,
                "file_attributes": file_attrs,
                "dataset_attributes": ds_attrs,
            }
    except (DataFormatError, InvalidSignalDataError):
        raise
    except Exception as exc:
        raise DataFormatError(f"Failed to load HDF5 file '{path}': {exc}") from exc

    explicit_fs = _validate_sampling_rate(sampling_rate_hz)
    embedded_fs, fs_diag = _extract_unambiguous_fs(combined_attrs)
    fs, resolved_diag = _resolve_sampling_rate(explicit_fs, embedded_fs, fs_diag)
    metadata["sampling_rate_diagnostics"] = resolved_diag

    resolved_units = units
    if resolved_units is None and "units" in combined_attrs:
        resolved_units = str(combined_attrs["units"])

    return SignalDataset.from_array(
        arr,
        sampling_rate_hz=fs,
        data_format="hdf5",
        metadata=metadata,
        units=resolved_units,
        channel_names=channel_names,
        channel_axis=channel_axis,
        source_path=str(path),
        nan_policy=nan_policy,
    )


def _extract_fits_sampling_rate(
    header: fits.Header,
    *,
    ndim: int,
    channel_axis: int,
) -> tuple[float | None, dict[str, Any]]:
    """Extract sampling rate in Hz from a FITS header with axis-order awareness.

    FITS uses Fortran/column-major axis numbering: ``NAXIS1`` corresponds to the
    last NumPy axis (``ndim - 1``). For 1D arrays, the sample axis is always
    FITS axis 1. For 2D arrays, the sample axis is ``1`` when ``channel_axis=0``
    and ``2`` when ``channel_axis=1``. WCS time-axis inference is skipped for
    ambiguous multidimensional layouts.
    """
    valid_fields: dict[str, float] = {}
    invalid_fields: dict[str, dict[str, Any]] = {}
    notes: list[str] = []

    for key in ("SRATE_HZ", "FS_HZ"):
        if key not in header:
            continue
        raw_val = header[key]
        try:
            parsed = _validate_sampling_rate(raw_val)
        except InvalidSignalDataError as exc:
            invalid_fields[key] = {"value": _scalarize_attr(raw_val), "error": str(exc)}
            continue
        if parsed is not None:
            valid_fields[key] = parsed

    # Axis-aware WCS TIME axis interpretation (1D or unambiguous 2D only).
    if ndim == 1:
        time_fits_axis: int | None = 1
    elif ndim == 2:
        time_np_axis = 1 if channel_axis == 0 else 0
        time_fits_axis = ndim - time_np_axis
    else:
        time_fits_axis = None
        notes.append(
            f"Skipped FITS WCS time-axis inference for {ndim}D layout."
        )

    if time_fits_axis is not None:
        ctype_key = f"CTYPE{time_fits_axis}"
        cunit_key = f"CUNIT{time_fits_axis}"
        cdelt_key = f"CDELT{time_fits_axis}"
        ctype = str(header.get(ctype_key, "")).strip().upper()
        cunit = str(header.get(cunit_key, "")).strip().lower()
        if ctype == "TIME" and cunit in ("s", "sec", "second", "seconds") and cdelt_key in header:
            raw_dt = header[cdelt_key]
            try:
                dt = _validate_sampling_rate(raw_dt)
            except InvalidSignalDataError as exc:
                invalid_fields[cdelt_key] = {"value": _scalarize_attr(raw_dt), "error": str(exc)}
            else:
                if dt is not None:
                    valid_fields[f"WCS_AXIS{time_fits_axis}({cdelt_key})"] = float(1.0 / dt)
        elif ndim == 2 and time_fits_axis == 2 and str(header.get("CTYPE1", "")).strip().upper() == "TIME":
            notes.append(
                "CTYPE1 is 'TIME' but channel_axis=1 maps FITS axis 1 to channels; "
                "did not infer sampling rate from CDELT1."
            )

    diagnostics: dict[str, Any] = {
        "valid_fields": valid_fields,
        "invalid_fields": invalid_fields,
        "embedded_conflict": False,
        "time_fits_axis": time_fits_axis,
    }
    if notes:
        diagnostics["notes"] = notes

    if not valid_fields:
        return None, diagnostics

    values = list(valid_fields.values())
    first = values[0]
    if any(not np.isclose(v, first, rtol=1e-9, atol=0.0) for v in values[1:]):
        diagnostics["embedded_conflict"] = True
        return None, diagnostics

    return first, diagnostics


def _load_fits(
    path: Path,
    *,
    hdu: int | str | None,
    sampling_rate_hz: float | None,
    units: str | None,
    channel_axis: int,
    channel_names: Sequence[str] | None,
    nan_policy: NonFinitePolicy,
) -> SignalDataset:
    axis = _validate_channel_axis(channel_axis)
    try:
        with fits.open(path, memmap=False) as hdul:
            if len(hdul) == 0:
                raise InvalidSignalDataError(f"FITS file '{path}' contains no HDUs.")

            if hdu is None:
                selected_index: int | None = None
                for idx, entry in enumerate(hdul):
                    if entry.data is not None:
                        selected_index = idx
                        break
                if selected_index is None:
                    raise InvalidSignalDataError(
                        f"FITS file '{path}' contains no HDU with numerical data."
                    )
                selected_hdu = hdul[selected_index]
            else:
                try:
                    selected_hdu = hdul[hdu]
                except (KeyError, IndexError) as exc:
                    raise DataFormatError(
                        f"Requested HDU {hdu!r} not found in FITS file '{path}'."
                    ) from exc
                if selected_hdu.data is None:
                    raise InvalidSignalDataError(
                        f"Selected HDU {hdu!r} in FITS file '{path}' contains no data."
                    )
                selected_index = hdul.index_of(hdu)

            if isinstance(selected_hdu, (fits.BinTableHDU, fits.TableHDU)):
                raise DataFormatError(
                    f"HDU {selected_index} in FITS file '{path}' is a table HDU; "
                    f"only numeric image/array HDUs are supported in v0.1."
                )

            arr = np.array(selected_hdu.data, copy=True)
            header = selected_hdu.header
            header_dict = {
                key: _scalarize_attr(header[key])
                for key in header.keys()
                if key not in ("COMMENT", "HISTORY", "")
            }
            metadata: dict[str, Any] = {
                "hdu_index": int(selected_index),
                "hdu_name": str(selected_hdu.name),
                "header": header_dict,
            }
            embedded_fs, fs_diag = _extract_fits_sampling_rate(
                header,
                ndim=arr.ndim,
                channel_axis=axis,
            )
            extracted_units = str(header["BUNIT"]).strip() if "BUNIT" in header else None
    except (DataFormatError, InvalidSignalDataError):
        raise
    except Exception as exc:
        raise DataFormatError(f"Failed to load FITS file '{path}': {exc}") from exc

    explicit_fs = _validate_sampling_rate(sampling_rate_hz)
    fs, resolved_diag = _resolve_sampling_rate(explicit_fs, embedded_fs, fs_diag)
    metadata["sampling_rate_diagnostics"] = resolved_diag

    resolved_units = units if units is not None else (extracted_units or None)

    return SignalDataset.from_array(
        arr,
        sampling_rate_hz=fs,
        data_format="fits",
        metadata=metadata,
        units=resolved_units,
        channel_names=channel_names,
        channel_axis=axis,
        source_path=str(path),
        nan_policy=nan_policy,
    )


def load_signal(
    path: str | Path,
    *,
    sampling_rate_hz: float | None = None,
    units: str | None = None,
    channel_axis: int = 0,
    channel_names: Sequence[str] | None = None,
    signal_columns: str | Sequence[str] | None = None,
    time_column: str | None = None,
    key: str | None = None,
    dataset_path: str | None = None,
    hdu: int | str | None = None,
    nan_policy: NonFinitePolicy = "raise",
) -> SignalDataset:
    """Load a numerical signal dataset from a supported scientific file format.

    Parameters
    ----------
    path : str | Path
        Path to the input file.
    sampling_rate_hz : float | None, optional
        Caller-supplied sampling rate in Hz. Overrides embedded metadata when
        explicitly provided, while recording any conflict in
        ``metadata['sampling_rate_diagnostics']``.
    units : str | None, optional
        Amplitude units (e.g., ``'Jy'``, ``'V'``, ``'arbitrary'``).
    channel_axis : int, default 0
        Axis representing channels for 2D array formats (0 for
        ``(n_channels, n_samples)``, 1 for ``(n_samples, n_channels)``).
    channel_names : Sequence[str] | None, optional
        Explicit unique names for each channel.
    signal_columns : str | Sequence[str] | None, optional
        Required for CSV files: column name(s) containing signal samples.
    time_column : str | None, optional
        Optional CSV column containing strictly increasing, uniformly sampled
        timestamps in seconds. Used to infer ``sampling_rate_hz`` only when
        ``sampling_rate_hz`` is not explicitly provided.
    key : str | None, optional
        Array key for NPZ archives containing multiple arrays.
    dataset_path : str | None, optional
        Dataset path inside HDF5 files containing multiple datasets.
    hdu : int | str | None, optional
        HDU index or name for FITS files.
    nan_policy : {'raise', 'allow'}, default 'raise'
        Whether to raise ``InvalidSignalDataError`` on NaN/Inf values or preserve
        them while recording counts in ``metadata['data_quality']``.

    Returns
    -------
    SignalDataset
        Validated, immutable signal container with extracted metadata.
    """
    policy = _validate_nan_policy(nan_policy)
    axis = _validate_channel_axis(channel_axis)

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Signal file not found: '{file_path}'.")
    if not file_path.is_file():
        raise DataFormatError(f"Expected a file path, got a directory: '{file_path}'.")

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        supported = ", ".join(sorted(SUPPORTED_FORMATS.keys()))
        raise UnsupportedFormatError(
            f"Unsupported file format {suffix!r} for '{file_path}'. "
            f"Supported extensions: {supported}."
        )

    fmt = SUPPORTED_FORMATS[suffix]
    if fmt == "csv":
        return _load_csv(
            file_path,
            signal_columns=signal_columns,
            time_column=time_column,
            sampling_rate_hz=sampling_rate_hz,
            units=units,
            nan_policy=policy,
        )
    if fmt == "npy":
        return _load_npy(
            file_path,
            sampling_rate_hz=sampling_rate_hz,
            units=units,
            channel_axis=axis,
            channel_names=channel_names,
            nan_policy=policy,
        )
    if fmt == "npz":
        return _load_npz(
            file_path,
            key=key,
            sampling_rate_hz=sampling_rate_hz,
            units=units,
            channel_axis=axis,
            channel_names=channel_names,
            nan_policy=policy,
        )
    if fmt == "hdf5":
        return _load_hdf5(
            file_path,
            dataset_path=dataset_path,
            sampling_rate_hz=sampling_rate_hz,
            units=units,
            channel_axis=axis,
            channel_names=channel_names,
            nan_policy=policy,
        )
    return _load_fits(
        file_path,
        hdu=hdu,
        sampling_rate_hz=sampling_rate_hz,
        units=units,
        channel_axis=axis,
        channel_names=channel_names,
        nan_policy=policy,
    )
