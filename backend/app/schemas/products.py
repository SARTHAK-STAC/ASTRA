"""Strict Pydantic schemas for ASTRA v0.4 pulsar processing products API."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ProductType = Literal["dedispersed_timeseries", "dedispersed_cube", "folded_profile"]
DedispOutputMode = Literal["timeseries", "cube"]
DedispOutputDtype = Literal["float64", "float32"]
FoldNormalization = Literal["mean", "sum", "zero_mean_unit_peak"]


def _reject_bool_and_nonfinite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number, not a boolean.")
    if not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (no NaN or Inf).")
    return fval


def _reject_bool_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, not {type(value).__name__}.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")
    return value


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class TimeEpochSchema(_StrictModel):
    """Serializable split-MJD epoch without assuming UTC."""

    imjd: int | None = None
    smjd: float | None = None
    offs: float = 0.0
    mjd_float: float | None = None
    time_scale: str | None = None
    reference_frame: str | None = None
    timestamp_convention: str = "unknown"
    source: str | None = None


class PolarizationSchema(_StrictModel):
    n_pol: int = Field(ge=1)
    pol_type: str = "unknown"
    labels: list[str] | None = None


class FrequencyAxisSchema(_StrictModel):
    n_chan: int = Field(ge=1)
    unit: str = "MHz"
    fch1_mhz: float | None = None
    foff_mhz: float | None = None
    channel_bandwidth_mhz: float | None = None
    order: str = "unknown"
    is_subint_dependent: bool = False
    has_explicit_centers: bool = False


class DedisperseRequest(_StrictModel):
    """Request parameters for synchronous integer-sample incoherent dedispersion."""

    dm_pc_cm3: float
    ref_freq_mhz: float | Literal["inf"] | None = None
    output_mode: DedispOutputMode = "timeseries"
    edge_policy: Literal["truncate_tail"] = "truncate_tail"
    block_size: int = 4096
    output_dtype: DedispOutputDtype = "float64"
    channel_weights: list[float] | None = None

    @field_validator("dm_pc_cm3", mode="before")
    @classmethod
    def _val_dm(cls, v: Any) -> float:
        fval = _reject_bool_and_nonfinite(v, "dm_pc_cm3")
        if fval < 0.0:
            raise ValueError("dm_pc_cm3 must be >= 0.")
        return fval

    @field_validator("ref_freq_mhz", mode="before")
    @classmethod
    def _val_ref_freq(cls, v: Any) -> float | Literal["inf"] | None:
        if v is None or v == "inf":
            return v
        fval = _reject_bool_and_nonfinite(v, "ref_freq_mhz")
        if fval <= 0.0:
            raise ValueError("ref_freq_mhz must be strictly positive or 'inf'.")
        return fval

    @field_validator("block_size", mode="before")
    @classmethod
    def _val_block_size(cls, v: Any) -> int:
        return _reject_bool_int(v, "block_size", minimum=1)

    @field_validator("channel_weights", mode="before")
    @classmethod
    def _val_weights(cls, v: Any) -> list[float] | None:
        if v is None:
            return None
        if not isinstance(v, list) or len(v) == 0:
            raise ValueError("channel_weights must be a non-empty list of floats or null.")
        out: list[float] = []
        for idx, item in enumerate(v):
            fw = _reject_bool_and_nonfinite(item, f"channel_weights[{idx}]")
            if fw < 0.0:
                raise ValueError(f"channel_weights[{idx}] must be >= 0.")
            out.append(fw)
        return out


class FoldRequest(_StrictModel):
    """Request parameters for synchronous pulsar epoch folding."""

    period_s: float
    n_bin: int = 64
    p_dot: float = 0.0
    reference_offset_s: float = 0.0
    subint_duration_s: float | None = None
    drop_incomplete_subint: bool = False
    normalization: FoldNormalization = "mean"
    block_size: int = 4096

    @field_validator("period_s", mode="before")
    @classmethod
    def _val_period(cls, v: Any) -> float:
        fval = _reject_bool_and_nonfinite(v, "period_s")
        if fval <= 0.0:
            raise ValueError("period_s must be strictly positive.")
        return fval

    @field_validator("p_dot", mode="before")
    @classmethod
    def _val_p_dot(cls, v: Any) -> float:
        return _reject_bool_and_nonfinite(v, "p_dot")

    @field_validator("reference_offset_s", mode="before")
    @classmethod
    def _val_ref_off(cls, v: Any) -> float:
        return _reject_bool_and_nonfinite(v, "reference_offset_s")

    @field_validator("subint_duration_s", mode="before")
    @classmethod
    def _val_subint_dur(cls, v: Any) -> float | None:
        if v is None:
            return None
        fval = _reject_bool_and_nonfinite(v, "subint_duration_s")
        if fval <= 0.0:
            raise ValueError("subint_duration_s must be strictly positive.")
        return fval

    @field_validator("n_bin", mode="before")
    @classmethod
    def _val_n_bin(cls, v: Any) -> int:
        return _reject_bool_int(v, "n_bin", minimum=2)

    @field_validator("block_size", mode="before")
    @classmethod
    def _val_block_size(cls, v: Any) -> int:
        return _reject_bool_int(v, "block_size", minimum=1)


class ProcessingProductRecord(_StrictModel):
    """Persistent metadata summary for a stored v0.4 processing product."""

    product_id: str
    product_type: ProductType
    stored_filename: str
    source_observation_id: str | None = None
    parent_product_id: str | None = None
    shape: list[int]
    axis_names: list[str]
    dtype: str
    data_units: str | None = None
    payload_sha256: str
    payload_size_bytes: int = Field(ge=0)
    created_at_utc: str

    # Common scientific metadata (nullable when absent; never fabricated)
    dm_pc_cm3: float | None = None
    ref_freq_mhz: float | Literal["inf"] | None = None
    dispersion_constant: float | None = None
    tsamp_s: float | None = None
    tstart_mjd: TimeEpochSchema | None = None
    freq_axis: FrequencyAxisSchema | None = None
    polarization: PolarizationSchema | None = None

    # FoldedProfile-specific metadata
    period_s: float | None = None
    p_dot: float | None = None
    n_bin: int | None = None
    normalization: FoldNormalization | None = None
    valid_bin_count: int | None = None

    # Auxiliary array presence flags
    has_weight_sum: bool = False
    has_channel_weights: bool = False
    has_counts: bool = False
    has_valid_mask: bool = False
    has_phase_centers: bool = False
    has_subint_durations: bool = False


class ProductListResponse(_StrictModel):
    products: list[ProcessingProductRecord]
    count: int = Field(ge=0)


class ProductProvenanceRecord(_StrictModel):
    """Persistent lineage & processing provenance for a stored v0.4 product."""

    product_id: str
    product_type: ProductType
    operation: str
    algorithm_version: str
    created_at_utc: str
    source_observation_id: str | None = None
    source_sha256: str | None = None
    parent_product_id: str | None = None
    parent_payload_sha256: str | None = None
    payload_sha256: str
    payload_size_bytes: int = Field(ge=0)
    effective_parameters: dict[str, Any] = Field(default_factory=dict)
    source_observation_deleted: bool = False
    parent_product_deleted: bool = False
    product_deleted: bool = False


class ProductDataSliceResponse(_StrictModel):
    """Bounded JSON slice of a stored product. ``NaN`` values serialize as ``null``."""

    product_id: str
    product_type: ProductType
    axis_names: list[str]
    start: int = Field(ge=0)
    count: int = Field(ge=1)
    shape: list[int]
    dtype: str
    data_units: str | None = None
    data: list[Any]
    valid_mask: list[Any] | None = None
    weight_sum: list[Any] | None = None
    counts: list[Any] | None = None
    phase_centers: list[float] | None = None
    subint_durations_s: list[float] | None = None


class ProductDeleteResponse(_StrictModel):
    product_id: str
    deleted: bool = True
    provenance_retained: bool = True
