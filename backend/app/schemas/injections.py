"""Strict Pydantic schemas for ASTRA v0.5 injection and recovery API."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

PulseShapeSchema = Literal["gaussian", "narrow_gaussian", "broad_gaussian", "multi_component"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


def _check_real(v: Any, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{name} must be a real number, not {type(v).__name__}.")
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite.")
    return fv


class InjectionRequest(_StrictModel):
    period_s: float
    dm_pc_cm3: float
    pulse_width: float = 0.05
    pulse_shape: PulseShapeSchema = "gaussian"
    amplitude: float | None = None
    target_snr: float | None = None
    phase0: float = 0.25
    p_dot: float = 0.0
    seed: int | None = None
    add_noise_std: float = 0.0

    @field_validator("period_s", "pulse_width", mode="before")
    @classmethod
    def _pos(cls, v: Any, info: Any) -> float:
        fv = _check_real(v, info.field_name)
        if fv <= 0.0:
            raise ValueError(f"{info.field_name} must be > 0.")
        if info.field_name == "pulse_width" and fv >= 1.0:
            raise ValueError("pulse_width must be in (0, 1).")
        return fv

    @field_validator("dm_pc_cm3", "add_noise_std", mode="before")
    @classmethod
    def _nonneg(cls, v: Any, info: Any) -> float:
        fv = _check_real(v, info.field_name)
        if fv < 0.0:
            raise ValueError(f"{info.field_name} must be >= 0.")
        return fv

    @field_validator("phase0", "p_dot", mode="before")
    @classmethod
    def _fin(cls, v: Any, info: Any) -> float:
        fv = _check_real(v, info.field_name)
        if info.field_name == "phase0" and not (0.0 <= fv < 1.0):
            raise ValueError("phase0 must lie in [0, 1).")
        return fv

    @field_validator("seed", mode="before")
    @classmethod
    def _seed(cls, v: Any) -> int | None:
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError("seed must be a non-negative integer or null.")
        return v


class InjectionRecord(_StrictModel):
    injection_id: str
    source_observation_id: str
    source_sha256: str
    signal_model: PulseShapeSchema
    period_s: float
    p_dot: float
    dm_pc_cm3: float
    ref_freq_mhz: float
    dispersion_constant: float
    pulse_width: float
    amplitude_used: float
    requested_snr: float | None = None
    measured_pre_fold_snr: float | None = None
    phase0: float
    seed: int | None = None
    tsamp_s: float
    n_time: int
    n_chan: int
    injected_at_utc: str
    engine_version: str


class RecoverRequest(_StrictModel):
    n_bin: int = 64
    trial_dm_pc_cm3: float | None = None
    trial_period_s: float | None = None
    trial_p_dot: float | None = None
    block_size: int = 4096

    @field_validator("n_bin", "block_size", mode="before")
    @classmethod
    def _ints(cls, v: Any, info: Any) -> int:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"{info.field_name} must be an integer.")
        minimum = 2 if info.field_name == "n_bin" else 1
        if v < minimum:
            raise ValueError(f"{info.field_name} must be >= {minimum}.")
        return v


class RecoveryRecord(_StrictModel):
    recovery_id: str
    injection_id: str
    source_observation_id: str | None = None
    created_at_utc: str
    recovery_mode: str
    classification: str
    metrics: dict[str, Any]


class RecoveryReportResponse(_StrictModel):
    recovery_id: str
    injection_id: str
    source_observation_id: str | None = None
    created_at_utc: str
    recovery_mode: str
    metrics: dict[str, Any]
    expected_profile: list[float]
    recovered_profile: list[float | None]
    phase_centers: list[float]
    bin_counts: list[int]
