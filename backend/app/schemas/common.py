"""Shared request/response schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    error: ErrorDetail


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    app_name: str
    api_version: str
    engine_version: str
    supported_formats: list[str]
    limits: dict[str, int]


class LoadOptions(BaseModel):
    """Explicit options used when loading a dataset through ``astra.ingestion.load_signal``."""

    model_config = ConfigDict(extra="forbid")

    sampling_rate_hz: float | None = Field(default=None, gt=0.0)
    units: str | None = None
    channel_axis: Literal[0, 1] = 0
    channel_names: list[str] | None = None
    signal_columns: list[str] | None = None
    time_column: str | None = None
    key: str | None = None
    dataset_path: str | None = None
    hdu: int | str | None = None
    nan_policy: Literal["raise", "allow"] = "raise"
