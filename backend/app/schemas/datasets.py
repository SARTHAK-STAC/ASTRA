"""Dataset metadata and listing schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.schemas.common import LoadOptions


class DatasetRecord(BaseModel):
    """Persistent metadata describing an uploaded dataset."""

    dataset_id: str
    original_filename: str
    stored_filename: str
    data_format: str
    size_bytes: int
    sha256: str
    uploaded_at_utc: str
    sampling_rate_hz: float | None = None
    num_samples: int
    duration_s: float | None = None
    num_channels: int
    units: str | None = None
    channel_names: list[str] | None = None
    load_options: LoadOptions = Field(default_factory=LoadOptions)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DatasetListResponse(BaseModel):
    datasets: list[DatasetRecord]
    count: int


class DatasetDeleteResponse(BaseModel):
    dataset_id: str
    deleted: bool = True
    analyses_updated: int = 0
