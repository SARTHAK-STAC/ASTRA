"""Analysis provenance record schema."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class AnalysisRecord(BaseModel):
    """Persistent scientific provenance record stored per analysis run."""

    analysis_id: str
    dataset_id: str
    dataset_sha256: str
    analysis_type: Literal["fft", "peaks", "welch", "stft", "features"]
    effective_parameters: dict[str, Any] = Field(default_factory=dict)
    load_options: dict[str, Any] = Field(default_factory=dict)
    engine_version: str
    created_at_utc: str
    status: Literal["succeeded", "failed"]
    result_sha256: str | None = None
    error: dict[str, Any] | None = None
    source_dataset_deleted: bool = False
