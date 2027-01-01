"""Pydantic schemas for the ASTRA v0.3 observation backend API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ObservationDiagnosticItem(BaseModel):
    layer: str
    severity: str
    field: str
    code: str
    message: str


class ObservationRecord(BaseModel):
    """Summary & metadata representation of a registered astronomical observation."""

    observation_id: str
    original_filename: str
    stored_filename: str
    data_format: str
    mode: str
    shape: list[int]
    axis_names: list[str]
    n_if: int
    n_pol: int
    n_chan: int
    pol_type: str
    pol_labels: list[str] | None = None
    size_bytes: int
    sha256: str
    uploaded_at_utc: str
    source_name: str | None = None
    telescope: str | None = None
    receiver: str | None = None
    backend: str | None = None
    coordinates: dict[str, Any] | None = None
    tstart_mjd: dict[str, Any] | None = None
    tsamp_s: float | None = None
    duration_s: float | None = None
    freq_axis: dict[str, Any]
    data_units: str | None = None
    data_dtype: str | None = None
    dispersion_measure: float | None = None
    calibration: dict[str, Any] = Field(default_factory=dict)
    has_channel_weights: bool = False
    has_valid_mask: bool = False
    diagnostics: list[ObservationDiagnosticItem] = Field(default_factory=list)


class ObservationListResponse(BaseModel):
    observations: list[ObservationRecord]
    count: int


class ObservationDiagnosticsResponse(BaseModel):
    observation_id: str
    diagnostics: list[ObservationDiagnosticItem]
    count: int


class ObservationProvenanceRecord(BaseModel):
    observation_id: str
    data_format: str
    parser_name: str
    parser_version: str
    ingested_at_utc: str
    source_filename: str
    size_bytes: int
    sha256: str
    raw_header: dict[str, Any] = Field(default_factory=dict)
    diagnostics: list[ObservationDiagnosticItem] = Field(default_factory=list)
    source_observation_deleted: bool = False


class ObservationBlockResponse(BaseModel):
    observation_id: str
    mode: str
    shape: list[int]
    axis_names: list[str]
    start_index: int
    data_units: str | None = None
    scale_applied: bool = False
    data: list[Any]
    weights: list[Any] | None = None
    valid_mask: list[Any] | None = None


class ObservationDeleteResponse(BaseModel):
    observation_id: str
    deleted: bool = True
    provenance_preserved: bool = True
