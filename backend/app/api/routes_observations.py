"""Astronomical observation ingestion, metadata, diagnostics, and block endpoints."""

from __future__ import annotations

from fastapi import APIRouter, File, Query, Request, UploadFile, status

from app.api.routes_datasets import _read_upload_bounded
from app.config import Settings
from app.schemas.observations import (
    ObservationBlockResponse,
    ObservationDeleteResponse,
    ObservationDiagnosticsResponse,
    ObservationListResponse,
    ObservationProvenanceRecord,
    ObservationRecord,
)
from app.services.observation_service import ObservationService

router = APIRouter(prefix="/observations", tags=["observations"])


@router.post("", response_model=ObservationRecord, status_code=status.HTTP_201_CREATED)
async def upload_observation(
    request: Request,
    file: UploadFile = File(...),
) -> ObservationRecord:
    settings: Settings = request.app.state.settings
    service: ObservationService = request.app.state.observation_service
    content = await _read_upload_bounded(file, settings.max_observation_upload_bytes)
    return service.upload_observation(filename=file.filename, content=content)


@router.get("", response_model=ObservationListResponse)
def list_observations(request: Request) -> ObservationListResponse:
    service: ObservationService = request.app.state.observation_service
    records = service.list_observations()
    return ObservationListResponse(observations=records, count=len(records))


@router.get("/{observation_id}", response_model=ObservationRecord)
def get_observation(request: Request, observation_id: str) -> ObservationRecord:
    service: ObservationService = request.app.state.observation_service
    return service.get_observation(observation_id)


@router.get("/{observation_id}/metadata", response_model=ObservationRecord)
def get_observation_metadata(request: Request, observation_id: str) -> ObservationRecord:
    service: ObservationService = request.app.state.observation_service
    return service.get_observation(observation_id)


@router.get("/{observation_id}/diagnostics", response_model=ObservationDiagnosticsResponse)
def get_observation_diagnostics(
    request: Request, observation_id: str
) -> ObservationDiagnosticsResponse:
    service: ObservationService = request.app.state.observation_service
    return service.get_diagnostics(observation_id)


@router.get("/{observation_id}/provenance", response_model=ObservationProvenanceRecord)
def get_observation_provenance(
    request: Request, observation_id: str
) -> ObservationProvenanceRecord:
    service: ObservationService = request.app.state.observation_service
    return service.get_provenance(observation_id)


@router.get("/{observation_id}/blocks", response_model=ObservationBlockResponse)
def get_observation_block(
    request: Request,
    observation_id: str,
    start: int = Query(default=0, ge=0),
    count: int = Query(default=64, ge=1),
    freq_start: int | None = Query(default=None, ge=0),
    freq_stop: int | None = Query(default=None, ge=1),
    pol: int | None = Query(default=None, ge=0),
    apply_scaling: bool = Query(default=True),
) -> ObservationBlockResponse:
    service: ObservationService = request.app.state.observation_service
    return service.read_block(
        observation_id,
        start=start,
        count=count,
        freq_start=freq_start,
        freq_stop=freq_stop,
        pol=pol,
        apply_scaling=apply_scaling,
    )


@router.delete("/{observation_id}", response_model=ObservationDeleteResponse)
def delete_observation(request: Request, observation_id: str) -> ObservationDeleteResponse:
    service: ObservationService = request.app.state.observation_service
    return service.delete_observation(observation_id)
