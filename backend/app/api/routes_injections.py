"""FastAPI routes for ASTRA v0.5 synthetic pulsar injection and recovery."""

from __future__ import annotations

from fastapi import APIRouter, Request, status

from app.schemas.injections import (
    InjectionRecord,
    InjectionRequest,
    RecoverRequest,
    RecoveryRecord,
    RecoveryReportResponse,
)
from app.services.injection_service import InjectionService

router = APIRouter(tags=["injections"])


@router.post(
    "/observations/{observation_id}/injections",
    response_model=InjectionRecord,
    status_code=status.HTTP_201_CREATED,
)
def create_injection_route(
    request: Request,
    observation_id: str,
    body: InjectionRequest,
) -> InjectionRecord:
    service: InjectionService = request.app.state.injection_service
    return service.create_injection(observation_id, body)


@router.get("/injections/{injection_id}", response_model=InjectionRecord)
def get_injection_route(request: Request, injection_id: str) -> InjectionRecord:
    service: InjectionService = request.app.state.injection_service
    return service.get_injection(injection_id)


@router.post(
    "/injections/{injection_id}/recover",
    response_model=RecoveryRecord,
    status_code=status.HTTP_201_CREATED,
)
def recover_injection_route(
    request: Request,
    injection_id: str,
    body: RecoverRequest,
) -> RecoveryRecord:
    service: InjectionService = request.app.state.injection_service
    return service.recover(injection_id, body)


@router.get("/recoveries/{recovery_id}", response_model=RecoveryRecord)
def get_recovery_route(request: Request, recovery_id: str) -> RecoveryRecord:
    service: InjectionService = request.app.state.injection_service
    return service.get_recovery(recovery_id)


@router.get("/recoveries/{recovery_id}/report", response_model=RecoveryReportResponse)
def get_recovery_report_route(request: Request, recovery_id: str) -> RecoveryReportResponse:
    service: InjectionService = request.app.state.injection_service
    return service.get_recovery_report(recovery_id)
