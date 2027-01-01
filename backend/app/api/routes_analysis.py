"""Scientific analysis endpoints delegating to AnalysisService."""

from __future__ import annotations

from fastapi import APIRouter, Query, Request

from app.schemas.analysis import (
    FeaturesRequest,
    FeaturesResponse,
    FFTRequest,
    FFTResponse,
    PeaksRequest,
    PeaksResponse,
    PreviewResponse,
    STFTRequest,
    STFTResponse,
    WelchRequest,
    WelchResponse,
)
from app.services.analysis_service import AnalysisService

router = APIRouter(prefix="/datasets/{dataset_id}", tags=["analysis"])


@router.get("/preview", response_model=PreviewResponse)
def get_preview(
    request: Request,
    dataset_id: str,
    channel: str = Query(default="0", description="Channel index (0-based) or channel name."),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=1000, ge=1),
) -> PreviewResponse:
    service: AnalysisService = request.app.state.analysis_service
    parsed_channel: int | str = int(channel) if channel.isdigit() else channel
    return service.preview_dataset(
        dataset_id,
        channel=parsed_channel,
        offset=offset,
        limit=limit,
    )


@router.post("/analysis/fft", response_model=FFTResponse)
def post_fft(request: Request, dataset_id: str, payload: FFTRequest) -> FFTResponse:
    service: AnalysisService = request.app.state.analysis_service
    return service.run_fft(dataset_id, payload)


@router.post("/analysis/peaks", response_model=PeaksResponse)
def post_peaks(request: Request, dataset_id: str, payload: PeaksRequest) -> PeaksResponse:
    service: AnalysisService = request.app.state.analysis_service
    return service.run_peaks(dataset_id, payload)


@router.post("/analysis/welch", response_model=WelchResponse)
def post_welch(request: Request, dataset_id: str, payload: WelchRequest) -> WelchResponse:
    service: AnalysisService = request.app.state.analysis_service
    return service.run_welch(dataset_id, payload)


@router.post("/analysis/stft", response_model=STFTResponse)
def post_stft(request: Request, dataset_id: str, payload: STFTRequest) -> STFTResponse:
    service: AnalysisService = request.app.state.analysis_service
    return service.run_stft(dataset_id, payload)


@router.post("/analysis/features", response_model=FeaturesResponse)
def post_features(
    request: Request, dataset_id: str, payload: FeaturesRequest
) -> FeaturesResponse:
    service: AnalysisService = request.app.state.analysis_service
    return service.run_features(dataset_id, payload)
