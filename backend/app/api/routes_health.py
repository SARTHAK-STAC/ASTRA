"""Health check endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request

import astra
from astra.ingestion.loader import SUPPORTED_FORMATS

from app.config import Settings
from app.schemas.common import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def get_health(request: Request) -> HealthResponse:
    settings: Settings = request.app.state.settings
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        api_version=settings.app_version,
        engine_version=astra.__version__,
        supported_formats=sorted(SUPPORTED_FORMATS.keys()),
        limits={
            "max_upload_bytes": settings.max_upload_bytes,
            "max_total_storage_bytes": settings.max_total_storage_bytes,
            "max_preview_samples": settings.max_preview_samples,
            "max_fft_size": settings.max_fft_size,
            "max_response_bins": settings.max_response_bins,
            "max_stft_cells": settings.max_stft_cells,
            "max_stft_nperseg": settings.max_stft_nperseg,
            "max_stft_nfft": settings.max_stft_nfft,
            "max_welch_nperseg": settings.max_welch_nperseg,
            "max_welch_nfft": settings.max_welch_nfft,
            "max_peaks_limit": settings.max_peaks_limit,
            "max_response_bytes": settings.max_response_bytes,
            "max_observation_upload_bytes": settings.max_observation_upload_bytes,
            "max_observation_storage_bytes": settings.max_observation_storage_bytes,
            "max_observation_block_elements": settings.max_observation_block_elements,
        },
    )
