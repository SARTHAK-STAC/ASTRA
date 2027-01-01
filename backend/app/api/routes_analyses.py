"""Analysis provenance retrieval endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.schemas.provenance import AnalysisRecord
from app.services.analysis_service import AnalysisService

router = APIRouter(prefix="/analyses", tags=["provenance"])


@router.get("/{analysis_id}", response_model=AnalysisRecord)
def get_analysis(request: Request, analysis_id: str) -> AnalysisRecord:
    service: AnalysisService = request.app.state.analysis_service
    return service.get_analysis_record(analysis_id)
