"""FastAPI routes for ASTRA v0.4 dedispersion, folding, and product retrieval."""

from __future__ import annotations

from fastapi import APIRouter, Query, Request, status

from app.schemas.products import (
    DedisperseRequest,
    FoldRequest,
    ProcessingProductRecord,
    ProductDataSliceResponse,
    ProductDeleteResponse,
    ProductListResponse,
    ProductProvenanceRecord,
    ProductType,
)
from app.services.processing_service import ProcessingService

router = APIRouter(tags=["products"])


@router.post(
    "/observations/{observation_id}/processing/dedisperse",
    response_model=ProcessingProductRecord,
    status_code=status.HTTP_201_CREATED,
)
def dedisperse_observation_route(
    request: Request,
    observation_id: str,
    body: DedisperseRequest,
) -> ProcessingProductRecord:
    service: ProcessingService = request.app.state.processing_service
    return service.dedisperse(observation_id, body)


@router.post(
    "/products/{product_id}/fold",
    response_model=ProcessingProductRecord,
    status_code=status.HTTP_201_CREATED,
)
def fold_product_route(
    request: Request,
    product_id: str,
    body: FoldRequest,
) -> ProcessingProductRecord:
    service: ProcessingService = request.app.state.processing_service
    return service.fold(product_id, body)


@router.get("/products", response_model=ProductListResponse)
def list_products_route(
    request: Request,
    product_type: ProductType | None = Query(default=None),
    source_observation_id: str | None = Query(default=None),
) -> ProductListResponse:
    service: ProcessingService = request.app.state.processing_service
    return service.list_products(
        product_type=product_type,
        source_observation_id=source_observation_id,
    )


@router.get("/products/{product_id}", response_model=ProcessingProductRecord)
def get_product_route(request: Request, product_id: str) -> ProcessingProductRecord:
    service: ProcessingService = request.app.state.processing_service
    return service.get_product(product_id)


@router.get("/products/{product_id}/data", response_model=ProductDataSliceResponse)
def get_product_data_route(
    request: Request,
    product_id: str,
    start: int = Query(default=0, ge=0),
    count: int = Query(default=64, ge=1),
) -> ProductDataSliceResponse:
    service: ProcessingService = request.app.state.processing_service
    return service.get_product_data(product_id, start=start, count=count)


@router.get("/products/{product_id}/provenance", response_model=ProductProvenanceRecord)
def get_product_provenance_route(
    request: Request, product_id: str
) -> ProductProvenanceRecord:
    service: ProcessingService = request.app.state.processing_service
    return service.get_provenance(product_id)


@router.delete("/products/{product_id}", response_model=ProductDeleteResponse)
def delete_product_route(request: Request, product_id: str) -> ProductDeleteResponse:
    service: ProcessingService = request.app.state.processing_service
    return service.delete_product(product_id)
