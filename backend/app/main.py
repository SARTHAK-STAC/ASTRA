"""FastAPI application factory for the ASTRA v0.2 backend."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI
from starlette.middleware.trustedhost import TrustedHostMiddleware

# Ensure repository root (containing ``astra``) is importable when launched via
# ``uvicorn app.main:create_app --factory --app-dir backend``.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.api import (
    routes_analyses,
    routes_analysis,
    routes_datasets,
    routes_health,
    routes_injections,
    routes_observations,
    routes_products,
)
from app.config import Settings
from app.errors import register_exception_handlers
from app.services import AnalysisService, DatasetService
from app.services.injection_service import InjectionService
from app.services.observation_service import ObservationService
from app.services.processing_service import ProcessingService
from app.storage import DatasetStorage, ProvenanceStorage
from app.storage.observations import ObservationStorage
from app.storage.products import ProductStorage


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure a FastAPI instance for ASTRA v0.2."""
    resolved_settings = settings if settings is not None else Settings.from_env()
    resolved_settings.ensure_directories()

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description=(
            "Scientific signal-processing API exposing the ASTRA v0.1 engine "
            "with persistent analysis provenance and strict resource limits."
        ),
    )

    dataset_storage = DatasetStorage(resolved_settings)
    provenance_storage = ProvenanceStorage(resolved_settings)
    observation_storage = ObservationStorage(resolved_settings)
    product_storage = ProductStorage(resolved_settings)
    dataset_service = DatasetService(resolved_settings, dataset_storage, provenance_storage)
    analysis_service = AnalysisService(resolved_settings, dataset_service, provenance_storage)
    observation_service = ObservationService(resolved_settings, observation_storage)
    processing_service = ProcessingService(resolved_settings, observation_storage, product_storage)
    injection_service = InjectionService(resolved_settings, observation_storage)

    app.state.settings = resolved_settings
    app.state.dataset_storage = dataset_storage
    app.state.provenance_storage = provenance_storage
    app.state.observation_storage = observation_storage
    app.state.product_storage = product_storage
    app.state.dataset_service = dataset_service
    app.state.analysis_service = analysis_service
    app.state.observation_service = observation_service
    app.state.processing_service = processing_service
    app.state.injection_service = injection_service

    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=list(resolved_settings.allowed_hosts),
    )

    register_exception_handlers(app)

    prefix = resolved_settings.api_prefix
    app.include_router(routes_health.router, prefix=prefix)
    app.include_router(routes_datasets.router, prefix=prefix)
    app.include_router(routes_analysis.router, prefix=prefix)
    app.include_router(routes_analyses.router, prefix=prefix)
    app.include_router(routes_observations.router, prefix=prefix)
    app.include_router(routes_products.router, prefix=prefix)
    app.include_router(routes_injections.router, prefix=prefix)

    return app
