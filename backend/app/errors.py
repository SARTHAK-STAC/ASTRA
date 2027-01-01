"""Structured application exceptions and FastAPI error handlers."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


class AstraAPIError(Exception):
    """Base error producing a consistent, safe JSON error envelope."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = status.HTTP_400_BAD_REQUEST,
        error_code: str = "bad_request",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.details = details or {}


class DatasetNotFoundError(AstraAPIError):
    def __init__(self, dataset_id: str) -> None:
        super().__init__(
            f"Dataset '{dataset_id}' was not found.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="dataset_not_found",
        )


class AnalysisNotFoundError(AstraAPIError):
    def __init__(self, analysis_id: str) -> None:
        super().__init__(
            f"Analysis record '{analysis_id}' was not found.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="analysis_not_found",
        )


class ObservationNotFoundError(AstraAPIError):
    def __init__(self, observation_id: str) -> None:
        super().__init__(
            f"Observation '{observation_id}' was not found.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="observation_not_found",
        )


class ProductNotFoundError(AstraAPIError):
    def __init__(self, product_id: str) -> None:
        super().__init__(
            f"Processing product '{product_id}' was not found.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="product_not_found",
        )


class ProcessingIncompatibleError(AstraAPIError):
    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="processing_incompatible",
            details=details,
        )


class ResourceConflictError(AstraAPIError):
    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_409_CONFLICT,
            error_code="resource_conflict",
            details=details,
        )


class CorruptedRecordError(AstraAPIError):
    def __init__(self, message: str, *, error_code: str = "corrupted_record") -> None:
        super().__init__(
            message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code=error_code,
        )


class ResourceLimitExceededError(AstraAPIError):
    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            error_code="resource_limit_exceeded",
            details=details,
        )


class InvalidAnalysisRequestError(AstraAPIError):
    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="invalid_analysis_request",
            details=details,
        )


class UnsupportedUploadError(AstraAPIError):
    def __init__(self, message: str) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            error_code="unsupported_format",
        )


def _error_payload(code: str, message: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "error": {
            "code": code,
            "message": message,
            "details": details or {},
        }
    }


def register_exception_handlers(app: FastAPI) -> None:
    """Attach consistent JSON exception handlers to the FastAPI application."""

    @app.exception_handler(AstraAPIError)
    async def handle_astra_error(_request: Request, exc: AstraAPIError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(exc.error_code, exc.message, exc.details),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        sanitized_errors = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "Invalid value")),
                "type": str(err.get("type", "validation_error")),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=_error_payload(
                "validation_error",
                "Request validation failed.",
                {"errors": sanitized_errors},
            ),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_error_payload(
                "internal_error",
                "An unexpected server error occurred.",
            ),
        )
