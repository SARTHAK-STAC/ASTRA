"""Dataset upload, listing, metadata retrieval, and deletion endpoints."""

from __future__ import annotations

import json

from fastapi import APIRouter, File, Form, Request, UploadFile, status
from pydantic import ValidationError

from app.config import Settings
from app.errors import InvalidAnalysisRequestError, ResourceLimitExceededError
from app.schemas.common import LoadOptions
from app.schemas.datasets import DatasetDeleteResponse, DatasetListResponse, DatasetRecord
from app.services.dataset_service import DatasetService

router = APIRouter(prefix="/datasets", tags=["datasets"])

_UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB chunks


def _reject_json_constant(token: str) -> None:
    raise InvalidAnalysisRequestError(f"Non-standard JSON constant {token!r} is not allowed in load_options.")


def _parse_load_options(raw_json: str | None) -> LoadOptions:
    if raw_json is None or not raw_json.strip():
        return LoadOptions()
    try:
        parsed = json.loads(raw_json, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise InvalidAnalysisRequestError(
            f"load_options must be valid JSON: {exc.msg}."
        ) from exc
    if not isinstance(parsed, dict):
        raise InvalidAnalysisRequestError("load_options must be a JSON object.")
    try:
        return LoadOptions.model_validate(parsed)
    except ValidationError as exc:
        raise InvalidAnalysisRequestError(
            "Invalid load_options configuration.",
            details={"errors": [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]},
        ) from exc


async def _read_upload_bounded(file: UploadFile, max_bytes: int) -> bytes:
    """Read uploaded bytes incrementally without buffering unbounded payloads."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(_UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ResourceLimitExceededError(
                f"Uploaded file exceeds maximum allowed size ({max_bytes} bytes).",
                details={"max_upload_bytes": max_bytes},
            )
        chunks.append(chunk)
    return b"".join(chunks)


@router.post("", response_model=DatasetRecord, status_code=status.HTTP_201_CREATED)
async def upload_dataset(
    request: Request,
    file: UploadFile = File(...),
    load_options: str | None = Form(default=None),
) -> DatasetRecord:
    settings: Settings = request.app.state.settings
    service: DatasetService = request.app.state.dataset_service
    opts = _parse_load_options(load_options)
    content = await _read_upload_bounded(file, settings.max_upload_bytes)
    return service.upload_dataset(
        filename=file.filename,
        content=content,
        load_options=opts,
    )


@router.get("", response_model=DatasetListResponse)
def list_datasets(request: Request) -> DatasetListResponse:
    service: DatasetService = request.app.state.dataset_service
    records = service.list_datasets()
    return DatasetListResponse(datasets=records, count=len(records))


@router.get("/{dataset_id}", response_model=DatasetRecord)
def get_dataset(request: Request, dataset_id: str) -> DatasetRecord:
    service: DatasetService = request.app.state.dataset_service
    return service.get_dataset_record(dataset_id)


@router.delete("/{dataset_id}", response_model=DatasetDeleteResponse)
def delete_dataset(request: Request, dataset_id: str) -> DatasetDeleteResponse:
    service: DatasetService = request.app.state.dataset_service
    return service.delete_dataset(dataset_id)
