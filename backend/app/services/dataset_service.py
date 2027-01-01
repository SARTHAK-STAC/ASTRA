"""Dataset upload, loading, caching, listing, and deletion service."""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from astra.ingestion import (
    DataFormatError,
    InvalidSignalDataError,
    SignalDataset,
    UnsupportedFormatError,
    load_signal,
)
from astra.ingestion.loader import SUPPORTED_FORMATS

from app.config import Settings
from app.errors import (
    InvalidAnalysisRequestError,
    ResourceLimitExceededError,
    UnsupportedUploadError,
)
from app.schemas.common import LoadOptions
from app.schemas.datasets import DatasetDeleteResponse, DatasetRecord
from app.storage.datasets import DatasetStorage, compute_sha256
from app.storage.provenance import ProvenanceStorage

MAX_CACHED_DATASETS = 8


def _sanitize_for_json(value: Any) -> Any:
    """Recursively convert frozen metadata/numpy values into strict JSON-safe primitives."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, np.generic):
        return _sanitize_for_json(value.item())
    if isinstance(value, np.ndarray):
        return [_sanitize_for_json(v) for v in value.tolist()]
    if isinstance(value, Mapping):
        return {str(k): _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_sanitize_for_json(v) for v in value]
    return str(value)


def _strip_paths(message: str, *paths: Path) -> str:
    """Remove internal filesystem path strings from user-facing error messages."""
    sanitized = message
    for p in paths:
        s = str(p)
        if s:
            sanitized = sanitized.replace(s, "<dataset>")
            sanitized = sanitized.replace(s.replace("\\", "/"), "<dataset>")
    return sanitized


class DatasetService:
    """Coordinates dataset validation, persistence, caching, and deletion."""

    def __init__(
        self,
        settings: Settings,
        storage: DatasetStorage,
        provenance: ProvenanceStorage,
    ) -> None:
        self._settings = settings
        self._storage = storage
        self._provenance = provenance
        self._cache_lock = threading.RLock()
        self._cache: OrderedDict[tuple[str, str], SignalDataset] = OrderedDict()

    def upload_dataset(
        self,
        *,
        filename: str | None,
        content: bytes,
        load_options: LoadOptions,
    ) -> DatasetRecord:
        """Validate, store, ingest, and register an uploaded dataset."""
        original_name = Path(filename or "dataset").name
        suffix = Path(original_name).suffix.lower()
        if suffix not in SUPPORTED_FORMATS:
            supported = ", ".join(sorted(SUPPORTED_FORMATS.keys()))
            raise UnsupportedUploadError(
                f"Unsupported file format '{suffix}'. Supported extensions: {supported}."
            )

        size_bytes = len(content)
        if size_bytes == 0:
            raise InvalidAnalysisRequestError("Uploaded file is empty.")
        if size_bytes > self._settings.max_upload_bytes:
            raise ResourceLimitExceededError(
                f"Uploaded file ({size_bytes} bytes) exceeds maximum allowed size "
                f"({self._settings.max_upload_bytes} bytes).",
                details={
                    "size_bytes": size_bytes,
                    "max_upload_bytes": self._settings.max_upload_bytes,
                },
            )

        dataset_id = str(uuid.uuid4())
        stored_filename = f"{dataset_id}{suffix}"
        sha256 = compute_sha256(content)
        upload_path = self._storage.save_upload_with_quota(
            stored_filename,
            content,
            self._settings.max_total_storage_bytes,
        )

        try:
            ds = self._load_from_disk(upload_path, load_options)
        except (UnsupportedFormatError, DataFormatError, InvalidSignalDataError, ValueError) as exc:
            self._storage.remove_upload_if_exists(stored_filename)
            safe_msg = _strip_paths(str(exc), upload_path, self._settings.uploads_dir)
            raise InvalidAnalysisRequestError(safe_msg) from exc
        except Exception:
            self._storage.remove_upload_if_exists(stored_filename)
            raise

        record = DatasetRecord(
            dataset_id=dataset_id,
            original_filename=original_name,
            stored_filename=stored_filename,
            data_format=ds.data_format,
            size_bytes=size_bytes,
            sha256=sha256,
            uploaded_at_utc=datetime.now(timezone.utc).isoformat(),
            sampling_rate_hz=ds.sampling_rate_hz,
            num_samples=ds.num_samples,
            duration_s=ds.duration_s,
            num_channels=ds.num_channels,
            units=ds.units,
            channel_names=list(ds.channel_names) if ds.channel_names else None,
            load_options=load_options,
            metadata=_sanitize_for_json(ds.metadata),
        )
        try:
            self._storage.save_metadata(record)
        except Exception:
            self._storage.remove_upload_if_exists(stored_filename)
            raise

        self._put_cache(dataset_id, sha256, ds)
        return record

    def _load_from_disk(self, path: Path, opts: LoadOptions) -> SignalDataset:
        return load_signal(
            path,
            sampling_rate_hz=opts.sampling_rate_hz,
            units=opts.units,
            channel_axis=opts.channel_axis,
            channel_names=opts.channel_names,
            signal_columns=opts.signal_columns,
            time_column=opts.time_column,
            key=opts.key,
            dataset_path=opts.dataset_path,
            hdu=opts.hdu,
            nan_policy=opts.nan_policy,
        )

    def _put_cache(self, dataset_id: str, sha256: str, ds: SignalDataset) -> None:
        cache_key = (dataset_id, sha256)
        with self._cache_lock:
            self._cache[cache_key] = ds
            self._cache.move_to_end(cache_key)
            while len(self._cache) > MAX_CACHED_DATASETS:
                self._cache.popitem(last=False)

    def _evict_cache(self, dataset_id: str) -> None:
        with self._cache_lock:
            stale_keys = [k for k in self._cache if k[0] == dataset_id]
            for k in stale_keys:
                self._cache.pop(k, None)

    def get_dataset_record(self, dataset_id: str) -> DatasetRecord:
        return self._storage.get_metadata(dataset_id)

    def dataset_exists(self, dataset_id: str) -> bool:
        try:
            self._storage.get_metadata(dataset_id)
            return True
        except Exception:
            return False

    def list_datasets(self) -> list[DatasetRecord]:
        return self._storage.list_metadata()

    def load_dataset(self, dataset_id: str) -> tuple[DatasetRecord, SignalDataset]:
        """Return ``(DatasetRecord, SignalDataset)``, reusing the in-memory cache."""
        record = self._storage.get_metadata(dataset_id)
        cache_key = (record.dataset_id, record.sha256)
        with self._cache_lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)
                return record, cached

        upload_path = self._storage.upload_path(record.stored_filename)
        if not upload_path.is_file():
            raise InvalidAnalysisRequestError(
                f"Source file for dataset '{dataset_id}' is no longer available."
            )
        try:
            ds = self._load_from_disk(upload_path, record.load_options)
        except (DataFormatError, InvalidSignalDataError, ValueError) as exc:
            safe_msg = _strip_paths(str(exc), upload_path, self._settings.uploads_dir)
            raise InvalidAnalysisRequestError(safe_msg) from exc

        self._put_cache(record.dataset_id, record.sha256, ds)
        return record, ds

    def delete_dataset(self, dataset_id: str) -> DatasetDeleteResponse:
        """Delete source file and metadata while preserving analysis provenance."""
        self._storage.delete_dataset(dataset_id)
        self._evict_cache(dataset_id)
        analyses_updated = self._provenance.mark_dataset_deleted(dataset_id)
        return DatasetDeleteResponse(
            dataset_id=dataset_id,
            deleted=True,
            analyses_updated=analyses_updated,
        )
