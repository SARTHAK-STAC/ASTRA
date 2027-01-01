"""Atomic dataset file and metadata JSON storage."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.config import Settings
from app.errors import CorruptedRecordError, DatasetNotFoundError, ResourceLimitExceededError
from app.schemas.datasets import DatasetRecord


def validate_uuid(raw_id: str, *, label: str = "id") -> str:
    """Validate that an identifier is a canonical UUID string to prevent path traversal."""
    try:
        parsed = uuid.UUID(raw_id)
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid {label}: expected a valid UUID.") from exc
    return str(parsed)


def atomic_write_bytes(target: Path, payload: bytes) -> None:
    """Atomically write bytes to ``target`` using a temp file in the same directory."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".tmp_", suffix=".part")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class DatasetStorage:
    """Thread-safe, atomic local filesystem store for uploaded datasets."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.RLock()
        self._settings.ensure_directories()

    def _metadata_path(self, dataset_id: str) -> Path:
        try:
            safe_id = validate_uuid(dataset_id, label="dataset_id")
        except ValueError:
            raise DatasetNotFoundError(dataset_id)
        return self._settings.metadata_dir / f"{safe_id}.json"

    def upload_path(self, stored_filename: str) -> Path:
        safe_name = Path(stored_filename).name
        if safe_name != stored_filename or not safe_name:
            raise CorruptedRecordError("Dataset metadata contains an invalid stored filename.")
        return self._settings.uploads_dir / safe_name

    def total_upload_bytes(self) -> int:
        """Return total size in bytes of persisted upload files (excluding temp files)."""
        with self._lock:
            total = 0
            for entry in self._settings.uploads_dir.iterdir():
                if entry.is_file() and not entry.name.startswith(".tmp_"):
                    try:
                        total += entry.stat().st_size
                    except OSError:
                        continue
            return total

    def save_upload(self, stored_filename: str, content: bytes) -> Path:
        with self._lock:
            target = self.upload_path(stored_filename)
            atomic_write_bytes(target, content)
            return target

    def save_upload_with_quota(
        self,
        stored_filename: str,
        content: bytes,
        max_total_bytes: int,
    ) -> Path:
        """Atomically persist upload only if cumulative storage stays within quota."""
        with self._lock:
            current_bytes = self.total_upload_bytes()
            incoming_bytes = len(content)
            if current_bytes + incoming_bytes > max_total_bytes:
                raise ResourceLimitExceededError(
                    f"Upload ({incoming_bytes} bytes) would exceed cumulative storage quota "
                    f"({max_total_bytes} bytes; currently using {current_bytes} bytes).",
                    details={
                        "incoming_bytes": incoming_bytes,
                        "current_storage_bytes": current_bytes,
                        "max_total_storage_bytes": max_total_bytes,
                    },
                )
            target = self.upload_path(stored_filename)
            atomic_write_bytes(target, content)
            return target

    def save_metadata(self, record: DatasetRecord) -> None:
        with self._lock:
            path = self._metadata_path(record.dataset_id)
            payload = json.dumps(
                record.model_dump(mode="json"),
                sort_keys=True,
                indent=2,
                allow_nan=False,
            ).encode("utf-8")
            atomic_write_bytes(path, payload)

    def get_metadata(self, dataset_id: str) -> DatasetRecord:
        with self._lock:
            path = self._metadata_path(dataset_id)
            if not path.is_file():
                raise DatasetNotFoundError(dataset_id)
            try:
                raw: Any = json.loads(path.read_text(encoding="utf-8"))
                return DatasetRecord.model_validate(raw)
            except (json.JSONDecodeError, ValidationError, OSError) as exc:
                raise CorruptedRecordError(
                    f"Dataset metadata record '{dataset_id}' is corrupted or unreadable."
                ) from exc

    def list_metadata(self) -> list[DatasetRecord]:
        with self._lock:
            records: list[DatasetRecord] = []
            for path in sorted(self._settings.metadata_dir.glob("*.json")):
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    records.append(DatasetRecord.model_validate(raw))
                except (json.JSONDecodeError, ValidationError, OSError) as exc:
                    raise CorruptedRecordError(
                        "One or more dataset metadata records are corrupted or unreadable."
                    ) from exc
            records.sort(key=lambda r: r.uploaded_at_utc, reverse=True)
            return records

    def delete_dataset(self, dataset_id: str) -> DatasetRecord:
        """Delete uploaded source file and metadata record atomically under lock."""
        with self._lock:
            record = self.get_metadata(dataset_id)
            upload_file = self.upload_path(record.stored_filename)
            meta_file = self._metadata_path(dataset_id)
            if upload_file.exists():
                upload_file.unlink()
            if meta_file.exists():
                meta_file.unlink()
            return record

    def remove_upload_if_exists(self, stored_filename: str) -> None:
        with self._lock:
            target = self.upload_path(stored_filename)
            if target.exists():
                try:
                    target.unlink()
                except OSError:
                    pass
