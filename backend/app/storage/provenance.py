"""Persistent atomic provenance storage for scientific analysis records."""

from __future__ import annotations

import hashlib
import json
import threading
from typing import Any

from pydantic import ValidationError

from app.config import Settings
from app.errors import AnalysisNotFoundError, CorruptedRecordError
from app.schemas.provenance import AnalysisRecord
from app.storage.datasets import atomic_write_bytes, validate_uuid


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize a JSON-compatible object deterministically for hashing & storage."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha256_canonical(payload: Any) -> str:
    """Compute SHA-256 hex digest of the canonical JSON serialization."""
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


class ProvenanceStorage:
    """Thread-safe atomic store under ``datasets/raw/analyses/{analysis_uuid}.json``."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.RLock()
        self._settings.ensure_directories()

    def _record_path(self, analysis_id: str) -> Any:
        try:
            safe_id = validate_uuid(analysis_id, label="analysis_id")
        except ValueError:
            raise AnalysisNotFoundError(analysis_id)
        return self._settings.analyses_dir / f"{safe_id}.json"

    def save_record(self, record: AnalysisRecord) -> None:
        with self._lock:
            path = self._record_path(record.analysis_id)
            payload = json.dumps(
                record.model_dump(mode="json"),
                sort_keys=True,
                indent=2,
                allow_nan=False,
            ).encode("utf-8")
            atomic_write_bytes(path, payload)

    def get_record(self, analysis_id: str) -> AnalysisRecord:
        with self._lock:
            path = self._record_path(analysis_id)
            if not path.is_file():
                raise AnalysisNotFoundError(analysis_id)
            try:
                raw: Any = json.loads(path.read_text(encoding="utf-8"))
                return AnalysisRecord.model_validate(raw)
            except (json.JSONDecodeError, ValidationError, OSError) as exc:
                raise CorruptedRecordError(
                    f"Analysis provenance record '{analysis_id}' is corrupted or unreadable.",
                    error_code="corrupted_analysis_record",
                ) from exc

    def mark_dataset_deleted(self, dataset_id: str) -> int:
        """Mark all provenance records referencing ``dataset_id`` as deleted.

        Preserves original ``dataset_sha256``, ``result_sha256``, parameters,
        and status. Skips corrupted records safely rather than aborting deletion.
        """
        with self._lock:
            updated_count = 0
            for path in sorted(self._settings.analyses_dir.glob("*.json")):
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    record = AnalysisRecord.model_validate(raw)
                except (json.JSONDecodeError, ValidationError, OSError):
                    continue
                if record.dataset_id == dataset_id and not record.source_dataset_deleted:
                    updated = record.model_copy(update={"source_dataset_deleted": True})
                    payload = json.dumps(
                        updated.model_dump(mode="json"),
                        sort_keys=True,
                        indent=2,
                        allow_nan=False,
                    ).encode("utf-8")
                    atomic_write_bytes(path, payload)
                    updated_count += 1
            return updated_count
