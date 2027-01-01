"""Thread-safe atomic filesystem storage for astronomical observations & provenance."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.config import Settings
from app.errors import (
    CorruptedRecordError,
    ObservationNotFoundError,
    ResourceLimitExceededError,
)
from app.schemas.observations import ObservationProvenanceRecord, ObservationRecord
from app.storage.datasets import atomic_write_bytes, validate_uuid


class ObservationStorage:
    """Separate atomic storage under ``datasets/raw/observations/``."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.RLock()
        self._settings.ensure_directories()

    def _safe_id(self, observation_id: str) -> str:
        try:
            return validate_uuid(observation_id, label="observation_id")
        except ValueError:
            raise ObservationNotFoundError(observation_id)

    def _metadata_path(self, observation_id: str) -> Path:
        return self._settings.observations_metadata_dir / f"{self._safe_id(observation_id)}.json"

    def _provenance_path(self, observation_id: str) -> Path:
        return self._settings.observations_provenance_dir / f"{self._safe_id(observation_id)}.json"

    def file_path(self, stored_filename: str) -> Path:
        safe_name = Path(stored_filename).name
        if safe_name != stored_filename or not safe_name:
            raise CorruptedRecordError("Observation metadata contains an invalid stored filename.")
        return self._settings.observations_files_dir / safe_name

    def total_storage_bytes(self) -> int:
        with self._lock:
            total = 0
            for entry in self._settings.observations_files_dir.iterdir():
                if entry.is_file() and not entry.name.startswith(".tmp_"):
                    try:
                        total += entry.stat().st_size
                    except OSError:
                        continue
            return total

    def save_file_with_quota(self, stored_filename: str, content: bytes) -> Path:
        with self._lock:
            current = self.total_storage_bytes()
            incoming = len(content)
            max_total = self._settings.max_observation_storage_bytes
            if current + incoming > max_total:
                raise ResourceLimitExceededError(
                    f"Observation upload ({incoming} bytes) would exceed cumulative storage quota "
                    f"({max_total} bytes; currently using {current} bytes).",
                    details={
                        "incoming_bytes": incoming,
                        "current_storage_bytes": current,
                        "max_observation_storage_bytes": max_total,
                    },
                )
            target = self.file_path(stored_filename)
            atomic_write_bytes(target, content)
            return target

    def remove_file_if_exists(self, stored_filename: str) -> None:
        with self._lock:
            target = self.file_path(stored_filename)
            if target.exists():
                try:
                    target.unlink()
                except OSError:
                    pass

    def remove_provenance_if_exists(self, observation_id: str) -> None:
        with self._lock:
            path = self._provenance_path(observation_id)
            if path.exists():
                try:
                    path.unlink()
                except OSError:
                    pass

    def remove_metadata_if_exists(self, observation_id: str) -> None:
        with self._lock:
            path = self._metadata_path(observation_id)
            if path.exists():
                try:
                    path.unlink()
                except OSError:
                    pass

    def save_metadata(self, record: ObservationRecord) -> None:
        with self._lock:
            path = self._metadata_path(record.observation_id)
            payload = json.dumps(
                record.model_dump(mode="json"),
                sort_keys=True,
                indent=2,
                allow_nan=False,
            ).encode("utf-8")
            atomic_write_bytes(path, payload)

    def get_metadata(self, observation_id: str) -> ObservationRecord:
        with self._lock:
            path = self._metadata_path(observation_id)
            if not path.is_file():
                raise ObservationNotFoundError(observation_id)
            try:
                raw: Any = json.loads(path.read_text(encoding="utf-8"))
                return ObservationRecord.model_validate(raw)
            except (json.JSONDecodeError, ValidationError, OSError) as exc:
                raise CorruptedRecordError(
                    f"Observation metadata record '{observation_id}' is corrupted or unreadable."
                ) from exc

    def list_metadata(self) -> list[ObservationRecord]:
        with self._lock:
            records: list[ObservationRecord] = []
            for path in sorted(self._settings.observations_metadata_dir.glob("*.json")):
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    records.append(ObservationRecord.model_validate(raw))
                except (json.JSONDecodeError, ValidationError, OSError) as exc:
                    raise CorruptedRecordError(
                        "One or more observation metadata records are corrupted or unreadable."
                    ) from exc
            records.sort(key=lambda r: r.uploaded_at_utc, reverse=True)
            return records

    def save_provenance(self, record: ObservationProvenanceRecord) -> None:
        with self._lock:
            path = self._provenance_path(record.observation_id)
            payload = json.dumps(
                record.model_dump(mode="json"),
                sort_keys=True,
                indent=2,
                allow_nan=False,
            ).encode("utf-8")
            atomic_write_bytes(path, payload)

    def get_provenance(self, observation_id: str) -> ObservationProvenanceRecord:
        with self._lock:
            path = self._provenance_path(observation_id)
            if not path.is_file():
                raise ObservationNotFoundError(observation_id)
            try:
                raw: Any = json.loads(path.read_text(encoding="utf-8"))
                return ObservationProvenanceRecord.model_validate(raw)
            except (json.JSONDecodeError, ValidationError, OSError) as exc:
                raise CorruptedRecordError(
                    f"Observation provenance record '{observation_id}' is corrupted or unreadable."
                ) from exc

    def delete_observation(self, observation_id: str) -> ObservationRecord:
        """Delete source file & metadata while preserving provenance with deleted flag."""
        with self._lock:
            record = self.get_metadata(observation_id)
            src = self.file_path(record.stored_filename)
            meta = self._metadata_path(observation_id)
            if src.exists():
                src.unlink()
            if meta.exists():
                meta.unlink()
            prov_path = self._provenance_path(observation_id)
            if prov_path.is_file():
                try:
                    raw = json.loads(prov_path.read_text(encoding="utf-8"))
                    prov = ObservationProvenanceRecord.model_validate(raw)
                    updated = prov.model_copy(update={"source_observation_deleted": True})
                    payload = json.dumps(
                        updated.model_dump(mode="json"),
                        sort_keys=True,
                        indent=2,
                        allow_nan=False,
                    ).encode("utf-8")
                    atomic_write_bytes(prov_path, payload)
                except (json.JSONDecodeError, ValidationError, OSError):
                    pass
            return record
