"""Format-independent ingestion provenance for ASTRA v0.3 observations."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from astra.astronomy.metadata import ValidationDiagnostic, freeze_metadata, thaw_metadata

STREAM_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MiB


def compute_file_sha256(path: str | Path, *, chunk_bytes: int = STREAM_CHUNK_BYTES) -> tuple[str, int]:
    """Compute SHA-256 hex digest and size in bytes using bounded streaming reads."""
    file_path = Path(path)
    digest = hashlib.sha256()
    total = 0
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


@dataclass(frozen=True)
class SourceFileIdentity:
    """Identity of the original observation file (no full file path leaked in JSON)."""

    filename: str
    size_bytes: int
    sha256: str

    @classmethod
    def from_path(cls, path: str | Path) -> SourceFileIdentity:
        file_path = Path(path)
        sha256, size_bytes = compute_file_sha256(file_path)
        return cls(filename=file_path.name, size_bytes=size_bytes, sha256=sha256)

    def to_dict(self) -> dict[str, Any]:
        return {
            "filename": self.filename,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class IngestionProvenance:
    """Persistent, format-independent record describing how an observation was ingested."""

    data_format: str
    parser_name: str
    parser_version: str
    ingested_at_utc: str
    source_file: SourceFileIdentity | None = None
    raw_header: Mapping[str, Any] = field(default_factory=dict)
    diagnostics: tuple[ValidationDiagnostic, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw_header", freeze_metadata(self.raw_header))
        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-serializable provenance dictionary."""
        return {
            "data_format": self.data_format,
            "parser_name": self.parser_name,
            "parser_version": self.parser_version,
            "ingested_at_utc": self.ingested_at_utc,
            "source_file": self.source_file.to_dict() if self.source_file else None,
            "raw_header": thaw_metadata(self.raw_header),
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
