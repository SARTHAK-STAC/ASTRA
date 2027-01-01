"""Format-independent observation reader protocol and registry."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from astra.astronomy.errors import UnsupportedObservationFormatError
from astra.astronomy.models import ObservationBlock, ObservationDataset


@runtime_checkable
class ObservationReader(Protocol):
    """Contract implemented by future SIGPROC (.fil) and PSRFITS (.fits) readers.

    Separates lightweight header inspection from bounded-memory block decoding.
    """

    format_name: str

    @classmethod
    def can_read(cls, path: Path) -> bool:
        """Inspect magic bytes or headers only. Must never load full payloads."""
        ...

    def inspect(self) -> ObservationDataset:
        """Parse and validate metadata, returning a lazy ``ObservationDataset``."""
        ...

    def read_block(
        self,
        *,
        start: int,
        count: int,
        apply_scaling: bool = True,
        apply_weights: bool = False,
        freq_slice: slice | None = None,
        pol_indices: tuple[int, ...] | None = None,
    ) -> ObservationBlock:
        """Decode a bounded contiguous slice along the primary axis (time or subint)."""
        ...

    def close(self) -> None:
        """Release any open file descriptors or memory maps."""
        ...


class ReaderRegistry:
    """Simple registry mapping observation files to matching ``ObservationReader`` types."""

    def __init__(self) -> None:
        self._readers: list[type[ObservationReader]] = []

    def register(self, reader_cls: type[ObservationReader]) -> None:
        if reader_cls not in self._readers:
            self._readers.append(reader_cls)

    def resolve(self, path: str | Path) -> type[ObservationReader]:
        target = Path(path)
        for reader_cls in self._readers:
            if reader_cls.can_read(target):
                return reader_cls
        raise UnsupportedObservationFormatError(
            f"No registered observation reader supports '{target.name}'."
        )
