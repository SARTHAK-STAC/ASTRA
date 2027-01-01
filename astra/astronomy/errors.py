"""ASTRA astronomical observation ingestion errors."""

from __future__ import annotations


class ObservationError(ValueError):
    """Base exception for astronomical observation ingestion errors."""


class UnsupportedObservationFormatError(ObservationError):
    """Raised when a file or observation mode is not supported."""


class UnsupportedBitDepthError(ObservationError):
    """Raised when a sample bit depth or packing scheme is not supported."""


class TruncatedPayloadError(ObservationError):
    """Raised when binary payload size is shorter than expected geometry."""


class InvalidObservationHeaderError(ObservationError):
    """Raised when an observation header is malformed or exceeds safety limits."""


class StructuralValidationError(ObservationError):
    """Raised when observation array dimensions, masks, or weights are structurally invalid."""


class MetadataValidationError(ObservationError):
    """Raised when scientific metadata fails strict validation."""


class MetadataConflictError(ObservationError):
    """Raised when embedded metadata or caller overrides conflict under strict mode."""


class ProcessingCompatibilityError(ObservationError):
    """Raised when an observation is incompatible with a requested downstream operation."""
