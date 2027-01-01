"""Three-tier observation validation for ASTRA v0.3.

Layers:
1. ``validate_structure``: array dimensions, weights, and mask structural checks.
2. ``validate_metadata``: time scale, sampling interval, frequency axis, pol labels, units.
3. ``validate_processing_compatibility``: downstream operation eligibility (e.g., search vs. fold).

Validation never silently mutates scientific values.
"""

from __future__ import annotations

import numpy as np

from astra.astronomy.metadata import (
    FrequencyOrder,
    ObservationMode,
    PolarizationType,
    ValidationDiagnostic,
    ValidationSeverity,
)
from astra.astronomy.models import ObservationDataset


def validate_structure(obs: ObservationDataset) -> list[ValidationDiagnostic]:
    """Validate structural integrity of weights, masks, and subint durations."""
    diags: list[ValidationDiagnostic] = []

    if obs.channel_weights is not None:
        if not np.all(np.isfinite(obs.channel_weights)):
            diags.append(
                ValidationDiagnostic(
                    layer="structural",
                    severity=ValidationSeverity.ERROR,
                    field="channel_weights",
                    code="non_finite_weights",
                    message="channel_weights contains NaN or Inf values.",
                )
            )
        elif np.any(obs.channel_weights < 0.0):
            diags.append(
                ValidationDiagnostic(
                    layer="structural",
                    severity=ValidationSeverity.ERROR,
                    field="channel_weights",
                    code="negative_weights",
                    message="channel_weights contains negative values.",
                )
            )
        elif np.all(obs.channel_weights == 0.0):
            diags.append(
                ValidationDiagnostic(
                    layer="structural",
                    severity=ValidationSeverity.WARNING,
                    field="channel_weights",
                    code="all_zero_weights",
                    message="All channels have zero weight (no valid data).",
                )
            )

    if obs.valid_mask is not None and not np.any(obs.valid_mask):
        diags.append(
            ValidationDiagnostic(
                layer="structural",
                severity=ValidationSeverity.WARNING,
                field="valid_mask",
                code="all_invalid_mask",
                message="valid_mask marks every element as invalid.",
            )
        )

    if obs.subint_durations_s is not None:
        if not np.all(np.isfinite(obs.subint_durations_s)) or np.any(obs.subint_durations_s <= 0.0):
            diags.append(
                ValidationDiagnostic(
                    layer="structural",
                    severity=ValidationSeverity.ERROR,
                    field="subint_durations_s",
                    code="invalid_subint_duration",
                    message="subint_durations_s must contain strictly positive finite values.",
                )
            )

    return diags


def validate_metadata(obs: ObservationDataset) -> list[ValidationDiagnostic]:
    """Validate scientific metadata completeness and physical consistency."""
    diags: list[ValidationDiagnostic] = []

    if obs.tstart_mjd is None:
        diags.append(
            ValidationDiagnostic(
                layer="metadata",
                severity=ValidationSeverity.WARNING,
                field="tstart_mjd",
                code="missing_start_time",
                message="Observation start time (MJD) is unknown.",
            )
        )
    elif obs.tstart_mjd.time_scale is None:
        diags.append(
            ValidationDiagnostic(
                layer="metadata",
                severity=ValidationSeverity.WARNING,
                field="tstart_mjd.time_scale",
                code="missing_time_scale",
                message="MJD time scale is undeclared; ASTRA does not assume UTC.",
            )
        )

    if obs.mode == ObservationMode.SEARCH:
        if obs.time_axis is None or obs.time_axis.tsamp_s is None:
            diags.append(
                ValidationDiagnostic(
                    layer="metadata",
                    severity=ValidationSeverity.WARNING,
                    field="time_axis.tsamp_s",
                    code="missing_sampling_interval",
                    message="Sampling interval (tsamp_s) is unknown for search-mode observation.",
                )
            )

    if not obs.freq_axis.is_known:
        diags.append(
            ValidationDiagnostic(
                layer="metadata",
                severity=ValidationSeverity.WARNING,
                field="freq_axis",
                code="missing_frequency_axis",
                message="Frequency channel center coordinates are unknown.",
            )
        )
    elif obs.freq_axis.order == FrequencyOrder.DESCENDING:
        diags.append(
            ValidationDiagnostic(
                layer="metadata",
                severity=ValidationSeverity.INFO,
                field="freq_axis.order",
                code="descending_frequency_order",
                message="Frequency channels are stored in descending order (preserved as-is).",
            )
        )
    elif obs.freq_axis.order == FrequencyOrder.NONUNIFORM:
        diags.append(
            ValidationDiagnostic(
                layer="metadata",
                severity=ValidationSeverity.WARNING,
                field="freq_axis.order",
                code="nonuniform_frequency_grid",
                message="Frequency channels are non-uniformly spaced.",
            )
        )

    if obs.polarization.pol_type == PolarizationType.UNKNOWN:
        diags.append(
            ValidationDiagnostic(
                layer="metadata",
                severity=ValidationSeverity.WARNING,
                field="polarization.pol_type",
                code="unknown_polarization_type",
                message="Polarization interpretation is unknown; not assumed to be Stokes I.",
            )
        )

    if obs.data_units is None:
        diags.append(
            ValidationDiagnostic(
                layer="metadata",
                severity=ValidationSeverity.INFO,
                field="data_units",
                code="missing_data_units",
                message="Data amplitude units are not declared.",
            )
        )

    if obs.dispersion_measure is not None and (
        not np.isfinite(obs.dispersion_measure) or obs.dispersion_measure < 0.0
    ):
        diags.append(
            ValidationDiagnostic(
                layer="metadata",
                severity=ValidationSeverity.ERROR,
                field="dispersion_measure",
                code="invalid_dispersion_measure",
                message="dispersion_measure must be finite and non-negative.",
            )
        )

    return diags


def validate_processing_compatibility(
    obs: ObservationDataset,
    *,
    require_search_mode: bool = False,
    require_uniform_freq: bool = False,
    require_sampling_interval: bool = False,
) -> list[ValidationDiagnostic]:
    """Check whether an observation meets requirements for a downstream operation."""
    diags: list[ValidationDiagnostic] = []

    if require_search_mode and obs.mode != ObservationMode.SEARCH:
        diags.append(
            ValidationDiagnostic(
                layer="compatibility",
                severity=ValidationSeverity.ERROR,
                field="mode",
                code="incompatible_observation_mode",
                message=f"Operation requires search mode, got {obs.mode!r}.",
            )
        )

    if require_uniform_freq and obs.freq_axis.order not in (
        FrequencyOrder.ASCENDING,
        FrequencyOrder.DESCENDING,
        FrequencyOrder.SINGLE,
    ):
        diags.append(
            ValidationDiagnostic(
                layer="compatibility",
                severity=ValidationSeverity.ERROR,
                field="freq_axis",
                code="nonuniform_or_unknown_frequency_grid",
                message="Operation requires a known uniform frequency channel grid.",
            )
        )

    if require_sampling_interval and (obs.time_axis is None or obs.time_axis.tsamp_s is None):
        diags.append(
            ValidationDiagnostic(
                layer="compatibility",
                severity=ValidationSeverity.ERROR,
                field="time_axis.tsamp_s",
                code="missing_sampling_interval",
                message="Operation requires a known strictly positive sampling interval.",
            )
        )

    return diags


def validate_observation(obs: ObservationDataset) -> tuple[ValidationDiagnostic, ...]:
    """Run structural and metadata validation layers together."""
    return tuple(validate_structure(obs) + validate_metadata(obs))
