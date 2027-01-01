"""Quantitative pulsar injection-recovery evaluation for ASTRA v0.5.

Reuses ASTRA v0.4's existing ``dedisperse_array()`` and ``fold_product()``
directly — zero duplicate dedispersion or folding algorithms.

This module evaluates known/trial-parameter recovery only. It does NOT perform
blind pulsar discovery or independent periodicity searching.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import math
from typing import Any, Literal
import uuid

import numpy as np

from astra.astronomy.dedispersion import compute_dispersion_delays_s, dedisperse_array
from astra.astronomy.errors import MetadataValidationError
from astra.astronomy.folding import fold_product
from astra.astronomy.injection import (
    InjectedObservation,
    InjectionConfig,
    evaluate_pulse_profile,
)
from astra.astronomy.products import DedispersedTimeSeries, FoldedProfile

RecoveryClass = Literal["recovered", "marginal", "not_recovered", "negative_control"]
_MAD_TO_STD: float = 1.4826


@dataclass(frozen=True)
class RecoveryMetrics:
    """Quantitative scientific recovery metrics comparing recovered vs injected signal."""

    # Period (reference/trial — NOT blind discovery)
    injected_period_s: float
    reference_period_s: float
    period_error_s: float
    relative_period_error: float

    # Dispersion
    injected_dm_pc_cm3: float
    applied_dm_pc_cm3: float
    dm_error_pc_cm3: float
    residual_dispersion_delay_s: float

    # Profile agreement
    n_bin: int
    valid_bin_count: int
    profile_correlation: float | None
    peak_bin_expected: int
    peak_bin_recovered: int | None
    peak_bin_error: int | None
    phase_alignment_error: float | None
    injected_amplitude: float
    recovered_amplitude: float | None
    amplitude_ratio: float | None

    # Signal quality
    requested_snr: float | None
    measured_pre_fold_snr: float | None
    recovered_snr: float | None
    recovery_efficiency: float | None
    classification: RecoveryClass

    def to_dict(self) -> dict[str, Any]:
        return {
            "injected_period_s": self.injected_period_s,
            "reference_period_s": self.reference_period_s,
            "period_error_s": self.period_error_s,
            "relative_period_error": self.relative_period_error,
            "injected_dm_pc_cm3": self.injected_dm_pc_cm3,
            "applied_dm_pc_cm3": self.applied_dm_pc_cm3,
            "dm_error_pc_cm3": self.dm_error_pc_cm3,
            "residual_dispersion_delay_s": self.residual_dispersion_delay_s,
            "n_bin": self.n_bin,
            "valid_bin_count": self.valid_bin_count,
            "profile_correlation": self.profile_correlation,
            "peak_bin_expected": self.peak_bin_expected,
            "peak_bin_recovered": self.peak_bin_recovered,
            "peak_bin_error": self.peak_bin_error,
            "phase_alignment_error": self.phase_alignment_error,
            "injected_amplitude": self.injected_amplitude,
            "recovered_amplitude": self.recovered_amplitude,
            "amplitude_ratio": self.amplitude_ratio,
            "requested_snr": self.requested_snr,
            "measured_pre_fold_snr": self.measured_pre_fold_snr,
            "recovered_snr": self.recovered_snr,
            "recovery_efficiency": self.recovery_efficiency,
            "classification": self.classification,
        }


@dataclass(frozen=True)
class RecoveryReport:
    """Complete reproducible report for one injection-recovery experiment."""

    recovery_id: str
    injection_id: str
    source_observation_id: str | None
    created_at_utc: str
    metrics: RecoveryMetrics
    expected_profile: tuple[float, ...]
    recovered_profile: tuple[float | None, ...]
    phase_centers: tuple[float, ...]
    bin_counts: tuple[int, ...]
    recovery_mode: str = "known_trial_parameters"

    def to_dict(self) -> dict[str, Any]:
        return {
            "recovery_id": self.recovery_id,
            "injection_id": self.injection_id,
            "source_observation_id": self.source_observation_id,
            "created_at_utc": self.created_at_utc,
            "recovery_mode": self.recovery_mode,
            "metrics": self.metrics.to_dict(),
            "expected_profile": list(self.expected_profile),
            "recovered_profile": list(self.recovered_profile),
            "phase_centers": list(self.phase_centers),
            "bin_counts": list(self.bin_counts),
        }


def _circular_bin_error(b1: int, b2: int, n_bin: int) -> int:
    diff = abs(b1 - b2) % n_bin
    return min(diff, n_bin - diff)


def _robust_noise_std(
    vals: np.ndarray,
    *,
    off_pulse_mask: np.ndarray | None = None,
) -> tuple[float, float, str, int]:
    """Estimate baseline and noise std from genuinely off-pulse bins.

    Returns ``(baseline, noise_std, estimator_name, n_off_pulse_bins)``.
    When an explicit ``off_pulse_mask`` is supplied with at least 8 valid bins,
    uses median and ``1.4826 * MAD`` on those off-pulse bins only, preventing
    broad pulses (e.g. FWHM=0.25) from contaminating the noise estimate.
    Otherwise falls back to iterative 3-sigma clipped MAD on all valid bins.
    """
    if off_pulse_mask is not None and int(np.sum(off_pulse_mask)) >= 8:
        sample = vals[off_pulse_mask]
        med = float(np.median(sample))
        mad = float(np.median(np.abs(sample - med)))
        return med, _MAD_TO_STD * mad, "template_off_pulse_mad", int(sample.size)

    # Fallback: iterative 3-sigma clipping against pulse contamination
    keep = np.ones(vals.size, dtype=bool)
    for _ in range(3):
        if int(np.sum(keep)) < 4:
            break
        s = vals[keep]
        med = float(np.median(s))
        sigma = _MAD_TO_STD * float(np.median(np.abs(s - med)))
        if sigma <= 0.0:
            break
        next_keep = np.abs(vals - med) <= 3.0 * sigma
        if int(np.sum(next_keep)) < 4 or np.array_equal(next_keep, keep):
            break
        keep = next_keep
    sample = vals[keep]
    med = float(np.median(sample))
    mad = float(np.median(np.abs(sample - med)))
    return med, _MAD_TO_STD * mad, "clipped_mad", int(sample.size)


def evaluate_recovery(
    injected: InjectedObservation,
    recovered_profile: FoldedProfile,
    config: InjectionConfig,
    *,
    applied_dm_pc_cm3: float,
    applied_period_s: float,
    recovery_id: str | None = None,
) -> RecoveryReport:
    """Compute quantitative recovery metrics from an injected observation and folded profile."""
    if recovered_profile.phase_centers is None:
        raise MetadataValidationError("recovered_profile must include phase_centers.")
    phase_centers = np.asarray(recovered_profile.phase_centers, dtype=np.float64)
    n_bin = int(recovered_profile.n_bin)

    # Collapse across subint/if/pol/chan cleanly (mean over valid entries) for summary evaluation
    prof_nd = np.asarray(recovered_profile.data, dtype=np.float64)
    prof_axes = tuple(range(prof_nd.ndim - 1))
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        prof_1d = np.nanmean(prof_nd, axis=prof_axes)
    if recovered_profile.counts is not None:
        cnt_1d = np.sum(np.asarray(recovered_profile.counts, dtype=np.int64), axis=prof_axes)
    else:
        cnt_1d = np.zeros(n_bin, dtype=np.int64)

    valid_mask = np.isfinite(prof_1d)
    valid_count = int(np.sum(valid_mask))

    template = evaluate_pulse_profile(phase_centers, config)
    expected_1d = config.amplitude if config.amplitude is not None else injected.provenance.amplitude_used
    expected_profile = template * expected_1d
    peak_bin_exp = int(np.argmax(template))

    # Residual dispersion delay across band due to DM mismatch
    freqs = injected.freq_axis.get_centers()
    assert freqs is not None
    d_inj = compute_dispersion_delays_s(
        freqs,
        config.dm_pc_cm3,
        ref_freq_mhz=injected.provenance.ref_freq_mhz,
        dispersion_constant=config.dispersion_constant,
    )
    d_app = compute_dispersion_delays_s(
        freqs,
        applied_dm_pc_cm3,
        ref_freq_mhz=injected.provenance.ref_freq_mhz,
        dispersion_constant=config.dispersion_constant,
    )
    res_delay_s = float(np.max(np.abs(d_inj - d_app)))

    p_err = float(applied_period_s - config.period_s)
    p_rel_err = abs(p_err) / float(config.period_s)
    dm_err = float(applied_dm_pc_cm3 - config.dm_pc_cm3)

    corr: float | None = None
    peak_bin_rec: int | None = None
    peak_bin_err: int | None = None
    phase_err: float | None = None
    rec_amp: float | None = None
    amp_ratio: float | None = None
    rec_snr: float | None = None
    eff: float | None = None

    if valid_count >= 2:
        y_val = prof_1d[valid_mask]
        x_val = template[valid_mask]
        # Genuinely off-pulse bins: template contributes < 5% of peak
        off_pulse_mask = x_val < 0.05
        baseline, noise_std, _est_name, _n_off = _robust_noise_std(
            y_val, off_pulse_mask=off_pulse_mask
        )
        # Peak bin computed over valid bins
        valid_indices = np.flatnonzero(valid_mask)
        peak_bin_rec = int(valid_indices[int(np.argmax(y_val))])
        peak_val = float(prof_1d[peak_bin_rec])
        rec_amp = peak_val - baseline

        peak_bin_err = _circular_bin_error(peak_bin_rec, peak_bin_exp, n_bin)
        phase_err = float(peak_bin_err) / float(n_bin)

        if np.std(y_val) > 0.0 and np.std(x_val) > 0.0:
            c_val = float(np.corrcoef(x_val, y_val)[0, 1])
            corr = c_val if math.isfinite(c_val) else None

        if injected.provenance.amplitude_used > 0.0:
            amp_ratio = rec_amp / float(injected.provenance.amplitude_used)

        if noise_std > 0.0 and math.isfinite(noise_std):
            rec_snr = rec_amp / noise_std
        elif rec_amp > 0.0 and injected.provenance.amplitude_used > 0.0:
            # Noiseless synthetic signal case
            rec_snr = float("inf")

        if (
            rec_snr is not None
            and math.isfinite(rec_snr)
            and injected.provenance.measured_pre_fold_snr is not None
            and injected.provenance.measured_pre_fold_snr > 0.0
        ):
            n_samp_per_bin = float(np.mean(cnt_1d[valid_mask])) if np.any(cnt_1d[valid_mask] > 0) else 1.0
            expected_folded_snr = injected.provenance.measured_pre_fold_snr * math.sqrt(max(n_samp_per_bin, 1.0))
            eff = rec_snr / expected_folded_snr

    # Classification (negative controls are NEVER marked "recovered")
    if injected.provenance.amplitude_used <= 0.0:
        classification: RecoveryClass = "negative_control"
    elif (
        rec_snr is not None
        and (math.isinf(rec_snr) or rec_snr >= 6.0)
        and corr is not None
        and corr >= 0.7
        and phase_err is not None
        and phase_err <= 0.1
    ):
        classification = "recovered"
    elif (
        rec_snr is not None
        and rec_snr >= 3.5
        and corr is not None
        and corr >= 0.4
    ):
        classification = "marginal"
    else:
        classification = "not_recovered"

    # Replace inf/nan SNR for JSON-safe metric reporting
    safe_rec_snr: float | None = (
        rec_snr if (rec_snr is not None and math.isfinite(rec_snr)) else None
    )

    metrics = RecoveryMetrics(
        injected_period_s=float(config.period_s),
        reference_period_s=float(applied_period_s),
        period_error_s=p_err,
        relative_period_error=p_rel_err,
        injected_dm_pc_cm3=float(config.dm_pc_cm3),
        applied_dm_pc_cm3=float(applied_dm_pc_cm3),
        dm_error_pc_cm3=dm_err,
        residual_dispersion_delay_s=res_delay_s,
        n_bin=n_bin,
        valid_bin_count=valid_count,
        profile_correlation=corr,
        peak_bin_expected=peak_bin_exp,
        peak_bin_recovered=peak_bin_rec,
        peak_bin_error=peak_bin_err,
        phase_alignment_error=phase_err,
        injected_amplitude=float(injected.provenance.amplitude_used),
        recovered_amplitude=rec_amp,
        amplitude_ratio=amp_ratio,
        requested_snr=config.target_snr,
        measured_pre_fold_snr=injected.provenance.measured_pre_fold_snr,
        recovered_snr=safe_rec_snr,
        recovery_efficiency=eff,
        classification=classification,
    )

    rec_prof_list = tuple(float(v) if math.isfinite(v) else None for v in prof_1d.tolist())
    return RecoveryReport(
        recovery_id=recovery_id if recovery_id is not None else str(uuid.uuid4()),
        injection_id=injected.provenance.injection_id,
        source_observation_id=injected.provenance.source_observation_id,
        created_at_utc=datetime.now(UTC).isoformat(),
        metrics=metrics,
        expected_profile=tuple(float(v) for v in expected_profile.tolist()),
        recovered_profile=rec_prof_list,
        phase_centers=tuple(float(v) for v in phase_centers.tolist()),
        bin_counts=tuple(int(c) for c in cnt_1d.tolist()),
    )


def run_injection_recovery(
    injected: InjectedObservation,
    config: InjectionConfig,
    *,
    n_bin: int = 64,
    trial_dm_pc_cm3: float | None = None,
    trial_period_s: float | None = None,
    trial_p_dot: float | None = None,
    block_size: int = 4096,
    recovery_id: str | None = None,
) -> tuple[DedispersedTimeSeries, FoldedProfile, RecoveryReport]:
    """Run ASTRA v0.4 dedispersion + folding on an injected observation and evaluate recovery."""
    dm = config.dm_pc_cm3 if trial_dm_pc_cm3 is None else float(trial_dm_pc_cm3)
    period = config.period_s if trial_period_s is None else float(trial_period_s)
    p_dot = config.p_dot if trial_p_dot is None else float(trial_p_dot)

    assert injected.time_axis.tsamp_s is not None
    dedisp = dedisperse_array(
        injected.data,
        injected.freq_axis,
        injected.time_axis.tsamp_s,
        dm,
        ref_freq_mhz=injected.provenance.ref_freq_mhz,
        dispersion_constant=config.dispersion_constant,
        channel_weights=injected.channel_weights,
        output_mode="timeseries",
        block_size=block_size,
        polarization=injected.polarization,
        tstart_mjd=injected.tstart_mjd,
        data_units=injected.data_units,
        source_observation_id=injected.provenance.source_observation_id,
    )
    assert isinstance(dedisp, DedispersedTimeSeries)
    folded = fold_product(
        dedisp,
        period,
        n_bin,
        p_dot=p_dot,
        normalization="mean",
        block_size=block_size,
    )
    report = evaluate_recovery(
        injected,
        folded,
        config,
        applied_dm_pc_cm3=dm,
        applied_period_s=period,
        recovery_id=recovery_id,
    )
    return dedisp, folded, report
