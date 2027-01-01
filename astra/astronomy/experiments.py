"""Reproducible pulsar recovery sensitivity & completeness experiments for ASTRA v0.5.

Measures **known-parameter recovery** (using supplied/trial period and DM)
across controlled sweeps of SNR, DM, pulse width, observation duration, and
frequency-channel count, plus negative controls for false-positive rates.

This module does NOT perform blind pulsar discovery.
All temporary signal arrays are released after each trial to keep memory bounded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
import math
import time
from typing import Any
import uuid

import numpy as np

from astra.astronomy.axes import FrequencyAxis
from astra.astronomy.errors import MetadataValidationError
from astra.astronomy.injection import (
    INJECTION_ENGINE_VERSION,
    InjectionConfig,
    inject_pulsar_signal,
)
from astra.astronomy.recovery import run_injection_recovery

EXPERIMENT_FRAMEWORK_VERSION: str = "0.5.0"
DEFAULT_Z_95: float = 1.959963984540054


def wilson_confidence_interval(
    successes: int,
    n_trials: int,
    *,
    z: float = DEFAULT_Z_95,
) -> tuple[float, float]:
    """Compute the Wilson score binomial confidence interval ``(low, high)`` in ``[0, 1]``."""
    if isinstance(successes, bool) or not isinstance(successes, int) or successes < 0:
        raise MetadataValidationError(f"successes must be a non-negative int, got {successes!r}.")
    if isinstance(n_trials, bool) or not isinstance(n_trials, int) or n_trials < 1:
        raise MetadataValidationError(f"n_trials must be a positive int, got {n_trials!r}.")
    if successes > n_trials:
        raise MetadataValidationError(
            f"successes ({successes}) cannot exceed n_trials ({n_trials})."
        )
    if isinstance(z, bool) or not math.isfinite(z) or z <= 0.0:
        raise MetadataValidationError(f"z must be strictly positive and finite, got {z!r}.")

    p_hat = successes / n_trials
    z2 = z * z
    denom = 1.0 + z2 / n_trials
    center = (p_hat + z2 / (2.0 * n_trials)) / denom
    margin = (z / denom) * math.sqrt(
        (p_hat * (1.0 - p_hat) + z2 / (4.0 * n_trials)) / n_trials
    )
    lo = 0.0 if successes == 0 else max(0.0, center - margin)
    hi = 1.0 if successes == n_trials else min(1.0, center + margin)
    return (lo, hi)


def _validate_positive_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise MetadataValidationError(f"{name} must be a positive int, got {val!r}.")
    return val


@dataclass(frozen=True)
class TrialOutcome:
    """Single deterministic trial outcome inside a sensitivity experiment."""

    parameter_value: float
    trial_index: int
    seed: int
    classification: str
    recovered: bool
    profile_correlation: float | None
    period_error_s: float
    dm_error_pc_cm3: float
    phase_alignment_error: float | None
    recovered_snr: float | None
    recovered_amplitude: float | None
    residual_dispersion_delay_s: float
    n_pulses: float
    runtime_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "parameter_value": self.parameter_value,
            "trial_index": self.trial_index,
            "seed": self.seed,
            "classification": self.classification,
            "recovered": self.recovered,
            "profile_correlation": self.profile_correlation,
            "period_error_s": self.period_error_s,
            "dm_error_pc_cm3": self.dm_error_pc_cm3,
            "phase_alignment_error": self.phase_alignment_error,
            "recovered_snr": self.recovered_snr,
            "recovered_amplitude": self.recovered_amplitude,
            "residual_dispersion_delay_s": self.residual_dispersion_delay_s,
            "n_pulses": self.n_pulses,
            "runtime_s": self.runtime_s,
        }


@dataclass(frozen=True)
class ConditionSummary:
    """Aggregated binomial and distribution statistics for one sweep point."""

    parameter_name: str
    parameter_value: float
    n_trials: int
    n_recovered: int
    n_marginal: int
    n_not_recovered: int
    n_negative_control: int
    recovery_fraction: float
    ci_low: float
    ci_high: float
    mean_correlation: float | None
    std_correlation: float | None
    median_period_error_s: float
    median_dm_error_pc_cm3: float
    mean_recovered_snr: float | None
    median_recovered_snr: float | None
    mean_phase_error: float | None
    mean_runtime_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "parameter_name": self.parameter_name,
            "parameter_value": self.parameter_value,
            "n_trials": self.n_trials,
            "n_recovered": self.n_recovered,
            "n_marginal": self.n_marginal,
            "n_not_recovered": self.n_not_recovered,
            "n_negative_control": self.n_negative_control,
            "recovery_fraction": self.recovery_fraction,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "mean_correlation": self.mean_correlation,
            "std_correlation": self.std_correlation,
            "median_period_error_s": self.median_period_error_s,
            "median_dm_error_pc_cm3": self.median_dm_error_pc_cm3,
            "mean_recovered_snr": self.mean_recovered_snr,
            "median_recovered_snr": self.median_recovered_snr,
            "mean_phase_error": self.mean_phase_error,
            "mean_runtime_s": self.mean_runtime_s,
        }


@dataclass(frozen=True)
class ExperimentResult:
    """Complete reproducible result bundle for one sensitivity experiment."""

    experiment_id: str
    experiment_name: str
    parameter_name: str
    seed: int
    n_trials_per_condition: int
    created_at_utc: str
    framework_version: str
    injection_engine_version: str
    recovery_mode: str
    config: dict[str, Any]
    summaries: tuple[ConditionSummary, ...]
    trials: tuple[TrialOutcome, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "experiment_name": self.experiment_name,
            "parameter_name": self.parameter_name,
            "seed": self.seed,
            "n_trials_per_condition": self.n_trials_per_condition,
            "created_at_utc": self.created_at_utc,
            "framework_version": self.framework_version,
            "injection_engine_version": self.injection_engine_version,
            "recovery_mode": self.recovery_mode,
            "config": self.config,
            "summaries": [s.to_dict() for s in self.summaries],
            "trials": [t.to_dict() for t in self.trials],
        }


def _aggregate_condition(param_name: str, param_val: float, trials: list[TrialOutcome]) -> ConditionSummary:
    n = len(trials)
    n_rec = sum(1 for t in trials if t.classification == "recovered")
    n_marg = sum(1 for t in trials if t.classification == "marginal")
    n_not = sum(1 for t in trials if t.classification == "not_recovered")
    n_neg = sum(1 for t in trials if t.classification == "negative_control")
    ci_lo, ci_hi = wilson_confidence_interval(n_rec, n)

    corrs = [t.profile_correlation for t in trials if t.profile_correlation is not None]
    snrs = [t.recovered_snr for t in trials if t.recovered_snr is not None]
    ph_errs = [t.phase_alignment_error for t in trials if t.phase_alignment_error is not None]
    p_errs = [t.period_error_s for t in trials]
    dm_errs = [t.dm_error_pc_cm3 for t in trials]

    return ConditionSummary(
        parameter_name=param_name,
        parameter_value=float(param_val),
        n_trials=n,
        n_recovered=n_rec,
        n_marginal=n_marg,
        n_not_recovered=n_not,
        n_negative_control=n_neg,
        recovery_fraction=n_rec / n,
        ci_low=ci_lo,
        ci_high=ci_hi,
        mean_correlation=float(np.mean(corrs)) if corrs else None,
        std_correlation=float(np.std(corrs)) if corrs else None,
        median_period_error_s=float(np.median(p_errs)),
        median_dm_error_pc_cm3=float(np.median(dm_errs)),
        mean_recovered_snr=float(np.mean(snrs)) if snrs else None,
        median_recovered_snr=float(np.median(snrs)) if snrs else None,
        mean_phase_error=float(np.mean(ph_errs)) if ph_errs else None,
        mean_runtime_s=float(np.mean([t.runtime_s for t in trials])),
    )


def _run_single_trial(
    *,
    param_value: float,
    trial_index: int,
    seed: int,
    n_time: int,
    n_chan: int,
    f_high_mhz: float,
    f_low_mhz: float,
    tsamp_s: float,
    noise_std: float,
    cfg: InjectionConfig,
    n_bin: int,
    trial_dm: float | None = None,
    trial_period: float | None = None,
) -> TrialOutcome:
    t0 = time.perf_counter()
    # Spawn separate child RNG stream for background vs injection noise
    bg_ss, _ = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(bg_ss)
    bg = rng.normal(0.0, noise_std, size=(n_time, 1, 1, n_chan))
    freqs = np.linspace(f_high_mhz, f_low_mhz, n_chan, dtype=np.float64)
    freq_axis = FrequencyAxis(n_chan=n_chan, centers_mhz=freqs)

    inj = inject_pulsar_signal(bg, freq_axis, tsamp_s, cfg)
    dd, folded, report = run_injection_recovery(
        inj,
        cfg,
        n_bin=n_bin,
        trial_dm_pc_cm3=trial_dm,
        trial_period_s=trial_period,
    )
    elapsed = time.perf_counter() - t0
    m = report.metrics
    n_pulses = (n_time * tsamp_s) / cfg.period_s

    # Release large temporary arrays promptly
    del bg, inj, dd, folded

    return TrialOutcome(
        parameter_value=float(param_value),
        trial_index=trial_index,
        seed=seed,
        classification=m.classification,
        recovered=(m.classification == "recovered"),
        profile_correlation=m.profile_correlation,
        period_error_s=m.period_error_s,
        dm_error_pc_cm3=m.dm_error_pc_cm3,
        phase_alignment_error=m.phase_alignment_error,
        recovered_snr=m.recovered_snr,
        recovered_amplitude=m.recovered_amplitude,
        residual_dispersion_delay_s=m.residual_dispersion_delay_s,
        n_pulses=n_pulses,
        runtime_s=elapsed,
    )


def _seed_seq(base_seed: int, n_values: int, n_trials: int) -> np.ndarray:
    ss = np.random.SeedSequence(base_seed)
    return np.array([int(s.generate_state(1)[0]) for s in ss.spawn(n_values * n_trials)], dtype=np.int64)


def run_snr_sensitivity_experiment(
    snr_values: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0),
    *,
    n_trials: int = 10,
    seed: int = 2027,
    n_time: int = 2000,
    n_chan: int = 16,
    tsamp_s: float = 5e-4,
    period_s: float = 0.05,
    dm_pc_cm3: float = 5.0,
    pulse_width: float = 0.04,
    n_bin: int = 64,
) -> ExperimentResult:
    _validate_positive_int(n_trials, "n_trials")
    if len(snr_values) == 0:
        raise MetadataValidationError("snr_values must not be empty.")
    seeds = _seed_seq(seed, len(snr_values), n_trials)
    summaries: list[ConditionSummary] = []
    all_trials: list[TrialOutcome] = []
    idx = 0
    for snr in snr_values:
        cond_trials: list[TrialOutcome] = []
        for t in range(n_trials):
            s = int(seeds[idx]); idx += 1
            cfg = InjectionConfig(
                period_s=period_s, dm_pc_cm3=dm_pc_cm3, pulse_width=pulse_width,
                target_snr=float(snr), phase0=0.35, seed=s,
            )
            tr = _run_single_trial(
                param_value=snr, trial_index=t, seed=s, n_time=n_time, n_chan=n_chan,
                f_high_mhz=1500.0, f_low_mhz=1300.0, tsamp_s=tsamp_s, noise_std=1.0,
                cfg=cfg, n_bin=n_bin,
            )
            cond_trials.append(tr)
            all_trials.append(tr)
        summaries.append(_aggregate_condition("target_snr", snr, cond_trials))
    return ExperimentResult(
        experiment_id=str(uuid.uuid4()),
        experiment_name="snr_sensitivity",
        parameter_name="target_snr",
        seed=seed,
        n_trials_per_condition=n_trials,
        created_at_utc=datetime.now(UTC).isoformat(),
        framework_version=EXPERIMENT_FRAMEWORK_VERSION,
        injection_engine_version=INJECTION_ENGINE_VERSION,
        recovery_mode="known_trial_parameters",
        config={"snr_values": list(snr_values), "n_time": n_time, "n_chan": n_chan, "tsamp_s": tsamp_s, "period_s": period_s, "dm_pc_cm3": dm_pc_cm3, "pulse_width": pulse_width, "n_bin": n_bin},
        summaries=tuple(summaries),
        trials=tuple(all_trials),
    )


def run_dm_sensitivity_experiment(
    dm_values: tuple[float, ...] = (0.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0),
    *,
    n_trials: int = 8,
    seed: int = 2028,
    target_snr: float = 8.0,
    n_chan: int = 16,
    tsamp_s: float = 5e-4,
    period_s: float = 0.05,
    pulse_width: float = 0.04,
    n_bin: int = 64,
) -> ExperimentResult:
    _validate_positive_int(n_trials, "n_trials")
    if len(dm_values) == 0:
        raise MetadataValidationError("dm_values must not be empty.")
    seeds = _seed_seq(seed, len(dm_values), n_trials)
    summaries: list[ConditionSummary] = []
    all_trials: list[TrialOutcome] = []
    idx = 0
    for dm in dm_values:
        # Scale observation length so every DM retains at least 1,200 post-trim samples
        max_delay_s = 4148.808 * float(dm) * (1.0 / (1300.0**2) - 1.0 / (1500.0**2))
        n_time = 1200 + int(math.ceil(max_delay_s / tsamp_s)) + 16
        cond_trials: list[TrialOutcome] = []
        for t in range(n_trials):
            s = int(seeds[idx]); idx += 1
            cfg = InjectionConfig(
                period_s=period_s, dm_pc_cm3=float(dm), pulse_width=pulse_width,
                target_snr=target_snr, phase0=0.35, seed=s,
            )
            tr = _run_single_trial(
                param_value=dm, trial_index=t, seed=s, n_time=n_time, n_chan=n_chan,
                f_high_mhz=1500.0, f_low_mhz=1300.0, tsamp_s=tsamp_s, noise_std=1.0,
                cfg=cfg, n_bin=n_bin,
            )
            cond_trials.append(tr)
            all_trials.append(tr)
        summaries.append(_aggregate_condition("dm_pc_cm3", dm, cond_trials))
    return ExperimentResult(
        experiment_id=str(uuid.uuid4()),
        experiment_name="dm_sensitivity",
        parameter_name="dm_pc_cm3",
        seed=seed,
        n_trials_per_condition=n_trials,
        created_at_utc=datetime.now(UTC).isoformat(),
        framework_version=EXPERIMENT_FRAMEWORK_VERSION,
        injection_engine_version=INJECTION_ENGINE_VERSION,
        recovery_mode="known_trial_parameters",
        config={"dm_values": list(dm_values), "target_snr": target_snr, "n_chan": n_chan, "tsamp_s": tsamp_s, "period_s": period_s, "pulse_width": pulse_width, "n_bin": n_bin},
        summaries=tuple(summaries),
        trials=tuple(all_trials),
    )


def run_width_sensitivity_experiment(
    width_values: tuple[float, ...] = (0.01, 0.02, 0.04, 0.08, 0.15, 0.25),
    *,
    n_trials: int = 10,
    seed: int = 2029,
    target_snr: float = 6.0,
    n_time: int = 2000,
    n_chan: int = 16,
    tsamp_s: float = 5e-4,
    period_s: float = 0.05,
    dm_pc_cm3: float = 5.0,
    n_bin: int = 64,
) -> ExperimentResult:
    _validate_positive_int(n_trials, "n_trials")
    if len(width_values) == 0:
        raise MetadataValidationError("width_values must not be empty.")
    seeds = _seed_seq(seed, len(width_values), n_trials)
    summaries: list[ConditionSummary] = []
    all_trials: list[TrialOutcome] = []
    idx = 0
    for w in width_values:
        cond_trials: list[TrialOutcome] = []
        for t in range(n_trials):
            s = int(seeds[idx]); idx += 1
            cfg = InjectionConfig(
                period_s=period_s, dm_pc_cm3=dm_pc_cm3, pulse_width=float(w),
                target_snr=target_snr, phase0=0.35, seed=s,
            )
            tr = _run_single_trial(
                param_value=w, trial_index=t, seed=s, n_time=n_time, n_chan=n_chan,
                f_high_mhz=1500.0, f_low_mhz=1300.0, tsamp_s=tsamp_s, noise_std=1.0,
                cfg=cfg, n_bin=n_bin,
            )
            cond_trials.append(tr)
            all_trials.append(tr)
        summaries.append(_aggregate_condition("pulse_width_fwhm", w, cond_trials))
    return ExperimentResult(
        experiment_id=str(uuid.uuid4()),
        experiment_name="width_sensitivity",
        parameter_name="pulse_width_fwhm",
        seed=seed,
        n_trials_per_condition=n_trials,
        created_at_utc=datetime.now(UTC).isoformat(),
        framework_version=EXPERIMENT_FRAMEWORK_VERSION,
        injection_engine_version=INJECTION_ENGINE_VERSION,
        recovery_mode="known_trial_parameters",
        config={"width_values": list(width_values), "target_snr": target_snr, "n_time": n_time, "n_chan": n_chan, "tsamp_s": tsamp_s, "period_s": period_s, "dm_pc_cm3": dm_pc_cm3, "n_bin": n_bin},
        summaries=tuple(summaries),
        trials=tuple(all_trials),
    )


def run_duration_sensitivity_experiment(
    duration_values_s: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0),
    *,
    n_trials: int = 10,
    seed: int = 2030,
    target_snr: float = 4.0,
    n_chan: int = 16,
    tsamp_s: float = 5e-4,
    period_s: float = 0.05,
    dm_pc_cm3: float = 5.0,
    pulse_width: float = 0.04,
    n_bin: int = 64,
) -> ExperimentResult:
    _validate_positive_int(n_trials, "n_trials")
    if len(duration_values_s) == 0:
        raise MetadataValidationError("duration_values_s must not be empty.")
    seeds = _seed_seq(seed, len(duration_values_s), n_trials)
    summaries: list[ConditionSummary] = []
    all_trials: list[TrialOutcome] = []
    idx = 0
    for dur in duration_values_s:
        n_time = max(int(round(dur / tsamp_s)), 100)
        cond_trials: list[TrialOutcome] = []
        for t in range(n_trials):
            s = int(seeds[idx]); idx += 1
            cfg = InjectionConfig(
                period_s=period_s, dm_pc_cm3=dm_pc_cm3, pulse_width=pulse_width,
                target_snr=target_snr, phase0=0.35, seed=s,
            )
            tr = _run_single_trial(
                param_value=dur, trial_index=t, seed=s, n_time=n_time, n_chan=n_chan,
                f_high_mhz=1500.0, f_low_mhz=1300.0, tsamp_s=tsamp_s, noise_std=1.0,
                cfg=cfg, n_bin=n_bin,
            )
            cond_trials.append(tr)
            all_trials.append(tr)
        summaries.append(_aggregate_condition("duration_s", dur, cond_trials))
    return ExperimentResult(
        experiment_id=str(uuid.uuid4()),
        experiment_name="duration_sensitivity",
        parameter_name="duration_s",
        seed=seed,
        n_trials_per_condition=n_trials,
        created_at_utc=datetime.now(UTC).isoformat(),
        framework_version=EXPERIMENT_FRAMEWORK_VERSION,
        injection_engine_version=INJECTION_ENGINE_VERSION,
        recovery_mode="known_trial_parameters",
        config={"duration_values_s": list(duration_values_s), "target_snr": target_snr, "n_chan": n_chan, "tsamp_s": tsamp_s, "period_s": period_s, "dm_pc_cm3": dm_pc_cm3, "pulse_width": pulse_width, "n_bin": n_bin},
        summaries=tuple(summaries),
        trials=tuple(all_trials),
    )


def run_channel_resolution_experiment(
    channel_counts: tuple[int, ...] = (4, 8, 16, 32, 64),
    *,
    n_trials: int = 8,
    seed: int = 2031,
    target_snr: float = 6.0,
    n_time: int = 1600,
    tsamp_s: float = 5e-4,
    period_s: float = 0.05,
    dm_pc_cm3: float = 10.0,
    pulse_width: float = 0.04,
    n_bin: int = 64,
) -> ExperimentResult:
    _validate_positive_int(n_trials, "n_trials")
    if len(channel_counts) == 0:
        raise MetadataValidationError("channel_counts must not be empty.")
    seeds = _seed_seq(seed, len(channel_counts), n_trials)
    summaries: list[ConditionSummary] = []
    all_trials: list[TrialOutcome] = []
    idx = 0
    for nc in channel_counts:
        _validate_positive_int(nc, "channel_count")
        cond_trials: list[TrialOutcome] = []
        for t in range(n_trials):
            s = int(seeds[idx]); idx += 1
            cfg = InjectionConfig(
                period_s=period_s, dm_pc_cm3=dm_pc_cm3, pulse_width=pulse_width,
                target_snr=target_snr, phase0=0.35, seed=s,
            )
            tr = _run_single_trial(
                param_value=float(nc), trial_index=t, seed=s, n_time=n_time, n_chan=nc,
                f_high_mhz=1500.0, f_low_mhz=1300.0, tsamp_s=tsamp_s, noise_std=1.0,
                cfg=cfg, n_bin=n_bin,
            )
            cond_trials.append(tr)
            all_trials.append(tr)
        summaries.append(_aggregate_condition("n_chan", float(nc), cond_trials))
    return ExperimentResult(
        experiment_id=str(uuid.uuid4()),
        experiment_name="channel_resolution",
        parameter_name="n_chan",
        seed=seed,
        n_trials_per_condition=n_trials,
        created_at_utc=datetime.now(UTC).isoformat(),
        framework_version=EXPERIMENT_FRAMEWORK_VERSION,
        injection_engine_version=INJECTION_ENGINE_VERSION,
        recovery_mode="known_trial_parameters",
        config={"channel_counts": list(channel_counts), "target_snr": target_snr, "n_time": n_time, "tsamp_s": tsamp_s, "period_s": period_s, "dm_pc_cm3": dm_pc_cm3, "pulse_width": pulse_width, "n_bin": n_bin},
        summaries=tuple(summaries),
        trials=tuple(all_trials),
    )


def run_negative_control_experiment(
    *,
    n_trials: int = 20,
    seed: int = 2032,
    n_time: int = 1600,
    n_chan: int = 16,
    tsamp_s: float = 5e-4,
    period_s: float = 0.05,
    n_bin: int = 64,
) -> ExperimentResult:
    """Measure false-positive recovery rate on zero-amplitude and mismatched-period trials."""
    _validate_positive_int(n_trials, "n_trials")
    seeds = _seed_seq(seed, 2, n_trials)
    summaries: list[ConditionSummary] = []
    all_trials: list[TrialOutcome] = []
    idx = 0

    # 1. Zero-amplitude injections (true negative controls)
    zero_trials: list[TrialOutcome] = []
    for t in range(n_trials):
        s = int(seeds[idx]); idx += 1
        cfg = InjectionConfig(period_s=period_s, dm_pc_cm3=5.0, pulse_width=0.04, amplitude=0.0, phase0=0.35, seed=s)
        tr = _run_single_trial(
            param_value=0.0, trial_index=t, seed=s, n_time=n_time, n_chan=n_chan,
            f_high_mhz=1500.0, f_low_mhz=1300.0, tsamp_s=tsamp_s, noise_std=1.0,
            cfg=cfg, n_bin=n_bin,
        )
        zero_trials.append(tr)
        all_trials.append(tr)
    summaries.append(_aggregate_condition("control_type_zero_amp", 0.0, zero_trials))

    # 2. Strong signal folded at deliberately wrong period (tests false recovery under mismatch)
    mismatch_trials: list[TrialOutcome] = []
    for t in range(n_trials):
        s = int(seeds[idx]); idx += 1
        cfg = InjectionConfig(period_s=period_s, dm_pc_cm3=5.0, pulse_width=0.04, target_snr=8.0, phase0=0.35, seed=s)
        tr = _run_single_trial(
            param_value=1.0, trial_index=t, seed=s, n_time=n_time, n_chan=n_chan,
            f_high_mhz=1500.0, f_low_mhz=1300.0, tsamp_s=tsamp_s, noise_std=1.0,
            cfg=cfg, n_bin=n_bin, trial_period=period_s * 1.3713,
        )
        mismatch_trials.append(tr)
        all_trials.append(tr)
    summaries.append(_aggregate_condition("control_type_wrong_period", 1.0, mismatch_trials))

    return ExperimentResult(
        experiment_id=str(uuid.uuid4()),
        experiment_name="negative_controls",
        parameter_name="control_type",
        seed=seed,
        n_trials_per_condition=n_trials,
        created_at_utc=datetime.now(UTC).isoformat(),
        framework_version=EXPERIMENT_FRAMEWORK_VERSION,
        injection_engine_version=INJECTION_ENGINE_VERSION,
        recovery_mode="negative_control_evaluation",
        config={"n_time": n_time, "n_chan": n_chan, "tsamp_s": tsamp_s, "period_s": period_s, "n_bin": n_bin},
        summaries=tuple(summaries),
        trials=tuple(all_trials),
    )
