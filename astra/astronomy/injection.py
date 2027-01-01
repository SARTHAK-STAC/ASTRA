"""Synthetic pulsar signal injection model and engine for ASTRA v0.5.

Injects deterministic, dispersed periodic pulsar-like signals into decoded
4D search-mode arrays ``(n_time, n_if, n_pol, n_chan)`` without modifying the
original observation or re-quantizing packed telescope formats (such as 2-bit
PSRFITS, where re-packing would clip faint signals and alter file identity).

Dispersion and phase math reuse ASTRA v0.4's existing public functions:
- ``compute_dispersion_delays_s()`` (``K_DM = 4148.808`` MHz^2 pc^-1 cm^3 s)
- ``compute_pulse_phase()`` (``float64`` phase evolution with optional ``p_dot``)

Convention:
- A pulse emitted at phase ``phase0`` at ``ref_freq_mhz`` arrives at
  channel ``c`` delayed by ``+delay_s[c]``, so the pulse phase evaluated at
  sample time ``t`` in channel ``c`` is ``phase(t - delay_s[c])``.
- This aligns exactly with ``dedisperse_array()``, which shifts channel ``c``
  by ``-delay_s[c]`` (reading ``data[t + shift_c, c]``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
import math
from typing import Any, Literal
import uuid

import numpy as np

from astra.astronomy.axes import FrequencyAxis, TimeAxis
from astra.astronomy.dedispersion import compute_dispersion_delays_s
from astra.astronomy.errors import MetadataValidationError, StructuralValidationError
from astra.astronomy.folding import compute_pulse_phase
from astra.astronomy.metadata import PolarizationMetadata, TimeEpoch, freeze_metadata
from astra.astronomy.products import DEFAULT_DISPERSION_CONSTANT, _to_immutable_array

INJECTION_ENGINE_VERSION: str = "0.5.0"
PulseShape = Literal["gaussian", "narrow_gaussian", "broad_gaussian", "multi_component"]
SnrCalibrationMode = Literal["global_std", "bandpass_robust_mad", "bandpass_rfi_aware_std"]
VALID_PULSE_SHAPES: frozenset[str] = frozenset(
    {"gaussian", "narrow_gaussian", "broad_gaussian", "multi_component"}
)
VALID_SNR_CALIBRATIONS: frozenset[str] = frozenset(
    {"global_std", "bandpass_robust_mad", "bandpass_rfi_aware_std"}
)
_FWHM_TO_SIGMA: float = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
_MAD_TO_STD: float = 1.4826


def compute_rfi_channel_mask(
    data: np.ndarray,
    *,
    mad_sigma_threshold: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Identify dead and extreme-RFI frequency channels using robust per-channel MAD.

    Returns ``(good_mask, dead_mask, rfi_mask)``, each a 1D boolean array of length ``n_chan``.
    """
    arr = np.asarray(data)
    if arr.ndim != 4 or arr.size == 0:
        raise StructuralValidationError(
            f"data must be a non-empty 4D array (n_time, n_if, n_pol, n_chan), got shape {arr.shape}."
        )
    thresh = _validate_real_positive(mad_sigma_threshold, "mad_sigma_threshold")
    n_chan = arr.shape[3]
    ch_flat = arr.reshape(-1, n_chan).astype(np.float64, copy=False)
    ch_med = np.nanmedian(ch_flat, axis=0)
    ch_mad_std = _MAD_TO_STD * np.nanmedian(np.abs(ch_flat - ch_med[None, :]), axis=0)
    med_ch_mad = float(np.nanmedian(ch_mad_std)) if ch_mad_std.size > 0 else 0.0
    dead_mask = (~np.isfinite(ch_mad_std)) | (ch_mad_std <= 0.0)
    rfi_mask = (
        np.isfinite(ch_mad_std) & (ch_mad_std > thresh * med_ch_mad)
        if med_ch_mad > 0.0
        else np.zeros(n_chan, dtype=bool)
    )
    good_mask = (~dead_mask) & (~rfi_mask)
    return good_mask, dead_mask, rfi_mask


def _validate_real_positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MetadataValidationError(f"{name} must be a positive real number, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise MetadataValidationError(f"{name} must be finite and > 0, got {value!r}.")
    return fval


def _validate_real_nonneg(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MetadataValidationError(f"{name} must be a non-negative real number, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise MetadataValidationError(f"{name} must be finite and >= 0, got {value!r}.")
    return fval


def _validate_real_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MetadataValidationError(f"{name} must be a finite real number, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise MetadataValidationError(f"{name} must be finite, got {value!r}.")
    return fval


@dataclass(frozen=True)
class PulseComponent:
    """Single Gaussian sub-component in a multi-component pulse profile."""

    center_offset: float
    width_fwhm: float
    relative_amplitude: float = 1.0

    def __post_init__(self) -> None:
        _validate_real_finite(self.center_offset, "center_offset")
        w = _validate_real_positive(self.width_fwhm, "width_fwhm")
        if w >= 1.0:
            raise MetadataValidationError(f"width_fwhm must be in (0, 1), got {w!r}.")
        _validate_real_positive(self.relative_amplitude, "relative_amplitude")


@dataclass(frozen=True)
class InjectionConfig:
    """Validated physical and numerical configuration for pulsar signal injection."""

    period_s: float
    dm_pc_cm3: float
    pulse_width: float = 0.05  # FWHM in phase units (0, 1)
    pulse_shape: PulseShape = "gaussian"
    amplitude: float | None = None
    target_snr: float | None = None
    phase0: float = 0.25  # initial phase in [0, 1)
    p_dot: float = 0.0
    ref_freq_mhz: float | None = None
    dispersion_constant: float = DEFAULT_DISPERSION_CONSTANT
    seed: int | None = None
    components: tuple[PulseComponent, ...] | None = None
    add_noise_std: float = 0.0  # optional additive Gaussian noise std for synthetic tests
    snr_calibration: SnrCalibrationMode = "global_std"  # explicit, backward-compatible

    def __post_init__(self) -> None:
        _validate_real_positive(self.period_s, "period_s")
        _validate_real_nonneg(self.dm_pc_cm3, "dm_pc_cm3")
        w = _validate_real_positive(self.pulse_width, "pulse_width")
        if w >= 1.0:
            raise MetadataValidationError(f"pulse_width (FWHM phase) must be in (0, 1), got {w!r}.")
        if not isinstance(self.pulse_shape, str) or self.pulse_shape not in VALID_PULSE_SHAPES:
            raise MetadataValidationError(
                f"Unsupported pulse_shape {self.pulse_shape!r}. "
                f"Expected one of {sorted(VALID_PULSE_SHAPES)}."
            )
        if (self.amplitude is None) == (self.target_snr is None):
            raise MetadataValidationError(
                "Specify exactly one of 'amplitude' or 'target_snr'."
            )
        if self.amplitude is not None:
            _validate_real_nonneg(self.amplitude, "amplitude")
        if self.target_snr is not None:
            _validate_real_positive(self.target_snr, "target_snr")
        ph = _validate_real_finite(self.phase0, "phase0")
        if not (0.0 <= ph < 1.0):
            raise MetadataValidationError(f"phase0 must lie in [0, 1), got {ph!r}.")
        _validate_real_finite(self.p_dot, "p_dot")
        if self.ref_freq_mhz is not None:
            if isinstance(self.ref_freq_mhz, bool):
                raise MetadataValidationError("ref_freq_mhz cannot be bool.")
            rf = float(self.ref_freq_mhz)
            if math.isnan(rf) or rf <= 0.0:
                raise MetadataValidationError(
                    f"ref_freq_mhz must be positive (finite or +inf), got {self.ref_freq_mhz!r}."
                )
        _validate_real_positive(self.dispersion_constant, "dispersion_constant")
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0
        ):
            raise MetadataValidationError(f"seed must be a non-negative int or None, got {self.seed!r}.")
        _validate_real_nonneg(self.add_noise_std, "add_noise_std")
        if (
            not isinstance(self.snr_calibration, str)
            or self.snr_calibration not in VALID_SNR_CALIBRATIONS
        ):
            raise MetadataValidationError(
                f"Unsupported snr_calibration {self.snr_calibration!r}. "
                f"Expected one of {sorted(VALID_SNR_CALIBRATIONS)}."
            )
        if self.components is not None:
            if len(self.components) == 0:
                raise MetadataValidationError("components must be non-empty when supplied.")
            object.__setattr__(self, "components", tuple(self.components))


@dataclass(frozen=True)
class InjectionProvenance:
    """Reproducible provenance record for a single synthetic injection."""

    injection_id: str
    source_observation_id: str | None
    signal_model: str
    period_s: float
    p_dot: float
    dm_pc_cm3: float
    ref_freq_mhz: float
    dispersion_constant: float
    pulse_width: float
    amplitude_used: float
    requested_snr: float | None
    measured_pre_fold_snr: float | None
    phase0: float
    seed: int | None
    tsamp_s: float
    n_time: int
    n_chan: int
    injected_at_utc: str
    engine_version: str = INJECTION_ENGINE_VERSION
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "parameters", freeze_metadata(self.parameters))


@dataclass(frozen=True)
class InjectedObservation:
    """Immutable 4D search-mode observation containing an injected pulsar signal."""

    data: np.ndarray
    time_axis: TimeAxis
    freq_axis: FrequencyAxis
    polarization: PolarizationMetadata
    tstart_mjd: TimeEpoch | None
    channel_weights: np.ndarray | None
    valid_mask: np.ndarray | None
    data_units: str | None
    provenance: InjectionProvenance

    def __post_init__(self) -> None:
        object.__setattr__(self, "data", _to_immutable_array(np.asarray(self.data)))
        if self.channel_weights is not None:
            object.__setattr__(
                self,
                "channel_weights",
                _to_immutable_array(np.asarray(self.channel_weights, dtype=np.float64)),
            )
        if self.valid_mask is not None:
            object.__setattr__(
                self,
                "valid_mask",
                _to_immutable_array(np.asarray(self.valid_mask, dtype=bool)),
            )

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(d) for d in self.data.shape)


def _resolve_components(config: InjectionConfig) -> tuple[PulseComponent, ...]:
    if config.components is not None:
        return config.components
    if config.pulse_shape == "narrow_gaussian":
        return (PulseComponent(0.0, min(config.pulse_width, 0.02), 1.0),)
    if config.pulse_shape == "broad_gaussian":
        return (PulseComponent(0.0, max(config.pulse_width, 0.12), 1.0),)
    if config.pulse_shape == "multi_component":
        return (
            PulseComponent(0.0, config.pulse_width, 1.0),
            PulseComponent(0.08, max(config.pulse_width * 0.8, 0.005), 0.55),
        )
    return (PulseComponent(0.0, config.pulse_width, 1.0),)


def evaluate_pulse_profile(phase: np.ndarray, config: InjectionConfig) -> np.ndarray:
    """Evaluate a peak-normalized pulse template (max = 1.0) at phases in ``[0, 1)``."""
    ph = np.asarray(phase, dtype=np.float64)
    profile = np.zeros_like(ph, dtype=np.float64)
    for comp in _resolve_components(config):
        sigma = comp.width_fwhm * _FWHM_TO_SIGMA
        delta = np.mod(ph - (config.phase0 + comp.center_offset) + 0.5, 1.0) - 0.5
        profile += comp.relative_amplitude * np.exp(-0.5 * (delta / sigma) ** 2)
    peak = float(np.max(profile)) if profile.size > 0 else 0.0
    if peak > 0.0:
        profile /= peak
    return profile


def inject_pulsar_signal(
    data: np.ndarray,
    freq_axis: FrequencyAxis,
    tsamp_s: float,
    config: InjectionConfig,
    *,
    polarization: PolarizationMetadata | None = None,
    tstart_mjd: TimeEpoch | None = None,
    channel_weights: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    data_units: str | None = None,
    source_observation_id: str | None = None,
    injection_id: str | None = None,
    output_dtype: np.dtype[Any] | type = np.float64,
) -> InjectedObservation:
    """Inject a synthetic dispersed periodic signal into a 4D array copy.

    The caller's ``data`` array is never modified.
    """
    arr = np.asarray(data)
    if arr.ndim != 4 or arr.size == 0:
        raise StructuralValidationError(
            f"data must be a non-empty 4D array (n_time, n_if, n_pol, n_chan), got shape {arr.shape}."
        )
    if np.issubdtype(arr.dtype, np.complexfloating) or not np.issubdtype(arr.dtype, np.number):
        raise StructuralValidationError(f"data must be real-valued numeric, got dtype {arr.dtype}.")
    if not freq_axis.is_known or freq_axis.is_subint_dependent:
        raise MetadataValidationError(
            "freq_axis must have a known shared frequency grid for signal injection."
        )
    freqs = freq_axis.get_centers()
    assert freqs is not None
    n_time, n_if, n_pol, n_chan = arr.shape
    if freqs.size != n_chan:
        raise StructuralValidationError(
            f"freq_axis.n_chan ({freqs.size}) does not match data.shape[3] ({n_chan})."
        )
    dt_s = _validate_real_positive(tsamp_s, "tsamp_s")
    out_dt = np.dtype(output_dtype)
    if out_dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise MetadataValidationError(f"output_dtype must be float32 or float64, got {output_dtype!r}.")

    if channel_weights is not None:
        cw = np.asarray(channel_weights)
        if cw.ndim != 1 or cw.shape[0] != n_chan:
            raise StructuralValidationError(
                f"channel_weights must be 1D with shape ({n_chan},), got {cw.shape}."
            )
        if cw.dtype == np.bool_ or np.issubdtype(cw.dtype, np.complexfloating) or not np.issubdtype(cw.dtype, np.number):
            raise StructuralValidationError(
                f"channel_weights must be real-valued numeric (non-bool), got dtype {cw.dtype}."
            )
        cw_f64 = cw.astype(np.float64, copy=True)
        if not np.all(np.isfinite(cw_f64)) or np.any(cw_f64 < 0.0):
            raise StructuralValidationError(
                "channel_weights must contain only finite non-negative values."
            )
        channel_weights = cw_f64

    # Defensive working copy — original array is untouched
    work = np.array(arr, dtype=np.float64, copy=True)

    # Optional additive white Gaussian noise (for controlled synthetic experiments)
    rng = np.random.default_rng(config.seed)
    if config.add_noise_std > 0.0:
        work += rng.normal(0.0, config.add_noise_std, size=work.shape)

    bg_global_std = float(np.nanstd(work))
    # Shared dead/RFI channel screen (1.4826 * MAD along time axis), immune to static bandpass slope
    ch_flat = work.reshape(-1, n_chan)
    ch_med = np.nanmedian(ch_flat, axis=0)
    ch_mad_std = _MAD_TO_STD * np.nanmedian(np.abs(ch_flat - ch_med[None, :]), axis=0)
    ch_std = np.nanstd(ch_flat, axis=0)
    good_mask, dead_mask, rfi_mask = compute_rfi_channel_mask(work, mad_sigma_threshold=5.0)
    if channel_weights is not None:
        eff_good = good_mask & (channel_weights > 0.0)
    else:
        eff_good = good_mask
    n_good = int(np.sum(eff_good))
    bp_eff_std = (
        float(math.sqrt(float(np.sum(ch_mad_std[eff_good] ** 2))) / float(n_good))
        if n_good > 0
        else 0.0
    )
    bp_rfi_aware_std = (
        float(math.sqrt(float(np.sum(ch_std[eff_good] ** 2))) / float(n_good))
        if n_good > 0
        else 0.0
    )

    if config.amplitude is not None:
        amp_used = float(config.amplitude)
    elif config.snr_calibration == "bandpass_robust_mad":
        assert config.target_snr is not None
        if not math.isfinite(bp_eff_std) or bp_eff_std <= 0.0:
            raise MetadataValidationError(
                "Cannot compute amplitude from bandpass_robust_mad on zero-variance or non-finite background."
            )
        amp_used = float(config.target_snr) * bp_eff_std
    elif config.snr_calibration == "bandpass_rfi_aware_std":
        assert config.target_snr is not None
        if not math.isfinite(bp_rfi_aware_std) or bp_rfi_aware_std <= 0.0:
            raise MetadataValidationError(
                "Cannot compute amplitude from bandpass_rfi_aware_std on zero-variance or non-finite background."
            )
        amp_used = float(config.target_snr) * bp_rfi_aware_std
    else:
        assert config.target_snr is not None
        if not math.isfinite(bg_global_std) or bg_global_std <= 0.0:
            raise MetadataValidationError(
                "Cannot compute amplitude from target_snr on a zero-variance or non-finite background."
            )
        amp_used = float(config.target_snr) * bg_global_std / math.sqrt(float(n_chan))

    ref_freq = (
        float(np.max(freqs))
        if config.ref_freq_mhz is None
        else float(config.ref_freq_mhz)
    )
    delays_s = compute_dispersion_delays_s(
        freqs,
        config.dm_pc_cm3,
        ref_freq_mhz=ref_freq,
        dispersion_constant=config.dispersion_constant,
    )
    t_s = np.arange(n_time, dtype=np.float64) * dt_s

    # Inject per channel with exact delayed arrival time (t - delay_s[c])
    for c in range(n_chan):
        phases_c = compute_pulse_phase(t_s - delays_s[c], config.period_s, p_dot=config.p_dot)
        pulse_c = amp_used * evaluate_pulse_profile(phases_c, config)
        work[:, :, :, c] += pulse_c[:, None, None]

    measured_snr = (
        (amp_used / bp_eff_std)
        if (config.snr_calibration == "bandpass_robust_mad" and math.isfinite(bp_eff_std) and bp_eff_std > 0.0)
        else (amp_used / bp_rfi_aware_std)
        if (config.snr_calibration == "bandpass_rfi_aware_std" and math.isfinite(bp_rfi_aware_std) and bp_rfi_aware_std > 0.0)
        else (amp_used * math.sqrt(float(n_chan)) / bg_global_std)
        if (math.isfinite(bg_global_std) and bg_global_std > 0.0)
        else None
    )
    pol_meta = polarization if polarization is not None else PolarizationMetadata(n_pol=n_pol)
    inj_id = injection_id if injection_id is not None else str(uuid.uuid4())

    prov = InjectionProvenance(
        injection_id=inj_id,
        source_observation_id=source_observation_id,
        signal_model=config.pulse_shape,
        period_s=config.period_s,
        p_dot=config.p_dot,
        dm_pc_cm3=config.dm_pc_cm3,
        ref_freq_mhz=ref_freq,
        dispersion_constant=config.dispersion_constant,
        pulse_width=config.pulse_width,
        amplitude_used=amp_used,
        requested_snr=config.target_snr,
        measured_pre_fold_snr=measured_snr,
        phase0=config.phase0,
        seed=config.seed,
        tsamp_s=dt_s,
        n_time=n_time,
        n_chan=n_chan,
        injected_at_utc=datetime.now(UTC).isoformat(),
        parameters={
            "add_noise_std": config.add_noise_std,
            "snr_calibration": config.snr_calibration,
            "bg_global_std": bg_global_std,
            "bg_bandpass_effective_std": bp_eff_std,
            "bg_bandpass_rfi_aware_std": bp_rfi_aware_std,
            "n_good_channels": n_good,
            "n_dead_channels": int(np.sum(dead_mask)),
            "n_flagged_rfi_channels": int(np.sum(rfi_mask)),
            "flagged_channel_indices": tuple(int(i) for i in np.flatnonzero(~eff_good).tolist()),
            "channel_weights_supplied": channel_weights is not None,
            "output_dtype": str(out_dt),
            "freq_min_mhz": float(np.min(freqs)),
            "freq_max_mhz": float(np.max(freqs)),
            "space": "decoded_float_array",
        },
    )

    return InjectedObservation(
        data=work.astype(out_dt, copy=False),
        time_axis=TimeAxis(n_samples=n_time, tsamp_s=dt_s),
        freq_axis=freq_axis,
        polarization=pol_meta,
        tstart_mjd=tstart_mjd,
        channel_weights=channel_weights,
        valid_mask=valid_mask,
        data_units=data_units,
        provenance=prov,
    )
