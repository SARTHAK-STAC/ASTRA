"""Conservative time-domain RFI masking and blind noise estimation for ASTRA.

Designed as a non-destructive prerequisite for v0.6 blind DM-period search:
- Never modifies input observation arrays.
- Keeps time and channel masks separate from underlying data.
- Blind noise estimation never depends on pulse templates, phase, period, or DM.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from astra.astronomy.errors import MetadataValidationError, StructuralValidationError
from astra.astronomy.injection import compute_rfi_channel_mask
from astra.astronomy.products import _to_immutable_array

_MAD_TO_STD: float = 1.4826


def _validate_positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MetadataValidationError(f"{name} must be a positive real number, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise MetadataValidationError(f"{name} must be finite and > 0, got {value!r}.")
    return fval


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise MetadataValidationError(f"{name} must be a positive integer, got {value!r}.")
    return value


@dataclass(frozen=True)
class BlindNoiseEstimate:
    """Result of a template-free, blind-compatible robust noise estimate."""

    baseline: float
    noise_std: float
    estimator: str
    n_valid_samples: int
    n_inlier_samples: int
    outlier_fraction: float
    converged: bool


@dataclass(frozen=True)
class TimeDomainRfiMask:
    """Immutable time- and channel-domain RFI mask with full provenance."""

    time_valid_mask: np.ndarray  # 1D bool (n_time,) — True = valid
    channel_valid_mask: np.ndarray  # 1D bool (n_chan,) — True = valid
    zero_dm_baseline: float
    zero_dm_noise_std: float
    zero_dm_sigma_threshold: float
    channel_mad_sigma_threshold: float
    n_time_total: int
    n_time_flagged: int
    n_chan_total: int
    n_chan_flagged: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "time_valid_mask",
            _to_immutable_array(np.asarray(self.time_valid_mask, dtype=bool)),
        )
        object.__setattr__(
            self,
            "channel_valid_mask",
            _to_immutable_array(np.asarray(self.channel_valid_mask, dtype=bool)),
        )

    @property
    def flagged_time_fraction(self) -> float:
        return self.n_time_flagged / float(self.n_time_total) if self.n_time_total > 0 else 0.0

    @property
    def flagged_channel_fraction(self) -> float:
        return self.n_chan_flagged / float(self.n_chan_total) if self.n_chan_total > 0 else 0.0

    def to_provenance_dict(self) -> dict[str, Any]:
        return {
            "zero_dm_baseline": self.zero_dm_baseline,
            "zero_dm_noise_std": self.zero_dm_noise_std,
            "zero_dm_sigma_threshold": self.zero_dm_sigma_threshold,
            "channel_mad_sigma_threshold": self.channel_mad_sigma_threshold,
            "n_time_total": self.n_time_total,
            "n_time_flagged": self.n_time_flagged,
            "flagged_time_fraction": self.flagged_time_fraction,
            "n_chan_total": self.n_chan_total,
            "n_chan_flagged": self.n_chan_flagged,
            "flagged_channel_fraction": self.flagged_channel_fraction,
            "flagged_channel_indices": [
                int(i) for i in np.flatnonzero(~self.channel_valid_mask).tolist()
            ],
        }


def estimate_blind_noise(
    values: np.ndarray,
    *,
    sigma_clip: float = 3.0,
    max_iter: int = 5,
    min_samples: int = 16,
) -> BlindNoiseEstimate:
    """Estimate baseline and Gaussian-equivalent noise std without any pulse template.

    Excludes non-finite samples explicitly (never treats NaN as zero) and raises
    ``MetadataValidationError`` when fewer than ``min_samples`` finite samples exist.
    Uses iterative symmetric sigma-clipping around the median with ``1.4826 * MAD``.
    """
    clip = _validate_positive_float(sigma_clip, "sigma_clip")
    iters = _validate_positive_int(max_iter, "max_iter")
    min_n = _validate_positive_int(min_samples, "min_samples")

    arr = np.asarray(values, dtype=np.float64).ravel()
    finite = arr[np.isfinite(arr)]
    n_valid = int(finite.size)
    if n_valid < min_n:
        raise MetadataValidationError(
            f"Insufficient finite samples for blind noise estimation: got {n_valid}, need >= {min_n}."
        )

    keep = np.ones(n_valid, dtype=bool)
    converged = False
    med = float(np.median(finite))
    sigma = _MAD_TO_STD * float(np.median(np.abs(finite - med)))

    for _ in range(iters):
        if sigma <= 0.0:
            converged = True
            break
        next_keep = np.abs(finite - med) <= clip * sigma
        n_next = int(np.sum(next_keep))
        if n_next < min_n:
            break
        if np.array_equal(next_keep, keep):
            converged = True
            break
        keep = next_keep
        sample = finite[keep]
        med = float(np.median(sample))
        sigma = _MAD_TO_STD * float(np.median(np.abs(sample - med)))

    inliers = finite[keep]
    n_in = int(inliers.size)
    med = float(np.median(inliers))
    sigma = _MAD_TO_STD * float(np.median(np.abs(inliers - med)))
    return BlindNoiseEstimate(
        baseline=med,
        noise_std=sigma,
        estimator="blind_iterative_clipped_mad",
        n_valid_samples=n_valid,
        n_inlier_samples=n_in,
        outlier_fraction=(n_valid - n_in) / float(n_valid),
        converged=converged,
    )


def compute_time_domain_rfi_mask(
    data: np.ndarray,
    *,
    channel_valid_mask: np.ndarray | None = None,
    zero_dm_sigma_threshold: float = 6.0,
    channel_mad_sigma_threshold: float = 5.0,
    min_time_samples: int = 16,
) -> TimeDomainRfiMask:
    """Detect broadband zero-DM impulsive RFI samples conservatively without modifying data.

    By default screens dead/narrowband RFI channels via ``compute_rfi_channel_mask()``
    first, averages over valid channels at each time sample (zero-DM series), estimates
    robust noise via ``estimate_blind_noise()``, and flags samples deviating by more
    than ``zero_dm_sigma_threshold`` sigma (default ``6.0``).
    """
    arr = np.asarray(data)
    if arr.ndim != 4 or arr.size == 0:
        raise StructuralValidationError(
            f"data must be a non-empty 4D array (n_time, n_if, n_pol, n_chan), got shape {arr.shape}."
        )
    if arr.dtype == np.bool_ or np.issubdtype(arr.dtype, np.complexfloating) or not np.issubdtype(arr.dtype, np.number):
        raise StructuralValidationError(f"data must be real-valued numeric, got dtype {arr.dtype}.")
    z_thresh = _validate_positive_float(zero_dm_sigma_threshold, "zero_dm_sigma_threshold")
    c_thresh = _validate_positive_float(channel_mad_sigma_threshold, "channel_mad_sigma_threshold")

    n_time, _n_if, _n_pol, n_chan = arr.shape
    if channel_valid_mask is None:
        good_chan, _, _ = compute_rfi_channel_mask(arr, mad_sigma_threshold=c_thresh)
    else:
        cm = np.asarray(channel_valid_mask)
        if cm.dtype != np.bool_ or cm.ndim != 1 or cm.shape[0] != n_chan:
            raise StructuralValidationError(
                f"channel_valid_mask must be a 1D bool array of shape ({n_chan},), got dtype={cm.dtype}, shape={cm.shape}."
            )
        good_chan = cm.copy()

    if not np.any(good_chan):
        raise StructuralValidationError("All channels are masked; cannot compute zero-DM time-domain RFI mask.")

    # Compute zero-DM mean over valid channels without mutating input
    good_slice = arr[:, :, :, good_chan].astype(np.float64, copy=False)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        zero_dm = np.nanmean(good_slice, axis=(1, 2, 3))

    est = estimate_blind_noise(zero_dm, sigma_clip=3.0, max_iter=5, min_samples=min_time_samples)
    if est.noise_std > 0.0 and math.isfinite(est.noise_std):
        time_valid = np.isfinite(zero_dm) & (np.abs(zero_dm - est.baseline) <= z_thresh * est.noise_std)
    else:
        time_valid = np.isfinite(zero_dm)

    return TimeDomainRfiMask(
        time_valid_mask=time_valid,
        channel_valid_mask=good_chan,
        zero_dm_baseline=est.baseline,
        zero_dm_noise_std=est.noise_std,
        zero_dm_sigma_threshold=z_thresh,
        channel_mad_sigma_threshold=c_thresh,
        n_time_total=n_time,
        n_time_flagged=int(np.sum(~time_valid)),
        n_chan_total=n_chan,
        n_chan_flagged=int(np.sum(~good_chan)),
    )


def build_dedispersion_valid_mask(data_shape: tuple[int, int, int, int], rfi_mask: TimeDomainRfiMask) -> np.ndarray:
    """Expand 1D time and channel validity masks to a 4D boolean mask for ``dedisperse_array()``."""
    n_time, n_if, n_pol, n_chan = data_shape
    if rfi_mask.time_valid_mask.shape != (n_time,):
        raise StructuralValidationError(
            f"time_valid_mask length {rfi_mask.time_valid_mask.shape[0]} does not match n_time={n_time}."
        )
    if rfi_mask.channel_valid_mask.shape != (n_chan,):
        raise StructuralValidationError(
            f"channel_valid_mask length {rfi_mask.channel_valid_mask.shape[0]} does not match n_chan={n_chan}."
        )
    mask_2d = rfi_mask.time_valid_mask[:, None] & rfi_mask.channel_valid_mask[None, :]
    return np.broadcast_to(mask_2d[:, None, None, :], (n_time, n_if, n_pol, n_chan)).copy()
