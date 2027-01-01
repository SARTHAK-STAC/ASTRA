"""CPU-based epoch folding engine for ASTRA v0.4.

Folds already-dedispersed periodic observations (``DedispersedTimeSeries`` or
``DedispersedCube``) modulo a user-supplied known or trial spin period ``P``
(and optional constant period derivative ``p_dot``).

Phase model (computed in ``float64``):

    nu0    = 1 / period_s
    nu_dot = -p_dot / period_s**2
    phase  = (nu0 * dt + 0.5 * nu_dot * dt**2) % 1

Bin assignment (floor rule, strictly in ``[0, n_bin)``):

    bin_index = floor(phase * n_bin)

Accumulation tracks three independent accumulators per output cell:
- Weighted sum ``S`` (``float64``)
- Accumulated weight ``W`` (``float64``)
- Sample count ``C`` (``int64``)

Empty or zero-weight bins remain ``NaN`` with ``valid_mask == False``.
This module performs epoch folding only; it does NOT perform periodicity
searching or candidate detection.
"""

from __future__ import annotations

from datetime import UTC, datetime
import math
from typing import Any

import numpy as np

from astra.astronomy.errors import (
    MetadataConflictError,
    MetadataValidationError,
    ProcessingCompatibilityError,
    StructuralValidationError,
)
from astra.astronomy.metadata import TimeEpoch
from astra.astronomy.products import (
    VALID_NORMALIZATIONS,
    DedispersedCube,
    DedispersedTimeSeries,
    FoldedProfile,
    NormalizationMode,
    ProcessingProvenance,
)

FOLDING_ALGORITHM_NAME: str = "epoch_folding"
FOLDING_ALGORITHM_VERSION: str = "0.4.0"
DEFAULT_FOLD_BLOCK_SIZE: int = 4096


def _validate_positive_finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise MetadataValidationError(f"{name} must be a positive finite number, not bool.")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise MetadataValidationError(
            f"{name} must be a positive finite number, got {value!r}."
        ) from exc
    if not math.isfinite(val) or val <= 0.0:
        raise MetadataValidationError(f"{name} must be strictly positive and finite, got {value!r}.")
    return val


def _validate_finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise MetadataValidationError(f"{name} must be a finite number, not bool.")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise MetadataValidationError(
            f"{name} must be a finite number, got {value!r}."
        ) from exc
    if not math.isfinite(val):
        raise MetadataValidationError(f"{name} must be finite, got {value!r}.")
    return val


def _validate_positive_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise MetadataValidationError(
            f"{name} must be an integer >= {minimum}, got {value!r}."
        )
    return value


def _epoch_delta_seconds(t_start: TimeEpoch, t_ref: TimeEpoch) -> float:
    """Compute ``t_start - t_ref`` in seconds without assuming UTC."""
    if t_start.time_scale != t_ref.time_scale:
        raise MetadataConflictError(
            f"Incompatible time scales between observation epoch ({t_start.time_scale!r}) "
            f"and reference epoch ({t_ref.time_scale!r})."
        )
    if (
        t_start.imjd is not None
        and t_start.smjd is not None
        and t_ref.imjd is not None
        and t_ref.smjd is not None
    ):
        return (
            float(t_start.imjd - t_ref.imjd) * 86400.0
            + (float(t_start.smjd) - float(t_ref.smjd))
            + (float(t_start.offs) - float(t_ref.offs))
        )
    if t_start.mjd_float is not None and t_ref.mjd_float is not None:
        return (float(t_start.mjd_float) - float(t_ref.mjd_float)) * 86400.0
    raise MetadataValidationError(
        "Cannot compute elapsed time between incomplete TimeEpoch objects."
    )


def compute_pulse_phase(
    dt_s: np.ndarray,
    period_s: float,
    p_dot: float = 0.0,
) -> np.ndarray:
    """Compute pulse phases in ``[0, 1)`` using ``float64`` precision.

    Uses:
        ``nu0 = 1 / period_s``
        ``nu_dot = -p_dot / period_s**2``
        ``phase = (nu0 * dt_s + 0.5 * nu_dot * dt_s**2) % 1.0``
    """
    p = _validate_positive_finite(period_s, "period_s")
    pd = _validate_finite(p_dot, "p_dot")
    dt = np.asarray(dt_s, dtype=np.float64)
    if not np.all(np.isfinite(dt)):
        raise MetadataValidationError("dt_s must contain only finite values.")

    nu0 = 1.0 / p
    nu_dot = -pd / (p * p)
    phase = np.mod(nu0 * dt + 0.5 * nu_dot * dt * dt, 1.0)
    # Guard against float64 modulo rounding directly to 1.0 for tiny negative inputs
    phase = np.where(phase >= 1.0, 0.0, phase)
    return phase


def compute_phase_bins(phase: np.ndarray, n_bin: int) -> np.ndarray:
    """Map phases in ``[0, 1)`` to integer bin indices in ``[0, n_bin)``."""
    nb = _validate_positive_int(n_bin, "n_bin", minimum=2)
    ph = np.asarray(phase, dtype=np.float64)
    if not np.all(np.isfinite(ph)):
        raise MetadataValidationError("phase must contain only finite values.")
    if np.any((ph < 0.0) | (ph >= 1.0)):
        raise MetadataValidationError("phase values must lie strictly in [0, 1).")
    bins = np.floor(ph * nb).astype(np.int64)
    # Defensive clamp in case float64 multiplication hits nb
    return np.clip(bins, 0, nb - 1)


def _normalize_profiles(
    s_acc: np.ndarray,
    w_acc: np.ndarray,
    valid_bins: np.ndarray,
    normalization: str,
) -> np.ndarray:
    out = np.full(s_acc.shape, np.nan, dtype=np.float64)
    if normalization == "sum":
        out[valid_bins] = s_acc[valid_bins]
        return out

    np.divide(s_acc, w_acc, out=out, where=valid_bins)
    if normalization == "mean":
        return out

    # zero_mean_unit_peak: normalized independently along the last (phase-bin) axis
    flat_out = out.reshape(-1, out.shape[-1])
    flat_val = valid_bins.reshape(-1, valid_bins.shape[-1])
    for row_idx in range(flat_out.shape[0]):
        mask = flat_val[row_idx]
        if not np.any(mask):
            continue
        vals = flat_out[row_idx, mask]
        centered = vals - float(np.mean(vals))
        peak = float(np.max(np.abs(centered)))
        if peak > 0.0:
            flat_out[row_idx, mask] = centered / peak
        else:
            flat_out[row_idx, mask] = 0.0
    return out


def fold_product(
    product: DedispersedTimeSeries | DedispersedCube,
    period_s: float,
    n_bin: int,
    *,
    p_dot: float = 0.0,
    reference_epoch: TimeEpoch | None = None,
    reference_offset_s: float = 0.0,
    subint_duration_s: float | None = None,
    drop_incomplete_subint: bool = False,
    normalization: NormalizationMode = "mean",
    block_size: int = DEFAULT_FOLD_BLOCK_SIZE,
    data_units: str | None = None,
) -> FoldedProfile:
    """Fold a ``DedispersedTimeSeries`` or ``DedispersedCube`` at a supplied period.

    - ``DedispersedTimeSeries`` ``(n_time, n_if, n_pol)`` ->
      4D ``FoldedProfile`` ``(n_subint, n_if, n_pol, n_bin)``.
    - ``DedispersedCube`` ``(n_time, n_if, n_pol, n_chan)`` ->
      5D ``FoldedProfile`` ``(n_subint, n_if, n_pol, n_chan, n_bin)``.
    """
    is_ts = isinstance(product, DedispersedTimeSeries)
    is_cube = isinstance(product, DedispersedCube)
    if not (is_ts or is_cube):
        raise StructuralValidationError(
            "fold_product requires a DedispersedTimeSeries or DedispersedCube, "
            f"got {type(product).__name__}."
        )

    p = _validate_positive_finite(period_s, "period_s")
    pd = _validate_finite(p_dot, "p_dot")
    nb = _validate_positive_int(n_bin, "n_bin", minimum=2)
    bsize = _validate_positive_int(block_size, "block_size", minimum=1)
    ref_off = _validate_finite(reference_offset_s, "reference_offset_s")

    if not isinstance(drop_incomplete_subint, bool):
        raise MetadataValidationError(
            f"drop_incomplete_subint must be a bool, got {drop_incomplete_subint!r}."
        )
    if not isinstance(normalization, str) or normalization not in VALID_NORMALIZATIONS:
        raise MetadataValidationError(
            f"Unsupported normalization {normalization!r}. "
            f"Expected one of {sorted(VALID_NORMALIZATIONS)}."
        )

    tsamp_s = product.time_axis.tsamp_s
    if tsamp_s is None:
        raise MetadataValidationError("Input product is missing time_axis.tsamp_s.")

    # Reference epoch handling: never invent UTC or silently mix time scales
    if reference_epoch is not None and not isinstance(reference_epoch, TimeEpoch):
        raise MetadataValidationError(
            f"reference_epoch must be a TimeEpoch or None, got {type(reference_epoch).__name__}."
        )

    if reference_epoch is not None and product.tstart_mjd is not None:
        epoch_shift_s = _epoch_delta_seconds(product.tstart_mjd, reference_epoch)
        eff_epoch = reference_epoch
    elif reference_epoch is not None:
        epoch_shift_s = 0.0
        eff_epoch = reference_epoch
    else:
        epoch_shift_s = 0.0
        eff_epoch = product.tstart_mjd

    t_origin_offset_s = epoch_shift_s + ref_off
    n_time = product.shape[0]

    # Subintegration partitioning
    if subint_duration_s is None:
        samples_per_subint = n_time
        n_subint = 1
        n_time_used = n_time
        subint_counts = np.array([n_time], dtype=np.int64)
        final_policy = "single_subint"
    else:
        sub_dur = _validate_positive_finite(subint_duration_s, "subint_duration_s")
        samples_per_subint = int(math.floor(sub_dur / tsamp_s))
        if samples_per_subint < 1:
            raise MetadataValidationError(
                f"subint_duration_s ({sub_dur} s) is smaller than tsamp_s ({tsamp_s} s)."
            )
        n_full = n_time // samples_per_subint
        rem = n_time % samples_per_subint
        if drop_incomplete_subint:
            if n_full < 1:
                raise ProcessingCompatibilityError(
                    f"Input length ({n_time} samples) is shorter than one full subintegration "
                    f"({samples_per_subint} samples) with drop_incomplete_subint=True."
                )
            n_subint = n_full
            n_time_used = n_full * samples_per_subint
            subint_counts = np.full(n_full, samples_per_subint, dtype=np.int64)
            final_policy = "drop_incomplete"
        else:
            counts_list = [samples_per_subint] * n_full
            if rem > 0:
                counts_list.append(rem)
            n_subint = len(counts_list)
            n_time_used = n_time
            subint_counts = np.array(counts_list, dtype=np.int64)
            final_policy = "keep_partial" if rem > 0 else "exact_multiple"

    subint_durations = subint_counts.astype(np.float64) * tsamp_s

    if is_ts:
        _, n_if, n_pol = product.shape
        out_shape: tuple[int, ...] = (n_subint, n_if, n_pol, nb)
        freq_axis = None
    else:
        _, n_if, n_pol, n_chan = product.shape
        out_shape = (n_subint, n_if, n_pol, n_chan, nb)
        freq_axis = product.freq_axis

    s_acc = np.zeros(out_shape, dtype=np.float64)
    w_acc = np.zeros(out_shape, dtype=np.float64)
    c_acc = np.zeros(out_shape, dtype=np.int64)

    # Bounded-memory block folding loop
    for start in range(0, n_time_used, bsize):
        end = min(start + bsize, n_time_used)
        idx = np.arange(start, end, dtype=np.int64)
        dt_s = idx.astype(np.float64) * tsamp_s + t_origin_offset_s
        phases = compute_pulse_phase(dt_s, p, p_dot=pd)
        bins = compute_phase_bins(phases, nb)
        subints = idx // samples_per_subint

        x_chunk = product.data[start:end].astype(np.float64, copy=False)
        valid_chunk = np.isfinite(x_chunk)

        if is_ts:
            if product.weight_sum is not None:
                ws = product.weight_sum[start:end].astype(np.float64, copy=False)
                if ws.ndim == 1:
                    w_chunk = np.broadcast_to(ws[:, None, None], x_chunk.shape)
                else:
                    w_chunk = ws
            else:
                w_chunk = np.ones_like(x_chunk, dtype=np.float64)

            if product.valid_mask is not None:
                vm = product.valid_mask[start:end]
                if vm.ndim == 1:
                    valid_chunk = valid_chunk & vm[:, None, None]
                else:
                    valid_chunk = valid_chunk & vm

            valid_chunk = valid_chunk & (w_chunk > 0.0)
            wx_chunk = np.where(valid_chunk, w_chunk * x_chunk, 0.0)
            w_eff = np.where(valid_chunk, w_chunk, 0.0)
            c_eff = valid_chunk.astype(np.int64)

            # Accumulate per unique (subint, bin) pair touched in this chunk
            for s_idx in np.unique(subints):
                sel = subints == s_idx
                b_sel = bins[sel]
                np.add.at(s_acc[s_idx], (slice(None), slice(None), b_sel), np.moveaxis(wx_chunk[sel], 0, -1))
                np.add.at(w_acc[s_idx], (slice(None), slice(None), b_sel), np.moveaxis(w_eff[sel], 0, -1))
                np.add.at(c_acc[s_idx], (slice(None), slice(None), b_sel), np.moveaxis(c_eff[sel], 0, -1))
        else:
            if product.channel_weights is not None:
                cw = product.channel_weights.astype(np.float64, copy=False)
                w_chunk = np.broadcast_to(cw[None, None, None, :], x_chunk.shape)
            else:
                w_chunk = np.ones_like(x_chunk, dtype=np.float64)

            if product.valid_mask is not None:
                vm = product.valid_mask
                if vm.ndim == 1:
                    valid_chunk = valid_chunk & vm[None, None, None, :]
                else:
                    valid_chunk = valid_chunk & vm[start:end]

            valid_chunk = valid_chunk & (w_chunk > 0.0)
            wx_chunk = np.where(valid_chunk, w_chunk * x_chunk, 0.0)
            w_eff = np.where(valid_chunk, w_chunk, 0.0)
            c_eff = valid_chunk.astype(np.int64)

            for s_idx in np.unique(subints):
                sel = subints == s_idx
                b_sel = bins[sel]
                np.add.at(
                    s_acc[s_idx],
                    (slice(None), slice(None), slice(None), b_sel),
                    np.moveaxis(wx_chunk[sel], 0, -1),
                )
                np.add.at(
                    w_acc[s_idx],
                    (slice(None), slice(None), slice(None), b_sel),
                    np.moveaxis(w_eff[sel], 0, -1),
                )
                np.add.at(
                    c_acc[s_idx],
                    (slice(None), slice(None), slice(None), b_sel),
                    np.moveaxis(c_eff[sel], 0, -1),
                )

    valid_bins = w_acc > 0.0
    folded = _normalize_profiles(s_acc, w_acc, valid_bins, normalization)
    phase_centers = (np.arange(nb, dtype=np.float64) + 0.5) / float(nb)

    src_id = product.provenance.source_observation_id if product.provenance else None
    src_sha = product.provenance.source_sha256 if product.provenance else None

    eff_params: dict[str, Any] = {
        "algorithm_name": FOLDING_ALGORITHM_NAME,
        "period_s": p,
        "nu0_hz": 1.0 / p,
        "p_dot": pd,
        "nu_dot_hz_per_s": -pd / (p * p),
        "n_bin": nb,
        "normalization": normalization,
        "tsamp_s": tsamp_s,
        "n_time_input": n_time,
        "n_time_used": n_time_used,
        "n_subint": n_subint,
        "samples_per_subint": samples_per_subint,
        "final_subint_policy": final_policy,
        "reference_offset_s": ref_off,
        "epoch_shift_s": epoch_shift_s,
        "reference_time_scale": eff_epoch.time_scale if eff_epoch is not None else None,
        "block_size": bsize,
        "input_type": type(product).__name__,
        "dm_pc_cm3": product.dm_pc_cm3,
    }
    prov = ProcessingProvenance(
        operation="fold",
        algorithm_version=FOLDING_ALGORITHM_VERSION,
        created_at_utc=datetime.now(UTC).isoformat(),
        source_observation_id=src_id,
        source_sha256=src_sha,
        effective_parameters=eff_params,
    )

    out_units = data_units if data_units is not None else (
        None if normalization == "zero_mean_unit_peak" else product.data_units
    )
    return FoldedProfile(
        data=folded,
        period_s=p,
        n_bin=nb,
        p_dot=pd,
        reference_epoch=eff_epoch,
        subint_durations_s=subint_durations,
        normalization=normalization,
        weight_sum=w_acc,
        counts=c_acc,
        valid_mask=valid_bins,
        dm_pc_cm3=product.dm_pc_cm3,
        freq_axis=freq_axis,
        polarization=product.polarization,
        phase_centers=phase_centers,
        data_units=out_units,
        provenance=prov,
    )
