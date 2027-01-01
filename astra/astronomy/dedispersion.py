"""CPU-based integer-sample incoherent dedispersion engine for ASTRA v0.4.

Implements cold-plasma incoherent dedispersion using:

    Δt(ν) = K_DM * DM * (ν^-2 - ν_ref^-2)

where ``K_DM = 4148.808`` (MHz^2 pc^-1 cm^3 s), ``DM`` is in ``pc cm^-3``,
frequencies are in ``MHz``, and delays are in seconds.

Channel delays are rounded to nearest integer samples (``np.rint``) using each
channel's actual center frequency (never assuming channel ordering).

Streaming contract:
- Processes observations in bounded output chunks of length ``block_size`` with
  an input overlap of ``k_max - k_min`` samples so no full-observation copy is
  created.
- Memory complexity is ``O((block_size + |k_max - k_min|) * n_if * n_pol * n_chan)``
  for input buffers plus the output buffer.
- Output is deterministic and independent of ``block_size``.

Edge policy:
- Default (and only supported policy in v0.4.0): ``"truncate_tail"``.
  Every retained output sample has valid source-sample indices across all
  channels; unavailable edge samples are never filled with zeros.

Weight semantics:
- Statistical weights (such as PSRFITS ``DAT_WTS``) are kept strictly separate
  from sample amplitudes and used only in normalized weighted reductions:
  ``T[t] = sum(w_c * x_c) / sum(w_c)`` over valid channels.
- Only static 1D channel weights ``(n_chan,)`` are supported in v0.4.0.
"""

from __future__ import annotations

from datetime import UTC, datetime
import math
from typing import Any, Literal

import numpy as np

from astra.astronomy.axes import FrequencyAxis, TimeAxis
from astra.astronomy.errors import (
    MetadataValidationError,
    ProcessingCompatibilityError,
    StructuralValidationError,
)
from astra.astronomy.metadata import ObservationMode, PolarizationMetadata, TimeEpoch
from astra.astronomy.products import (
    DEFAULT_DISPERSION_CONSTANT,
    DedispersedCube,
    DedispersedTimeSeries,
    ProcessingProvenance,
)
from astra.astronomy.readers.base import ObservationReader

DEDISPERSION_ALGORITHM_NAME: str = "integer_incoherent_dedispersion"
DEDISPERSION_ALGORITHM_VERSION: str = "0.4.0"
DEFAULT_BLOCK_SIZE: int = 4096
VALID_EDGE_POLICIES: frozenset[str] = frozenset({"truncate_tail"})
VALID_OUTPUT_MODES: frozenset[str] = frozenset({"timeseries", "cube"})

OutputMode = Literal["timeseries", "cube"]
EdgePolicy = Literal["truncate_tail"]


def _validate_dm(dm_pc_cm3: Any) -> float:
    if isinstance(dm_pc_cm3, bool):
        raise MetadataValidationError("dm_pc_cm3 must be a non-negative finite number, not bool.")
    try:
        val = float(dm_pc_cm3)
    except (TypeError, ValueError) as exc:
        raise MetadataValidationError(
            f"dm_pc_cm3 must be a non-negative finite number, got {dm_pc_cm3!r}."
        ) from exc
    if not math.isfinite(val) or val < 0.0:
        raise MetadataValidationError(f"dm_pc_cm3 must be finite and >= 0, got {dm_pc_cm3!r}.")
    return val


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


def _validate_freqs_mhz(freqs_mhz: Any) -> np.ndarray:
    arr = np.asarray(freqs_mhz)
    if arr.ndim != 1 or arr.size == 0:
        raise StructuralValidationError(
            f"freqs_mhz must be a non-empty 1D array, got shape {arr.shape}."
        )
    if np.issubdtype(arr.dtype, np.complexfloating) or not np.issubdtype(arr.dtype, np.number):
        raise StructuralValidationError(
            f"freqs_mhz must be real-valued numeric, got dtype {arr.dtype}."
        )
    out = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(out)) or np.any(out <= 0.0):
        raise MetadataValidationError(
            "freqs_mhz must contain only strictly positive finite frequencies (MHz)."
        )
    return out


def _resolve_ref_freq(
    freqs_mhz: np.ndarray,
    ref_freq_mhz: float | None,
) -> tuple[float, float, str]:
    """Return ``(ref_freq_mhz, inv_ref_sq, convention)``."""
    if ref_freq_mhz is None:
        ref = float(np.max(freqs_mhz))
        return ref, 1.0 / (ref * ref), "highest_channel_in_band"
    if isinstance(ref_freq_mhz, bool):
        raise MetadataValidationError(
            "ref_freq_mhz must be a positive finite number, +inf, or None, not bool."
        )
    try:
        ref = float(ref_freq_mhz)
    except (TypeError, ValueError) as exc:
        raise MetadataValidationError(
            f"ref_freq_mhz must be a positive finite number, +inf, or None, got {ref_freq_mhz!r}."
        ) from exc
    if math.isnan(ref) or ref <= 0.0:
        raise MetadataValidationError(
            f"ref_freq_mhz must be strictly positive (finite or +inf), got {ref_freq_mhz!r}."
        )
    if math.isinf(ref):
        return float("inf"), 0.0, "infinite"
    return ref, 1.0 / (ref * ref), "explicit_finite"


def _validate_block_size(block_size: Any) -> int:
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise MetadataValidationError(
            f"block_size must be a positive integer, got {block_size!r}."
        )
    return block_size


def _validate_channel_weights(channel_weights: Any, n_chan: int) -> np.ndarray | None:
    if channel_weights is None:
        return None
    w = np.asarray(channel_weights)
    if w.ndim != 1 or w.shape[0] != n_chan:
        raise StructuralValidationError(
            f"channel_weights must be 1D with shape ({n_chan},), got {w.shape}. "
            "Time-dependent weights are unsupported in v0.4.0."
        )
    if np.issubdtype(w.dtype, np.complexfloating) or not np.issubdtype(w.dtype, np.number):
        raise StructuralValidationError(
            f"channel_weights must be real-valued numeric, got dtype {w.dtype}."
        )
    w_f64 = w.astype(np.float64, copy=False)
    if not np.all(np.isfinite(w_f64)) or np.any(w_f64 < 0.0):
        raise StructuralValidationError(
            "channel_weights must contain only finite non-negative values."
        )
    return w_f64


def _validate_output_dtype(output_dtype: Any) -> np.dtype[Any]:
    dt = np.dtype(output_dtype)
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise MetadataValidationError(
            f"output_dtype must be float32 or float64, got {output_dtype!r}."
        )
    return dt


def compute_dispersion_delays_s(
    freqs_mhz: np.ndarray,
    dm_pc_cm3: float,
    ref_freq_mhz: float | None = None,
    dispersion_constant: float = DEFAULT_DISPERSION_CONSTANT,
) -> np.ndarray:
    """Compute cold-plasma dispersion delays in seconds relative to ``ref_freq_mhz``.

    Formula:
        ``Δt(ν) = dispersion_constant * dm_pc_cm3 * (ν^-2 - ν_ref^-2)``

    If ``ref_freq_mhz`` is ``None``, the highest frequency in ``freqs_mhz`` is
    used so all delays are non-negative. If ``ref_freq_mhz`` is ``float('inf')``,
    ``ν_ref^-2 = 0``.
    """
    freqs = _validate_freqs_mhz(freqs_mhz)
    dm = _validate_dm(dm_pc_cm3)
    k_dm = _validate_positive_finite(dispersion_constant, "dispersion_constant")
    _, inv_ref_sq, _ = _resolve_ref_freq(freqs, ref_freq_mhz)
    return k_dm * dm * ((1.0 / (freqs * freqs)) - inv_ref_sq)


def compute_integer_shifts(
    freqs_mhz: np.ndarray,
    dm_pc_cm3: float,
    tsamp_s: float,
    ref_freq_mhz: float | None = None,
    dispersion_constant: float = DEFAULT_DISPERSION_CONSTANT,
) -> np.ndarray:
    """Compute nearest-integer sample shifts ``round(Δt / tsamp_s)`` per channel."""
    dt_s = _validate_positive_finite(tsamp_s, "tsamp_s")
    delays_s = compute_dispersion_delays_s(
        freqs_mhz=freqs_mhz,
        dm_pc_cm3=dm_pc_cm3,
        ref_freq_mhz=ref_freq_mhz,
        dispersion_constant=dispersion_constant,
    )
    return np.rint(delays_s / dt_s).astype(np.int64)


def _compute_window_bounds(
    n_time: int,
    shifts: np.ndarray,
    edge_policy: str,
) -> tuple[int, int, int, int, int]:
    """Return ``(k_min, k_max, t_start_orig, tail_trim, n_time_out)``."""
    if not isinstance(edge_policy, str) or edge_policy not in VALID_EDGE_POLICIES:
        raise MetadataValidationError(
            f"Unsupported edge_policy {edge_policy!r}. Expected one of {sorted(VALID_EDGE_POLICIES)}."
        )
    k_min = int(np.min(shifts))
    k_max = int(np.max(shifts))
    t_start_orig = max(0, -k_min)
    tail_trim = max(0, k_max)
    n_time_out = n_time - t_start_orig - tail_trim
    if n_time_out <= 0:
        raise ProcessingCompatibilityError(
            f"Observation length ({n_time} samples) is too short for dispersion shift span "
            f"[{k_min}, {k_max}] under edge_policy={edge_policy!r} "
            f"(requires > {t_start_orig + tail_trim} samples)."
        )
    return k_min, k_max, t_start_orig, tail_trim, n_time_out


def _build_provenance(
    *,
    dm: float,
    ref_freq: float,
    ref_convention: str,
    k_dm: float,
    tsamp_s: float,
    shifts: np.ndarray,
    edge_policy: str,
    output_mode: str,
    block_size: int,
    n_time_in: int,
    n_time_out: int,
    t_start_orig: int,
    tail_trim: int,
    weighting_mode: str,
    source_observation_id: str | None,
    source_sha256: str | None,
) -> ProcessingProvenance:
    params: dict[str, Any] = {
        "dm_pc_cm3": dm,
        "ref_freq_mhz": "inf" if math.isinf(ref_freq) else ref_freq,
        "ref_freq_convention": ref_convention,
        "dispersion_constant": k_dm,
        "dispersion_constant_units": "MHz^2 pc^-1 cm^3 s",
        "frequency_units": "MHz",
        "delay_units": "s",
        "shift_rounding": "nearest_integer_rint",
        "tsamp_s": tsamp_s,
        "channel_shifts_samples": tuple(int(s) for s in shifts.tolist()),
        "shift_min_samples": int(np.min(shifts)),
        "shift_max_samples": int(np.max(shifts)),
        "edge_policy": edge_policy,
        "output_mode": output_mode,
        "block_size": block_size,
        "input_n_time": n_time_in,
        "output_n_time": n_time_out,
        "input_start_index": t_start_orig,
        "input_end_index_exclusive": t_start_orig + n_time_out,
        "head_trimmed_samples": t_start_orig,
        "tail_trimmed_samples": tail_trim,
        "weighting_mode": weighting_mode,
    }
    return ProcessingProvenance(
        operation="dedisperse",
        algorithm_version=DEDISPERSION_ALGORITHM_VERSION,
        created_at_utc=datetime.now(UTC).isoformat(),
        source_observation_id=source_observation_id,
        source_sha256=source_sha256,
        effective_parameters={
            "algorithm_name": DEDISPERSION_ALGORITHM_NAME,
            **params,
        },
    )


def _dedisperse_streaming(
    *,
    fetch_block: Any,
    n_time: int,
    n_if: int,
    n_pol: int,
    n_chan: int,
    freq_axis: FrequencyAxis,
    tsamp_s: float,
    dm_pc_cm3: float,
    ref_freq_mhz: float | None,
    dispersion_constant: float,
    channel_weights: np.ndarray | None,
    channel_valid_mask: np.ndarray | None,
    output_mode: OutputMode,
    edge_policy: EdgePolicy,
    block_size: int,
    polarization: PolarizationMetadata,
    tstart_mjd: TimeEpoch | None,
    data_units: str | None,
    source_observation_id: str | None,
    source_sha256: str | None,
    output_dtype: np.dtype[Any],
) -> DedispersedTimeSeries | DedispersedCube:
    if output_mode not in VALID_OUTPUT_MODES:
        raise MetadataValidationError(
            f"Unsupported output_mode {output_mode!r}. Expected one of {sorted(VALID_OUTPUT_MODES)}."
        )
    if freq_axis.is_subint_dependent:
        raise ProcessingCompatibilityError(
            "Subintegration-dependent frequency grids are unsupported for dedispersion in v0.4.0."
        )
    if not freq_axis.is_known:
        raise MetadataValidationError("freq_axis must have known channel frequencies.")
    if freq_axis.n_chan != n_chan:
        raise StructuralValidationError(
            f"freq_axis.n_chan ({freq_axis.n_chan}) does not match data channel count ({n_chan})."
        )

    freqs = freq_axis.get_centers()
    assert freqs is not None
    freqs = _validate_freqs_mhz(freqs)

    dm = _validate_dm(dm_pc_cm3)
    dt_s = _validate_positive_finite(tsamp_s, "tsamp_s")
    k_dm = _validate_positive_finite(dispersion_constant, "dispersion_constant")
    ref_freq, inv_ref_sq, ref_convention = _resolve_ref_freq(freqs, ref_freq_mhz)
    bsize = _validate_block_size(block_size)

    delays_s = k_dm * dm * ((1.0 / (freqs * freqs)) - inv_ref_sq)
    shifts = np.rint(delays_s / dt_s).astype(np.int64)
    k_min, k_max, t_start_orig, tail_trim, n_time_out = _compute_window_bounds(
        n_time, shifts, edge_policy
    )
    rel_shifts = shifts - k_min

    weights_1d = _validate_channel_weights(channel_weights, n_chan)
    if weights_1d is None:
        eff_weights = np.ones(n_chan, dtype=np.float64)
        weighting_mode = "unweighted_mean"
    else:
        eff_weights = weights_1d
        weighting_mode = "static_channel_weights"

    if channel_valid_mask is None:
        static_chan_valid = np.ones(n_chan, dtype=bool)
    else:
        cm = np.asarray(channel_valid_mask)
        if cm.dtype != np.bool_ or cm.shape != (n_chan,):
            raise StructuralValidationError(
                f"channel_valid_mask must be a 1D bool array of shape ({n_chan},), got "
                f"dtype={cm.dtype}, shape={cm.shape}."
            )
        static_chan_valid = cm

    if output_mode == "timeseries":
        out_data = np.empty((n_time_out, n_if, n_pol), dtype=output_dtype)
        out_wsum = np.empty((n_time_out, n_if, n_pol), dtype=np.float64)
        out_valid = np.empty((n_time_out, n_if, n_pol), dtype=bool)
    else:
        out_data = np.empty((n_time_out, n_if, n_pol, n_chan), dtype=output_dtype)
        out_valid = np.empty((n_time_out, n_if, n_pol, n_chan), dtype=bool)

    for out_start in range(0, n_time_out, bsize):
        chunk_len = min(bsize, n_time_out - out_start)
        in_start = t_start_orig + out_start + k_min
        in_count = chunk_len + (k_max - k_min)

        blk_data, blk_mask = fetch_block(in_start, in_count)
        if np.any(np.isinf(blk_data)):
            raise StructuralValidationError("Input signal data contains Inf values.")

        if output_mode == "timeseries":
            acc = np.zeros((chunk_len, n_if, n_pol), dtype=np.float64)
            wsum = np.zeros((chunk_len, n_if, n_pol), dtype=np.float64)
            for c in range(n_chan):
                w_c = float(eff_weights[c])
                if not static_chan_valid[c] or w_c <= 0.0:
                    continue
                rs = int(rel_shifts[c])
                vals = blk_data[rs : rs + chunk_len, :, :, c].astype(np.float64, copy=False)
                valid_c = np.isfinite(vals)
                if blk_mask is not None:
                    valid_c = valid_c & blk_mask[rs : rs + chunk_len, :, :, c]
                acc += np.where(valid_c, w_c * vals, 0.0)
                wsum += np.where(valid_c, w_c, 0.0)

            has_valid = wsum > 0.0
            reduced = np.full((chunk_len, n_if, n_pol), np.nan, dtype=np.float64)
            np.divide(acc, wsum, out=reduced, where=has_valid)

            out_data[out_start : out_start + chunk_len] = reduced.astype(output_dtype, copy=False)
            out_wsum[out_start : out_start + chunk_len] = wsum
            out_valid[out_start : out_start + chunk_len] = has_valid
        else:
            for c in range(n_chan):
                rs = int(rel_shifts[c])
                vals = blk_data[rs : rs + chunk_len, :, :, c]
                valid_c = np.isfinite(vals) & static_chan_valid[c]
                if blk_mask is not None:
                    valid_c = valid_c & blk_mask[rs : rs + chunk_len, :, :, c]
                out_slice = np.where(valid_c, vals, np.nan)
                out_data[out_start : out_start + chunk_len, :, :, c] = out_slice.astype(
                    output_dtype, copy=False
                )
                out_valid[out_start : out_start + chunk_len, :, :, c] = valid_c

        del blk_data, blk_mask

    prov = _build_provenance(
        dm=dm,
        ref_freq=ref_freq,
        ref_convention=ref_convention,
        k_dm=k_dm,
        tsamp_s=dt_s,
        shifts=shifts,
        edge_policy=edge_policy,
        output_mode=output_mode,
        block_size=bsize,
        n_time_in=n_time,
        n_time_out=n_time_out,
        t_start_orig=t_start_orig,
        tail_trim=tail_trim,
        weighting_mode=weighting_mode,
        source_observation_id=source_observation_id,
        source_sha256=source_sha256,
    )
    out_time_axis = TimeAxis(n_samples=n_time_out, tsamp_s=dt_s)

    if output_mode == "timeseries":
        return DedispersedTimeSeries(
            data=out_data,
            time_axis=out_time_axis,
            dm_pc_cm3=dm,
            ref_freq_mhz=ref_freq,
            polarization=polarization,
            dispersion_constant=k_dm,
            tstart_mjd=tstart_mjd,
            weight_sum=out_wsum,
            valid_mask=out_valid,
            data_units=data_units,
            provenance=prov,
        )

    return DedispersedCube(
        data=out_data,
        time_axis=out_time_axis,
        freq_axis=freq_axis,
        dm_pc_cm3=dm,
        ref_freq_mhz=ref_freq,
        polarization=polarization,
        dispersion_constant=k_dm,
        tstart_mjd=tstart_mjd,
        channel_weights=weights_1d,
        valid_mask=out_valid,
        data_units=data_units,
        provenance=prov,
    )


def dedisperse_array(
    data: np.ndarray,
    freq_axis: FrequencyAxis,
    tsamp_s: float,
    dm_pc_cm3: float,
    *,
    ref_freq_mhz: float | None = None,
    dispersion_constant: float = DEFAULT_DISPERSION_CONSTANT,
    channel_weights: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    output_mode: OutputMode = "timeseries",
    edge_policy: EdgePolicy = "truncate_tail",
    block_size: int = DEFAULT_BLOCK_SIZE,
    polarization: PolarizationMetadata | None = None,
    tstart_mjd: TimeEpoch | None = None,
    data_units: str | None = None,
    source_observation_id: str | None = None,
    source_sha256: str | None = None,
    output_dtype: np.dtype[Any] | type = np.float64,
) -> DedispersedTimeSeries | DedispersedCube:
    """Incoherently dedisperse a 4D search-mode array ``(n_time, n_if, n_pol, n_chan)``."""
    arr = np.asarray(data)
    if arr.ndim != 4 or arr.size == 0:
        raise StructuralValidationError(
            f"data must be a non-empty 4D array (n_time, n_if, n_pol, n_chan), got shape {arr.shape}."
        )
    if np.issubdtype(arr.dtype, np.complexfloating) or not np.issubdtype(arr.dtype, np.number):
        raise StructuralValidationError(
            f"data must be real-valued numeric, got dtype {arr.dtype}."
        )
    n_time, n_if, n_pol, n_chan = arr.shape
    out_dt = _validate_output_dtype(output_dtype)

    chan_mask: np.ndarray | None = None
    full_mask: np.ndarray | None = None
    if valid_mask is not None:
        m = np.asarray(valid_mask)
        if m.dtype != np.bool_:
            raise StructuralValidationError(
                f"valid_mask must have bool dtype, got {m.dtype}."
            )
        if m.shape == (n_chan,):
            chan_mask = m
        elif m.shape == arr.shape:
            full_mask = m
        else:
            raise StructuralValidationError(
                f"valid_mask shape {m.shape} must match ({n_chan},) or data shape {arr.shape}."
            )

    pol_meta = polarization if polarization is not None else PolarizationMetadata(n_pol=n_pol)
    if pol_meta.n_pol != n_pol:
        raise StructuralValidationError(
            f"polarization.n_pol ({pol_meta.n_pol}) does not match data.shape[2] ({n_pol})."
        )

    def _fetch(in_start: int, in_count: int) -> tuple[np.ndarray, np.ndarray | None]:
        sl = slice(in_start, in_start + in_count)
        return arr[sl], (full_mask[sl] if full_mask is not None else None)

    return _dedisperse_streaming(
        fetch_block=_fetch,
        n_time=n_time,
        n_if=n_if,
        n_pol=n_pol,
        n_chan=n_chan,
        freq_axis=freq_axis,
        tsamp_s=tsamp_s,
        dm_pc_cm3=dm_pc_cm3,
        ref_freq_mhz=ref_freq_mhz,
        dispersion_constant=dispersion_constant,
        channel_weights=channel_weights,
        channel_valid_mask=chan_mask,
        output_mode=output_mode,
        edge_policy=edge_policy,
        block_size=block_size,
        polarization=pol_meta,
        tstart_mjd=tstart_mjd,
        data_units=data_units,
        source_observation_id=source_observation_id,
        source_sha256=source_sha256,
        output_dtype=out_dt,
    )


def dedisperse_observation(
    reader: ObservationReader,
    dm_pc_cm3: float,
    *,
    ref_freq_mhz: float | None = None,
    dispersion_constant: float = DEFAULT_DISPERSION_CONSTANT,
    channel_weights: np.ndarray | None = None,
    output_mode: OutputMode = "timeseries",
    edge_policy: EdgePolicy = "truncate_tail",
    block_size: int = DEFAULT_BLOCK_SIZE,
    output_dtype: np.dtype[Any] | type = np.float64,
) -> DedispersedTimeSeries | DedispersedCube:
    """Stream and incoherently dedisperse a search-mode observation via ``ObservationReader``."""
    dataset = reader.inspect()
    if dataset.mode != ObservationMode.SEARCH:
        raise ProcessingCompatibilityError(
            f"Dedispersion requires ObservationMode.SEARCH, got {dataset.mode!r}."
        )
    if dataset.time_axis.tsamp_s is None:
        raise MetadataValidationError(
            "Observation is missing a valid sampling interval (time_axis.tsamp_s)."
        )
    out_dt = _validate_output_dtype(output_dtype)
    n_time, n_if, n_pol, n_chan = dataset.shape

    src_id = dataset.observation_id
    src_sha = (
        dataset.provenance.source_file.sha256
        if dataset.provenance is not None and dataset.provenance.source_file is not None
        else None
    )

    resolved_weights = channel_weights
    if resolved_weights is None and dataset.channel_weights is not None:
        w = np.asarray(dataset.channel_weights)
        if w.ndim == 1:
            resolved_weights = w
        elif w.ndim == 2 and (w.shape[0] == 1 or np.array_equal(w, np.broadcast_to(w[0], w.shape))):
            resolved_weights = w[0]
        else:
            raise StructuralValidationError(
                f"Observation channel_weights shape {w.shape} is time-dependent and "
                "unsupported in v0.4.0."
            )

    chan_mask: np.ndarray | None = None
    if dataset.valid_mask is not None:
        m = np.asarray(dataset.valid_mask)
        if m.ndim == 1 and m.shape[0] == n_chan:
            chan_mask = m
        elif m.ndim == 2 and m.shape[0] == 1 and m.shape[1] == n_chan:
            chan_mask = m[0]

    def _fetch(in_start: int, in_count: int) -> tuple[np.ndarray, np.ndarray | None]:
        blk = reader.read_block(
            start=in_start,
            count=in_count,
            apply_scaling=True,
            apply_weights=False,
        )
        blk_mask: np.ndarray | None = None
        if blk.valid_mask is not None:
            bm = np.asarray(blk.valid_mask)
            if bm.ndim == 1 and bm.shape[0] == n_chan:
                blk_mask = np.broadcast_to(bm[None, None, None, :], blk.data.shape)
            elif bm.shape == blk.data.shape:
                blk_mask = bm
        return blk.data, blk_mask

    return _dedisperse_streaming(
        fetch_block=_fetch,
        n_time=n_time,
        n_if=n_if,
        n_pol=n_pol,
        n_chan=n_chan,
        freq_axis=dataset.freq_axis,
        tsamp_s=dataset.time_axis.tsamp_s,
        dm_pc_cm3=dm_pc_cm3,
        ref_freq_mhz=ref_freq_mhz,
        dispersion_constant=dispersion_constant,
        channel_weights=resolved_weights,
        channel_valid_mask=chan_mask,
        output_mode=output_mode,
        edge_policy=edge_policy,
        block_size=block_size,
        polarization=dataset.polarization,
        tstart_mjd=dataset.tstart_mjd,
        data_units=dataset.data_units,
        source_observation_id=src_id,
        source_sha256=src_sha,
        output_dtype=out_dt,
    )
