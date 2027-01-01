"""Independent scalar-oracle scientific validation tests for ASTRA v0.4.

These tests verify ASTRA's dedispersion and epoch-folding engines against
standalone pure-Python mathematical reference implementations (using explicit
scalar loops and ``math``/``decimal`` without reusing ASTRA helpers).
"""

from __future__ import annotations

import math
from decimal import Decimal, getcontext

import numpy as np
import pytest

from astra.astronomy import (
    DEFAULT_DISPERSION_CONSTANT,
    DedispersedCube,
    DedispersedTimeSeries,
    FoldedProfile,
    FrequencyAxis,
    PolarizationMetadata,
    TimeAxis,
    compute_dispersion_delays_s,
    compute_integer_shifts,
    dedisperse_array,
    fold_product,
)

# High-precision reference constant matching Lorimer & Kramer (2004) / sigpyproc DM_CONSTANT_LK
_K_DM = 4148.808


def _oracle_delays_and_shifts(
    freqs_mhz: list[float],
    dm: float,
    tsamp_s: float,
    ref_freq_mhz: float | None,
) -> tuple[list[float], list[int]]:
    inv_ref_sq = (
        0.0
        if ref_freq_mhz is not None and math.isinf(ref_freq_mhz)
        else 1.0 / ((max(freqs_mhz) if ref_freq_mhz is None else ref_freq_mhz) ** 2)
    )
    delays = [_K_DM * dm * (1.0 / (f * f) - inv_ref_sq) for f in freqs_mhz]
    # Round-half-to-even matches IEEE-754 / NumPy np.rint
    shifts = [int(round(d / tsamp_s)) for d in delays]
    return delays, shifts


def _oracle_dedisperse_ts(
    data: np.ndarray,
    freqs_mhz: list[float],
    tsamp_s: float,
    dm: float,
    *,
    ref_freq_mhz: float | None = None,
    weights: list[float] | None = None,
    chan_mask: list[bool] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_time, n_if, n_pol, n_chan = data.shape
    _, shifts = _oracle_delays_and_shifts(freqs_mhz, dm, tsamp_s, ref_freq_mhz)
    head = max(0, -min(shifts))
    tail = max(0, max(shifts))
    n_out = n_time - head - tail
    out = np.full((n_out, n_if, n_pol), math.nan, dtype=np.float64)
    wsum = np.zeros((n_out, n_if, n_pol), dtype=np.float64)
    valid = np.zeros((n_out, n_if, n_pol), dtype=bool)
    w_eff = weights if weights is not None else [1.0] * n_chan
    m_eff = chan_mask if chan_mask is not None else [True] * n_chan
    for t_out in range(n_out):
        t_orig = head + t_out
        for i_if in range(n_if):
            for i_pol in range(n_pol):
                num = 0.0
                den = 0.0
                for c in range(n_chan):
                    if not m_eff[c] or w_eff[c] <= 0.0:
                        continue
                    v = float(data[t_orig + shifts[c], i_if, i_pol, c])
                    if math.isnan(v):
                        continue
                    num += w_eff[c] * v
                    den += w_eff[c]
                wsum[t_out, i_if, i_pol] = den
                if den > 0.0:
                    out[t_out, i_if, i_pol] = num / den
                    valid[t_out, i_if, i_pol] = True
    return out, wsum, valid


def _oracle_fold(
    data: np.ndarray,
    tsamp_s: float,
    period_s: float,
    n_bin: int,
    *,
    p_dot: float = 0.0,
    weights: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    subint_duration_s: float | None = None,
    drop_incomplete: bool = False,
    normalization: str = "mean",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    getcontext().prec = 50
    n_time, n_if, n_pol = data.shape
    if subint_duration_s is None:
        sps = n_time
        n_sub = 1
        n_used = n_time
    else:
        sps = int(math.floor(subint_duration_s / tsamp_s))
        n_full = n_time // sps
        rem = n_time % sps
        n_sub = n_full if drop_incomplete else n_full + (1 if rem > 0 else 0)
        n_used = n_full * sps if drop_incomplete else n_time

    s_acc = np.zeros((n_sub, n_if, n_pol, n_bin), dtype=np.float64)
    w_acc = np.zeros((n_sub, n_if, n_pol, n_bin), dtype=np.float64)
    c_acc = np.zeros((n_sub, n_if, n_pol, n_bin), dtype=np.int64)

    p_dec = Decimal(str(period_s))
    pd_dec = Decimal(str(p_dot))
    nu0 = Decimal(1) / p_dec
    nu_dot = -pd_dec / (p_dec * p_dec)
    dt_step = Decimal(str(tsamp_s))

    for i in range(n_used):
        dt = Decimal(i) * dt_step
        raw_phase = nu0 * dt + Decimal("0.5") * nu_dot * dt * dt
        phase = float(raw_phase - int(raw_phase // 1))
        if phase >= 1.0:
            phase = 0.0
        b = min(int(math.floor(phase * n_bin)), n_bin - 1)
        s = i // sps
        for i_if in range(n_if):
            for i_pol in range(n_pol):
                val = float(data[i, i_if, i_pol])
                if not math.isfinite(val):
                    continue
                if mask is not None and not bool(mask[i, i_if, i_pol]):
                    continue
                w = float(weights[i, i_if, i_pol]) if weights is not None else 1.0
                if w <= 0.0:
                    continue
                s_acc[s, i_if, i_pol, b] += w * val
                w_acc[s, i_if, i_pol, b] += w
                c_acc[s, i_if, i_pol, b] += 1

    valid = w_acc > 0.0
    out = np.full_like(s_acc, math.nan)
    for idx in np.ndindex(out.shape):
        if valid[idx]:
            out[idx] = s_acc[idx] if normalization == "sum" else s_acc[idx] / w_acc[idx]
    if normalization == "zero_mean_unit_peak":
        for s in range(n_sub):
            for i_if in range(n_if):
                for i_pol in range(n_pol):
                    m = valid[s, i_if, i_pol]
                    if not np.any(m):
                        continue
                    vals = out[s, i_if, i_pol, m]
                    centered = vals - float(np.mean(vals))
                    peak = float(np.max(np.abs(centered)))
                    out[s, i_if, i_pol, m] = centered / peak if peak > 0.0 else 0.0
    return out, w_acc, c_acc, valid


@pytest.mark.parametrize(
    ("freqs", "dm", "tsamp", "ref_freq"),
    [
        ([1500.0, 1450.0, 1400.0, 1350.0], 2.64, 1e-4, None),
        ([1300.0, 1350.0, 1400.0, 1450.0], 5.0, 2e-4, None),
        ([1500.0, 1420.0, 1340.0, 1260.0], 3.5, 9.6e-5, 1380.0),
        ([1500.0, 1400.0, 1300.0], 1.2, 5e-4, float("inf")),
        ([1500.0, 1400.0, 1300.0], 0.0, 1e-4, None),
    ],
)
def test_dedispersion_matches_independent_scalar_oracle(
    freqs: list[float],
    dm: float,
    tsamp: float,
    ref_freq: float | None,
) -> None:
    assert DEFAULT_DISPERSION_CONSTANT == _K_DM
    o_delays, o_shifts = _oracle_delays_and_shifts(freqs, dm, tsamp, ref_freq)
    a_delays = compute_dispersion_delays_s(np.array(freqs), dm, ref_freq_mhz=ref_freq)
    a_shifts = compute_integer_shifts(np.array(freqs), dm, tsamp, ref_freq_mhz=ref_freq)
    assert np.allclose(a_delays, o_delays, rtol=1e-13, atol=1e-15)
    assert list(a_shifts.tolist()) == o_shifts

    rng = np.random.default_rng(101)
    span = max(o_shifts) - min(o_shifts)
    n_time = span + 60
    data = rng.standard_normal((n_time, 2, 2, len(freqs)))
    data[n_time // 2, 0, 1, 0] = np.nan  # inject NaN sample

    weights = [1.0 + 0.5 * c for c in range(len(freqs))]
    weights[-1] = 0.0  # zero-weight channel excluded
    chan_mask = [True] * len(freqs)
    if len(freqs) > 2:
        chan_mask[1] = False  # masked channel excluded

    o_out, o_wsum, o_valid = _oracle_dedisperse_ts(
        data, freqs, tsamp, dm, ref_freq_mhz=ref_freq, weights=weights, chan_mask=chan_mask
    )
    a_res = dedisperse_array(
        data,
        FrequencyAxis(n_chan=len(freqs), centers_mhz=np.array(freqs)),
        tsamp,
        dm,
        ref_freq_mhz=ref_freq,
        channel_weights=np.array(weights),
        valid_mask=np.array(chan_mask, dtype=bool),
        block_size=13,
    )
    assert isinstance(a_res, DedispersedTimeSeries)
    assert a_res.shape == o_out.shape
    assert np.array_equal(a_res.valid_mask, o_valid)
    assert np.allclose(a_res.weight_sum, o_wsum, rtol=1e-13, atol=1e-14)
    assert np.allclose(a_res.data, o_out, rtol=1e-13, atol=1e-13, equal_nan=True)


@pytest.mark.parametrize("normalization", ["mean", "sum", "zero_mean_unit_peak"])
@pytest.mark.parametrize("p_dot", [0.0, 2.5e-7])
@pytest.mark.parametrize("drop_incomplete", [False, True])
def test_folding_matches_independent_decimal_oracle(
    normalization: str,
    p_dot: float,
    drop_incomplete: bool,
) -> None:
    rng = np.random.default_rng(202)
    n_time = 135
    tsamp = 0.001
    period = 0.023
    n_bin = 19  # non-commensurate with tsamp/period -> produces empty bins in short subints
    data = rng.standard_normal((n_time, 1, 2))
    weights = rng.uniform(0.0, 3.0, size=(n_time, 1, 2))
    weights[::11, 0, 0] = 0.0  # zero-weight samples
    mask = np.ones((n_time, 1, 2), dtype=bool)
    mask[5::17, 0, 1] = False  # invalid samples

    ts = DedispersedTimeSeries(
        data=data,
        time_axis=TimeAxis(n_samples=n_time, tsamp_s=tsamp),
        dm_pc_cm3=1.0,
        ref_freq_mhz=1500.0,
        polarization=PolarizationMetadata(n_pol=2),
        weight_sum=weights,
        valid_mask=mask,
    )

    o_out, o_w, o_c, o_v = _oracle_fold(
        data,
        tsamp,
        period,
        n_bin,
        p_dot=p_dot,
        weights=weights,
        mask=mask,
        subint_duration_s=0.05,
        drop_incomplete=drop_incomplete,
        normalization=normalization,
    )
    a_prof = fold_product(
        ts,
        period,
        n_bin,
        p_dot=p_dot,
        subint_duration_s=0.05,
        drop_incomplete_subint=drop_incomplete,
        normalization=normalization,  # type: ignore[arg-type]
        block_size=17,
    )
    assert isinstance(a_prof, FoldedProfile)
    assert a_prof.shape == o_out.shape
    assert np.array_equal(a_prof.counts, o_c)
    assert np.array_equal(a_prof.valid_mask, o_v)
    assert np.allclose(a_prof.weight_sum, o_w, rtol=1e-13, atol=1e-14)
    assert np.allclose(a_prof.data, o_out, rtol=1e-12, atol=1e-12, equal_nan=True)
