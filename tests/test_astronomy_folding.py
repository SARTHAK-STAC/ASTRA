"""Deterministic scientific validation tests for ASTRA v0.4 Stage 3 pulsar folding."""

from __future__ import annotations

import numpy as np
import pytest

from astra.astronomy import (
    FOLDED_4D_AXIS_NAMES,
    FOLDED_5D_AXIS_NAMES,
    FOLDING_ALGORITHM_NAME,
    FOLDING_ALGORITHM_VERSION,
    DedispersedCube,
    DedispersedTimeSeries,
    FoldedProfile,
    FrequencyAxis,
    MetadataConflictError,
    MetadataValidationError,
    PolarizationMetadata,
    ProcessingCompatibilityError,
    ProcessingProvenance,
    StructuralValidationError,
    TimeAxis,
    TimeEpoch,
    compute_phase_bins,
    compute_pulse_phase,
    fold_product,
)


def _make_ts(
    data: np.ndarray,
    tsamp_s: float,
    *,
    weight_sum: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    tstart_mjd: TimeEpoch | None = None,
    data_units: str | None = "Jy",
    source_id: str | None = "obs-fold-1",
    source_sha: str | None = "abc123",
) -> DedispersedTimeSeries:
    return DedispersedTimeSeries(
        data=data,
        time_axis=TimeAxis(n_samples=data.shape[0], tsamp_s=tsamp_s),
        dm_pc_cm3=2.64,
        ref_freq_mhz=1500.0,
        polarization=PolarizationMetadata(n_pol=data.shape[2]),
        tstart_mjd=tstart_mjd,
        weight_sum=weight_sum,
        valid_mask=valid_mask,
        data_units=data_units,
        provenance=ProcessingProvenance(
            operation="dedisperse",
            algorithm_version="0.4.0",
            created_at_utc="2027-01-01T00:00:00+00:00",
            source_observation_id=source_id,
            source_sha256=source_sha,
        ),
    )


def _make_cube(
    data: np.ndarray,
    tsamp_s: float,
    freqs_mhz: np.ndarray,
    *,
    channel_weights: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
) -> DedispersedCube:
    return DedispersedCube(
        data=data,
        time_axis=TimeAxis(n_samples=data.shape[0], tsamp_s=tsamp_s),
        freq_axis=FrequencyAxis(n_chan=freqs_mhz.size, centers_mhz=freqs_mhz),
        dm_pc_cm3=2.64,
        ref_freq_mhz=float(np.max(freqs_mhz)),
        polarization=PolarizationMetadata(n_pol=data.shape[2]),
        channel_weights=channel_weights,
        valid_mask=valid_mask,
    )


def test_phase_and_bin_calculations_with_p_dot() -> None:
    period = 0.1
    p_dot = 1e-4  # intentionally large for clear phase-drift verification
    dt = np.array([0.0, 0.05, 0.1, 1.0, -1e-16])
    phases = compute_pulse_phase(dt, period, p_dot=p_dot)
    assert np.all((phases >= 0.0) & (phases < 1.0))

    nu0 = 1.0 / period
    nu_dot = -p_dot / (period * period)
    expected = np.mod(nu0 * dt + 0.5 * nu_dot * dt * dt, 1.0)
    expected = np.where(expected >= 1.0, 0.0, expected)
    assert np.allclose(phases, expected, rtol=0.0, atol=1e-14)

    bins = compute_phase_bins(phases, 16)
    assert bins.dtype == np.int64
    assert np.all((bins >= 0) & (bins < 16))


@pytest.mark.parametrize("n_bin", [8, 16, 32])
def test_fold_periodic_pulse_timeseries_4d(n_bin: int) -> None:
    period = 0.05
    tsamp = 0.001
    n_time = 500  # 10 full periods
    t = np.arange(n_time, dtype=np.float64) * tsamp
    phases = compute_pulse_phase(t, period)
    target_bin = n_bin // 4
    bins = compute_phase_bins(phases, n_bin)

    data = np.zeros((n_time, 2, 3), dtype=np.float64)
    for i_if in range(2):
        for i_pol in range(3):
            data[bins == target_bin, i_if, i_pol] = 10.0 * (i_if + 1) + i_pol

    ts = _make_ts(data, tsamp)
    prof = fold_product(ts, period, n_bin, normalization="mean")
    assert isinstance(prof, FoldedProfile)
    assert prof.axis_names == FOLDED_4D_AXIS_NAMES
    assert prof.shape == (1, 2, 3, n_bin)
    assert prof.data_units == "Jy"
    for i_if in range(2):
        for i_pol in range(3):
            peak_bin = int(np.nanargmax(prof.data[0, i_if, i_pol]))
            assert peak_bin == target_bin
            expected_peak = 10.0 * (i_if + 1) + i_pol
            assert np.isclose(prof.data[0, i_if, i_pol, target_bin], expected_peak)

    # Provenance check
    assert prof.provenance is not None
    assert prof.provenance.operation == "fold"
    assert prof.provenance.algorithm_version == FOLDING_ALGORITHM_VERSION
    assert prof.provenance.source_observation_id == "obs-fold-1"
    assert prof.provenance.source_sha256 == "abc123"
    assert prof.provenance.effective_parameters["algorithm_name"] == FOLDING_ALGORITHM_NAME
    assert prof.provenance.effective_parameters["nu_dot_hz_per_s"] == 0.0


def test_fold_with_nonzero_p_dot_recovers_sharp_peak() -> None:
    period = 0.02
    p_dot = 5e-6
    tsamp = 1e-4
    n_time = 2000
    t = np.arange(n_time, dtype=np.float64) * tsamp
    n_bin = 20
    target_bin = 7
    true_bins = compute_phase_bins(compute_pulse_phase(t, period, p_dot=p_dot), n_bin)

    data = np.zeros((n_time, 1, 1), dtype=np.float64)
    data[true_bins == target_bin, 0, 0] = 5.0
    ts = _make_ts(data, tsamp)

    prof = fold_product(ts, period, n_bin, p_dot=p_dot, normalization="mean")
    assert np.isclose(prof.data[0, 0, 0, target_bin], 5.0)
    other = np.delete(prof.data[0, 0, 0], target_bin)
    assert np.allclose(other, 0.0)


def test_fold_cube_5d_preserves_if_pol_chan() -> None:
    period = 0.04
    tsamp = 0.001
    n_time = 200
    n_bin = 10
    freqs = np.linspace(1500.0, 1400.0, 4)
    t = np.arange(n_time, dtype=np.float64) * tsamp
    bins = compute_phase_bins(compute_pulse_phase(t, period), n_bin)

    data = np.zeros((n_time, 2, 2, 4), dtype=np.float64)
    for c in range(4):
        data[bins == c, :, :, c] = 3.0 + c

    cube = _make_cube(data, tsamp, freqs, channel_weights=np.array([1.0, 2.0, 3.0, 4.0]))
    prof = fold_product(cube, period, n_bin, normalization="mean")
    assert prof.axis_names == FOLDED_5D_AXIS_NAMES
    assert prof.shape == (1, 2, 2, 4, n_bin)
    for c in range(4):
        assert np.allclose(prof.data[0, :, :, c, c], 3.0 + c)


def test_subintegrations_and_final_partial_policy() -> None:
    n_time = 105
    tsamp = 0.001
    data = np.ones((n_time, 1, 1), dtype=np.float64)
    ts = _make_ts(data, tsamp)

    # Keep partial trailing subintegration (50, 50, 5)
    prof_keep = fold_product(ts, 0.01, 5, subint_duration_s=0.05, drop_incomplete_subint=False)
    assert prof_keep.shape == (3, 1, 1, 5)
    assert np.allclose(prof_keep.subint_durations_s, [0.05, 0.05, 0.005])
    assert prof_keep.provenance is not None
    assert prof_keep.provenance.effective_parameters["final_subint_policy"] == "keep_partial"

    # Drop incomplete trailing subintegration (50, 50)
    prof_drop = fold_product(ts, 0.01, 5, subint_duration_s=0.05, drop_incomplete_subint=True)
    assert prof_drop.shape == (2, 1, 1, 5)
    assert np.allclose(prof_drop.subint_durations_s, [0.05, 0.05])
    assert prof_drop.provenance is not None
    assert prof_drop.provenance.effective_parameters["final_subint_policy"] == "drop_incomplete"


def test_weighted_accumulation_empty_bins_and_normalizations() -> None:
    # 10 samples, period = 0.01, tsamp = 0.001 -> only bins 0..9 hit if n_bin=20 (even bins hit, odd empty!)
    tsamp = 0.001
    period = 0.01
    n_bin = 20
    data = np.full((10, 1, 1), 2.0, dtype=np.float64)
    weights = np.full(10, 1.0, dtype=np.float64)
    # Sample 0 has value 10 with weight 3
    data[0, 0, 0] = 10.0
    weights[0] = 3.0
    # Sample 1 is masked out -> bin 2 becomes empty (NaN, valid_mask=False)
    mask = np.ones(10, dtype=bool)
    mask[1] = False
    # Sample 2 has zero weight -> bin 4 becomes empty
    weights[2] = 0.0

    ts = _make_ts(data, tsamp, weight_sum=weights, valid_mask=mask)

    prof_mean = fold_product(ts, period, n_bin, normalization="mean")
    assert np.isclose(prof_mean.data[0, 0, 0, 0], 10.0)
    assert np.isclose(prof_mean.weight_sum[0, 0, 0, 0], 3.0)
    assert prof_mean.counts[0, 0, 0, 0] == 1
    assert np.isnan(prof_mean.data[0, 0, 0, 1])
    assert bool(prof_mean.valid_mask[0, 0, 0, 1]) is False
    assert np.isnan(prof_mean.data[0, 0, 0, 2])
    assert bool(prof_mean.valid_mask[0, 0, 0, 2]) is False
    assert np.isnan(prof_mean.data[0, 0, 0, 4])
    assert bool(prof_mean.valid_mask[0, 0, 0, 4]) is False

    prof_sum = fold_product(ts, period, n_bin, normalization="sum")
    assert np.isclose(prof_sum.data[0, 0, 0, 0], 30.0)
    assert np.isnan(prof_sum.data[0, 0, 0, 1])

    prof_norm = fold_product(ts, period, n_bin, normalization="zero_mean_unit_peak")
    valid = prof_norm.valid_mask[0, 0, 0]
    assert np.isclose(np.mean(prof_norm.data[0, 0, 0, valid]), 0.0, atol=1e-12)
    assert np.isclose(np.max(np.abs(prof_norm.data[0, 0, 0, valid])), 1.0, atol=1e-12)
    assert prof_norm.data_units is None  # normalized profile drops physical flux unit


def test_block_size_consistency_and_immutability() -> None:
    rng = np.random.default_rng(123)
    data = rng.standard_normal((230, 1, 2))
    ts = _make_ts(data, 0.001)

    ref = fold_product(ts, 0.037, 16, subint_duration_s=0.1, block_size=1024)
    for bsize in (1, 7, 32, 64):
        res = fold_product(ts, 0.037, 16, subint_duration_s=0.1, block_size=bsize)
        assert np.array_equal(res.data, ref.data, equal_nan=True)
        assert np.array_equal(res.weight_sum, ref.weight_sum)
        assert np.array_equal(res.counts, ref.counts)
        assert np.array_equal(res.valid_mask, ref.valid_mask)

    for arr in (ref.data, ref.weight_sum, ref.counts, ref.valid_mask, ref.subint_durations_s, ref.phase_centers):
        assert not arr.flags.writeable
        with pytest.raises(ValueError, match="WRITEABLE"):
            arr.setflags(write=True)


def test_validation_and_epoch_scale_errors() -> None:
    data = np.ones((20, 1, 1), dtype=np.float64)
    ts = _make_ts(data, 0.001, tstart_mjd=TimeEpoch(imjd=60000, smjd=10.0, time_scale="utc"))

    with pytest.raises(StructuralValidationError, match="DedispersedTimeSeries"):
        fold_product(np.ones((10, 1, 1)), 0.01, 8)  # type: ignore[arg-type]
    with pytest.raises(MetadataValidationError, match="period_s"):
        fold_product(ts, 0.0, 8)
    with pytest.raises(MetadataValidationError, match="p_dot"):
        fold_product(ts, 0.01, 8, p_dot=float("nan"))
    with pytest.raises(MetadataValidationError, match="n_bin"):
        fold_product(ts, 0.01, 1)
    with pytest.raises(MetadataValidationError, match="normalization"):
        fold_product(ts, 0.01, 8, normalization="bad")  # type: ignore[arg-type]
    with pytest.raises(MetadataConflictError, match="time scales"):
        fold_product(
            ts,
            0.01,
            8,
            reference_epoch=TimeEpoch(imjd=60000, smjd=10.0, time_scale="tai"),
        )
    with pytest.raises(ProcessingCompatibilityError, match="shorter than one full subintegration"):
        fold_product(ts, 0.01, 8, subint_duration_s=1.0, drop_incomplete_subint=True)
