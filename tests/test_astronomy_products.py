"""Unit tests for ASTRA v0.4 Stage 1 immutable processing result models."""

from __future__ import annotations

import numpy as np
import pytest

from astra.astronomy import (
    DEDISPERSED_CUBE_AXIS_NAMES,
    DEDISPERSED_TS_AXIS_NAMES,
    DEFAULT_DISPERSION_CONSTANT,
    FOLDED_4D_AXIS_NAMES,
    FOLDED_5D_AXIS_NAMES,
    DedispersedCube,
    DedispersedTimeSeries,
    FoldedProfile,
    FrequencyAxis,
    FrequencyOrder,
    MetadataValidationError,
    PolarizationMetadata,
    PolarizationType,
    ProcessingProvenance,
    StructuralValidationError,
    TimeAxis,
    TimeEpoch,
)


def _sample_prov() -> ProcessingProvenance:
    return ProcessingProvenance(
        operation="dedisperse",
        algorithm_version="0.4.0",
        created_at_utc="2027-01-01T00:00:00+00:00",
        source_observation_id="obs-1",
        source_sha256="abc123",
        effective_parameters={"dm": 2.64},
    )


def test_dedispersed_time_series_valid_and_immutable() -> None:
    src = np.ones((100, 1, 2), dtype=np.float64)
    ts = DedispersedTimeSeries(
        data=src,
        time_axis=TimeAxis(n_samples=100, tsamp_s=1e-4),
        dm_pc_cm3=2.64,
        ref_freq_mhz=1496.5,
        polarization=PolarizationMetadata(n_pol=2, pol_type=PolarizationType.DUAL_LIN),
        tstart_mjd=TimeEpoch(imjd=60000, smjd=100.0),  # time_scale stays None
        weight_sum=np.full(100, 512.0),
        valid_mask=np.ones(100, dtype=bool),
        provenance=_sample_prov(),
    )
    assert ts.shape == (100, 1, 2)
    assert ts.axis_names == DEDISPERSED_TS_AXIS_NAMES
    assert ts.dispersion_constant == DEFAULT_DISPERSION_CONSTANT
    assert ts.tstart_mjd is not None and ts.tstart_mjd.time_scale is None
    assert not ts.data.flags.writeable
    src[0, 0, 0] = 999.0
    assert ts.data[0, 0, 0] == 1.0
    with pytest.raises(ValueError):
        ts.data[0, 0, 0] = -1.0


def test_dedispersed_cube_preserves_descending_freq_and_rejects_subint_dep() -> None:
    data = np.zeros((50, 1, 1, 8), dtype=np.float32)
    freq_desc = FrequencyAxis(n_chan=8, fch1_mhz=1500.0, foff_mhz=-1.5)
    cube = DedispersedCube(
        data=data,
        time_axis=TimeAxis(n_samples=50, tsamp_s=1e-3),
        freq_axis=freq_desc,
        dm_pc_cm3=0.0,
        ref_freq_mhz=1500.0,
        polarization=PolarizationMetadata(n_pol=1),
        channel_weights=np.ones(8),
        valid_mask=np.ones(8, dtype=bool),
    )
    assert cube.shape == (50, 1, 1, 8)
    assert cube.axis_names == DEDISPERSED_CUBE_AXIS_NAMES
    assert cube.freq_axis.order == FrequencyOrder.DESCENDING
    assert not cube.data.flags.writeable

    # Subintegration-dependent frequency grid rejected in v0.4.0
    subint_freq = FrequencyAxis(n_chan=8, centers_mhz=np.ones((2, 8)) * 1400.0)
    with pytest.raises(MetadataValidationError, match="Subintegration-dependent"):
        DedispersedCube(
            data=data,
            time_axis=TimeAxis(n_samples=50, tsamp_s=1e-3),
            freq_axis=subint_freq,
            dm_pc_cm3=1.0,
            ref_freq_mhz=1400.0,
            polarization=PolarizationMetadata(n_pol=1),
        )


def test_folded_profile_4d_and_5d_with_nan_empty_bins() -> None:
    # 5D frequency-resolved with an empty NaN bin
    arr5 = np.ones((2, 1, 1, 4, 8), dtype=np.float64)
    arr5[0, 0, 0, 2, 7] = np.nan
    mask5 = np.ones((2, 1, 1, 4, 8), dtype=bool)
    mask5[0, 0, 0, 2, 7] = False
    prof5 = FoldedProfile(
        data=arr5,
        period_s=0.00575745,
        n_bin=8,
        subint_durations_s=np.array([10.0, 10.0]),
        normalization="mean",
        weight_sum=np.ones((2, 1, 1, 4, 8)),
        counts=np.ones((2, 1, 1, 4, 8), dtype=np.int64),
        valid_mask=mask5,
        phase_centers=(np.arange(8) + 0.5) / 8.0,
    )
    assert prof5.axis_names == FOLDED_5D_AXIS_NAMES
    assert np.isnan(prof5.data[0, 0, 0, 2, 7])
    assert bool(prof5.valid_mask[0, 0, 0, 2, 7]) is False

    # 4D frequency-scrunched
    prof4 = FoldedProfile(
        data=np.zeros((2, 1, 1, 16), dtype=np.float64),
        period_s=0.5,
        n_bin=16,
        normalization="sum",
    )
    assert prof4.axis_names == FOLDED_4D_AXIS_NAMES
    assert prof4.shape == (2, 1, 1, 16)


def test_product_validation_errors() -> None:
    pol1 = PolarizationMetadata(n_pol=1)

    # Empty data rejected
    with pytest.raises(StructuralValidationError, match="empty"):
        DedispersedTimeSeries(
            data=np.empty((0, 1, 1)),
            time_axis=TimeAxis(n_samples=1, tsamp_s=1e-3),
            dm_pc_cm3=1.0,
            ref_freq_mhz=1400.0,
            polarization=pol1,
        )

    # Missing tsamp_s rejected
    with pytest.raises(MetadataValidationError, match="tsamp_s"):
        DedispersedTimeSeries(
            data=np.ones((4, 1, 1)),
            time_axis=TimeAxis(n_samples=4, tsamp_s=None),
            dm_pc_cm3=1.0,
            ref_freq_mhz=1400.0,
            polarization=pol1,
        )

    # Negative period & invalid normalization rejected
    with pytest.raises(MetadataValidationError, match="period_s"):
        FoldedProfile(data=np.ones((1, 1, 1, 8)), period_s=-0.1, n_bin=8)
    with pytest.raises(MetadataValidationError, match="normalization"):
        FoldedProfile(
            data=np.ones((1, 1, 1, 8)),
            period_s=0.1,
            n_bin=8,
            normalization="invalid",  # type: ignore[arg-type]
        )

    # Mismatched weights/counts/mask shapes rejected
    with pytest.raises(StructuralValidationError, match="weight_sum"):
        FoldedProfile(
            data=np.ones((2, 1, 1, 8)),
            period_s=0.1,
            n_bin=8,
            weight_sum=np.ones((2, 1, 1, 4)),
        )
    with pytest.raises(StructuralValidationError, match="counts"):
        FoldedProfile(
            data=np.ones((2, 1, 1, 8)),
            period_s=0.1,
            n_bin=8,
            counts=np.ones((2, 1, 1, 8), dtype=np.float64),
        )
    with pytest.raises(StructuralValidationError, match="valid_mask"):
        FoldedProfile(
            data=np.ones((2, 1, 1, 8)),
            period_s=0.1,
            n_bin=8,
            valid_mask=np.ones((1, 1, 1, 8), dtype=bool),
        )


def _assert_truly_immutable(arr: np.ndarray, new_val: object) -> None:
    assert not arr.flags.writeable
    with pytest.raises(ValueError):
        arr.flat[0] = new_val
    with pytest.raises(ValueError, match="WRITEABLE"):
        arr.setflags(write=True)
    assert not arr.flags.writeable


def test_setflags_bypass_blocked_on_all_exposed_arrays() -> None:
    # DedispersedTimeSeries
    ts_data = np.ones((8, 1, 2), dtype=np.float64)
    ts_w = np.full(8, 2.0, dtype=np.float64)
    ts_m = np.ones(8, dtype=bool)
    ts = DedispersedTimeSeries(
        data=ts_data,
        time_axis=TimeAxis(n_samples=8, tsamp_s=1e-3),
        dm_pc_cm3=2.64,
        ref_freq_mhz=1496.5,
        polarization=PolarizationMetadata(n_pol=2),
        weight_sum=ts_w,
        valid_mask=ts_m,
    )
    ts_data[...] = 0.0
    ts_w[...] = 0.0
    ts_m[...] = False
    assert np.all(ts.data == 1.0)
    assert np.all(ts.weight_sum == 2.0)
    assert np.all(ts.valid_mask)
    _assert_truly_immutable(ts.data, -1.0)
    _assert_truly_immutable(ts.weight_sum, -1.0)
    _assert_truly_immutable(ts.valid_mask, False)

    # DedispersedCube (including explicit freq_axis.centers_mhz)
    cube_data = np.full((6, 1, 1, 4), 3.0, dtype=np.float32)
    cube_centers = np.array([1500.0, 1498.5, 1497.0, 1495.5], dtype=np.float64)
    cube_w = np.ones(4, dtype=np.float64)
    cube_m = np.ones(4, dtype=bool)
    cube = DedispersedCube(
        data=cube_data,
        time_axis=TimeAxis(n_samples=6, tsamp_s=1e-3),
        freq_axis=FrequencyAxis(n_chan=4, centers_mhz=cube_centers),
        dm_pc_cm3=1.0,
        ref_freq_mhz=1500.0,
        polarization=PolarizationMetadata(n_pol=1),
        channel_weights=cube_w,
        valid_mask=cube_m,
    )
    cube_data[...] = -9.0
    cube_centers[...] = 0.0
    cube_w[...] = 0.0
    cube_m[...] = False
    assert np.all(cube.data == 3.0)
    assert cube.freq_axis.centers_mhz is not None
    assert np.allclose(cube.freq_axis.centers_mhz, [1500.0, 1498.5, 1497.0, 1495.5])
    assert np.all(cube.channel_weights == 1.0)
    assert np.all(cube.valid_mask)
    _assert_truly_immutable(cube.data, -1.0)
    _assert_truly_immutable(cube.freq_axis.centers_mhz, 999.0)
    _assert_truly_immutable(cube.channel_weights, -1.0)
    _assert_truly_immutable(cube.valid_mask, False)

    # FoldedProfile (5D with NaN empty bin + all optional arrays)
    fp_data = np.ones((2, 1, 1, 4, 8), dtype=np.float64)
    fp_data[1, 0, 0, 3, 5] = np.nan
    fp_dur = np.array([10.0, 12.0], dtype=np.float64)
    fp_w = np.full((2, 1, 1, 4, 8), 5.0, dtype=np.float64)
    fp_c = np.full((2, 1, 1, 4, 8), 3, dtype=np.int64)
    fp_m = np.ones((2, 1, 1, 4, 8), dtype=bool)
    fp_m[1, 0, 0, 3, 5] = False
    fp_p = (np.arange(8) + 0.5) / 8.0
    fp_centers = np.array([1400.0, 1399.0, 1398.0, 1397.0], dtype=np.float64)
    fp = FoldedProfile(
        data=fp_data,
        period_s=0.05,
        n_bin=8,
        subint_durations_s=fp_dur,
        weight_sum=fp_w,
        counts=fp_c,
        valid_mask=fp_m,
        phase_centers=fp_p,
        freq_axis=FrequencyAxis(n_chan=4, centers_mhz=fp_centers),
    )
    fp_data[...] = 0.0
    fp_dur[...] = 1.0
    fp_w[...] = 0.0
    fp_c[...] = 0
    fp_m[...] = False
    fp_p[...] = 0.0
    fp_centers[...] = 0.0

    assert np.isnan(fp.data[1, 0, 0, 3, 5])
    assert bool(fp.valid_mask[1, 0, 0, 3, 5]) is False
    assert fp.data[0, 0, 0, 0, 0] == 1.0
    assert np.allclose(fp.subint_durations_s, [10.0, 12.0])
    assert np.all(fp.weight_sum == 5.0)
    assert np.all(fp.counts == 3)
    assert np.allclose(fp.phase_centers, (np.arange(8) + 0.5) / 8.0)
    assert fp.freq_axis is not None and fp.freq_axis.centers_mhz is not None
    assert np.allclose(fp.freq_axis.centers_mhz, [1400.0, 1399.0, 1398.0, 1397.0])

    _assert_truly_immutable(fp.data, 42.0)
    _assert_truly_immutable(fp.subint_durations_s, 99.0)
    _assert_truly_immutable(fp.weight_sum, 99.0)
    _assert_truly_immutable(fp.counts, 99)
    _assert_truly_immutable(fp.valid_mask, False)
    _assert_truly_immutable(fp.phase_centers, 0.9)
    _assert_truly_immutable(fp.freq_axis.centers_mhz, 999.0)


def test_bytes_backed_preserves_dtype_and_noncontiguous_layout() -> None:
    src = np.arange(24, dtype=">f4").reshape(4, 2, 3)[:, ::-1, :]
    assert not src.flags.c_contiguous
    ts = DedispersedTimeSeries(
        data=src,
        time_axis=TimeAxis(n_samples=4, tsamp_s=1e-3),
        dm_pc_cm3=0.5,
        ref_freq_mhz=1400.0,
        polarization=PolarizationMetadata(n_pol=3),
    )
    assert ts.data.dtype == np.dtype(">f4")
    assert ts.data.shape == (4, 2, 3)
    assert np.array_equal(ts.data, src)
    _assert_truly_immutable(ts.data, 0.0)
