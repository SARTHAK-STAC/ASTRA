"""Deterministic scientific validation tests for ASTRA v0.4 Stage 2 dedispersion."""

from __future__ import annotations

import math

import numpy as np
import pytest

from astra.astronomy import (
    DEDISPERSION_ALGORITHM_NAME,
    DEDISPERSION_ALGORITHM_VERSION,
    DEFAULT_DISPERSION_CONSTANT,
    DedispersedCube,
    DedispersedTimeSeries,
    FrequencyAxis,
    FrequencyOrder,
    MetadataValidationError,
    ObservationBlock,
    ObservationDataset,
    ObservationMode,
    PolarizationMetadata,
    ProcessingCompatibilityError,
    StructuralValidationError,
    TimeAxis,
    TimeEpoch,
    compute_dispersion_delays_s,
    compute_integer_shifts,
    dedisperse_array,
    dedisperse_observation,
)
from astra.astronomy.provenance import IngestionProvenance, SourceFileIdentity


def _inject_dispersed_pulse(
    n_time: int,
    freqs_mhz: np.ndarray,
    tsamp_s: float,
    dm: float,
    t0_index: int,
    *,
    n_if: int = 1,
    n_pol: int = 1,
    amplitude: float = 10.0,
    ref_freq_mhz: float | None = None,
) -> np.ndarray:
    """Create a synthetic 4D search-mode array containing a dispersed impulse."""
    data = np.zeros((n_time, n_if, n_pol, freqs_mhz.size), dtype=np.float64)
    shifts = compute_integer_shifts(freqs_mhz, dm, tsamp_s, ref_freq_mhz=ref_freq_mhz)
    for c, sh in enumerate(shifts):
        idx = t0_index + int(sh)
        if 0 <= idx < n_time:
            for i_if in range(n_if):
                for i_pol in range(n_pol):
                    data[idx, i_if, i_pol, c] = amplitude * (1.0 + 0.1 * i_if + 0.2 * i_pol)
    return data


def test_delay_and_shift_calculations() -> None:
    freqs = np.array([1500.0, 1400.0, 1300.0])
    dm = 10.0
    delays = compute_dispersion_delays_s(freqs, dm)
    expected = DEFAULT_DISPERSION_CONSTANT * dm * (1.0 / freqs**2 - 1.0 / 1500.0**2)
    assert np.allclose(delays, expected, rtol=0.0, atol=1e-15)
    assert delays[0] == 0.0
    assert delays[1] > 0.0 and delays[2] > delays[1]

    # Infinite reference frequency produces strictly positive absolute delays
    delays_inf = compute_dispersion_delays_s(freqs, dm, ref_freq_mhz=float("inf"))
    expected_inf = DEFAULT_DISPERSION_CONSTANT * dm / freqs**2
    assert np.allclose(delays_inf, expected_inf, rtol=0.0, atol=1e-15)

    # Explicit middle reference frequency produces negative, zero, and positive delays
    delays_mid = compute_dispersion_delays_s(freqs, dm, ref_freq_mhz=1400.0)
    assert delays_mid[0] < 0.0
    assert delays_mid[1] == 0.0
    assert delays_mid[2] > 0.0


@pytest.mark.parametrize("ascending", [True, False])
@pytest.mark.parametrize("tsamp_s", [1e-4, 5e-4])
def test_pulse_alignment_ascending_and_descending(ascending: bool, tsamp_s: float) -> None:
    n_time = 600
    freqs = np.linspace(1200.0, 1500.0, 16) if ascending else np.linspace(1500.0, 1200.0, 16)
    freq_axis = FrequencyAxis(n_chan=16, centers_mhz=freqs)
    dm = 5.0
    t0 = 100
    data = _inject_dispersed_pulse(n_time, freqs, tsamp_s, dm, t0, amplitude=8.0)

    shifts = compute_integer_shifts(freqs, dm, tsamp_s)
    expected_n_out = n_time - int(np.max(shifts))

    ts = dedisperse_array(data, freq_axis, tsamp_s, dm, output_mode="timeseries")
    assert isinstance(ts, DedispersedTimeSeries)
    assert ts.shape == (expected_n_out, 1, 1)
    assert int(np.argmax(ts.data[:, 0, 0])) == t0
    assert np.isclose(ts.data[t0, 0, 0], 8.0)
    assert ts.provenance is not None
    assert ts.provenance.effective_parameters["algorithm_name"] == DEDISPERSION_ALGORITHM_NAME
    assert ts.provenance.algorithm_version == DEDISPERSION_ALGORITHM_VERSION
    assert ts.provenance.effective_parameters["dispersion_constant"] == DEFAULT_DISPERSION_CONSTANT

    cube = dedisperse_array(data, freq_axis, tsamp_s, dm, output_mode="cube")
    assert isinstance(cube, DedispersedCube)
    assert cube.shape == (expected_n_out, 1, 1, 16)
    expected_order = FrequencyOrder.ASCENDING if ascending else FrequencyOrder.DESCENDING
    assert cube.freq_axis.order == expected_order
    # Every channel's pulse is now aligned at sample t0
    assert np.allclose(cube.data[t0, 0, 0, :], 8.0)


def test_negative_and_positive_shifts_explicit_mid_reference() -> None:
    freqs = np.linspace(1500.0, 1200.0, 8)
    freq_axis = FrequencyAxis(n_chan=8, centers_mhz=freqs)
    tsamp_s = 1e-4
    dm = 2.0
    ref_mid = float(freqs[3])
    shifts = compute_integer_shifts(freqs, dm, tsamp_s, ref_freq_mhz=ref_mid)
    assert np.min(shifts) < 0 and np.max(shifts) > 0

    t0 = 150
    n_time = 400
    data = _inject_dispersed_pulse(n_time, freqs, tsamp_s, dm, t0, ref_freq_mhz=ref_mid)
    ts = dedisperse_array(data, freq_axis, tsamp_s, dm, ref_freq_mhz=ref_mid)
    head_trim = int(-np.min(shifts))
    tail_trim = int(np.max(shifts))
    assert ts.shape[0] == n_time - head_trim - tail_trim
    assert ts.provenance is not None
    assert ts.provenance.effective_parameters["input_start_index"] == head_trim
    assert ts.provenance.effective_parameters["tail_trimmed_samples"] == tail_trim
    # Original t0 maps to t0 - head_trim in output
    assert int(np.argmax(ts.data[:, 0, 0])) == t0 - head_trim
    assert np.isclose(ts.data[t0 - head_trim, 0, 0], 10.0)


def test_infinite_reference_frequency_explicit() -> None:
    freqs = np.array([1500.0, 1400.0, 1300.0])
    freq_axis = FrequencyAxis(n_chan=3, centers_mhz=freqs)
    tsamp_s = 1e-3
    dm = 5.0
    shifts = compute_integer_shifts(freqs, dm, tsamp_s, ref_freq_mhz=float("inf"))
    assert np.all(shifts > 0)

    n_time = 200
    t0 = 10
    data = _inject_dispersed_pulse(
        n_time, freqs, tsamp_s, dm, t0, ref_freq_mhz=float("inf")
    )
    ts = dedisperse_array(data, freq_axis, tsamp_s, dm, ref_freq_mhz=float("inf"))
    assert math.isinf(ts.ref_freq_mhz) and ts.ref_freq_mhz > 0
    assert ts.provenance is not None
    assert ts.provenance.effective_parameters["ref_freq_convention"] == "infinite"
    assert int(np.argmax(ts.data[:, 0, 0])) == t0
    assert np.isclose(ts.data[t0, 0, 0], 10.0)


def test_zero_dm_identity_and_multi_if_pol() -> None:
    rng = np.random.default_rng(42)
    data = rng.standard_normal((50, 2, 3, 4))
    freq_axis = FrequencyAxis(n_chan=4, fch1_mhz=1500.0, foff_mhz=-1.0)

    cube = dedisperse_array(
        data, freq_axis, 1e-3, 0.0, output_mode="cube"
    )
    assert cube.shape == data.shape
    assert np.allclose(cube.data, data)

    ts = dedisperse_array(data, freq_axis, 1e-3, 0.0, output_mode="timeseries")
    assert ts.shape == (50, 2, 3)
    assert np.allclose(ts.data, np.mean(data, axis=3))


def test_weighted_reduction_and_invalid_or_zero_weight_channels() -> None:
    n_time = 100
    freqs = np.array([1500.0, 1450.0, 1400.0, 1350.0])
    freq_axis = FrequencyAxis(n_chan=4, centers_mhz=freqs)
    tsamp_s = 1e-3
    data = np.zeros((n_time, 1, 1, 4), dtype=np.float64)
    # Channel values at t=0: [2, 10, 1000 (masked), 9999 (zero weight)]
    data[:, 0, 0, 0] = 2.0
    data[:, 0, 0, 1] = 10.0
    data[:, 0, 0, 2] = 1000.0
    data[:, 0, 0, 3] = 9999.0

    weights = np.array([1.0, 3.0, 5.0, 0.0])
    mask = np.array([True, True, False, True])

    ts = dedisperse_array(
        data,
        freq_axis,
        tsamp_s,
        0.0,
        channel_weights=weights,
        valid_mask=mask,
    )
    # Weighted mean of ch0 (2, w=1) and ch1 (10, w=3) = (2 + 30) / 4 = 8.0
    assert np.allclose(ts.data[:, 0, 0], 8.0)
    assert np.allclose(ts.weight_sum[:, 0, 0], 4.0)
    assert np.all(ts.valid_mask)

    # All-zero weights produce NaN with valid_mask=False (never division by zero)
    ts_zero = dedisperse_array(
        data, freq_axis, tsamp_s, 0.0, channel_weights=np.zeros(4)
    )
    assert np.all(np.isnan(ts_zero.data))
    assert np.all(ts_zero.weight_sum == 0.0)
    assert not np.any(ts_zero.valid_mask)


def test_streaming_consistency_across_block_sizes() -> None:
    rng = np.random.default_rng(7)
    n_time = 250
    freqs = np.linspace(1500.0, 1300.0, 12)
    freq_axis = FrequencyAxis(n_chan=12, centers_mhz=freqs)
    tsamp_s = 2e-4
    dm = 3.5
    data = rng.standard_normal((n_time, 1, 2, 12)) + _inject_dispersed_pulse(
        n_time, freqs, tsamp_s, dm, 80, n_pol=2, amplitude=15.0
    )

    ref = dedisperse_array(data, freq_axis, tsamp_s, dm, block_size=1024)
    for bsize in (1, 7, 16, 64):
        res = dedisperse_array(data, freq_axis, tsamp_s, dm, block_size=bsize)
        assert res.shape == ref.shape
        assert np.array_equal(res.data, ref.data)
        assert np.array_equal(res.weight_sum, ref.weight_sum)
        assert np.array_equal(res.valid_mask, ref.valid_mask)


def test_returned_products_are_truly_immutable() -> None:
    freqs = np.linspace(1500.0, 1400.0, 4)
    freq_axis = FrequencyAxis(n_chan=4, centers_mhz=freqs)
    data = np.ones((40, 1, 1, 4), dtype=np.float64)
    ts = dedisperse_array(data, freq_axis, 1e-3, 1.0)
    assert not ts.data.flags.writeable
    with pytest.raises(ValueError, match="WRITEABLE"):
        ts.data.setflags(write=True)
    with pytest.raises(ValueError, match="WRITEABLE"):
        ts.weight_sum.setflags(write=True)
    with pytest.raises(ValueError, match="WRITEABLE"):
        ts.valid_mask.setflags(write=True)


def test_validation_errors() -> None:
    freqs = np.linspace(1500.0, 1400.0, 4)
    freq_axis = FrequencyAxis(n_chan=4, centers_mhz=freqs)
    data = np.ones((20, 1, 1, 4), dtype=np.float64)

    with pytest.raises(MetadataValidationError, match="dm_pc_cm3"):
        dedisperse_array(data, freq_axis, 1e-3, -1.0)
    with pytest.raises(MetadataValidationError, match="ref_freq_mhz"):
        dedisperse_array(data, freq_axis, 1e-3, 1.0, ref_freq_mhz=0.0)
    with pytest.raises(MetadataValidationError, match="ref_freq_mhz"):
        dedisperse_array(data, freq_axis, 1e-3, 1.0, ref_freq_mhz=float("nan"))
    with pytest.raises(MetadataValidationError, match="block_size"):
        dedisperse_array(data, freq_axis, 1e-3, 1.0, block_size=0)
    with pytest.raises(MetadataValidationError, match="block_size"):
        dedisperse_array(data, freq_axis, 1e-3, 1.0, block_size=True)
    with pytest.raises(StructuralValidationError, match="channel_weights"):
        dedisperse_array(data, freq_axis, 1e-3, 1.0, channel_weights=np.ones((2, 4)))
    with pytest.raises(ProcessingCompatibilityError, match="too short"):
        dedisperse_array(data, freq_axis, 1e-4, 50.0)


class _StubSearchReader:
    format_name = "stub"

    def __init__(self, data: np.ndarray, dataset: ObservationDataset, weights: np.ndarray | None = None) -> None:
        self._data = data
        self._dataset = dataset
        self._weights = weights
        self.calls: list[tuple[int, int, bool]] = []

    @classmethod
    def can_read(cls, path):  # noqa: ANN001
        return False

    def inspect(self) -> ObservationDataset:
        return self._dataset

    def read_block(
        self,
        *,
        start: int,
        count: int,
        apply_scaling: bool = True,
        apply_weights: bool = False,
        freq_slice=None,  # noqa: ANN001
        pol_indices=None,  # noqa: ANN001
    ) -> ObservationBlock:
        self.calls.append((start, count, apply_weights))
        return ObservationBlock(
            data=self._data[start : start + count],
            mode=ObservationMode.SEARCH,
            axis_names=("time", "if", "pol", "chan"),
            start_index=start,
            weights=self._weights,
        )

    def close(self) -> None:
        pass


def test_dedisperse_observation_streams_and_preserves_provenance() -> None:
    n_time = 200
    freqs = np.linspace(1500.0, 1400.0, 8)
    tsamp_s = 1e-4
    dm = 2.5
    t0 = 50
    data = _inject_dispersed_pulse(n_time, freqs, tsamp_s, dm, t0, amplitude=12.0)

    dataset = ObservationDataset(
        observation_id="obs-stub-1",
        data_format="stub",
        mode=ObservationMode.SEARCH,
        shape=data.shape,
        axis_names=("time", "if", "pol", "chan"),
        n_if=1,
        polarization=PolarizationMetadata(n_pol=1),
        freq_axis=FrequencyAxis(n_chan=8, centers_mhz=freqs),
        time_axis=TimeAxis(n_samples=n_time, tsamp_s=tsamp_s),
        tstart_mjd=TimeEpoch(imjd=60000, smjd=12.5),  # time_scale intentionally None
        channel_weights=np.ones(8, dtype=np.float64),
        provenance=IngestionProvenance(
            data_format="stub",
            parser_name="stub",
            parser_version="0.1",
            ingested_at_utc="2027-01-01T00:00:00+00:00",
            source_file=SourceFileIdentity(filename="stub.fil", size_bytes=1, sha256="deadbeef"),
        ),
    )
    reader = _StubSearchReader(data, dataset)
    res = dedisperse_observation(reader, dm, block_size=32)

    assert isinstance(res, DedispersedTimeSeries)
    assert len(reader.calls) > 1
    assert all(aw is False for _, _, aw in reader.calls)
    assert int(np.argmax(res.data[:, 0, 0])) == t0
    assert np.isclose(res.data[t0, 0, 0], 12.0)
    assert res.tstart_mjd is not None and res.tstart_mjd.time_scale is None
    assert res.provenance is not None
    assert res.provenance.source_observation_id == "obs-stub-1"
    assert res.provenance.source_sha256 == "deadbeef"


def test_dedisperse_observation_constant_2d_weights_vs_varying() -> None:
    n_time = 100
    freqs = np.linspace(1500.0, 1400.0, 4)
    data = np.ones((n_time, 1, 1, 4), dtype=np.float64)
    base_kwargs = dict(
        observation_id="obs-2d-w",
        data_format="stub",
        mode=ObservationMode.SEARCH,
        shape=data.shape,
        axis_names=("time", "if", "pol", "chan"),
        n_if=1,
        polarization=PolarizationMetadata(n_pol=1),
        freq_axis=FrequencyAxis(n_chan=4, centers_mhz=freqs),
        time_axis=TimeAxis(n_samples=n_time, tsamp_s=1e-3),
    )

    # Identical rows in 2D DAT_WTS collapse safely to static 1D weights
    w_const = np.tile(np.array([1.0, 2.0, 3.0, 4.0]), (5, 1))
    ds_const = ObservationDataset(**base_kwargs, channel_weights=w_const)
    res = dedisperse_observation(_StubSearchReader(data, ds_const), 0.0)
    assert np.allclose(res.data, 1.0)
    assert np.allclose(res.weight_sum, 10.0)

    # Genuinely time-varying 2D DAT_WTS must still be rejected
    w_vary = w_const.copy()
    w_vary[3, 0] = 9.0
    ds_vary = ObservationDataset(**base_kwargs, channel_weights=w_vary)
    with pytest.raises(StructuralValidationError, match="time-dependent"):
        dedisperse_observation(_StubSearchReader(data, ds_vary), 0.0)
