"""Tests for the ASTRA scientific data loader (astra.ingestion.loader)."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from astra.ingestion import (
    DataFormatError,
    InvalidSignalDataError,
    SignalDataset,
    UnsupportedFormatError,
    load_signal,
)


def test_csv_requires_explicit_signal_columns(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame({"t": [0.0, 0.001, 0.002], "val": [1.0, 2.0, 3.0]}).to_csv(csv_path, index=False)

    with pytest.raises(DataFormatError, match="signal_columns"):
        load_signal(csv_path)


def test_csv_loads_signal_and_infers_uniform_sampling_rate(tmp_path: Path) -> None:
    fs = 500.0
    t = np.arange(500) / fs
    y = np.sin(2.0 * np.pi * 25.0 * t)
    csv_path = tmp_path / "wave.csv"
    pd.DataFrame({"time_s": t, "ch_a": y, "ch_b": 2.0 * y}).to_csv(csv_path, index=False)

    ds = load_signal(
        csv_path,
        signal_columns=["ch_a", "ch_b"],
        time_column="time_s",
        units="V",
    )

    assert ds.data_format == "csv"
    assert ds.num_channels == 2
    assert ds.num_samples == 500
    assert ds.sampling_rate_hz == pytest.approx(fs, rel=1e-9)
    assert ds.duration_s == pytest.approx(1.0, rel=1e-9)
    assert ds.units == "V"
    assert ds.channel_names == ("ch_a", "ch_b")
    assert not ds.samples.flags.writeable
    np.testing.assert_allclose(ds.select_channel("ch_a"), y)
    np.testing.assert_allclose(ds.select_channel(1), 2.0 * y)


def test_csv_without_time_or_fs_keeps_metadata_none(tmp_path: Path) -> None:
    csv_path = tmp_path / "no_fs.csv"
    pd.DataFrame({"sig": [0.1, 0.2, 0.3, 0.4]}).to_csv(csv_path, index=False)

    ds = load_signal(csv_path, signal_columns="sig")
    assert ds.sampling_rate_hz is None
    assert ds.duration_s is None
    assert ds.units is None


def test_npy_loads_and_preserves_multichannel_layout(tmp_path: Path) -> None:
    data = np.arange(20, dtype=np.float32).reshape(10, 2)  # (n_samples, n_channels)
    npy_path = tmp_path / "multi.npy"
    np.save(npy_path, data)

    ds = load_signal(
        npy_path,
        sampling_rate_hz=100.0,
        channel_axis=1,
        channel_names=("pol_x", "pol_y"),
    )

    assert ds.data_format == "npy"
    assert ds.num_channels == 2
    assert ds.num_samples == 10
    assert ds.duration_s == pytest.approx(0.1)
    assert ds.samples.shape == (2, 10)
    np.testing.assert_array_equal(ds.select_channel("pol_x"), data[:, 0])
    np.testing.assert_array_equal(ds.select_channel("pol_y"), data[:, 1])

    ch1 = ds.get_channel_dataset("pol_y")
    assert isinstance(ch1, SignalDataset)
    assert ch1.num_channels == 1
    assert ch1.channel_names == ("pol_y",)
    np.testing.assert_array_equal(ch1.samples, data[:, 1])


def test_npz_requires_key_when_multiple_arrays_exist(tmp_path: Path) -> None:
    npz_path = tmp_path / "multi.npz"
    np.savez(npz_path, a=np.ones(10), b=np.zeros(10))

    with pytest.raises(DataFormatError, match="multiple arrays"):
        load_signal(npz_path)

    ds = load_signal(npz_path, key="a", sampling_rate_hz=10.0)
    assert ds.data_format == "npz"
    assert ds.num_samples == 10
    np.testing.assert_array_equal(ds.samples, np.ones(10))


def test_npz_extracts_embedded_sampling_rate_and_units(tmp_path: Path) -> None:
    npz_path = tmp_path / "meta.npz"
    np.savez(
        npz_path,
        signal=np.sin(np.linspace(0, 1, 100)),
        sampling_rate_hz=np.array(1000.0),
        units=np.array("Jy"),
    )
    ds = load_signal(npz_path, key="signal")
    assert ds.sampling_rate_hz == pytest.approx(1000.0)
    assert ds.units == "Jy"


def test_hdf5_loading_and_ambiguous_dataset_error(tmp_path: Path) -> None:
    h5_path = tmp_path / "obs.h5"
    with h5py.File(h5_path, "w") as h5f:
        ds1 = h5f.create_dataset("ch0", data=np.linspace(-1, 1, 64))
        ds1.attrs["sampling_rate_hz"] = 256.0
        ds1.attrs["units"] = "mV"
        h5f.create_dataset("group/ch1", data=np.zeros(64))

    with pytest.raises(DataFormatError, match="multiple datasets"):
        load_signal(h5_path)

    ds = load_signal(h5_path, dataset_path="ch0")
    assert ds.data_format == "hdf5"
    assert ds.sampling_rate_hz == pytest.approx(256.0)
    assert ds.units == "mV"
    assert ds.num_samples == 64
    assert ds.duration_s == pytest.approx(64 / 256.0)


def test_fits_loading_and_header_extraction(tmp_path: Path) -> None:
    fits_path = tmp_path / "test_obs.fits"
    arr = np.cos(np.linspace(0, 4 * np.pi, 128))
    hdr = fits.Header()
    hdr["SRATE_HZ"] = 512.0
    hdr["BUNIT"] = "Jy"
    fits.PrimaryHDU(data=arr, header=hdr).writeto(fits_path)

    ds = load_signal(fits_path)
    assert ds.data_format == "fits"
    assert ds.sampling_rate_hz == pytest.approx(512.0)
    assert ds.units == "Jy"
    assert ds.num_samples == 128
    assert ds.duration_s == pytest.approx(128 / 512.0)
    np.testing.assert_allclose(ds.samples, arr)


def test_unsupported_format_and_missing_file(tmp_path: Path) -> None:
    txt_path = tmp_path / "signal.txt"
    txt_path.write_text("1 2 3\n", encoding="utf-8")

    with pytest.raises(UnsupportedFormatError, match="Unsupported file format"):
        load_signal(txt_path)

    with pytest.raises(FileNotFoundError):
        load_signal(tmp_path / "does_not_exist.npy")


def test_empty_invalid_dimensions_and_non_finite_values(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty.npy"
    np.save(empty_path, np.array([], dtype=np.float64))
    with pytest.raises(InvalidSignalDataError, match="empty"):
        load_signal(empty_path)

    arr3d_path = tmp_path / "cube.npy"
    np.save(arr3d_path, np.zeros((2, 3, 4)))
    with pytest.raises(InvalidSignalDataError, match="3D"):
        load_signal(arr3d_path)

    nan_path = tmp_path / "nan.npy"
    np.save(nan_path, np.array([1.0, np.nan, np.inf, 2.0]))
    with pytest.raises(InvalidSignalDataError, match="non-finite"):
        load_signal(nan_path)

    ds_allowed = load_signal(nan_path, nan_policy="allow")
    assert ds_allowed.metadata["data_quality"]["nan_count"] == 1
    assert ds_allowed.metadata["data_quality"]["inf_count"] == 1
    assert ds_allowed.metadata["data_quality"]["has_non_finite"] is True


def test_invalid_sampling_rates_rejected(tmp_path: Path) -> None:
    npy_path = tmp_path / "ok.npy"
    np.save(npy_path, np.ones(16))

    for bad_fs in (0.0, -100.0, np.nan, np.inf):
        with pytest.raises(InvalidSignalDataError, match="sampling_rate_hz"):
            load_signal(npy_path, sampling_rate_hz=bad_fs)


def test_original_array_is_not_mutated() -> None:
    original = np.array([1.0, 2.0, 3.0, 4.0])
    ds = SignalDataset.from_array(original, sampling_rate_hz=4.0)
    original[0] = 999.0
    assert ds.samples[0] == 1.0
    with pytest.raises(ValueError):
        ds.samples[0] = -5.0


def test_invalid_nan_policy_rejected_even_for_clean_data(tmp_path: Path) -> None:
    npy_path = tmp_path / "clean.npy"
    np.save(npy_path, np.array([1.0, 2.0, 3.0, 4.0]))

    for bad_policy in ("ignore", "drop", "", None, True):
        with pytest.raises(InvalidSignalDataError, match="nan_policy"):
            load_signal(npy_path, nan_policy=bad_policy)  # type: ignore[arg-type]
        with pytest.raises(InvalidSignalDataError, match="nan_policy"):
            SignalDataset.from_array([1.0, 2.0, 3.0], nan_policy=bad_policy)  # type: ignore[arg-type]


def test_time_column_high_rate_small_intervals_uniform_and_nonuniform(tmp_path: Path) -> None:
    # 1 GHz uniform sampling: dt = 1 ns (would be masked by a large absolute tolerance)
    dt_ns = 1e-9
    t_uniform = np.arange(100, dtype=np.float64) * dt_ns
    sig = np.sin(np.linspace(0.0, 2.0 * np.pi, 100))
    uniform_csv = tmp_path / "uniform_ghz.csv"
    pd.DataFrame({"time_s": t_uniform, "sig": sig}).to_csv(uniform_csv, index=False)

    ds = load_signal(uniform_csv, signal_columns="sig", time_column="time_s")
    assert ds.sampling_rate_hz == pytest.approx(1e9, rel=1e-6)

    # Nonuniform at nanosecond scale (one interval is 1.5 ns instead of 1.0 ns)
    t_nonuniform = t_uniform.copy()
    t_nonuniform[50:] += 0.5e-9
    nonuniform_csv = tmp_path / "nonuniform_ghz.csv"
    pd.DataFrame({"time_s": t_nonuniform, "sig": sig}).to_csv(nonuniform_csv, index=False)

    with pytest.raises(InvalidSignalDataError, match="not uniformly sampled"):
        load_signal(nonuniform_csv, signal_columns="sig", time_column="time_s")


def test_channel_selection_rejects_bool_float_and_negative_index() -> None:
    ds = SignalDataset.from_array(
        np.arange(12, dtype=np.float64).reshape(3, 4),
        sampling_rate_hz=4.0,
        channel_names=("a", "b", "c"),
    )

    for bad_selector in (True, False, 0.0, 1.5, -1, 3):
        with pytest.raises(InvalidSignalDataError):
            ds.select_channel(bad_selector)  # type: ignore[arg-type]
        with pytest.raises(InvalidSignalDataError):
            ds.get_channel_dataset(bad_selector)  # type: ignore[arg-type]


def test_channel_axis_and_channel_names_validation(tmp_path: Path) -> None:
    npy_path = tmp_path / "multi.npy"
    np.save(npy_path, np.ones((2, 5)))

    for bad_axis in (True, False, 0.5, 2, -1):
        with pytest.raises(InvalidSignalDataError, match="channel_axis"):
            load_signal(npy_path, channel_axis=bad_axis)  # type: ignore[arg-type]

    # Single string must not be silently iterated into characters ('c', 'h')
    with pytest.raises(InvalidSignalDataError, match="str/bytes"):
        load_signal(npy_path, channel_names="ch")  # type: ignore[arg-type]

    # Duplicate channel names must be rejected
    with pytest.raises(InvalidSignalDataError, match="unique"):
        load_signal(npy_path, channel_names=("dup", "dup"))


def test_signal_dataset_prevents_sample_and_metadata_mutation() -> None:
    ds = SignalDataset.from_array(
        np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        sampling_rate_hz=3.0,
        channel_names=("x", "y"),
        metadata={"nested": {"gain": 1.5}, "tags": ["a", "b"]},
    )

    # Re-enabling write access on a returned array only affects the caller's copy
    returned = ds.samples
    assert not returned.flags.writeable
    returned.setflags(write=True)
    returned[0, 0] = -999.0
    assert ds.samples[0, 0] == 1.0

    selected = ds.select_channel("x")
    selected.setflags(write=True)
    selected[0] = -888.0
    assert ds.samples[0, 0] == 1.0

    # Metadata mappings are frozen recursively
    with pytest.raises(TypeError):
        ds.metadata["new_key"] = 123  # type: ignore[index]
    with pytest.raises(TypeError):
        ds.metadata["nested"]["gain"] = 999.0  # type: ignore[index]
    assert isinstance(ds.metadata["tags"], tuple)


def test_signal_dataset_direct_construction_validates_invariants() -> None:
    arr = np.array([1.0, 2.0, 3.0, 4.0])

    with pytest.raises(InvalidSignalDataError, match="num_samples"):
        SignalDataset(
            samples=arr,
            sampling_rate_hz=4.0,
            num_samples=99,
            duration_s=1.0,
            num_channels=1,
            data_format="array",
        )

    with pytest.raises(InvalidSignalDataError, match="num_channels"):
        SignalDataset(
            samples=arr,
            sampling_rate_hz=4.0,
            num_samples=4,
            duration_s=1.0,
            num_channels=2,
            data_format="array",
        )

    with pytest.raises(InvalidSignalDataError, match="duration_s"):
        SignalDataset(
            samples=arr,
            sampling_rate_hz=4.0,
            num_samples=4,
            duration_s=5.0,
            num_channels=1,
            data_format="array",
        )

    with pytest.raises(InvalidSignalDataError, match="duration_s"):
        SignalDataset(
            samples=arr,
            sampling_rate_hz=None,
            num_samples=4,
            duration_s=1.0,
            num_channels=1,
            data_format="array",
        )


def test_sampling_rate_metadata_fallback_preserves_invalid_values(tmp_path: Path) -> None:
    h5_path = tmp_path / "fallback.h5"
    with h5py.File(h5_path, "w") as h5f:
        ds = h5f.create_dataset("sig", data=np.ones(16))
        ds.attrs["sampling_rate_hz"] = -50.0  # invalid
        ds.attrs["fs_hz"] = 250.0  # valid fallback

    loaded = load_signal(h5_path, dataset_path="sig")
    assert loaded.sampling_rate_hz == pytest.approx(250.0)
    diag = loaded.metadata["sampling_rate_diagnostics"]
    assert "sampling_rate_hz" in diag["invalid_fields"]
    assert diag["invalid_fields"]["sampling_rate_hz"]["value"] == -50.0
    assert diag["valid_fields"]["fs_hz"] == pytest.approx(250.0)


def test_sampling_rate_conflicts_detected_and_recorded(tmp_path: Path) -> None:
    # Conflicting embedded fields with no explicit override -> None, never silently chosen
    npz_conflict = tmp_path / "conflict.npz"
    np.savez(
        npz_conflict,
        signal=np.ones(16),
        sampling_rate_hz=np.array(100.0),
        fs_hz=np.array(200.0),
    )
    ds_conflict = load_signal(npz_conflict, key="signal")
    assert ds_conflict.sampling_rate_hz is None
    assert ds_conflict.duration_s is None
    assert ds_conflict.metadata["sampling_rate_diagnostics"]["conflict"] is True
    assert ds_conflict.metadata["sampling_rate_diagnostics"]["resolution"] == "unresolved_embedded_conflict"

    # Explicit override vs embedded metadata -> explicit preserved, conflict recorded
    ds_override = load_signal(npz_conflict, key="signal", sampling_rate_hz=500.0)
    assert ds_override.sampling_rate_hz == pytest.approx(500.0)
    assert ds_override.metadata["sampling_rate_diagnostics"]["conflict"] is True
    assert ds_override.metadata["sampling_rate_diagnostics"]["resolution"] == "explicit_override"

    npz_single = tmp_path / "single_fs.npz"
    np.savez(npz_single, signal=np.ones(16), sampling_rate_hz=np.array(100.0))
    ds_single_override = load_signal(npz_single, key="signal", sampling_rate_hz=400.0)
    assert ds_single_override.sampling_rate_hz == pytest.approx(400.0)
    diag = ds_single_override.metadata["sampling_rate_diagnostics"]
    assert diag["conflict"] is True
    assert diag["explicit_sampling_rate_hz"] == pytest.approx(400.0)
    assert diag["embedded_sampling_rate_hz"] == pytest.approx(100.0)


def test_fits_axis_order_and_2d_time_axis_interpretation(tmp_path: Path) -> None:
    # 2D FITS array with shape (n_samples=32, n_channels=2), so time is NumPy axis 0 -> FITS axis 2
    fits_ch_axis1 = tmp_path / "axis2_time.fits"
    arr = np.arange(64, dtype=np.float64).reshape(32, 2)
    hdr = fits.Header()
    hdr["CTYPE1"] = "CHANNEL"
    hdr["CTYPE2"] = "TIME"
    hdr["CUNIT2"] = "s"
    hdr["CDELT2"] = 0.005  # 200 Hz along FITS axis 2
    fits.PrimaryHDU(data=arr, header=hdr).writeto(fits_ch_axis1)

    ds = load_signal(fits_ch_axis1, channel_axis=1)
    assert ds.num_channels == 2
    assert ds.num_samples == 32
    assert ds.sampling_rate_hz == pytest.approx(200.0)
    assert ds.metadata["sampling_rate_diagnostics"]["time_fits_axis"] == 2

    # If CTYPE1='TIME' but channel_axis=1 maps FITS axis 1 to channels, do NOT infer from CDELT1
    fits_mismatch = tmp_path / "mismatch_axis.fits"
    hdr_bad = fits.Header()
    hdr_bad["CTYPE1"] = "TIME"
    hdr_bad["CUNIT1"] = "s"
    hdr_bad["CDELT1"] = 0.001
    fits.PrimaryHDU(data=arr, header=hdr_bad).writeto(fits_mismatch)

    ds_mismatch = load_signal(fits_mismatch, channel_axis=1)
    assert ds_mismatch.sampling_rate_hz is None
    assert "notes" in ds_mismatch.metadata["sampling_rate_diagnostics"]

    # Explicit sampling_rate_hz override is preserved and conflict is recorded
    fits_override = tmp_path / "override.fits"
    hdr_ov = fits.Header()
    hdr_ov["SRATE_HZ"] = 100.0
    fits.PrimaryHDU(data=np.ones(16), header=hdr_ov).writeto(fits_override)

    ds_ov = load_signal(fits_override, sampling_rate_hz=250.0)
    assert ds_ov.sampling_rate_hz == pytest.approx(250.0)
    assert ds_ov.metadata["sampling_rate_diagnostics"]["conflict"] is True
    assert ds_ov.metadata["sampling_rate_diagnostics"]["resolution"] == "explicit_override"
