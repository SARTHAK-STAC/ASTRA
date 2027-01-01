"""Tests for ASTRA v0.2 backend health and dataset CRUD endpoints."""

from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings
from app.main import create_app
from tests.asgi_client import make_client


def _build_client(tmp_path: Path, **overrides: int) -> tuple[Any, Settings]:
    settings = Settings(data_root=tmp_path / "raw", **overrides)
    app = create_app(settings)
    return make_client(app), settings


def test_health_endpoint(tmp_path: Path) -> None:
    client, settings = _build_client(tmp_path)
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["engine_version"] == "0.1.0"
    assert ".fits" in body["supported_formats"]
    assert body["limits"]["max_fft_size"] == settings.max_fft_size


def test_upload_list_get_delete_npy_dataset(tmp_path: Path) -> None:
    client, settings = _build_client(tmp_path)
    fs = 1000.0
    arr = np.sin(2.0 * np.pi * 50.0 * np.arange(500) / fs)
    buf = io.BytesIO()
    np.save(buf, arr)
    payload = buf.getvalue()

    resp = client.post(
        "/api/v1/datasets",
        files={"file": ("tone.npy", payload, "application/octet-stream")},
        data={"load_options": json.dumps({"sampling_rate_hz": fs, "units": "V"})},
    )
    assert resp.status_code == 201
    created = resp.json()
    ds_id = created["dataset_id"]
    assert created["data_format"] == "npy"
    assert created["num_samples"] == 500
    assert created["num_channels"] == 1
    assert created["sampling_rate_hz"] == pytest.approx(fs)
    assert created["duration_s"] == pytest.approx(0.5)
    assert created["units"] == "V"
    assert created["sha256"] == hashlib.sha256(payload).hexdigest()

    list_resp = client.get("/api/v1/datasets")
    assert list_resp.status_code == 200
    assert list_resp.json()["count"] == 1

    get_resp = client.get(f"/api/v1/datasets/{ds_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["dataset_id"] == ds_id

    del_resp = client.delete(f"/api/v1/datasets/{ds_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True
    assert not (settings.uploads_dir / created["stored_filename"]).exists()
    assert not (settings.metadata_dir / f"{ds_id}.json").exists()

    assert client.get(f"/api/v1/datasets/{ds_id}").status_code == 404


def test_upload_csv_npz_hdf5_fits(tmp_path: Path) -> None:
    client, _ = _build_client(tmp_path)
    t = np.arange(100) / 100.0
    y = np.cos(2.0 * np.pi * 10.0 * t)

    # CSV (explicit signal_columns required)
    csv_buf = io.StringIO()
    pd.DataFrame({"time_s": t, "sig": y}).to_csv(csv_buf, index=False)
    csv_bytes = csv_buf.getvalue().encode("utf-8")

    bad_csv = client.post(
        "/api/v1/datasets",
        files={"file": ("sig.csv", csv_bytes, "text/csv")},
    )
    assert bad_csv.status_code == 422

    ok_csv = client.post(
        "/api/v1/datasets",
        files={"file": ("sig.csv", csv_bytes, "text/csv")},
        data={"load_options": json.dumps({"signal_columns": ["sig"], "time_column": "time_s"})},
    )
    assert ok_csv.status_code == 201
    assert ok_csv.json()["sampling_rate_hz"] == pytest.approx(100.0)

    # NPZ
    npz_buf = io.BytesIO()
    np.savez(npz_buf, signal=y, sampling_rate_hz=np.array(100.0), units=np.array("Jy"))
    ok_npz = client.post(
        "/api/v1/datasets",
        files={"file": ("sig.npz", npz_buf.getvalue(), "application/octet-stream")},
        data={"load_options": json.dumps({"key": "signal"})},
    )
    assert ok_npz.status_code == 201
    assert ok_npz.json()["units"] == "Jy"

    # HDF5
    h5_path = tmp_path / "sample.h5"
    with h5py.File(h5_path, "w") as h5f:
        ds = h5f.create_dataset("signal", data=y)
        ds.attrs["sampling_rate_hz"] = 100.0
    ok_h5 = client.post(
        "/api/v1/datasets",
        files={"file": ("sig.h5", h5_path.read_bytes(), "application/octet-stream")},
        data={"load_options": json.dumps({"dataset_path": "signal"})},
    )
    assert ok_h5.status_code == 201
    assert ok_h5.json()["data_format"] == "hdf5"

    # FITS
    fits_path = tmp_path / "sample.fits"
    hdr = fits.Header()
    hdr["SRATE_HZ"] = 100.0
    hdr["BUNIT"] = "mJy"
    fits.PrimaryHDU(data=y, header=hdr).writeto(fits_path)
    ok_fits = client.post(
        "/api/v1/datasets",
        files={"file": ("sig.fits", fits_path.read_bytes(), "application/octet-stream")},
    )
    assert ok_fits.status_code == 201
    assert ok_fits.json()["units"] == "mJy"


def test_upload_rejections_and_limits(tmp_path: Path) -> None:
    client, _ = _build_client(tmp_path, max_upload_bytes=1024)

    # Unsupported extension
    bad_ext = client.post(
        "/api/v1/datasets",
        files={"file": ("notes.txt", b"1 2 3", "text/plain")},
    )
    assert bad_ext.status_code == 415

    # Empty file
    empty = client.post(
        "/api/v1/datasets",
        files={"file": ("empty.npy", b"", "application/octet-stream")},
    )
    assert empty.status_code == 422

    # Oversized upload
    too_big = client.post(
        "/api/v1/datasets",
        files={"file": ("big.npy", b"x" * 2048, "application/octet-stream")},
    )
    assert too_big.status_code == 413

    # Unknown dataset / invalid UUID path traversal
    assert client.get("/api/v1/datasets/not-a-uuid").status_code == 404
    assert client.get("/api/v1/datasets/../../secret").status_code == 404
