"""Tests for persistent scientific analysis provenance in ASTRA v0.2."""

from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import astra
from app.config import Settings
from app.main import create_app
from app.storage.provenance import sha256_canonical
from tests.asgi_client import make_client


def _setup(tmp_path: Path) -> tuple[Any, Settings]:
    settings = Settings(data_root=tmp_path / "raw")
    return make_client(create_app(settings)), settings


def _upload(client: Any, arr: np.ndarray, load_options: dict[str, Any]) -> dict[str, Any]:
    buf = io.BytesIO()
    np.save(buf, arr)
    resp = client.post(
        "/api/v1/datasets",
        files={"file": ("sig.npy", buf.getvalue(), "application/octet-stream")},
        data={"load_options": json.dumps(load_options)},
    )
    assert resp.status_code == 201
    return resp.json()


def test_provenance_success_hashes_and_dataset_deletion(tmp_path: Path) -> None:
    client, settings = _setup(tmp_path)
    fs = 100.0
    sig = np.sin(2.0 * np.pi * 10.0 * np.arange(100) / fs)
    ds = _upload(client, sig, {"sampling_rate_hz": fs, "units": "V"})
    ds_id = ds["dataset_id"]

    fft_resp = client.post(f"/api/v1/datasets/{ds_id}/analysis/fft", json={"window": "hann"})
    assert fft_resp.status_code == 200
    fft_body = fft_resp.json()
    analysis_id = fft_body["analysis_id"]

    # Retrieve provenance record
    prov_resp = client.get(f"/api/v1/analyses/{analysis_id}")
    assert prov_resp.status_code == 200
    prov = prov_resp.json()

    assert prov["analysis_id"] == analysis_id
    assert prov["dataset_id"] == ds_id
    assert prov["dataset_sha256"] == ds["sha256"]
    assert prov["analysis_type"] == "fft"
    assert prov["engine_version"] == astra.__version__
    assert prov["status"] == "succeeded"
    assert prov["error"] is None
    assert prov["source_dataset_deleted"] is False
    assert prov["effective_parameters"]["n_fft"] == 100
    assert prov["effective_parameters"]["window"] == "hann"
    assert prov["effective_parameters"]["sampling_rate_hz"] == pytest.approx(fs)

    # Verify canonical result hash matches independently computed SHA-256
    canonical_result = {
        "analysis_type": "fft",
        "frequencies": fft_body["frequencies"],
        "amplitudes": fft_body["amplitudes"],
        "frequency_unit": fft_body["frequency_unit"],
        "amplitude_unit": fft_body["amplitude_unit"],
        "n_samples": fft_body["n_samples"],
        "n_fft": fft_body["n_fft"],
        "coherent_gain": fft_body["coherent_gain"],
        "frequency_resolution": fft_body["frequency_resolution"],
        "bin_spacing": fft_body["bin_spacing"],
    }
    assert prov["result_sha256"] == sha256_canonical(canonical_result)

    # Provenance record must NOT store full signal/frequency arrays
    raw_file = settings.analyses_dir / f"{analysis_id}.json"
    assert raw_file.is_file()
    raw_text = raw_file.read_text(encoding="utf-8")
    assert '"frequencies"' not in raw_text
    assert '"amplitudes"' not in raw_text

    # Delete source dataset -> provenance record is preserved & marked deleted
    del_resp = client.delete(f"/api/v1/datasets/{ds_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["analyses_updated"] == 1

    prov_after = client.get(f"/api/v1/analyses/{analysis_id}")
    assert prov_after.status_code == 200
    assert prov_after.json()["source_dataset_deleted"] is True
    assert prov_after.json()["dataset_sha256"] == ds["sha256"]
    assert prov_after.json()["result_sha256"] == prov["result_sha256"]


def test_provenance_records_failure_without_leaking_paths(tmp_path: Path) -> None:
    client, settings = _setup(tmp_path)
    bad = np.array([1.0, np.nan, 2.0, 3.0])
    ds = _upload(client, bad, {"sampling_rate_hz": 10.0, "nan_policy": "allow"})
    ds_id = ds["dataset_id"]

    resp = client.post(f"/api/v1/datasets/{ds_id}/analysis/fft", json={})
    assert resp.status_code == 422

    records = list(settings.analyses_dir.glob("*.json"))
    assert len(records) == 1
    data = json.loads(records[0].read_text(encoding="utf-8"))
    assert data["status"] == "failed"
    assert data["result_sha256"] is None
    assert data["dataset_sha256"] == ds["sha256"]
    assert data["error"]["code"] == "invalid_analysis_request"
    assert str(tmp_path) not in json.dumps(data["error"])


def test_unknown_and_corrupted_provenance_record(tmp_path: Path) -> None:
    client, settings = _setup(tmp_path)
    assert client.get("/api/v1/analyses/00000000-0000-0000-0000-000000000000").status_code == 404
    assert client.get("/api/v1/analyses/invalid-id").status_code == 404

    corrupt_id = "11111111-1111-1111-1111-111111111111"
    (settings.analyses_dir / f"{corrupt_id}.json").write_text("{not valid json", encoding="utf-8")
    corrupt_resp = client.get(f"/api/v1/analyses/{corrupt_id}")
    assert corrupt_resp.status_code == 500
    assert corrupt_resp.json()["error"]["code"] == "corrupted_analysis_record"
