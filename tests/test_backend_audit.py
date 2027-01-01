"""Independent engineering audit tests for ASTRA v0.2 backend."""

from __future__ import annotations

import concurrent.futures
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

from app.config import Settings
from app.main import create_app
from app.storage.provenance import canonical_json_bytes, sha256_canonical
from tests.asgi_client import make_client


def _upload_npy(client: Any, arr: np.ndarray, fs: float = 1000.0) -> dict[str, Any]:
    buf = io.BytesIO()
    np.save(buf, arr)
    resp = client.post(
        "/api/v1/datasets",
        files={"file": ("audit.npy", buf.getvalue(), "application/octet-stream")},
        data={"load_options": json.dumps({"sampling_rate_hz": fs})},
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


def test_canonical_serialization_determinism_and_tamper_detection() -> None:
    obj_a = {"b": [1, 2, 3], "a": {"z": 1.5, "y": "Hz"}}
    obj_b = {"a": {"y": "Hz", "z": 1.5}, "b": [1, 2, 3]}
    assert canonical_json_bytes(obj_a) == canonical_json_bytes(obj_b)
    assert sha256_canonical(obj_a) == sha256_canonical(obj_b)

    tampered = {"a": {"y": "Hz", "z": 1.500001}, "b": [1, 2, 3]}
    assert sha256_canonical(tampered) != sha256_canonical(obj_a)

    with pytest.raises(ValueError):
        canonical_json_bytes({"bad": float("nan")})


def test_concurrent_uploads_analyses_and_no_partial_files(tmp_path: Path) -> None:
    settings = Settings(data_root=tmp_path / "raw")
    app = create_app(settings)
    client = make_client(app)

    sig = np.sin(2.0 * np.pi * 50.0 * np.arange(512) / 1000.0)

    def _upload_one(_i: int) -> str:
        return _upload_npy(client, sig, fs=1000.0)["dataset_id"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        dataset_ids = list(pool.map(_upload_one, range(6)))

    assert len(set(dataset_ids)) == 6
    assert client.get("/api/v1/datasets").json()["count"] == 6

    target_id = dataset_ids[0]

    def _analyze_one(idx: int) -> str:
        endpoint = "fft" if idx % 2 == 0 else "features"
        resp = client.post(f"/api/v1/datasets/{target_id}/analysis/{endpoint}", json={})
        assert resp.status_code == 200
        return resp.json()["analysis_id"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        analysis_ids = list(pool.map(_analyze_one, range(12)))

    assert len(set(analysis_ids)) == 12
    assert len(list(settings.analyses_dir.glob("*.json"))) == 12
    assert list(settings.uploads_dir.glob(".tmp_*")) == []
    assert list(settings.metadata_dir.glob(".tmp_*")) == []
    assert list(settings.analyses_dir.glob(".tmp_*")) == []


def test_analysis_and_delete_race_preserves_provenance(tmp_path: Path) -> None:
    settings = Settings(data_root=tmp_path / "raw")
    app = create_app(settings)
    client = make_client(app)

    sig = np.sin(2.0 * np.pi * 40.0 * np.arange(1024) / 1000.0)
    ds_id = _upload_npy(client, sig, fs=1000.0)["dataset_id"]

    def _run_fft() -> int:
        return client.post(f"/api/v1/datasets/{ds_id}/analysis/fft", json={}).status_code

    def _delete() -> int:
        return client.delete(f"/api/v1/datasets/{ds_id}").status_code

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_run_fft), pool.submit(_run_fft), pool.submit(_delete), pool.submit(_run_fft)]
        codes = [f.result() for f in futs]

    # Delete must succeed once; analyses either succeed (200) or see missing dataset (404)
    assert 200 in codes
    assert all(c in (200, 404, 422) for c in codes)

    # Dataset must be gone and every persisted provenance record must have valid JSON
    assert client.get(f"/api/v1/datasets/{ds_id}").status_code == 404
    for path in settings.analyses_dir.glob("*.json"):
        rec = json.loads(path.read_text(encoding="utf-8"))
        assert rec["dataset_id"] == ds_id
        assert rec["status"] in ("succeeded", "failed")


def test_restart_recovery_and_corrupted_dataset_metadata(tmp_path: Path) -> None:
    data_root = tmp_path / "raw"
    settings = Settings(data_root=data_root)
    client1 = make_client(create_app(settings))
    sig = np.cos(2.0 * np.pi * 25.0 * np.arange(256) / 500.0)
    ds = _upload_npy(client1, sig, fs=500.0)
    aid = client1.post(f"/api/v1/datasets/{ds['dataset_id']}/analysis/features", json={}).json()["analysis_id"]

    # Simulate process restart with brand new FastAPI app instance
    client2 = make_client(create_app(Settings(data_root=data_root)))
    assert client2.get(f"/api/v1/datasets/{ds['dataset_id']}").status_code == 200
    assert client2.get(f"/api/v1/analyses/{aid}").status_code == 200

    # Corrupt metadata file -> clean 500 error without leaking internal paths
    corrupt_id = "22222222-2222-2222-2222-222222222222"
    (settings.metadata_dir / f"{corrupt_id}.json").write_text("{corrupt", encoding="utf-8")
    corrupt_resp = client2.get(f"/api/v1/datasets/{corrupt_id}")
    assert corrupt_resp.status_code == 500
    assert corrupt_resp.json()["error"]["code"] == "corrupted_record"
    assert str(tmp_path) not in corrupt_resp.text


def test_security_malformed_json_nan_options_and_path_traversal(tmp_path: Path) -> None:
    settings = Settings(data_root=tmp_path / "raw", max_upload_bytes=512)
    client = make_client(create_app(settings))

    # Malformed load_options JSON
    bad_json = client.post(
        "/api/v1/datasets",
        files={"file": ("a.npy", b"abc", "application/octet-stream")},
        data={"load_options": "{bad"},
    )
    assert bad_json.status_code == 422

    # Non-standard JSON NaN constant rejected
    nan_json = client.post(
        "/api/v1/datasets",
        files={"file": ("a.npy", b"abc", "application/octet-stream")},
        data={"load_options": '{"sampling_rate_hz": NaN}'},
    )
    assert nan_json.status_code == 422

    # Bounded chunked upload rejection
    huge = client.post(
        "/api/v1/datasets",
        files={"file": ("big.npy", b"x" * 2048, "application/octet-stream")},
    )
    assert huge.status_code == 413
    assert list(settings.uploads_dir.iterdir()) == []

    # Path traversal across endpoints
    for route in (
        "/api/v1/datasets/../../etc/passwd",
        "/api/v1/datasets/..%2F..%2Fsecret/preview",
        "/api/v1/analyses/../../secret",
    ):
        assert client.get(route).status_code == 404
