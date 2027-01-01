"""Release-readiness tests for Host-header validation and cumulative storage quota."""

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
from tests.asgi_client import make_client


def _make_npy_bytes(n: int = 16) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.ones(n, dtype=np.float64))
    return buf.getvalue()


def _upload(client: Any, content: bytes, *, filename: str = "sig.npy", load_options: dict[str, Any] | None = None) -> Any:
    data = {"load_options": json.dumps(load_options)} if load_options else None
    return client.post(
        "/api/v1/datasets",
        files={"file": (filename, content, "application/octet-stream")},
        data=data,
    )


def test_trusted_host_middleware_allows_local_and_rejects_unexpected(tmp_path: Path) -> None:
    settings = Settings(data_root=tmp_path / "raw")
    client = make_client(create_app(settings))

    assert client.get("/api/v1/health", headers={"host": "127.0.0.1"}).status_code == 200
    assert client.get("/api/v1/health", headers={"host": "localhost"}).status_code == 200
    assert client.get("/api/v1/health", headers={"host": "127.0.0.1:8000"}).status_code == 200
    assert client.get("/api/v1/health", headers={"host": "evil.example.com"}).status_code == 400
    assert client.get("/api/v1/health", headers={"host": "attacker.local"}).status_code == 400


def test_custom_allowed_hosts_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ASTRA_DATA_ROOT", str(tmp_path / "raw"))
    monkeypatch.setenv("ASTRA_ALLOWED_HOSTS", "observatory.local,127.0.0.1")
    settings = Settings.from_env()
    assert settings.allowed_hosts == ("observatory.local", "127.0.0.1")

    client = make_client(create_app(settings))
    assert client.get("/api/v1/health", headers={"host": "observatory.local"}).status_code == 200
    assert client.get("/api/v1/health", headers={"host": "localhost"}).status_code == 400


def test_cumulative_storage_quota_exhaustion_failed_upload_and_delete_release(tmp_path: Path) -> None:
    payload = _make_npy_bytes(16)
    file_size = len(payload)
    # Allow exactly 2 files worth of storage
    settings = Settings(
        data_root=tmp_path / "raw",
        max_upload_bytes=file_size * 2,
        max_total_storage_bytes=file_size * 2,
    )
    app = create_app(settings)
    client = make_client(app)
    storage = app.state.dataset_service._storage

    # Failed upload (NaN rejected by loader) must NOT consume quota
    nan_buf = io.BytesIO()
    np.save(nan_buf, np.array([1.0, np.nan, 2.0, 3.0], dtype=np.float64))
    failed_resp = _upload(client, nan_buf.getvalue(), load_options={"sampling_rate_hz": 10.0})
    assert failed_resp.status_code == 422
    assert storage.total_upload_bytes() == 0

    r1 = _upload(client, payload, load_options={"sampling_rate_hz": 100.0})
    assert r1.status_code == 201
    r2 = _upload(client, payload, load_options={"sampling_rate_hz": 100.0})
    assert r2.status_code == 201
    assert storage.total_upload_bytes() == file_size * 2

    # Third upload exceeds cumulative quota -> HTTP 413
    r3 = _upload(client, payload, load_options={"sampling_rate_hz": 100.0})
    assert r3.status_code == 413
    assert r3.json()["error"]["code"] == "resource_limit_exceeded"
    assert storage.total_upload_bytes() == file_size * 2

    # Delete first dataset -> releases quota so next upload succeeds
    del_resp = client.delete(f"/api/v1/datasets/{r1.json()['dataset_id']}")
    assert del_resp.status_code == 200
    assert storage.total_upload_bytes() == file_size

    r4 = _upload(client, payload, load_options={"sampling_rate_hz": 100.0})
    assert r4.status_code == 201
    assert storage.total_upload_bytes() == file_size * 2


def test_cumulative_storage_quota_under_concurrent_uploads(tmp_path: Path) -> None:
    payload = _make_npy_bytes(16)
    file_size = len(payload)
    # Quota fits at most 3 of 8 concurrent uploads
    settings = Settings(
        data_root=tmp_path / "raw",
        max_upload_bytes=file_size * 3,
        max_total_storage_bytes=file_size * 3,
    )
    app = create_app(settings)
    client = make_client(app)
    storage = app.state.dataset_service._storage

    def _try_upload(_i: int) -> int:
        return _upload(client, payload, load_options={"sampling_rate_hz": 100.0}).status_code

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        codes = list(pool.map(_try_upload, range(8)))

    assert codes.count(201) == 3
    assert codes.count(413) == 5
    assert storage.total_upload_bytes() == file_size * 3
