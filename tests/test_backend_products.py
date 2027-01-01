"""Service and FastAPI route tests for ASTRA v0.4 Stage 5 Step 3 products API."""

from __future__ import annotations

import struct
import sys
import uuid
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings
from app.main import create_app
from astra.astronomy.readers.sigproc import SIGPROC_HEADER_TYPES
from tests.asgi_client import make_client


def _pack_str(s: str) -> bytes:
    enc = s.encode("ascii")
    return struct.pack("<i", len(enc)) + enc


def _build_f32_sigproc(
    *,
    n_time: int = 200,
    n_chan: int = 8,
    fch1: float = 1500.0,
    foff: float = -10.0,
    tsamp: float = 1e-3,
    tstart: float = 60000.5,
) -> bytes:
    hdr = bytearray(_pack_str("HEADER_START"))
    fields = {
        "telescope_id": 6,
        "machine_id": 10,
        "data_type": 1,
        "source_name": "SYNTH_PSR",
        "fch1": fch1,
        "foff": foff,
        "tstart": tstart,
        "tsamp": tsamp,
        "nchans": n_chan,
        "nifs": 1,
        "nbits": 32,
    }
    for key, val in fields.items():
        hdr.extend(_pack_str(key))
        kind = SIGPROC_HEADER_TYPES[key]
        if kind == "str":
            hdr.extend(_pack_str(str(val)))
        elif kind == "byte":
            hdr.extend(struct.pack("<b", int(val)))
        elif kind == "int":
            hdr.extend(struct.pack("<i", int(val)))
        else:
            hdr.extend(struct.pack("<d", float(val)))
    hdr.extend(_pack_str("HEADER_END"))
    # Deterministic float32 periodic-like signal
    t = np.arange(n_time, dtype=np.float32)[:, None]
    arr = np.broadcast_to((t % 20 == 0).astype(np.float32) * 5.0 + 1.0, (n_time, n_chan)).copy()
    return bytes(hdr) + arr.tobytes(order="C")


def _upload_obs(client: object, data: bytes, name: str = "synth.fil") -> dict:
    resp = client.post(  # type: ignore[attr-defined]
        "/api/v1/observations",
        files={"file": (name, data, "application/octet-stream")},
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


def test_end_to_end_dedisperse_fold_retrieve_and_delete(tmp_path: Path) -> None:
    app = create_app(Settings(data_root=tmp_path))
    client = make_client(app)

    obs = _upload_obs(client, _build_f32_sigproc(n_time=200, n_chan=8))
    obs_id = obs["observation_id"]

    # 1. Dedisperse -> timeseries (default float64)
    r_dd = client.post(
        f"/api/v1/observations/{obs_id}/processing/dedisperse",
        json={"dm_pc_cm3": 2.0, "output_mode": "timeseries"},
    )
    assert r_dd.status_code == 201, r_dd.text
    dd_meta = r_dd.json()
    dd_id = dd_meta["product_id"]
    assert dd_meta["product_type"] == "dedispersed_timeseries"
    assert dd_meta["dtype"] == "float64"
    assert dd_meta["source_observation_id"] == obs_id

    # 2. Dedisperse -> cube
    r_cube = client.post(
        f"/api/v1/observations/{obs_id}/processing/dedisperse",
        json={"dm_pc_cm3": 0.0, "output_mode": "cube", "ref_freq_mhz": "inf"},
    )
    assert r_cube.status_code == 201, r_cube.text
    cube_meta = r_cube.json()
    assert cube_meta["product_type"] == "dedispersed_cube"
    assert cube_meta["ref_freq_mhz"] == "inf"
    assert cube_meta["shape"] == [200, 1, 1, 8]

    # 3. Fold dedispersed timeseries with large n_bin to produce empty NaN bins -> JSON null
    r_fold = client.post(
        f"/api/v1/products/{dd_id}/fold",
        json={"period_s": 0.02, "n_bin": 40, "normalization": "mean"},
    )
    assert r_fold.status_code == 201, r_fold.text
    fold_meta = r_fold.json()
    fold_id = fold_meta["product_id"]
    assert fold_meta["product_type"] == "folded_profile"
    assert fold_meta["parent_product_id"] == dd_id
    assert fold_meta["shape"] == [1, 1, 1, 40]
    assert 0 < fold_meta["valid_bin_count"] < 40  # some bins hit, some empty (NaN -> null)

    # 4. Data slice serializes empty NaN bins as JSON null with valid_mask=False
    r_data = client.get(f"/api/v1/products/{fold_id}/data", params={"start": 0, "count": 1})
    assert r_data.status_code == 200, r_data.text
    payload = r_data.json()
    vals = payload["data"][0][0][0]
    mask = payload["valid_mask"][0][0][0]
    assert any(v is None for v in vals)
    assert all((v is None) == (not m) for v, m in zip(vals, mask))
    assert payload["counts"] is not None
    assert len(payload["phase_centers"]) == 40

    # 5. List, metadata & provenance lineage
    r_list = client.get("/api/v1/products", params={"source_observation_id": obs_id})
    assert r_list.status_code == 200 and r_list.json()["count"] == 3
    r_prov = client.get(f"/api/v1/products/{fold_id}/provenance")
    assert r_prov.status_code == 200
    prov = r_prov.json()
    assert prov["source_observation_id"] == obs_id
    assert prov["source_sha256"] == obs["sha256"]
    assert prov["parent_product_id"] == dd_id
    assert prov["parent_payload_sha256"] == dd_meta["payload_sha256"]

    # 6. Deleting source observation does NOT destroy derived products and updates derived deletion flag
    r_del_obs = client.delete(f"/api/v1/observations/{obs_id}")
    assert r_del_obs.status_code == 200
    assert client.get(f"/api/v1/products/{dd_id}").status_code == 200
    assert client.get(f"/api/v1/products/{fold_id}").status_code == 200
    assert client.get(f"/api/v1/products/{dd_id}/provenance").json()["source_observation_deleted"] is True
    assert client.get(f"/api/v1/products/{fold_id}/provenance").json()["source_observation_deleted"] is True

    # 7. Deleting parent dedispersed product retains child folded product & derives parent_product_deleted=True
    r_del_dd = client.delete(f"/api/v1/products/{dd_id}")
    assert r_del_dd.status_code == 200
    assert client.get(f"/api/v1/products/{fold_id}").status_code == 200
    assert client.get(f"/api/v1/products/{fold_id}/provenance").json()["parent_product_deleted"] is True

    # 8. Deleting folded product retains provenance with product_deleted=True
    r_del_fold = client.delete(f"/api/v1/products/{fold_id}")
    assert r_del_fold.status_code == 200
    assert client.get(f"/api/v1/products/{fold_id}").status_code == 404
    prov_after = client.get(f"/api/v1/products/{fold_id}/provenance")
    assert prov_after.status_code == 200
    assert prov_after.json()["product_deleted"] is True

    # 9. Malformed source_observation_id filter returns 422
    assert client.get("/api/v1/products", params={"source_observation_id": "not-a-uuid"}).status_code == 422


def test_limits_preflight_and_error_responses(tmp_path: Path) -> None:
    app = create_app(
        Settings(
            data_root=tmp_path,
            max_product_elements=500,
            max_fold_bins=32,
            max_product_response_elements=16,
        )
    )
    client = make_client(app)

    # Missing observation / product -> 404
    missing_id = str(uuid.uuid4())
    assert client.post(
        f"/api/v1/observations/{missing_id}/processing/dedisperse",
        json={"dm_pc_cm3": 1.0},
    ).status_code == 404
    assert client.get(f"/api/v1/products/{missing_id}").status_code == 404

    obs = _upload_obs(client, _build_f32_sigproc(n_time=200, n_chan=8))
    obs_id = obs["observation_id"]

    # Oversized cube output (200 * 8 = 1600 > 500) rejected BEFORE calling dedisperse_observation
    with patch("app.services.processing_service.dedisperse_observation") as mock_dd:
        r_big = client.post(
            f"/api/v1/observations/{obs_id}/processing/dedisperse",
            json={"dm_pc_cm3": 0.0, "output_mode": "cube"},
        )
        assert r_big.status_code == 413
        mock_dd.assert_not_called()

    # Valid timeseries succeeds
    r_dd = client.post(
        f"/api/v1/observations/{obs_id}/processing/dedisperse",
        json={"dm_pc_cm3": 0.0, "output_mode": "timeseries"},
    )
    assert r_dd.status_code == 201
    dd_id = r_dd.json()["product_id"]

    # Excessive n_bin > max_fold_bins (32) rejected BEFORE calling fold_product
    with patch("app.services.processing_service.fold_product") as mock_fp:
        r_nb = client.post(f"/api/v1/products/{dd_id}/fold", json={"period_s": 0.02, "n_bin": 64})
        assert r_nb.status_code == 413
        mock_fp.assert_not_called()

    # Valid fold succeeds, then folding a folded_profile is rejected (422)
    r_fold = client.post(f"/api/v1/products/{dd_id}/fold", json={"period_s": 0.02, "n_bin": 16})
    assert r_fold.status_code == 201
    fold_id = r_fold.json()["product_id"]
    r_bad_parent = client.post(f"/api/v1/products/{fold_id}/fold", json={"period_s": 0.02, "n_bin": 16})
    assert r_bad_parent.status_code == 422

    # Response element limit enforced on /data slice
    assert client.get(f"/api/v1/products/{dd_id}/data", params={"start": 0, "count": 50}).status_code == 413

    # Corrupted stored payload -> 500 corrupted_record
    payload_file = tmp_path / "products" / "payloads" / f"{dd_id}.npz"
    raw = bytearray(payload_file.read_bytes())
    raw[-1] ^= 0xFF
    payload_file.write_bytes(bytes(raw))
    r_corrupt = client.get(f"/api/v1/products/{dd_id}/data", params={"start": 0, "count": 4})
    assert r_corrupt.status_code == 500
    assert r_corrupt.json()["error"]["code"] == "corrupted_record"

    # Invalid JSON parameter -> 422
    assert client.post(
        f"/api/v1/observations/{obs_id}/processing/dedisperse",
        json={"dm_pc_cm3": -5.0},
    ).status_code == 422
