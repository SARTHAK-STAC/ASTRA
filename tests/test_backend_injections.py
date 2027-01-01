"""API integration tests for ASTRA v0.5 synthetic pulsar injection & recovery."""

from __future__ import annotations

import struct
import sys
import uuid
from pathlib import Path

import numpy as np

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


def _build_noisy_sigproc(n_time: int = 1200, n_chan: int = 16) -> bytes:
    hdr = bytearray(_pack_str("HEADER_START"))
    fields = {
        "telescope_id": 6,
        "machine_id": 10,
        "data_type": 1,
        "source_name": "INJ_BG",
        "fch1": 1500.0,
        "foff": -10.0,
        "tstart": 60000.5,
        "tsamp": 1e-3,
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
    arr = np.random.default_rng(77).normal(0.0, 1.0, size=(n_time, n_chan)).astype(np.float32)
    return bytes(hdr) + arr.tobytes(order="C")


def test_injection_recovery_api_end_to_end(tmp_path: Path) -> None:
    app = create_app(Settings(data_root=tmp_path, max_fold_bins=128))
    client = make_client(app)

    r_obs = client.post(
        "/api/v1/observations",
        files={"file": ("bg.fil", _build_noisy_sigproc(), "application/octet-stream")},
    )
    assert r_obs.status_code == 201
    obs_id = r_obs.json()["observation_id"]

    # Inject strong dispersed Gaussian pulse
    r_inj = client.post(
        f"/api/v1/observations/{obs_id}/injections",
        json={
            "period_s": 0.05,
            "dm_pc_cm3": 3.0,
            "pulse_width": 0.04,
            "pulse_shape": "gaussian",
            "amplitude": 4.0,
            "phase0": 0.3,
            "seed": 42,
        },
    )
    assert r_inj.status_code == 201, r_inj.text
    inj = r_inj.json()
    inj_id = inj["injection_id"]
    assert inj["source_observation_id"] == obs_id
    assert client.get(f"/api/v1/injections/{inj_id}").status_code == 200

    # Recover
    r_rec = client.post(f"/api/v1/injections/{inj_id}/recover", json={"n_bin": 64})
    assert r_rec.status_code == 201, r_rec.text
    rec = r_rec.json()
    rec_id = rec["recovery_id"]
    assert rec["classification"] == "recovered"
    assert rec["metrics"]["profile_correlation"] > 0.9

    assert client.get(f"/api/v1/recoveries/{rec_id}").status_code == 200
    r_rep = client.get(f"/api/v1/recoveries/{rec_id}/report")
    assert r_rep.status_code == 200
    assert len(r_rep.json()["recovered_profile"]) == 64

    # Negative control (zero amplitude)
    r_neg = client.post(
        f"/api/v1/observations/{obs_id}/injections",
        json={"period_s": 0.05, "dm_pc_cm3": 1.0, "amplitude": 0.0},
    )
    assert r_neg.status_code == 201
    r_neg_rec = client.post(
        f"/api/v1/injections/{r_neg.json()['injection_id']}/recover",
        json={"n_bin": 64},
    )
    assert r_neg_rec.status_code == 201
    assert r_neg_rec.json()["classification"] == "negative_control"

    # Error handling: missing IDs (404), invalid params (422), excessive n_bin (413)
    assert client.get(f"/api/v1/injections/{uuid.uuid4()}").status_code == 404
    assert client.get(f"/api/v1/recoveries/{uuid.uuid4()}").status_code == 404
    assert client.post(
        f"/api/v1/observations/{obs_id}/injections",
        json={"period_s": -1.0, "dm_pc_cm3": 1.0, "amplitude": 1.0},
    ).status_code == 422
    assert client.post(
        f"/api/v1/injections/{inj_id}/recover",
        json={"n_bin": 512},
    ).status_code == 413


def test_injection_persists_across_backend_restart_and_detects_corruption(tmp_path: Path) -> None:
    # 1. Start app #1, upload obs, create injection
    obs_bytes = _build_noisy_sigproc()
    app1 = create_app(Settings(data_root=tmp_path, max_fold_bins=128))
    client1 = make_client(app1)
    r_obs = client1.post(
        "/api/v1/observations",
        files={"file": ("bg.fil", obs_bytes, "application/octet-stream")},
    )
    assert r_obs.status_code == 201
    obs_id = r_obs.json()["observation_id"]
    orig_sha = r_obs.json()["sha256"]

    r_inj = client1.post(
        f"/api/v1/observations/{obs_id}/injections",
        json={
            "period_s": 0.05,
            "dm_pc_cm3": 3.0,
            "pulse_width": 0.04,
            "pulse_shape": "gaussian",
            "amplitude": 4.0,
            "phase0": 0.3,
            "seed": 42,
        },
    )
    assert r_inj.status_code == 201
    inj_id = r_inj.json()["injection_id"]

    # 2. Simulate full backend restart: brand-new app instance on same storage root
    del client1, app1
    app2 = create_app(Settings(data_root=tmp_path, max_fold_bins=128))
    client2 = make_client(app2)

    # Retrieve injection & run recovery AFTER restart
    r_get = client2.get(f"/api/v1/injections/{inj_id}")
    assert r_get.status_code == 200
    assert r_get.json()["source_sha256"] == orig_sha

    r_rec = client2.post(f"/api/v1/injections/{inj_id}/recover", json={"n_bin": 64})
    assert r_rec.status_code == 201, r_rec.text
    rec = r_rec.json()
    assert rec["classification"] == "recovered"
    assert rec["metrics"]["profile_correlation"] > 0.9

    # Original observation SHA-256 unchanged
    obs_after = client2.get(f"/api/v1/observations/{obs_id}").json()
    assert obs_after["sha256"] == orig_sha

    # 3. Corrupted payload triggers 500 corrupted_record (not silent wrong data)
    pay_path = tmp_path / "injections" / "payloads" / f"{inj_id}.npz"
    raw = bytearray(pay_path.read_bytes())
    raw[-1] ^= 0xFF
    pay_path.write_bytes(bytes(raw))
    r_corrupt = client2.post(f"/api/v1/injections/{inj_id}/recover", json={"n_bin": 64})
    assert r_corrupt.status_code == 500
    assert r_corrupt.json()["error"]["code"] == "corrupted_record"

    # 4. Missing payload triggers 500 corrupted_record
    pay_path.unlink()
    r_missing = client2.post(f"/api/v1/injections/{inj_id}/recover", json={"n_bin": 64})
    assert r_missing.status_code == 500
    assert r_missing.json()["error"]["code"] == "corrupted_record"
