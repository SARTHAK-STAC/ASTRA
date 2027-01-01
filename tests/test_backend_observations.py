"""Comprehensive tests for ASTRA v0.3 Stage 5 /api/v1/observations backend."""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy.io import fits

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from astra.astronomy.readers.sigproc import SIGPROC_HEADER_TYPES
from app.config import Settings
from app.main import create_app
from tests.asgi_client import make_client


def _pack_str(s: str) -> bytes:
    enc = s.encode("ascii")
    return struct.pack("<i", len(enc)) + enc


def _build_sigproc_bytes(
    *,
    n_time: int = 8,
    n_if: int = 1,
    n_chan: int = 4,
    nbits: int = 8,
    fch1: float = 1500.0,
    foff: float = -1.5,
) -> bytes:
    hdr_fields: dict[str, Any] = {
        "telescope_id": 6,
        "machine_id": 10,
        "data_type": 1,
        "source_name": "TEST_PULSAR",
        "fch1": fch1,
        "foff": foff,
        "nchans": n_chan,
        "nifs": n_if,
        "nbits": nbits,
        "tstart": 60000.5,
        "tsamp": 6.4e-5,
    }
    parts = [_pack_str("HEADER_START")]
    for k, v in hdr_fields.items():
        parts.append(_pack_str(k))
        ft = SIGPROC_HEADER_TYPES[k]
        if ft == "str":
            parts.append(_pack_str(str(v)))
        elif ft == "byte":
            parts.append(struct.pack("<b", int(v)))
        elif ft == "int":
            parts.append(struct.pack("<i", int(v)))
        else:
            parts.append(struct.pack("<d", float(v)))
    parts.append(_pack_str("HEADER_END"))
    payload = np.arange(n_time * n_if * n_chan, dtype=np.uint8).tobytes()
    return b"".join(parts) + payload


def _build_psrfits_search_bytes(
    *,
    n_subint: int = 2,
    nsblk: int = 4,
    n_pol: int = 2,
    n_chan: int = 3,
) -> bytes:
    raw = np.arange(n_subint * nsblk * n_pol * n_chan, dtype=np.uint8).reshape(
        n_subint, nsblk, n_pol, n_chan
    )
    pri = fits.Header()
    pri["FITSTYPE"] = "PSRFITS"
    pri["OBS_MODE"] = "SEARCH"
    pri["TELESCOP"] = "PARKES"
    pri["SRC_NAME"] = "J0437-4715"
    pri["STT_IMJD"] = 60000
    pri["STT_SMJD"] = 100
    pri["STT_OFFS"] = 0.0

    cols = fits.ColDefs(
        [
            fits.Column(name="DAT_FREQ", format=f"{n_chan}D", array=np.tile(np.linspace(1500.0, 1480.0, n_chan), (n_subint, 1))),
            fits.Column(name="DAT_WTS", format=f"{n_chan}E", array=np.ones((n_subint, n_chan), dtype=np.float32)),
            fits.Column(name="DAT_SCL", format=f"{n_pol * n_chan}E", array=np.full((n_subint, n_pol * n_chan), 2.0, dtype=np.float32)),
            fits.Column(name="DAT_OFFS", format=f"{n_pol * n_chan}E", array=np.full((n_subint, n_pol * n_chan), 1.0, dtype=np.float32)),
            fits.Column(name="DATA", format=f"{nsblk * n_pol * n_chan}B", dim=f"({n_chan},{n_pol},{nsblk})", array=raw),
        ]
    )
    subint = fits.BinTableHDU.from_columns(cols, name="SUBINT")
    subint.header["NCHAN"] = n_chan
    subint.header["NPOL"] = n_pol
    subint.header["NSBLK"] = nsblk
    subint.header["NBITS"] = 8
    subint.header["TBIN"] = 9.6e-5
    subint.header["POL_TYPE"] = "AABB"
    subint.header["ZERO_OFF"] = 0.0

    buf = io.BytesIO()
    fits.HDUList([fits.PrimaryHDU(header=pri), subint]).writeto(buf)
    return buf.getvalue()


def _build_client(tmp_path: Path, **overrides: int) -> tuple[Any, Settings]:
    settings = Settings(data_root=tmp_path / "raw", **overrides)
    return make_client(create_app(settings)), settings


def test_upload_sigproc_and_psrfits_metadata_diagnostics_provenance(tmp_path: Path) -> None:
    client, settings = _build_client(tmp_path)

    # 1. SIGPROC .fil upload (content-based detection even with generic extension!)
    fil_bytes = _build_sigproc_bytes(n_time=8, n_if=1, n_chan=4, nbits=8)
    r_fil = client.post(
        "/api/v1/observations",
        files={"file": ("obs.dat", fil_bytes, "application/octet-stream")},
    )
    assert r_fil.status_code == 201, r_fil.text
    fil_rec = r_fil.json()
    fil_id = fil_rec["observation_id"]
    assert fil_rec["data_format"] == "sigproc_fil"
    assert fil_rec["mode"] == "search"
    assert fil_rec["shape"] == [8, 1, 1, 4]
    assert fil_rec["tstart_mjd"]["time_scale"] is None  # never fabricates UTC
    assert fil_rec["sha256"] == hashlib.sha256(fil_bytes).hexdigest()

    # Metadata & diagnostics endpoints
    meta = client.get(f"/api/v1/observations/{fil_id}/metadata").json()
    assert meta["source_name"] == "TEST_PULSAR"
    diags = client.get(f"/api/v1/observations/{fil_id}/diagnostics").json()
    assert diags["count"] >= 1
    assert any(d["code"] == "missing_time_scale" for d in diags["diagnostics"])

    # 2. PSRFITS upload
    fits_bytes = _build_psrfits_search_bytes(n_subint=2, nsblk=4, n_pol=2, n_chan=3)
    r_fits = client.post(
        "/api/v1/observations",
        files={"file": ("parkes.fits", fits_bytes, "application/octet-stream")},
    )
    assert r_fits.status_code == 201, r_fits.text
    fits_rec = r_fits.json()
    fits_id = fits_rec["observation_id"]
    assert fits_rec["data_format"] == "psrfits"
    assert fits_rec["shape"] == [8, 1, 2, 3]
    assert fits_rec["n_pol"] == 2
    assert fits_rec["pol_type"] == "dual_lin"
    assert fits_rec["dispersion_measure"] is None  # missing DM stays null

    # Listing returns both observations
    listing = client.get("/api/v1/observations").json()
    assert listing["count"] == 2

    # Provenance before delete
    prov_before = client.get(f"/api/v1/observations/{fits_id}/provenance").json()
    assert prov_before["sha256"] == hashlib.sha256(fits_bytes).hexdigest()
    assert prov_before["source_observation_deleted"] is False
    assert str(tmp_path) not in str(prov_before)

    # Delete preserves provenance & marks source_observation_deleted=True
    del_resp = client.delete(f"/api/v1/observations/{fits_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["provenance_preserved"] is True
    assert client.get(f"/api/v1/observations/{fits_id}").status_code == 404
    assert client.delete(f"/api/v1/observations/{fits_id}").status_code == 404

    prov_after = client.get(f"/api/v1/observations/{fits_id}/provenance").json()
    assert prov_after["source_observation_deleted"] is True
    assert prov_after["sha256"] == prov_before["sha256"]
    assert not (settings.observations_files_dir / fits_rec["stored_filename"]).exists()


def test_observation_block_access_slices_and_bounds(tmp_path: Path) -> None:
    client, _ = _build_client(tmp_path, max_observation_block_elements=24)
    fits_bytes = _build_psrfits_search_bytes(n_subint=2, nsblk=4, n_pol=2, n_chan=3)
    obs_id = client.post(
        "/api/v1/observations",
        files={"file": ("obs.fits", fits_bytes, "application/octet-stream")},
    ).json()["observation_id"]

    # First block
    b0 = client.get(f"/api/v1/observations/{obs_id}/blocks", params={"start": 0, "count": 2})
    assert b0.status_code == 200
    assert b0.json()["shape"] == [2, 1, 2, 3]
    assert b0.json()["start_index"] == 0
    assert b0.json()["scale_applied"] is True

    # Middle block crossing SUBINT row boundary with channel + pol selection
    bm = client.get(
        f"/api/v1/observations/{obs_id}/blocks",
        params={"start": 2, "count": 4, "freq_start": 1, "freq_stop": 3, "pol": 1},
    )
    assert bm.status_code == 200
    assert bm.json()["shape"] == [4, 1, 1, 2]
    assert bm.json()["start_index"] == 2

    # Last block (clamped to remaining samples)
    bl = client.get(f"/api/v1/observations/{obs_id}/blocks", params={"start": 6, "count": 5})
    assert bl.status_code == 200
    assert bl.json()["shape"] == [2, 1, 2, 3]

    # Invalid start / freq / pol / oversized block
    assert client.get(f"/api/v1/observations/{obs_id}/blocks", params={"start": 99, "count": 1}).status_code == 422
    assert client.get(f"/api/v1/observations/{obs_id}/blocks", params={"start": 0, "count": 1, "freq_start": 2, "freq_stop": 5}).status_code == 422
    assert client.get(f"/api/v1/observations/{obs_id}/blocks", params={"start": 0, "count": 1, "pol": 5}).status_code == 422
    assert client.get(f"/api/v1/observations/{obs_id}/blocks", params={"start": 0, "count": 8}).status_code == 413


def test_observation_upload_rejections_cleanup_and_concurrency(tmp_path: Path) -> None:
    fil_bytes = _build_sigproc_bytes(n_time=4, n_if=1, n_chan=4, nbits=8)
    client, settings = _build_client(
        tmp_path,
        max_observation_upload_bytes=len(fil_bytes) * 2,
        max_observation_storage_bytes=len(fil_bytes) * 2,
    )

    # Unsupported content rejected & cleaned up
    bad = client.post(
        "/api/v1/observations",
        files={"file": ("fake.fil", b"NOT_A_REAL_FILTERBANK", "application/octet-stream")},
    )
    assert bad.status_code == 415
    assert list(settings.observations_files_dir.iterdir()) == []

    # Oversized upload rejected
    too_big = client.post(
        "/api/v1/observations",
        files={"file": ("big.fil", b"x" * (len(fil_bytes) * 3), "application/octet-stream")},
    )
    assert too_big.status_code == 413

    # Unknown observation ID / path traversal
    assert client.get("/api/v1/observations/00000000-0000-0000-0000-000000000000").status_code == 404
    assert client.get("/api/v1/observations/../../secret").status_code == 404

    # Concurrent uploads obey cumulative quota (fits 2 of 5)
    def _upload(_i: int) -> int:
        return client.post(
            "/api/v1/observations",
            files={"file": ("c.fil", fil_bytes, "application/octet-stream")},
        ).status_code

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        codes = list(pool.map(_upload, range(5)))

    assert codes.count(201) == 2
    assert codes.count(413) == 3
    assert list(settings.observations_files_dir.glob(".tmp_*")) == []


def test_upload_metadata_failure_cleans_up_provenance_and_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, settings = _build_client(tmp_path)
    app = client.app
    storage = app.state.observation_storage
    fil_bytes = _build_sigproc_bytes(n_time=4, n_if=1, n_chan=4, nbits=8)

    def _boom(_record: Any) -> None:
        raise RuntimeError("Simulated disk failure writing metadata")

    monkeypatch.setattr(storage, "save_metadata", _boom)

    with pytest.raises(RuntimeError, match="Simulated disk failure"):
        app.state.observation_service.upload_observation(filename="fail.fil", content=fil_bytes)

    assert list(settings.observations_files_dir.iterdir()) == []
    assert list(settings.observations_metadata_dir.iterdir()) == []
    assert list(settings.observations_provenance_dir.iterdir()) == []
    assert storage.total_storage_bytes() == 0


def test_block_serialized_response_bytes_limit(tmp_path: Path) -> None:
    # Allow plenty of elements, but strictly cap serialized JSON byte size
    fits_bytes = _build_psrfits_search_bytes(n_subint=2, nsblk=4, n_pol=2, n_chan=3)

    # First measure actual serialized response size for a small block (includes weights & valid_mask)
    probe_client, _ = _build_client(tmp_path / "probe", max_response_bytes=1024 * 1024)
    obs_id = probe_client.post(
        "/api/v1/observations",
        files={"file": ("obs.fits", fits_bytes, "application/octet-stream")},
    ).json()["observation_id"]
    ok_resp = probe_client.get(f"/api/v1/observations/{obs_id}/blocks", params={"start": 0, "count": 2})
    assert ok_resp.status_code == 200
    exact_size = len(ok_resp.content)

    # Boundary: exactly at limit succeeds
    exact_client, _ = _build_client(tmp_path / "exact", max_response_bytes=exact_size)
    obs_id_exact = exact_client.post(
        "/api/v1/observations",
        files={"file": ("obs.fits", fits_bytes, "application/octet-stream")},
    ).json()["observation_id"]
    assert exact_client.get(f"/api/v1/observations/{obs_id_exact}/blocks", params={"start": 0, "count": 2}).status_code == 200

    # One byte below serialized size -> HTTP 413
    tight_client, _ = _build_client(tmp_path / "tight", max_response_bytes=exact_size - 1)
    obs_id_tight = tight_client.post(
        "/api/v1/observations",
        files={"file": ("obs.fits", fits_bytes, "application/octet-stream")},
    ).json()["observation_id"]
    too_big = tight_client.get(f"/api/v1/observations/{obs_id_tight}/blocks", params={"start": 0, "count": 2})
    assert too_big.status_code == 413
    assert too_big.json()["error"]["code"] == "resource_limit_exceeded"

