"""Functional, scientific, and security tests for ASTRA v0.2 analysis endpoints."""

from __future__ import annotations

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

from astra.signal import (
    compute_fft_spectrum,
    compute_psd_welch,
    compute_spectrogram,
    extract_features,
    find_spectral_peaks,
)

from app.config import Settings
from app.main import create_app
from tests.asgi_client import make_client


def _upload_npy(
    client: Any,
    arr: np.ndarray,
    *,
    filename: str = "signal.npy",
    load_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    buf = io.BytesIO()
    np.save(buf, arr)
    data = {"load_options": json.dumps(load_options)} if load_options else None
    resp = client.post(
        "/api/v1/datasets",
        files={"file": (filename, buf.getvalue(), "application/octet-stream")},
        data=data,
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


def _make_app_client(tmp_path: Path, **overrides: int) -> Any:
    settings = Settings(data_root=tmp_path / "raw", **overrides)
    return make_client(create_app(settings))


def test_analysis_endpoints_match_v01_engine_exactly(tmp_path: Path) -> None:
    client = _make_app_client(tmp_path)
    fs = 1000.0
    t = np.arange(2000) / fs
    sig = 1.5 * np.sin(2.0 * np.pi * 50.0 * t) + 0.8 * np.sin(2.0 * np.pi * 120.0 * t)
    ds_meta = _upload_npy(client, sig, load_options={"sampling_rate_hz": fs, "units": "V"})
    ds_id = ds_meta["dataset_id"]

    # Preview
    prev_resp = client.get(f"/api/v1/datasets/{ds_id}/preview", params={"offset": 10, "limit": 50})
    assert prev_resp.status_code == 200
    prev = prev_resp.json()
    assert prev["total_samples"] == 2000
    assert prev["returned_samples"] == 50
    assert prev["offset"] == 10
    assert prev["time_unit"] == "s"
    np.testing.assert_allclose(prev["samples"], sig[10:60])

    # FFT
    fft_resp = client.post(
        f"/api/v1/datasets/{ds_id}/analysis/fft",
        json={"window": "hann", "n_fft": 4096, "remove_mean": False},
    )
    assert fft_resp.status_code == 200
    fft_body = fft_resp.json()
    ref_fft = compute_fft_spectrum(sig, sampling_rate_hz=fs, window="hann", n_fft=4096, amplitude_unit="V")
    assert fft_body["frequency_unit"] == "Hz"
    assert fft_body["amplitude_unit"] == "V"
    assert fft_body["zero_padded"] is True
    assert fft_body["frequency_resolution"] == pytest.approx(ref_fft.frequency_resolution)
    assert fft_body["bin_spacing"] == pytest.approx(ref_fft.bin_spacing)
    np.testing.assert_allclose(fft_body["frequencies"], ref_fft.frequencies)
    np.testing.assert_allclose(fft_body["amplitudes"], ref_fft.amplitudes)

    # Peaks
    peaks_resp = client.post(
        f"/api/v1/datasets/{ds_id}/analysis/peaks",
        json={"window": "hann", "max_peaks": 2, "min_height": 0.1},
    )
    assert peaks_resp.status_code == 200
    peaks_body = peaks_resp.json()
    ref_spec = compute_fft_spectrum(sig, sampling_rate_hz=fs, window="hann", amplitude_unit="V")
    ref_peaks = find_spectral_peaks(ref_spec, max_peaks=2, min_height=0.1)
    assert peaks_body["peak_count"] == len(ref_peaks) == 2
    assert sorted(p["frequency"] for p in peaks_body["peaks"]) == pytest.approx(
        sorted(p.frequency for p in ref_peaks)
    )

    # Empty peak result when threshold exceeds all amplitudes
    empty_peaks = client.post(
        f"/api/v1/datasets/{ds_id}/analysis/peaks",
        json={"min_height": 1000.0},
    )
    assert empty_peaks.status_code == 200
    assert empty_peaks.json()["peak_count"] == 0
    assert empty_peaks.json()["peaks"] == []

    # Welch PSD
    welch_resp = client.post(
        f"/api/v1/datasets/{ds_id}/analysis/welch",
        json={"window": "hann", "nperseg": 512, "noverlap": 256},
    )
    assert welch_resp.status_code == 200
    welch_body = welch_resp.json()
    ref_welch = compute_psd_welch(sig, sampling_rate_hz=fs, window="hann", nperseg=512, noverlap=256, amplitude_unit="V")
    assert welch_body["psd_unit"] == ref_welch.psd_unit
    np.testing.assert_allclose(welch_body["frequencies"], ref_welch.frequencies)
    np.testing.assert_allclose(welch_body["psd"], ref_welch.psd)

    # STFT
    stft_resp = client.post(
        f"/api/v1/datasets/{ds_id}/analysis/stft",
        json={"window": "hann", "nperseg": 256, "noverlap": 128, "boundary": "zeros", "padded": True},
    )
    assert stft_resp.status_code == 200
    stft_body = stft_resp.json()
    ref_stft = compute_spectrogram(sig, sampling_rate_hz=fs, window="hann", nperseg=256, noverlap=128)
    assert stft_body["scaling"] == "spectrum"
    assert stft_body["shape"] == list(ref_stft.magnitude.shape)
    np.testing.assert_allclose(stft_body["frequencies"], ref_stft.frequencies)
    np.testing.assert_allclose(stft_body["times"], ref_stft.times)
    np.testing.assert_allclose(stft_body["magnitude"], ref_stft.magnitude)

    # Features
    feat_resp = client.post(
        f"/api/v1/datasets/{ds_id}/analysis/features",
        json={"window": "hann", "remove_mean": True, "exclude_dc": True},
    )
    assert feat_resp.status_code == 200
    feat_body = feat_resp.json()
    ref_feats = extract_features(sig, sampling_rate_hz=fs, window="hann", units="V").to_dict()
    for key, expected in ref_feats.items():
        if isinstance(expected, float):
            assert feat_body["features"][key] == pytest.approx(expected)
        else:
            assert feat_body["features"][key] == expected


def test_missing_sampling_rate_and_multichannel(tmp_path: Path) -> None:
    client = _make_app_client(tmp_path)
    arr = np.vstack(
        [
            np.sin(2.0 * np.pi * 0.1 * np.arange(128)),
            np.cos(2.0 * np.pi * 0.25 * np.arange(128)),
        ]
    )
    ds = _upload_npy(client, arr, load_options={"channel_names": ["ch_a", "ch_b"]})
    ds_id = ds["dataset_id"]

    # Sampling rate is None -> never fabricated
    prev = client.get(f"/api/v1/datasets/{ds_id}/preview", params={"channel": "ch_b", "limit": 16})
    assert prev.status_code == 200
    assert prev.json()["sampling_rate_hz"] is None
    assert prev.json()["time_unit"] == "samples"
    assert prev.json()["channel_name"] == "ch_b"

    fft_resp = client.post(f"/api/v1/datasets/{ds_id}/analysis/fft", json={"channel": "ch_b"})
    assert fft_resp.status_code == 200
    assert fft_resp.json()["frequency_unit"] == "cycles/sample"
    assert fft_resp.json()["sampling_rate_hz"] is None

    feat_resp = client.post(f"/api/v1/datasets/{ds_id}/analysis/features", json={"channel": 1})
    assert feat_resp.status_code == 200
    assert feat_resp.json()["features"]["duration_s"] is None
    assert feat_resp.json()["features"]["frequency_unit"] == "cycles/sample"

    # Invalid channel selection
    bad_ch = client.post(f"/api/v1/datasets/{ds_id}/analysis/fft", json={"channel": "missing"})
    assert bad_ch.status_code == 422


def test_resource_limits_and_nan_safety(tmp_path: Path) -> None:
    client = _make_app_client(
        tmp_path,
        max_preview_samples=50,
        max_fft_size=512,
        max_stft_cells=2000,
    )
    sig = np.sin(np.linspace(0, 10, 256))
    ds_id = _upload_npy(client, sig, load_options={"sampling_rate_hz": 100.0})["dataset_id"]

    assert client.get(f"/api/v1/datasets/{ds_id}/preview", params={"limit": 100}).status_code == 413
    assert client.post(f"/api/v1/datasets/{ds_id}/analysis/fft", json={"n_fft": 1024}).status_code == 413
    assert client.post(
        f"/api/v1/datasets/{ds_id}/analysis/stft",
        json={"nperseg": 128, "noverlap": 127},
    ).status_code == 413

    # Unknown dataset -> 404
    assert client.post("/api/v1/datasets/00000000-0000-0000-0000-000000000000/analysis/fft", json={}).status_code == 404

    # NaN allowed at upload: preview stays valid JSON, FFT fails cleanly with 422
    nan_sig = np.array([1.0, np.nan, 2.0, np.inf, 3.0, 4.0])
    nan_ds_id = _upload_npy(
        client,
        nan_sig,
        load_options={"sampling_rate_hz": 10.0, "nan_policy": "allow"},
    )["dataset_id"]

    nan_prev = client.get(f"/api/v1/datasets/{nan_ds_id}/preview", params={"limit": 10})
    assert nan_prev.status_code == 200
    assert nan_prev.json()["samples"][1] is None
    assert nan_prev.json()["non_finite_indices"] == [1, 3]

    nan_fft = client.post(f"/api/v1/datasets/{nan_ds_id}/analysis/fft", json={})
    assert nan_fft.status_code == 422
