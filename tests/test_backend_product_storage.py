"""Unit tests for ASTRA v0.4 Stage 5 Step 2 schemas and ProductStorage."""

from __future__ import annotations

import concurrent.futures
import math
import sys
import uuid
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from pydantic import ValidationError

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings
from app.errors import (
    CorruptedRecordError,
    InvalidAnalysisRequestError,
    ProductNotFoundError,
    ResourceConflictError,
    ResourceLimitExceededError,
)
from app.schemas.products import DedisperseRequest, FoldRequest
from app.storage.products import ProductStorage
from astra.astronomy import (
    DedispersedCube,
    DedispersedTimeSeries,
    FoldedProfile,
    FrequencyAxis,
    PolarizationMetadata,
    ProcessingProvenance,
    TimeAxis,
    TimeEpoch,
)


def _make_storage(tmp_path: Path, **overrides: object) -> ProductStorage:
    settings = Settings(data_root=tmp_path, **overrides)  # type: ignore[arg-type]
    return ProductStorage(settings)


def _sample_ts(*, ref_freq: float = 1500.0) -> DedispersedTimeSeries:
    return DedispersedTimeSeries(
        data=np.arange(12, dtype=np.float64).reshape(6, 1, 2),
        time_axis=TimeAxis(n_samples=6, tsamp_s=1e-3),
        dm_pc_cm3=2.64,
        ref_freq_mhz=ref_freq,
        polarization=PolarizationMetadata(n_pol=2),
        tstart_mjd=TimeEpoch(imjd=60000, smjd=10.5),
        weight_sum=np.full((6, 1, 2), 4.0, dtype=np.float64),
        valid_mask=np.ones((6, 1, 2), dtype=bool),
        data_units="arb",
        provenance=ProcessingProvenance(
            operation="dedisperse",
            algorithm_version="0.4.0",
            created_at_utc="2027-01-01T00:00:00+00:00",
            source_observation_id=str(uuid.uuid4()),
            source_sha256="deadbeef",
            effective_parameters={"dm_pc_cm3": 2.64},
        ),
    )


def _sample_cube() -> DedispersedCube:
    freqs = np.array([1500.0, 1499.0, 1498.0, 1497.0], dtype=np.float64)
    return DedispersedCube(
        data=np.linspace(0.0, 1.0, 24, dtype=np.float32).reshape(6, 1, 1, 4),
        time_axis=TimeAxis(n_samples=6, tsamp_s=1e-4),
        freq_axis=FrequencyAxis(n_chan=4, centers_mhz=freqs),
        dm_pc_cm3=1.5,
        ref_freq_mhz=1500.0,
        polarization=PolarizationMetadata(n_pol=1),
        channel_weights=np.array([1.0, 2.0, 0.0, 4.0], dtype=np.float64),
        valid_mask=np.array([True, True, False, True], dtype=bool),
        data_units="Jy",
    )


def _sample_fold() -> FoldedProfile:
    arr = np.ones((2, 1, 1, 8), dtype=np.float64)
    arr[1, 0, 0, 7] = np.nan
    mask = np.ones((2, 1, 1, 8), dtype=bool)
    mask[1, 0, 0, 7] = False
    return FoldedProfile(
        data=arr,
        period_s=0.05,
        n_bin=8,
        p_dot=1e-15,
        reference_epoch=TimeEpoch(imjd=60000, smjd=10.5),
        subint_durations_s=np.array([10.0, 10.0], dtype=np.float64),
        normalization="mean",
        weight_sum=np.full((2, 1, 1, 8), 3.0, dtype=np.float64),
        counts=np.full((2, 1, 1, 8), 5, dtype=np.int64),
        valid_mask=mask,
        dm_pc_cm3=2.64,
        phase_centers=(np.arange(8) + 0.5) / 8.0,
    )


def test_schema_validation_strictness() -> None:
    req = DedisperseRequest(dm_pc_cm3=2.64, ref_freq_mhz="inf")
    assert req.output_dtype == "float64"
    assert req.ref_freq_mhz == "inf"

    with pytest.raises(ValidationError):
        DedisperseRequest(dm_pc_cm3=True)  # bool rejected
    with pytest.raises(ValidationError):
        DedisperseRequest(dm_pc_cm3=float("nan"))
    with pytest.raises(ValidationError):
        DedisperseRequest(dm_pc_cm3=-1.0)
    with pytest.raises(ValidationError):
        DedisperseRequest(dm_pc_cm3=1.0, extra_field=1)  # extra rejected
    with pytest.raises(ValidationError):
        FoldRequest(period_s=0.0, n_bin=64)
    with pytest.raises(ValidationError):
        FoldRequest(period_s=0.01, n_bin=True)
    with pytest.raises(ValidationError):
        FoldRequest(period_s=0.01, n_bin=1)
    with pytest.raises(ValidationError):
        FoldRequest(period_s=0.01, n_bin=16, p_dot=float("inf"))


def test_roundtrip_all_product_types_and_immutability(tmp_path: Path) -> None:
    storage = _make_storage(tmp_path)

    # 1. DedispersedTimeSeries (including explicit +inf ref_freq)
    ts = _sample_ts(ref_freq=float("inf"))
    rec_ts = storage.save_product(ts)
    assert rec_ts.ref_freq_mhz == "inf"
    loaded_ts, _ = storage.load_product(rec_ts.product_id)
    assert isinstance(loaded_ts, DedispersedTimeSeries)
    assert math.isinf(loaded_ts.ref_freq_mhz)
    assert loaded_ts.data.dtype == np.float64
    assert np.array_equal(loaded_ts.data, ts.data)
    assert not loaded_ts.data.flags.writeable
    with pytest.raises(ValueError, match="WRITEABLE"):
        loaded_ts.data.setflags(write=True)

    # 2. DedispersedCube (float32 + descending explicit centers)
    cube = _sample_cube()
    rec_cube = storage.save_product(cube)
    loaded_cube, _ = storage.load_product(rec_cube.product_id)
    assert isinstance(loaded_cube, DedispersedCube)
    assert loaded_cube.data.dtype == np.float32
    assert np.array_equal(loaded_cube.data, cube.data)
    assert np.array_equal(loaded_cube.freq_axis.centers_mhz, cube.freq_axis.centers_mhz)
    assert np.array_equal(loaded_cube.channel_weights, cube.channel_weights)
    assert not loaded_cube.data.flags.writeable

    # 3. FoldedProfile (NaN empty bin preserved + counts + valid_mask)
    fold = _sample_fold()
    rec_fold = storage.save_product(
        fold,
        parent_product_id=rec_ts.product_id,
        parent_payload_sha256=rec_ts.payload_sha256,
    )
    loaded_fold, _ = storage.load_product(rec_fold.product_id)
    assert isinstance(loaded_fold, FoldedProfile)
    assert np.array_equal(loaded_fold.data, fold.data, equal_nan=True)
    assert np.isnan(loaded_fold.data[1, 0, 0, 7])
    assert bool(loaded_fold.valid_mask[1, 0, 0, 7]) is False
    assert np.array_equal(loaded_fold.counts, fold.counts)
    assert not loaded_fold.data.flags.writeable
    prov = storage.get_provenance(rec_fold.product_id)
    assert prov.parent_product_id == rec_ts.product_id
    assert prov.parent_payload_sha256 == rec_ts.payload_sha256


def test_tamper_detection_and_path_traversal(tmp_path: Path) -> None:
    storage = _make_storage(tmp_path)
    rec = storage.save_product(_sample_ts())

    # Path traversal rejected as not found
    with pytest.raises(ProductNotFoundError):
        storage.load_product("../../etc/passwd")

    # Tampered payload fails SHA-256 verification
    payload_file = tmp_path / "products" / "payloads" / rec.stored_filename
    data = bytearray(payload_file.read_bytes())
    data[-1] ^= 0xFF
    payload_file.write_bytes(bytes(data))
    with pytest.raises(CorruptedRecordError, match="SHA-256 mismatch"):
        storage.load_product(rec.product_id)


def test_quota_product_count_and_atomic_rollback(tmp_path: Path) -> None:
    # Product count limit
    s_count = _make_storage(tmp_path / "c", max_stored_products=1)
    s_count.save_product(_sample_ts())
    with pytest.raises(ResourceLimitExceededError, match="Maximum stored product count"):
        s_count.save_product(_sample_ts())

    # Byte quota limit
    s_bytes = _make_storage(tmp_path / "b", max_product_storage_bytes=100)
    with pytest.raises(ResourceLimitExceededError, match="cumulative product quota"):
        s_bytes.save_product(_sample_ts())

    # Rollback on metadata write failure leaves no orphan payload/provenance
    s_rb = _make_storage(tmp_path / "rb")
    call_count = 0
    real_write = __import__("app.storage.products", fromlist=["atomic_write_bytes"]).atomic_write_bytes

    def fail_third(path: Path, data: bytes) -> None:
        nonlocal call_count
        call_count += 1
        if call_count == 3:
            raise OSError("simulated disk failure on metadata")
        real_write(path, data)

    with patch("app.storage.products.atomic_write_bytes", side_effect=fail_third):
        with pytest.raises(OSError, match="simulated disk failure"):
            s_rb.save_product(_sample_ts())

    assert s_rb.total_storage_bytes() == 0
    assert s_rb.stored_product_count() == 0
    assert list((tmp_path / "rb" / "products" / "provenance").glob("*.json")) == []


def test_delete_retains_provenance_and_concurrent_saves(tmp_path: Path) -> None:
    storage = _make_storage(tmp_path)
    ts = _sample_ts()

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        recs = list(ex.map(lambda _: storage.save_product(ts), range(8)))

    assert storage.stored_product_count() == 8
    target_id = recs[0].product_id
    storage.delete_product(target_id)
    assert storage.stored_product_count() == 7
    with pytest.raises(ProductNotFoundError):
        storage.load_product(target_id)
    prov = storage.get_provenance(target_id)
    assert prov.product_deleted is True


def test_overwrite_and_rollback_preserve_existing_products(tmp_path: Path) -> None:
    storage = _make_storage(tmp_path)
    orig = storage.save_product(_sample_ts())
    orig_bytes = (tmp_path / "products" / "payloads" / orig.stored_filename).read_bytes()

    # Duplicate product_id rejected with ResourceConflictError
    with pytest.raises(ResourceConflictError):
        storage.save_product(_sample_ts(), product_id=orig.product_id)
    assert storage.stored_product_count() == 1
    assert (tmp_path / "products" / "payloads" / orig.stored_filename).read_bytes() == orig_bytes

    # Existing payload only, provenance only, or metadata only all rejected
    for subdir, suffix in (("payloads", ".npz"), ("provenance", ".json"), ("metadata", ".json")):
        pid = str(uuid.uuid4())
        (tmp_path / "products" / subdir / f"{pid}{suffix}").write_bytes(b"stub")
        with pytest.raises(ResourceConflictError):
            storage.save_product(_sample_ts(), product_id=pid)

    # Failure on 3rd write targeting an existing product_id must not clobber original
    with patch("app.storage.products.atomic_write_bytes", side_effect=OSError("boom")):
        with pytest.raises(ResourceConflictError):
            storage.save_product(_sample_ts(), product_id=orig.product_id)
    reloaded, _ = storage.load_product(orig.product_id)
    assert np.array_equal(reloaded.data, _sample_ts().data)


def test_provenance_integrity_checks_on_load(tmp_path: Path) -> None:
    import json

    # Missing provenance
    s1 = _make_storage(tmp_path / "missing")
    r1 = s1.save_product(_sample_ts())
    (tmp_path / "missing" / "products" / "provenance" / f"{r1.product_id}.json").unlink()
    with pytest.raises(CorruptedRecordError, match="missing"):
        s1.load_product(r1.product_id)

    # Mismatched product_id
    s2 = _make_storage(tmp_path / "pid")
    r2 = s2.save_product(_sample_ts())
    pf2 = tmp_path / "pid" / "products" / "provenance" / f"{r2.product_id}.json"
    p2 = json.loads(pf2.read_text(encoding="utf-8"))
    p2["product_id"] = str(uuid.uuid4())
    pf2.write_text(json.dumps(p2), encoding="utf-8")
    with pytest.raises(CorruptedRecordError, match="product_id mismatch"):
        s2.load_product(r2.product_id)

    # Mismatched payload_sha256
    s3 = _make_storage(tmp_path / "sha")
    r3 = s3.save_product(_sample_ts())
    pf3 = tmp_path / "sha" / "products" / "provenance" / f"{r3.product_id}.json"
    p3 = json.loads(pf3.read_text(encoding="utf-8"))
    p3["payload_sha256"] = "0" * 64
    pf3.write_text(json.dumps(p3), encoding="utf-8")
    with pytest.raises(CorruptedRecordError, match="SHA-256 mismatch"):
        s3.load_product(r3.product_id)


def test_element_limit_before_serialization_and_invalid_write_uuid(tmp_path: Path) -> None:
    storage = _make_storage(tmp_path, max_product_elements=4)
    with patch("app.storage.products._serialize_npz") as mock_ser:
        with pytest.raises(ResourceLimitExceededError, match="max_product_elements"):
            storage.save_product(_sample_ts())  # 12 elements > 4
        mock_ser.assert_not_called()
    assert storage.stored_product_count() == 0
    assert storage.total_storage_bytes() == 0

    for bad_id in ("not-a-uuid", "../escape", "12345"):
        with pytest.raises(InvalidAnalysisRequestError):
            storage.save_product(_sample_ts(), product_id=bad_id)


def test_settings_direct_construction_validation(tmp_path: Path) -> None:
    for bad in (0, -5, True, False, 1.5, "10"):
        with pytest.raises(ValueError, match="max_product_bytes"):
            Settings(data_root=tmp_path, max_product_bytes=bad)  # type: ignore[arg-type]
