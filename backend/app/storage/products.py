"""Thread-safe atomic filesystem storage for ASTRA v0.4 processing products.

Persists ``DedispersedTimeSeries``, ``DedispersedCube``, and ``FoldedProfile``
under ``datasets/raw/products/`` using:
- ``payloads/<uuid>.npz``   (uncompressed NumPy archive, loaded with ``allow_pickle=False``)
- ``metadata/<uuid>.json``  (``ProcessingProductRecord``, strict ``allow_nan=False``)
- ``provenance/<uuid>.json`` (``ProductProvenanceRecord``, preserved across deletion)
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import ValidationError

from astra.astronomy.axes import FrequencyAxis, TimeAxis
from astra.astronomy.metadata import (
    FrequencyOrder,
    PolarizationMetadata,
    PolarizationType,
    TimeEpoch,
)
from astra.astronomy.products import (
    DedispersedCube,
    DedispersedTimeSeries,
    FoldedProfile,
    ProcessingProvenance,
)

from app.config import Settings
from app.errors import (
    CorruptedRecordError,
    InvalidAnalysisRequestError,
    ProductNotFoundError,
    ResourceConflictError,
    ResourceLimitExceededError,
)
from app.schemas.products import (
    FrequencyAxisSchema,
    PolarizationSchema,
    ProcessingProductRecord,
    ProductProvenanceRecord,
    ProductType,
    TimeEpochSchema,
)
from app.storage.datasets import atomic_write_bytes, validate_uuid

StoredProduct = DedispersedTimeSeries | DedispersedCube | FoldedProfile


def _epoch_to_schema(epoch: TimeEpoch | None) -> TimeEpochSchema | None:
    if epoch is None:
        return None
    return TimeEpochSchema(
        imjd=epoch.imjd,
        smjd=epoch.smjd,
        offs=float(epoch.offs),
        mjd_float=epoch.mjd_float,
        time_scale=epoch.time_scale,
        reference_frame=epoch.reference_frame,
        timestamp_convention=epoch.timestamp_convention,
        source=epoch.source,
    )


def _schema_to_epoch(schema: TimeEpochSchema | None) -> TimeEpoch | None:
    if schema is None:
        return None
    return TimeEpoch(
        imjd=schema.imjd,
        smjd=schema.smjd,
        offs=schema.offs,
        mjd_float=schema.mjd_float,
        time_scale=schema.time_scale,
        reference_frame=schema.reference_frame,
        timestamp_convention=schema.timestamp_convention,
        source=schema.source,
    )


def _pol_to_schema(pol: PolarizationMetadata | None) -> PolarizationSchema | None:
    if pol is None:
        return None
    return PolarizationSchema(
        n_pol=pol.n_pol,
        pol_type=str(pol.pol_type.value if hasattr(pol.pol_type, "value") else pol.pol_type),
        labels=list(pol.labels) if pol.labels is not None else None,
    )


def _schema_to_pol(schema: PolarizationSchema | None) -> PolarizationMetadata | None:
    if schema is None:
        return None
    try:
        ptype = PolarizationType(schema.pol_type)
    except ValueError:
        ptype = PolarizationType.UNKNOWN
    return PolarizationMetadata(
        n_pol=schema.n_pol,
        pol_type=ptype,
        labels=tuple(schema.labels) if schema.labels is not None else None,
    )


def _freq_to_schema(freq: FrequencyAxis | None) -> FrequencyAxisSchema | None:
    if freq is None:
        return None
    return FrequencyAxisSchema(
        n_chan=freq.n_chan,
        unit=freq.unit,
        fch1_mhz=freq.fch1_mhz,
        foff_mhz=freq.foff_mhz,
        channel_bandwidth_mhz=freq.channel_bandwidth_mhz,
        order=str(freq.order.value if hasattr(freq.order, "value") else freq.order),
        is_subint_dependent=freq.is_subint_dependent,
        has_explicit_centers=freq.centers_mhz is not None,
    )


def _schema_to_freq(
    schema: FrequencyAxisSchema | None,
    centers_arr: np.ndarray | None,
) -> FrequencyAxis | None:
    if schema is None:
        return None
    try:
        order = FrequencyOrder(schema.order)
    except ValueError:
        order = FrequencyOrder.UNKNOWN
    if centers_arr is not None:
        return FrequencyAxis(
            n_chan=schema.n_chan,
            unit=schema.unit,
            centers_mhz=centers_arr,
            channel_bandwidth_mhz=schema.channel_bandwidth_mhz,
            order=order,
            is_subint_dependent=schema.is_subint_dependent,
        )
    return FrequencyAxis(
        n_chan=schema.n_chan,
        unit=schema.unit,
        fch1_mhz=schema.fch1_mhz,
        foff_mhz=schema.foff_mhz,
        channel_bandwidth_mhz=schema.channel_bandwidth_mhz,
        order=order,
        is_subint_dependent=schema.is_subint_dependent,
    )


def _thaw_params(params: Any) -> dict[str, Any]:
    if not params:
        return {}
    out: dict[str, Any] = {}
    for k, v in dict(params).items():
        if isinstance(v, tuple):
            out[str(k)] = list(v)
        elif isinstance(v, np.generic):
            out[str(k)] = v.item()
        elif isinstance(v, float) and math.isinf(v):
            out[str(k)] = "inf" if v > 0 else "-inf"
        else:
            out[str(k)] = v
    return out


def _serialize_npz(product: StoredProduct) -> tuple[bytes, str, ProductType, dict[str, bool]]:
    """Serialize an ASTRA product into uncompressed NPZ bytes (outside storage lock)."""
    arrays: dict[str, np.ndarray] = {"data": np.asarray(product.data)}
    flags = {
        "has_weight_sum": False,
        "has_channel_weights": False,
        "has_counts": False,
        "has_valid_mask": False,
        "has_phase_centers": False,
        "has_subint_durations": False,
    }

    if isinstance(product, DedispersedTimeSeries):
        ptype: ProductType = "dedispersed_timeseries"
        if product.weight_sum is not None:
            arrays["weight_sum"] = np.asarray(product.weight_sum)
            flags["has_weight_sum"] = True
        if product.valid_mask is not None:
            arrays["valid_mask"] = np.asarray(product.valid_mask)
            flags["has_valid_mask"] = True
    elif isinstance(product, DedispersedCube):
        ptype = "dedispersed_cube"
        if product.channel_weights is not None:
            arrays["channel_weights"] = np.asarray(product.channel_weights)
            flags["has_channel_weights"] = True
        if product.valid_mask is not None:
            arrays["valid_mask"] = np.asarray(product.valid_mask)
            flags["has_valid_mask"] = True
        if product.freq_axis.centers_mhz is not None:
            arrays["freq_centers_mhz"] = np.asarray(product.freq_axis.centers_mhz)
    elif isinstance(product, FoldedProfile):
        ptype = "folded_profile"
        if product.weight_sum is not None:
            arrays["weight_sum"] = np.asarray(product.weight_sum)
            flags["has_weight_sum"] = True
        if product.counts is not None:
            arrays["counts"] = np.asarray(product.counts)
            flags["has_counts"] = True
        if product.valid_mask is not None:
            arrays["valid_mask"] = np.asarray(product.valid_mask)
            flags["has_valid_mask"] = True
        if product.phase_centers is not None:
            arrays["phase_centers"] = np.asarray(product.phase_centers)
            flags["has_phase_centers"] = True
        if product.subint_durations_s is not None:
            arrays["subint_durations_s"] = np.asarray(product.subint_durations_s)
            flags["has_subint_durations"] = True
        if product.freq_axis is not None and product.freq_axis.centers_mhz is not None:
            arrays["freq_centers_mhz"] = np.asarray(product.freq_axis.centers_mhz)
    else:
        raise TypeError(f"Unsupported product type: {type(product).__name__}")

    buf = io.BytesIO()
    np.savez(buf, **arrays)  # uncompressed, deterministic array order
    payload = buf.getvalue()
    sha256 = hashlib.sha256(payload).hexdigest()
    return payload, sha256, ptype, flags


class ProductStorage:
    """Thread-safe atomic storage for v0.4 processing products."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.RLock()
        self._settings.ensure_directories()

    def _safe_id(self, product_id: str) -> str:
        try:
            return validate_uuid(product_id, label="product_id")
        except ValueError:
            raise ProductNotFoundError(product_id)

    def _payload_path(self, stored_filename: str) -> Path:
        safe_name = Path(stored_filename).name
        if safe_name != stored_filename or not safe_name:
            raise CorruptedRecordError("Product metadata contains an invalid stored filename.")
        return self._settings.products_payloads_dir / safe_name

    def _metadata_path(self, product_id: str) -> Path:
        return self._settings.products_metadata_dir / f"{self._safe_id(product_id)}.json"

    def _provenance_path(self, product_id: str) -> Path:
        return self._settings.products_provenance_dir / f"{self._safe_id(product_id)}.json"

    def total_storage_bytes(self) -> int:
        with self._lock:
            total = 0
            for entry in self._settings.products_payloads_dir.iterdir():
                if entry.is_file() and not entry.name.startswith(".tmp_"):
                    try:
                        total += entry.stat().st_size
                    except OSError:
                        continue
            return total

    def stored_product_count(self) -> int:
        with self._lock:
            return sum(
                1
                for entry in self._settings.products_metadata_dir.iterdir()
                if entry.is_file() and entry.suffix == ".json" and not entry.name.startswith(".tmp_")
            )

    def save_product(
        self,
        product: StoredProduct,
        *,
        product_id: str | None = None,
        source_observation_id: str | None = None,
        source_sha256: str | None = None,
        parent_product_id: str | None = None,
        parent_payload_sha256: str | None = None,
    ) -> ProcessingProductRecord:
        """Serialize, enforce quotas, and atomically persist a processing product."""
        if product_id is not None:
            try:
                pid = validate_uuid(product_id, label="product_id")
            except ValueError as exc:
                raise InvalidAnalysisRequestError(
                    f"Invalid product_id: expected a valid UUID, got {product_id!r}."
                ) from exc
        else:
            pid = str(uuid.uuid4())
        stored_filename = f"{pid}.npz"

        # Enforce element limit BEFORE serialization (Python arbitrary-precision int)
        n_elements = math.prod(int(d) for d in product.shape)
        if n_elements > self._settings.max_product_elements:
            raise ResourceLimitExceededError(
                f"Product element count ({n_elements}) exceeds max_product_elements "
                f"({self._settings.max_product_elements}).",
                details={
                    "product_elements": n_elements,
                    "max_product_elements": self._settings.max_product_elements,
                },
            )

        # Serialize & hash OUTSIDE lock to keep concurrency responsive
        payload, sha256, ptype, flags = _serialize_npz(product)
        incoming_bytes = len(payload)

        if incoming_bytes > self._settings.max_product_bytes:
            raise ResourceLimitExceededError(
                f"Serialized product ({incoming_bytes} bytes) exceeds max_product_bytes "
                f"({self._settings.max_product_bytes} bytes).",
                details={
                    "product_bytes": incoming_bytes,
                    "max_product_bytes": self._settings.max_product_bytes,
                },
            )

        created_at = datetime.now(UTC).isoformat()
        prov_obj = product.provenance
        ref_freq_val: float | str | None = None
        dm_val: float | None = None
        dconst_val: float | None = None
        tsamp_val: float | None = None
        tstart_schema: TimeEpochSchema | None = None
        freq_schema: FrequencyAxisSchema | None = None
        pol_schema: PolarizationSchema | None = _pol_to_schema(product.polarization)
        period_val: float | None = None
        pdot_val: float | None = None
        nbin_val: int | None = None
        norm_val: str | None = None
        valid_bin_count: int | None = None

        if isinstance(product, (DedispersedTimeSeries, DedispersedCube)):
            dm_val = float(product.dm_pc_cm3)
            ref_freq_val = "inf" if math.isinf(product.ref_freq_mhz) else float(product.ref_freq_mhz)
            dconst_val = float(product.dispersion_constant)
            tsamp_val = product.time_axis.tsamp_s
            tstart_schema = _epoch_to_schema(product.tstart_mjd)
            if isinstance(product, DedispersedCube):
                freq_schema = _freq_to_schema(product.freq_axis)
        else:
            dm_val = float(product.dm_pc_cm3) if product.dm_pc_cm3 is not None else None
            tstart_schema = _epoch_to_schema(product.reference_epoch)
            freq_schema = _freq_to_schema(product.freq_axis)
            period_val = float(product.period_s)
            pdot_val = float(product.p_dot)
            nbin_val = int(product.n_bin)
            norm_val = product.normalization
            if product.valid_mask is not None:
                valid_bin_count = int(np.sum(product.valid_mask))

        record = ProcessingProductRecord(
            product_id=pid,
            product_type=ptype,
            stored_filename=stored_filename,
            source_observation_id=source_observation_id
            or (prov_obj.source_observation_id if prov_obj else None),
            parent_product_id=parent_product_id,
            shape=[int(d) for d in product.shape],
            axis_names=list(product.axis_names),
            dtype=str(product.data.dtype),
            data_units=product.data_units,
            payload_sha256=sha256,
            payload_size_bytes=incoming_bytes,
            created_at_utc=created_at,
            dm_pc_cm3=dm_val,
            ref_freq_mhz=ref_freq_val,  # type: ignore[arg-type]
            dispersion_constant=dconst_val,
            tsamp_s=tsamp_val,
            tstart_mjd=tstart_schema,
            freq_axis=freq_schema,
            polarization=pol_schema,
            period_s=period_val,
            p_dot=pdot_val,
            n_bin=nbin_val,
            normalization=norm_val,  # type: ignore[arg-type]
            valid_bin_count=valid_bin_count,
            **flags,
        )

        prov_record = ProductProvenanceRecord(
            product_id=pid,
            product_type=ptype,
            operation=prov_obj.operation if prov_obj else ptype,
            algorithm_version=prov_obj.algorithm_version if prov_obj else "0.4.0",
            created_at_utc=created_at,
            source_observation_id=record.source_observation_id,
            source_sha256=source_sha256 or (prov_obj.source_sha256 if prov_obj else None),
            parent_product_id=parent_product_id,
            parent_payload_sha256=parent_payload_sha256,
            payload_sha256=sha256,
            payload_size_bytes=incoming_bytes,
            effective_parameters=_thaw_params(prov_obj.effective_parameters) if prov_obj else {},
        )

        meta_bytes = json.dumps(
            record.model_dump(mode="json"), sort_keys=True, indent=2, allow_nan=False
        ).encode("utf-8")
        prov_bytes = json.dumps(
            prov_record.model_dump(mode="json"), sort_keys=True, indent=2, allow_nan=False
        ).encode("utf-8")

        created_paths: list[Path] = []
        with self._lock:
            payload_path = self._payload_path(stored_filename)
            prov_path = self._provenance_path(pid)
            meta_path = self._metadata_path(pid)
            if payload_path.exists() or prov_path.exists() or meta_path.exists():
                raise ResourceConflictError(
                    f"Processing product '{pid}' already exists and cannot be overwritten."
                )

            current_bytes = self.total_storage_bytes()
            current_count = self.stored_product_count()
            if current_count >= self._settings.max_stored_products:
                raise ResourceLimitExceededError(
                    f"Maximum stored product count ({self._settings.max_stored_products}) reached.",
                    details={
                        "current_product_count": current_count,
                        "max_stored_products": self._settings.max_stored_products,
                    },
                )
            if current_bytes + incoming_bytes > self._settings.max_product_storage_bytes:
                raise ResourceLimitExceededError(
                    f"Product ({incoming_bytes} bytes) would exceed cumulative product quota "
                    f"({self._settings.max_product_storage_bytes} bytes; using {current_bytes} bytes).",
                    details={
                        "incoming_bytes": incoming_bytes,
                        "current_storage_bytes": current_bytes,
                        "max_product_storage_bytes": self._settings.max_product_storage_bytes,
                    },
                )

            try:
                atomic_write_bytes(payload_path, payload)
                created_paths.append(payload_path)
                atomic_write_bytes(prov_path, prov_bytes)
                created_paths.append(prov_path)
                atomic_write_bytes(meta_path, meta_bytes)
                created_paths.append(meta_path)
            except Exception:
                for p in reversed(created_paths):
                    if p.exists():
                        try:
                            p.unlink()
                        except OSError:
                            pass
                raise

        return record

    def get_metadata(self, product_id: str) -> ProcessingProductRecord:
        with self._lock:
            path = self._metadata_path(product_id)
            if not path.is_file():
                raise ProductNotFoundError(product_id)
            try:
                raw: Any = json.loads(path.read_text(encoding="utf-8"))
                return ProcessingProductRecord.model_validate(raw)
            except (json.JSONDecodeError, ValidationError, OSError) as exc:
                raise CorruptedRecordError(
                    f"Product metadata record '{product_id}' is corrupted or unreadable."
                ) from exc

    def list_metadata(
        self,
        *,
        product_type: ProductType | None = None,
        source_observation_id: str | None = None,
    ) -> list[ProcessingProductRecord]:
        with self._lock:
            records: list[ProcessingProductRecord] = []
            for path in sorted(self._settings.products_metadata_dir.glob("*.json")):
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    rec = ProcessingProductRecord.model_validate(raw)
                except (json.JSONDecodeError, ValidationError, OSError) as exc:
                    raise CorruptedRecordError(
                        "One or more product metadata records are corrupted or unreadable."
                    ) from exc
                if product_type is not None and rec.product_type != product_type:
                    continue
                if source_observation_id is not None and rec.source_observation_id != source_observation_id:
                    continue
                records.append(rec)
            records.sort(key=lambda r: r.created_at_utc, reverse=True)
            return records

    def get_provenance(self, product_id: str) -> ProductProvenanceRecord:
        with self._lock:
            path = self._provenance_path(product_id)
            if not path.is_file():
                raise ProductNotFoundError(product_id)
            try:
                raw: Any = json.loads(path.read_text(encoding="utf-8"))
                return ProductProvenanceRecord.model_validate(raw)
            except (json.JSONDecodeError, ValidationError, OSError) as exc:
                raise CorruptedRecordError(
                    f"Product provenance record '{product_id}' is corrupted or unreadable."
                ) from exc

    def load_product(self, product_id: str) -> tuple[StoredProduct, ProcessingProductRecord]:
        """Load and SHA-256-verify a stored product as an immutable ASTRA object."""
        with self._lock:
            record = self.get_metadata(product_id)
            payload_path = self._payload_path(record.stored_filename)
            if not payload_path.is_file():
                raise CorruptedRecordError(
                    f"Payload file for product '{product_id}' is missing."
                )
            try:
                payload_bytes = payload_path.read_bytes()
            except OSError as exc:
                raise CorruptedRecordError(
                    f"Payload file for product '{product_id}' could not be read."
                ) from exc

            try:
                prov_rec = self.get_provenance(product_id)
            except ProductNotFoundError as exc:
                raise CorruptedRecordError(
                    f"Provenance record for product '{product_id}' is missing."
                ) from exc

        if prov_rec.product_id != record.product_id:
            raise CorruptedRecordError(
                f"Provenance product_id mismatch for product '{product_id}'."
            )
        if prov_rec.payload_sha256 != record.payload_sha256:
            raise CorruptedRecordError(
                f"Provenance payload SHA-256 mismatch for product '{product_id}'."
            )

        # Verify hash and deserialize NPZ outside lock
        actual_sha = hashlib.sha256(payload_bytes).hexdigest()
        if actual_sha != record.payload_sha256:
            raise CorruptedRecordError(
                f"SHA-256 mismatch for product '{product_id}' payload."
            )

        try:
            with np.load(io.BytesIO(payload_bytes), allow_pickle=False) as npz:
                if "data" not in npz:
                    raise CorruptedRecordError("Stored product NPZ is missing 'data' array.")
                data = npz["data"]
                if list(data.shape) != record.shape or str(data.dtype) != record.dtype:
                    raise CorruptedRecordError(
                        f"Stored product '{product_id}' data shape/dtype does not match metadata."
                    )

                prov_obj = (
                    ProcessingProvenance(
                        operation=prov_rec.operation,
                        algorithm_version=prov_rec.algorithm_version,
                        created_at_utc=prov_rec.created_at_utc,
                        source_observation_id=prov_rec.source_observation_id,
                        source_sha256=prov_rec.source_sha256,
                        effective_parameters=prov_rec.effective_parameters,
                    )
                    if prov_rec is not None
                    else None
                )
                ref_freq = (
                    float("inf")
                    if record.ref_freq_mhz == "inf"
                    else float(record.ref_freq_mhz)
                    if record.ref_freq_mhz is not None
                    else None
                )
                pol_meta = _schema_to_pol(record.polarization)
                epoch = _schema_to_epoch(record.tstart_mjd)

                if record.product_type == "dedispersed_timeseries":
                    assert record.tsamp_s is not None and record.dm_pc_cm3 is not None
                    assert ref_freq is not None and record.dispersion_constant is not None
                    assert pol_meta is not None
                    return (
                        DedispersedTimeSeries(
                            data=data,
                            time_axis=TimeAxis(n_samples=data.shape[0], tsamp_s=record.tsamp_s),
                            dm_pc_cm3=record.dm_pc_cm3,
                            ref_freq_mhz=ref_freq,
                            polarization=pol_meta,
                            dispersion_constant=record.dispersion_constant,
                            tstart_mjd=epoch,
                            weight_sum=npz["weight_sum"] if "weight_sum" in npz else None,
                            valid_mask=npz["valid_mask"] if "valid_mask" in npz else None,
                            data_units=record.data_units,
                            provenance=prov_obj,
                        ),
                        record,
                    )

                if record.product_type == "dedispersed_cube":
                    assert record.tsamp_s is not None and record.dm_pc_cm3 is not None
                    assert ref_freq is not None and record.dispersion_constant is not None
                    assert pol_meta is not None
                    freq_axis = _schema_to_freq(
                        record.freq_axis,
                        npz["freq_centers_mhz"] if "freq_centers_mhz" in npz else None,
                    )
                    assert freq_axis is not None
                    return (
                        DedispersedCube(
                            data=data,
                            time_axis=TimeAxis(n_samples=data.shape[0], tsamp_s=record.tsamp_s),
                            freq_axis=freq_axis,
                            dm_pc_cm3=record.dm_pc_cm3,
                            ref_freq_mhz=ref_freq,
                            polarization=pol_meta,
                            dispersion_constant=record.dispersion_constant,
                            tstart_mjd=epoch,
                            channel_weights=npz["channel_weights"] if "channel_weights" in npz else None,
                            valid_mask=npz["valid_mask"] if "valid_mask" in npz else None,
                            data_units=record.data_units,
                            provenance=prov_obj,
                        ),
                        record,
                    )

                if record.product_type == "folded_profile":
                    assert record.period_s is not None and record.n_bin is not None
                    assert record.p_dot is not None and record.normalization is not None
                    freq_axis = _schema_to_freq(
                        record.freq_axis,
                        npz["freq_centers_mhz"] if "freq_centers_mhz" in npz else None,
                    )
                    return (
                        FoldedProfile(
                            data=data,
                            period_s=record.period_s,
                            n_bin=record.n_bin,
                            p_dot=record.p_dot,
                            reference_epoch=epoch,
                            subint_durations_s=npz["subint_durations_s"] if "subint_durations_s" in npz else None,
                            normalization=record.normalization,
                            weight_sum=npz["weight_sum"] if "weight_sum" in npz else None,
                            counts=npz["counts"] if "counts" in npz else None,
                            valid_mask=npz["valid_mask"] if "valid_mask" in npz else None,
                            dm_pc_cm3=record.dm_pc_cm3,
                            freq_axis=freq_axis,
                            polarization=pol_meta,
                            phase_centers=npz["phase_centers"] if "phase_centers" in npz else None,
                            data_units=record.data_units,
                            provenance=prov_obj,
                        ),
                        record,
                    )
        except CorruptedRecordError:
            raise
        except Exception as exc:
            raise CorruptedRecordError(
                f"Failed to deserialize stored product '{product_id}'."
            ) from exc

        raise CorruptedRecordError(f"Unsupported product_type {record.product_type!r}.")

    def delete_product(self, product_id: str) -> ProcessingProductRecord:
        """Delete payload and metadata while retaining provenance with product_deleted=True."""
        with self._lock:
            record = self.get_metadata(product_id)
            payload_path = self._payload_path(record.stored_filename)
            meta_path = self._metadata_path(product_id)
            if payload_path.exists():
                payload_path.unlink()
            if meta_path.exists():
                meta_path.unlink()
            prov_path = self._provenance_path(product_id)
            if prov_path.is_file():
                try:
                    raw = json.loads(prov_path.read_text(encoding="utf-8"))
                    prov = ProductProvenanceRecord.model_validate(raw)
                    updated = prov.model_copy(update={"product_deleted": True})
                    atomic_write_bytes(
                        prov_path,
                        json.dumps(
                            updated.model_dump(mode="json"),
                            sort_keys=True,
                            indent=2,
                            allow_nan=False,
                        ).encode("utf-8"),
                    )
                except (json.JSONDecodeError, ValidationError, OSError):
                    pass
            return record
