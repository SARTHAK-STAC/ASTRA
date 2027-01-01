"""Service layer connecting FastAPI to ASTRA v0.3 SIGPROC & PSRFITS readers."""

from __future__ import annotations

import math
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from astra.astronomy import (
    ObservationDataset,
    ObservationError,
    PsrfitsReader,
    ReaderRegistry,
    SigprocFilterbankReader,
    UnsupportedObservationFormatError,
)
from astra.astronomy.metadata import thaw_metadata

from app.config import Settings
from app.errors import (
    InvalidAnalysisRequestError,
    ResourceLimitExceededError,
    UnsupportedUploadError,
)
from app.schemas.observations import (
    ObservationBlockResponse,
    ObservationDeleteResponse,
    ObservationDiagnosticItem,
    ObservationDiagnosticsResponse,
    ObservationProvenanceRecord,
    ObservationRecord,
)
from app.storage.observations import ObservationStorage


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, np.ndarray):
        return [_json_safe(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


def _strip_paths(message: str, *paths: Path) -> str:
    out = message
    for p in paths:
        s = str(p)
        if s:
            out = out.replace(s, "<observation>")
            out = out.replace(s.replace("\\", "/"), "<observation>")
    return out


class ObservationService:
    """Content-based observation ingestion, metadata lookup, bounded block access, and deletion."""

    def __init__(self, settings: Settings, storage: ObservationStorage) -> None:
        self._settings = settings
        self._storage = storage
        self._registry = ReaderRegistry()
        self._registry.register(SigprocFilterbankReader)
        self._registry.register(PsrfitsReader)

    def _build_record(
        self,
        *,
        observation_id: str,
        original_filename: str,
        stored_filename: str,
        size_bytes: int,
        sha256: str,
        ds: ObservationDataset,
    ) -> ObservationRecord:
        coords_dict = (
            {
                "ra_deg": ds.coordinates.ra_deg,
                "dec_deg": ds.coordinates.dec_deg,
                "frame": ds.coordinates.frame,
            }
            if ds.coordinates is not None
            else None
        )
        tstart_dict = (
            {
                "imjd": ds.tstart_mjd.imjd,
                "smjd": ds.tstart_mjd.smjd,
                "offs": ds.tstart_mjd.offs,
                "mjd_float": ds.tstart_mjd.mjd_float,
                "time_scale": ds.tstart_mjd.time_scale,
                "reference_frame": ds.tstart_mjd.reference_frame,
                "timestamp_convention": ds.tstart_mjd.timestamp_convention,
                "source": ds.tstart_mjd.source,
            }
            if ds.tstart_mjd is not None
            else None
        )
        freq_dict: dict[str, Any] = {
            "n_chan": ds.freq_axis.n_chan,
            "unit": ds.freq_axis.unit,
            "fch1_mhz": ds.freq_axis.fch1_mhz,
            "foff_mhz": ds.freq_axis.foff_mhz,
            "channel_bandwidth_mhz": ds.freq_axis.channel_bandwidth_mhz,
            "order": str(ds.freq_axis.order),
            "is_subint_dependent": ds.freq_axis.is_subint_dependent,
            "is_known": ds.freq_axis.is_known,
        }
        if ds.freq_axis.is_known and not ds.freq_axis.is_subint_dependent:
            centers = ds.freq_axis.get_centers()
            if centers is not None:
                freq_dict["first_mhz"] = float(centers[0])
                freq_dict["last_mhz"] = float(centers[-1])
        elif ds.freq_axis.is_subint_dependent and ds.freq_axis.centers_mhz is not None:
            freq_dict["first_mhz"] = float(ds.freq_axis.centers_mhz[0, 0])
            freq_dict["last_mhz"] = float(ds.freq_axis.centers_mhz[0, -1])

        cal_dict = {
            "is_calibrated": ds.calibration.is_calibrated,
            "scale_applied": ds.calibration.scale_applied,
            "has_dat_scl_offs": ds.calibration.has_dat_scl_offs,
            "pol_calibrated": ds.calibration.pol_calibrated,
            "notes": list(ds.calibration.notes),
        }
        diag_items = [
            ObservationDiagnosticItem(
                layer=d.layer,
                severity=str(d.severity),
                field=d.field,
                code=d.code,
                message=d.message,
            )
            for d in ds.diagnostics
        ]

        tsamp_s = ds.time_axis.tsamp_s if ds.time_axis is not None else None
        duration_s = ds.time_axis.duration_s if ds.time_axis is not None else None
        if duration_s is None and ds.subint_durations_s is not None:
            duration_s = float(np.sum(ds.subint_durations_s))

        return ObservationRecord(
            observation_id=observation_id,
            original_filename=original_filename,
            stored_filename=stored_filename,
            data_format=ds.data_format,
            mode=str(ds.mode),
            shape=list(ds.shape),
            axis_names=list(ds.axis_names),
            n_if=ds.n_if,
            n_pol=ds.polarization.n_pol,
            n_chan=ds.freq_axis.n_chan,
            pol_type=str(ds.polarization.pol_type),
            pol_labels=list(ds.polarization.labels) if ds.polarization.labels else None,
            size_bytes=size_bytes,
            sha256=sha256,
            uploaded_at_utc=datetime.now(timezone.utc).isoformat(),
            source_name=ds.source_name,
            telescope=ds.telescope,
            receiver=ds.receiver,
            backend=ds.backend,
            coordinates=coords_dict,
            tstart_mjd=tstart_dict,
            tsamp_s=tsamp_s,
            duration_s=duration_s,
            freq_axis=freq_dict,
            data_units=ds.data_units,
            data_dtype=ds.data_dtype,
            dispersion_measure=ds.dispersion_measure,
            calibration=cal_dict,
            has_channel_weights=ds.channel_weights is not None,
            has_valid_mask=ds.valid_mask is not None,
            diagnostics=diag_items,
        )

    def upload_observation(
        self,
        *,
        filename: str | None,
        content: bytes,
    ) -> ObservationRecord:
        original_name = Path(filename or "observation").name
        suffix = Path(original_name).suffix.lower() or ".bin"
        if not content:
            raise InvalidAnalysisRequestError("Uploaded observation file is empty.")
        if len(content) > self._settings.max_observation_upload_bytes:
            raise ResourceLimitExceededError(
                f"Observation file ({len(content)} bytes) exceeds max_observation_upload_bytes "
                f"({self._settings.max_observation_upload_bytes} bytes)."
            )

        observation_id = str(uuid.uuid4())
        stored_filename = f"{observation_id}{suffix}"
        stored_path = self._storage.save_file_with_quota(stored_filename, content)

        reader = None
        try:
            reader_cls = self._registry.resolve(stored_path)
            reader = reader_cls(stored_path)
            ds = reader.inspect()
        except UnsupportedObservationFormatError as exc:
            self._storage.remove_file_if_exists(stored_filename)
            raise UnsupportedUploadError(
                _strip_paths(str(exc), stored_path, self._settings.observations_files_dir)
            ) from exc
        except (ObservationError, ValueError) as exc:
            self._storage.remove_file_if_exists(stored_filename)
            raise InvalidAnalysisRequestError(
                _strip_paths(str(exc), stored_path, self._settings.observations_files_dir)
            ) from exc
        except Exception:
            self._storage.remove_file_if_exists(stored_filename)
            raise
        finally:
            if reader is not None:
                reader.close()

        sha256 = ds.source_file.sha256 if ds.source_file else ""
        size_bytes = ds.source_file.size_bytes if ds.source_file else len(content)

        record = self._build_record(
            observation_id=observation_id,
            original_filename=original_name,
            stored_filename=stored_filename,
            size_bytes=size_bytes,
            sha256=sha256,
            ds=ds,
        )
        raw_hdr = _json_safe(thaw_metadata(ds.provenance.raw_header)) if ds.provenance else {}
        prov = ObservationProvenanceRecord(
            observation_id=observation_id,
            data_format=ds.data_format,
            parser_name=ds.provenance.parser_name if ds.provenance else "unknown",
            parser_version=ds.provenance.parser_version if ds.provenance else "unknown",
            ingested_at_utc=ds.provenance.ingested_at_utc if ds.provenance else record.uploaded_at_utc,
            source_filename=original_name,
            size_bytes=size_bytes,
            sha256=sha256,
            raw_header=raw_hdr,
            diagnostics=record.diagnostics,
            source_observation_deleted=False,
        )

        provenance_saved = False
        metadata_saved = False
        try:
            self._storage.save_provenance(prov)
            provenance_saved = True
            self._storage.save_metadata(record)
            metadata_saved = True
        except Exception:
            if metadata_saved:
                self._storage.remove_metadata_if_exists(observation_id)
            if provenance_saved:
                self._storage.remove_provenance_if_exists(observation_id)
            self._storage.remove_file_if_exists(stored_filename)
            raise

        return record

    def list_observations(self) -> list[ObservationRecord]:
        return self._storage.list_metadata()

    def get_observation(self, observation_id: str) -> ObservationRecord:
        return self._storage.get_metadata(observation_id)

    def get_diagnostics(self, observation_id: str) -> ObservationDiagnosticsResponse:
        rec = self._storage.get_metadata(observation_id)
        return ObservationDiagnosticsResponse(
            observation_id=rec.observation_id,
            diagnostics=rec.diagnostics,
            count=len(rec.diagnostics),
        )

    def get_provenance(self, observation_id: str) -> ObservationProvenanceRecord:
        return self._storage.get_provenance(observation_id)

    def delete_observation(self, observation_id: str) -> ObservationDeleteResponse:
        self._storage.delete_observation(observation_id)
        return ObservationDeleteResponse(
            observation_id=observation_id,
            deleted=True,
            provenance_preserved=True,
        )

    def read_block(
        self,
        observation_id: str,
        *,
        start: int = 0,
        count: int = 64,
        freq_start: int | None = None,
        freq_stop: int | None = None,
        pol: int | None = None,
        apply_scaling: bool = True,
    ) -> ObservationBlockResponse:
        rec = self._storage.get_metadata(observation_id)
        total_primary = rec.shape[0]

        if start < 0 or start >= total_primary:
            raise InvalidAnalysisRequestError(
                f"start ({start}) must be in [0, {total_primary})."
            )
        if count < 1:
            raise InvalidAnalysisRequestError("count must be >= 1.")

        actual_count = min(count, total_primary - start)

        f_lo = 0 if freq_start is None else freq_start
        f_hi = rec.n_chan if freq_stop is None else freq_stop
        if f_lo < 0 or f_hi > rec.n_chan or f_lo >= f_hi:
            raise InvalidAnalysisRequestError(
                f"Invalid frequency slice [{f_lo}, {f_hi}) for n_chan={rec.n_chan}."
            )
        sel_chan = f_hi - f_lo

        pol_indices: tuple[int, ...] | None = None
        if pol is not None:
            if pol < 0 or pol >= rec.n_pol:
                raise InvalidAnalysisRequestError(
                    f"pol index ({pol}) out of range for n_pol={rec.n_pol}."
                )
            pol_indices = (pol,)
            sel_pol = 1
        else:
            sel_pol = rec.n_pol

        n_bin = rec.shape[4] if len(rec.shape) == 5 else 1
        est_elements = actual_count * rec.n_if * sel_pol * sel_chan * n_bin
        if est_elements > self._settings.max_observation_block_elements:
            raise ResourceLimitExceededError(
                f"Requested block ({est_elements} elements) exceeds "
                f"max_observation_block_elements ({self._settings.max_observation_block_elements}).",
                details={
                    "requested_elements": est_elements,
                    "max_observation_block_elements": self._settings.max_observation_block_elements,
                },
            )

        src_path = self._storage.file_path(rec.stored_filename)
        reader_cls = self._registry.resolve(src_path)
        reader = reader_cls(src_path)
        try:
            block = reader.read_block(
                start=start,
                count=actual_count,
                apply_scaling=apply_scaling,
                apply_weights=False,
                freq_slice=slice(f_lo, f_hi),
                pol_indices=pol_indices,
            )
        except (ObservationError, ValueError) as exc:
            raise InvalidAnalysisRequestError(
                _strip_paths(str(exc), src_path, self._settings.observations_files_dir)
            ) from exc
        finally:
            reader.close()

        response = ObservationBlockResponse(
            observation_id=rec.observation_id,
            mode=str(block.mode),
            shape=list(block.data.shape),
            axis_names=list(block.axis_names),
            start_index=block.start_index,
            data_units=block.data_units,
            scale_applied=block.scale_applied,
            data=_json_safe(block.data),
            weights=_json_safe(block.weights) if block.weights is not None else None,
            valid_mask=_json_safe(block.valid_mask) if block.valid_mask is not None else None,
        )
        serialized = response.model_dump_json().encode("utf-8")
        serialized_bytes = len(serialized)
        if serialized_bytes > self._settings.max_response_bytes:
            raise ResourceLimitExceededError(
                f"Serialized block JSON response ({serialized_bytes} bytes) exceeds "
                f"max_response_bytes ({self._settings.max_response_bytes} bytes).",
                details={
                    "response_bytes": serialized_bytes,
                    "max_response_bytes": self._settings.max_response_bytes,
                },
            )
        return response
