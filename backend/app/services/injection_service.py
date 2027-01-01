"""Service layer for ASTRA v0.5 synthetic pulsar injection and recovery.

Persists injected observation payloads (uncompressed ``.npz``, loaded with
``allow_pickle=False``), SHA-256 manifests, and JSON provenance records atomically
on disk under ``datasets/raw/injections/`` so recovery works cleanly across
backend restarts without relying on an in-memory cache.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import threading
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from astra.astronomy import (
    FrequencyAxis,
    InjectedObservation,
    InjectionConfig,
    InjectionProvenance,
    MetadataValidationError,
    ObservationMode,
    PolarizationMetadata,
    PolarizationType,
    PsrfitsReader,
    PulseComponent,
    ReaderRegistry,
    SigprocFilterbankReader,
    StructuralValidationError,
    TimeAxis,
    TimeEpoch,
    inject_pulsar_signal,
    run_injection_recovery,
)
from astra.astronomy.metadata import FrequencyOrder

from app.config import Settings
from app.errors import (
    AstraAPIError,
    CorruptedRecordError,
    InvalidAnalysisRequestError,
    ProcessingIncompatibleError,
    ResourceLimitExceededError,
)
from app.schemas.injections import (
    InjectionRecord,
    InjectionRequest,
    RecoverRequest,
    RecoveryRecord,
    RecoveryReportResponse,
)
from app.storage.datasets import atomic_write_bytes, validate_uuid
from app.storage.observations import ObservationStorage


class InjectionNotFoundError(AstraAPIError):
    def __init__(self, injection_id: str) -> None:
        super().__init__(
            f"Injection '{injection_id}' was not found.",
            status_code=404,
            error_code="injection_not_found",
        )


class RecoveryNotFoundError(AstraAPIError):
    def __init__(self, recovery_id: str) -> None:
        super().__init__(
            f"Recovery '{recovery_id}' was not found.",
            status_code=404,
            error_code="recovery_not_found",
        )


def _serialize_injected_npz(injected: InjectedObservation) -> tuple[bytes, str]:
    arrays: dict[str, np.ndarray] = {"data": np.asarray(injected.data)}
    if injected.freq_axis.centers_mhz is not None:
        arrays["freq_centers_mhz"] = np.asarray(injected.freq_axis.centers_mhz)
    if injected.channel_weights is not None:
        arrays["channel_weights"] = np.asarray(injected.channel_weights)
    if injected.valid_mask is not None:
        arrays["valid_mask"] = np.asarray(injected.valid_mask)
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    payload = buf.getvalue()
    return payload, hashlib.sha256(payload).hexdigest()


class InjectionService:
    """Disk-persistent service for v0.5 synthetic pulsar injection and recovery."""

    def __init__(self, settings: Settings, observation_storage: ObservationStorage) -> None:
        self._settings = settings
        self._obs_storage = observation_storage
        self._lock = threading.RLock()
        self._injections_dir = settings.data_root / "injections"
        self._payloads_dir = self._injections_dir / "payloads"
        self._manifests_dir = self._injections_dir / "manifests"
        self._records_dir = self._injections_dir / "records"
        self._recoveries_dir = settings.data_root / "recoveries"
        for d in (
            self._payloads_dir,
            self._manifests_dir,
            self._records_dir,
            self._recoveries_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)
        self._registry = ReaderRegistry()
        self._registry.register(SigprocFilterbankReader)
        self._registry.register(PsrfitsReader)

    def _safe_id(self, raw_id: str, exc_cls: type[AstraAPIError]) -> str:
        try:
            return validate_uuid(raw_id, label="id")
        except ValueError as exc:
            raise exc_cls(raw_id) from exc

    def _total_payload_bytes(self) -> int:
        total = 0
        for entry in self._payloads_dir.iterdir():
            if entry.is_file() and not entry.name.startswith(".tmp_"):
                try:
                    total += entry.stat().st_size
                except OSError:
                    continue
        return total

    def create_injection(self, observation_id: str, req: InjectionRequest) -> InjectionRecord:
        obs_rec = self._obs_storage.get_metadata(observation_id)
        obs_path = self._obs_storage.file_path(obs_rec.stored_filename)
        if not obs_path.is_file():
            raise InvalidAnalysisRequestError("Source observation file is unavailable.")

        try:
            cfg = InjectionConfig(
                period_s=req.period_s,
                dm_pc_cm3=req.dm_pc_cm3,
                pulse_width=req.pulse_width,
                pulse_shape=req.pulse_shape,
                amplitude=req.amplitude,
                target_snr=req.target_snr,
                phase0=req.phase0,
                p_dot=req.p_dot,
                seed=req.seed,
                add_noise_std=req.add_noise_std,
            )
        except MetadataValidationError as exc:
            raise InvalidAnalysisRequestError(str(exc)) from exc

        reader_cls = self._registry.resolve(obs_path)
        reader = reader_cls(obs_path)
        try:
            ds = reader.inspect()
            if ds.mode != ObservationMode.SEARCH:
                raise ProcessingIncompatibleError(
                    f"Injection requires ObservationMode.SEARCH, got {ds.mode!r}."
                )
            if ds.time_axis is None or ds.time_axis.tsamp_s is None:
                raise ProcessingIncompatibleError("Observation is missing tsamp_s.")
            if not ds.freq_axis.is_known or ds.freq_axis.is_subint_dependent:
                raise ProcessingIncompatibleError(
                    "Observation requires a known shared frequency grid."
                )

            n_elements = math.prod(int(d) for d in ds.shape)
            if n_elements > self._settings.max_product_elements:
                raise ResourceLimitExceededError(
                    f"Observation array ({n_elements} elements) exceeds "
                    f"max_product_elements ({self._settings.max_product_elements})."
                )
            blk = reader.read_block(
                start=0, count=ds.shape[0], apply_scaling=True, apply_weights=False
            )
        finally:
            reader.close()

        inj_id = str(uuid.uuid4())
        try:
            injected = inject_pulsar_signal(
                blk.data,
                ds.freq_axis,
                ds.time_axis.tsamp_s,
                cfg,
                polarization=ds.polarization,
                tstart_mjd=ds.tstart_mjd,
                channel_weights=None,
                valid_mask=None,
                data_units=ds.data_units,
                source_observation_id=obs_rec.observation_id,
                injection_id=inj_id,
            )
        except (MetadataValidationError, StructuralValidationError) as exc:
            raise InvalidAnalysisRequestError(str(exc)) from exc

        # Serialize & hash outside lock
        payload, payload_sha = _serialize_injected_npz(injected)
        payload_bytes = len(payload)
        if payload_bytes > self._settings.max_product_bytes:
            raise ResourceLimitExceededError(
                f"Persisted injection payload ({payload_bytes} bytes) exceeds "
                f"max_product_bytes ({self._settings.max_product_bytes} bytes)."
            )

        p = injected.provenance
        rec = InjectionRecord(
            injection_id=inj_id,
            source_observation_id=obs_rec.observation_id,
            source_sha256=obs_rec.sha256,
            signal_model=req.pulse_shape,
            period_s=p.period_s,
            p_dot=p.p_dot,
            dm_pc_cm3=p.dm_pc_cm3,
            ref_freq_mhz=p.ref_freq_mhz,
            dispersion_constant=p.dispersion_constant,
            pulse_width=p.pulse_width,
            amplitude_used=p.amplitude_used,
            requested_snr=p.requested_snr,
            measured_pre_fold_snr=p.measured_pre_fold_snr,
            phase0=p.phase0,
            seed=p.seed,
            tsamp_s=p.tsamp_s,
            n_time=p.n_time,
            n_chan=p.n_chan,
            injected_at_utc=p.injected_at_utc,
            engine_version=p.engine_version,
        )

        manifest: dict[str, Any] = {
            "injection_id": inj_id,
            "payload_sha256": payload_sha,
            "payload_size_bytes": payload_bytes,
            "shape": [int(d) for d in injected.shape],
            "dtype": str(injected.data.dtype),
            "tsamp_s": p.tsamp_s,
            "data_units": injected.data_units,
            "freq_axis": {
                "n_chan": injected.freq_axis.n_chan,
                "unit": injected.freq_axis.unit,
                "fch1_mhz": injected.freq_axis.fch1_mhz,
                "foff_mhz": injected.freq_axis.foff_mhz,
                "channel_bandwidth_mhz": injected.freq_axis.channel_bandwidth_mhz,
                "order": str(
                    injected.freq_axis.order.value
                    if hasattr(injected.freq_axis.order, "value")
                    else injected.freq_axis.order
                ),
            },
            "polarization": {
                "n_pol": injected.polarization.n_pol,
                "pol_type": str(
                    injected.polarization.pol_type.value
                    if hasattr(injected.polarization.pol_type, "value")
                    else injected.polarization.pol_type
                ),
                "labels": list(injected.polarization.labels)
                if injected.polarization.labels is not None
                else None,
            },
            "tstart_mjd": (
                {
                    "imjd": injected.tstart_mjd.imjd,
                    "smjd": injected.tstart_mjd.smjd,
                    "offs": float(injected.tstart_mjd.offs),
                    "mjd_float": injected.tstart_mjd.mjd_float,
                    "time_scale": injected.tstart_mjd.time_scale,
                    "reference_frame": injected.tstart_mjd.reference_frame,
                    "timestamp_convention": injected.tstart_mjd.timestamp_convention,
                    "source": injected.tstart_mjd.source,
                }
                if injected.tstart_mjd is not None
                else None
            ),
            "config": {
                "period_s": cfg.period_s,
                "dm_pc_cm3": cfg.dm_pc_cm3,
                "pulse_width": cfg.pulse_width,
                "pulse_shape": cfg.pulse_shape,
                "amplitude": cfg.amplitude,
                "target_snr": cfg.target_snr,
                "phase0": cfg.phase0,
                "p_dot": cfg.p_dot,
                "ref_freq_mhz": (
                    "inf"
                    if cfg.ref_freq_mhz is not None and math.isinf(cfg.ref_freq_mhz)
                    else cfg.ref_freq_mhz
                ),
                "dispersion_constant": cfg.dispersion_constant,
                "seed": cfg.seed,
                "add_noise_std": cfg.add_noise_std,
                "components": (
                    [
                        {
                            "center_offset": c.center_offset,
                            "width_fwhm": c.width_fwhm,
                            "relative_amplitude": c.relative_amplitude,
                        }
                        for c in cfg.components
                    ]
                    if cfg.components is not None
                    else None
                ),
            },
        }

        manifest_bytes = json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")
        record_bytes = json.dumps(rec.model_dump(mode="json"), sort_keys=True, indent=2, allow_nan=False).encode("utf-8")

        created: list[Path] = []
        with self._lock:
            current_bytes = self._total_payload_bytes()
            if current_bytes + payload_bytes > self._settings.max_product_storage_bytes:
                raise ResourceLimitExceededError(
                    f"Injection payload ({payload_bytes} bytes) would exceed cumulative storage "
                    f"quota ({self._settings.max_product_storage_bytes} bytes; using {current_bytes} bytes)."
                )
            p_path = self._payloads_dir / f"{inj_id}.npz"
            m_path = self._manifests_dir / f"{inj_id}.json"
            r_path = self._records_dir / f"{inj_id}.json"
            try:
                atomic_write_bytes(p_path, payload)
                created.append(p_path)
                atomic_write_bytes(m_path, manifest_bytes)
                created.append(m_path)
                atomic_write_bytes(r_path, record_bytes)
                created.append(r_path)
            except Exception:
                for path in reversed(created):
                    if path.exists():
                        try:
                            path.unlink()
                        except OSError:
                            pass
                raise
        return rec

    def get_injection(self, injection_id: str) -> InjectionRecord:
        safe_id = self._safe_id(injection_id, InjectionNotFoundError)
        path = self._records_dir / f"{safe_id}.json"
        if not path.is_file():
            raise InjectionNotFoundError(injection_id)
        try:
            return InjectionRecord.model_validate(json.loads(path.read_text(encoding="utf-8")))
        except Exception as exc:
            raise CorruptedRecordError(
                f"Injection record '{injection_id}' is corrupted or unreadable."
            ) from exc

    def _load_injected(self, injection_id: str) -> tuple[InjectedObservation, InjectionConfig]:
        safe_id = self._safe_id(injection_id, InjectionNotFoundError)
        with self._lock:
            rec_path = self._records_dir / f"{safe_id}.json"
            man_path = self._manifests_dir / f"{safe_id}.json"
            pay_path = self._payloads_dir / f"{safe_id}.npz"
            if not rec_path.is_file():
                raise InjectionNotFoundError(injection_id)
            if not man_path.is_file() or not pay_path.is_file():
                raise CorruptedRecordError(
                    f"Persisted files for injection '{injection_id}' are incomplete or missing."
                )
            try:
                rec = InjectionRecord.model_validate(json.loads(rec_path.read_text(encoding="utf-8")))
                manifest = json.loads(man_path.read_text(encoding="utf-8"))
                payload_bytes = pay_path.read_bytes()
            except Exception as exc:
                raise CorruptedRecordError(
                    f"Persisted metadata for injection '{injection_id}' is corrupted."
                ) from exc

        actual_sha = hashlib.sha256(payload_bytes).hexdigest()
        if actual_sha != manifest.get("payload_sha256"):
            raise CorruptedRecordError(
                f"SHA-256 mismatch for injection '{injection_id}' payload."
            )
        if manifest.get("injection_id") != rec.injection_id:
            raise CorruptedRecordError(
                f"Manifest injection_id mismatch for '{injection_id}'."
            )

        try:
            with np.load(io.BytesIO(payload_bytes), allow_pickle=False) as npz:
                if "data" not in npz:
                    raise CorruptedRecordError("Injection NPZ payload is missing 'data'.")
                data = npz["data"]
                if list(data.shape) != manifest["shape"] or str(data.dtype) != manifest["dtype"]:
                    raise CorruptedRecordError(
                        f"Injection '{injection_id}' array shape/dtype mismatch."
                    )
                fa = manifest["freq_axis"]
                order = FrequencyOrder(fa["order"]) if fa.get("order") else FrequencyOrder.UNKNOWN
                if "freq_centers_mhz" in npz:
                    freq_axis = FrequencyAxis(
                        n_chan=fa["n_chan"],
                        unit=fa["unit"],
                        centers_mhz=npz["freq_centers_mhz"],
                        channel_bandwidth_mhz=fa.get("channel_bandwidth_mhz"),
                        order=order,
                    )
                else:
                    freq_axis = FrequencyAxis(
                        n_chan=fa["n_chan"],
                        unit=fa["unit"],
                        fch1_mhz=fa.get("fch1_mhz"),
                        foff_mhz=fa.get("foff_mhz"),
                        channel_bandwidth_mhz=fa.get("channel_bandwidth_mhz"),
                        order=order,
                    )
                pm = manifest["polarization"]
                pol = PolarizationMetadata(
                    n_pol=pm["n_pol"],
                    pol_type=PolarizationType(pm["pol_type"]),
                    labels=tuple(pm["labels"]) if pm.get("labels") is not None else None,
                )
                tm = manifest.get("tstart_mjd")
                epoch = (
                    TimeEpoch(
                        imjd=tm["imjd"],
                        smjd=tm["smjd"],
                        offs=tm["offs"],
                        mjd_float=tm["mjd_float"],
                        time_scale=tm["time_scale"],
                        reference_frame=tm["reference_frame"],
                        timestamp_convention=tm["timestamp_convention"],
                        source=tm["source"],
                    )
                    if tm is not None
                    else None
                )
                cm = manifest["config"]
                comps = (
                    tuple(
                        PulseComponent(
                            center_offset=c["center_offset"],
                            width_fwhm=c["width_fwhm"],
                            relative_amplitude=c["relative_amplitude"],
                        )
                        for c in cm["components"]
                    )
                    if cm.get("components") is not None
                    else None
                )
                cfg = InjectionConfig(
                    period_s=cm["period_s"],
                    dm_pc_cm3=cm["dm_pc_cm3"],
                    pulse_width=cm["pulse_width"],
                    pulse_shape=cm["pulse_shape"],
                    amplitude=cm["amplitude"],
                    target_snr=cm["target_snr"],
                    phase0=cm["phase0"],
                    p_dot=cm["p_dot"],
                    ref_freq_mhz=(
                        float("inf") if cm.get("ref_freq_mhz") == "inf" else cm.get("ref_freq_mhz")
                    ),
                    dispersion_constant=cm["dispersion_constant"],
                    seed=cm["seed"],
                    add_noise_std=cm["add_noise_std"],
                    components=comps,
                )
                prov = InjectionProvenance(
                    injection_id=rec.injection_id,
                    source_observation_id=rec.source_observation_id,
                    signal_model=rec.signal_model,
                    period_s=rec.period_s,
                    p_dot=rec.p_dot,
                    dm_pc_cm3=rec.dm_pc_cm3,
                    ref_freq_mhz=rec.ref_freq_mhz,
                    dispersion_constant=rec.dispersion_constant,
                    pulse_width=rec.pulse_width,
                    amplitude_used=rec.amplitude_used,
                    requested_snr=rec.requested_snr,
                    measured_pre_fold_snr=rec.measured_pre_fold_snr,
                    phase0=rec.phase0,
                    seed=rec.seed,
                    tsamp_s=rec.tsamp_s,
                    n_time=rec.n_time,
                    n_chan=rec.n_chan,
                    injected_at_utc=rec.injected_at_utc,
                    engine_version=rec.engine_version,
                )
                injected = InjectedObservation(
                    data=data,
                    time_axis=TimeAxis(n_samples=data.shape[0], tsamp_s=manifest["tsamp_s"]),
                    freq_axis=freq_axis,
                    polarization=pol,
                    tstart_mjd=epoch,
                    channel_weights=npz["channel_weights"] if "channel_weights" in npz else None,
                    valid_mask=npz["valid_mask"] if "valid_mask" in npz else None,
                    data_units=manifest.get("data_units"),
                    provenance=prov,
                )
                return injected, cfg
        except CorruptedRecordError:
            raise
        except Exception as exc:
            raise CorruptedRecordError(
                f"Failed to deserialize persisted injection '{injection_id}'."
            ) from exc

    def recover(self, injection_id: str, req: RecoverRequest) -> RecoveryRecord:
        if req.n_bin > self._settings.max_fold_bins:
            raise ResourceLimitExceededError(
                f"Requested n_bin ({req.n_bin}) exceeds max_fold_bins ({self._settings.max_fold_bins})."
            )
        injected, cfg = self._load_injected(injection_id)

        rec_id = str(uuid.uuid4())
        _, _, report = run_injection_recovery(
            injected,
            cfg,
            n_bin=req.n_bin,
            trial_dm_pc_cm3=req.trial_dm_pc_cm3,
            trial_period_s=req.trial_period_s,
            trial_p_dot=req.trial_p_dot,
            block_size=req.block_size,
            recovery_id=rec_id,
        )
        report_dict = report.to_dict()
        payload = json.dumps(report_dict, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")
        with self._lock:
            atomic_write_bytes(self._recoveries_dir / f"{rec_id}.json", payload)

        return RecoveryRecord(
            recovery_id=rec_id,
            injection_id=injected.provenance.injection_id,
            source_observation_id=report.source_observation_id,
            created_at_utc=report.created_at_utc,
            recovery_mode=report.recovery_mode,
            classification=report.metrics.classification,
            metrics=report.metrics.to_dict(),
        )

    def get_recovery_report(self, recovery_id: str) -> RecoveryReportResponse:
        safe_id = self._safe_id(recovery_id, RecoveryNotFoundError)
        path = self._recoveries_dir / f"{safe_id}.json"
        if not path.is_file():
            raise RecoveryNotFoundError(recovery_id)
        try:
            raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
            return RecoveryReportResponse.model_validate(raw)
        except Exception as exc:
            raise CorruptedRecordError(
                f"Recovery report '{recovery_id}' is corrupted or unreadable."
            ) from exc

    def get_recovery(self, recovery_id: str) -> RecoveryRecord:
        rep = self.get_recovery_report(recovery_id)
        return RecoveryRecord(
            recovery_id=rep.recovery_id,
            injection_id=rep.injection_id,
            source_observation_id=rep.source_observation_id,
            created_at_utc=rep.created_at_utc,
            recovery_mode=rep.recovery_mode,
            classification=str(rep.metrics["classification"]),
            metrics=rep.metrics,
        )
