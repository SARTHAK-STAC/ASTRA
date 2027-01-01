"""Service layer for ASTRA v0.5 synthetic pulsar injection and recovery."""

from __future__ import annotations

import json
import math
import threading
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from astra.astronomy import (
    InjectedObservation,
    InjectionConfig,
    MetadataValidationError,
    ObservationMode,
    PsrfitsReader,
    ReaderRegistry,
    SigprocFilterbankReader,
    StructuralValidationError,
    inject_pulsar_signal,
    run_injection_recovery,
)

from app.config import Settings
from app.errors import (
    AstraAPIError,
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


class InjectionService:
    """In-memory bounded registry + atomic JSON provenance store for v0.5 injection/recovery."""

    def __init__(self, settings: Settings, observation_storage: ObservationStorage) -> None:
        self._settings = settings
        self._obs_storage = observation_storage
        self._lock = threading.RLock()
        self._injections_dir = settings.data_root / "injections"
        self._recoveries_dir = settings.data_root / "recoveries"
        self._injections_dir.mkdir(parents=True, exist_ok=True)
        self._recoveries_dir.mkdir(parents=True, exist_ok=True)
        self._injected_cache: dict[str, tuple[InjectedObservation, InjectionConfig]] = {}
        self._registry = ReaderRegistry()
        self._registry.register(SigprocFilterbankReader)
        self._registry.register(PsrfitsReader)

    def _safe_id(self, raw_id: str, exc_cls: type[AstraAPIError]) -> str:
        try:
            return validate_uuid(raw_id, label="id")
        except ValueError as exc:
            raise exc_cls(raw_id) from exc

    def create_injection(self, observation_id: str, req: InjectionRequest) -> InjectionRecord:
        obs_rec = self._obs_storage.get_metadata(observation_id)
        obs_path = self._obs_storage.file_path(obs_rec.stored_filename)
        if not obs_path.is_file():
            raise InvalidAnalysisRequestError(f"Source observation file is unavailable.")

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
        payload = json.dumps(rec.model_dump(mode="json"), sort_keys=True, indent=2, allow_nan=False).encode("utf-8")
        with self._lock:
            atomic_write_bytes(self._injections_dir / f"{inj_id}.json", payload)
            self._injected_cache[inj_id] = (injected, cfg)
        return rec

    def get_injection(self, injection_id: str) -> InjectionRecord:
        safe_id = self._safe_id(injection_id, InjectionNotFoundError)
        path = self._injections_dir / f"{safe_id}.json"
        if not path.is_file():
            raise InjectionNotFoundError(injection_id)
        return InjectionRecord.model_validate(json.loads(path.read_text(encoding="utf-8")))

    def recover(self, injection_id: str, req: RecoverRequest) -> RecoveryRecord:
        if req.n_bin > self._settings.max_fold_bins:
            raise ResourceLimitExceededError(
                f"Requested n_bin ({req.n_bin}) exceeds max_fold_bins ({self._settings.max_fold_bins})."
            )
        safe_id = self._safe_id(injection_id, InjectionNotFoundError)
        with self._lock:
            entry = self._injected_cache.get(safe_id)
        if entry is None:
            raise InjectionNotFoundError(injection_id)
        injected, cfg = entry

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
            injection_id=safe_id,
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
        raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return RecoveryReportResponse.model_validate(raw)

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
