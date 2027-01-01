"""Scientific analysis service delegating strictly to the ASTRA v0.1 engine."""

from __future__ import annotations

import math
import uuid
from datetime import datetime, timezone
from typing import Any, Literal

import numpy as np

import astra
from astra.ingestion import InvalidSignalDataError, SignalDataset
from astra.signal import (
    compute_fft_spectrum,
    compute_psd_welch,
    compute_spectrogram,
    extract_features,
    find_spectral_peaks,
)

from app.config import Settings
from app.errors import (
    AstraAPIError,
    InvalidAnalysisRequestError,
    ResourceLimitExceededError,
)
from app.schemas.analysis import (
    FeaturesRequest,
    FeaturesResponse,
    FFTRequest,
    FFTResponse,
    PeakItem,
    PeaksRequest,
    PeaksResponse,
    PreviewResponse,
    STFTRequest,
    STFTResponse,
    WelchRequest,
    WelchResponse,
)
from app.schemas.datasets import DatasetRecord
from app.schemas.provenance import AnalysisRecord
from app.services.dataset_service import DatasetService
from app.storage.provenance import ProvenanceStorage, sha256_canonical

AnalysisType = Literal["fft", "peaks", "welch", "stft", "features"]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _estimate_stft_frames(
    n_samples: int,
    nperseg: int,
    noverlap: int,
    *,
    boundary: str | None,
    padded: bool,
) -> int:
    """Estimate frame count matching ``scipy.signal.stft`` geometry before allocation."""
    hop = nperseg - noverlap
    effective_len = n_samples + (nperseg if boundary is not None else 0)
    if effective_len < nperseg:
        return 1 if padded else 0
    if padded:
        remainder = (effective_len - nperseg) % hop
        if remainder != 0:
            effective_len += hop - remainder
    return ((effective_len - nperseg) // hop) + 1


def _estimate_json_bytes(n_floats: int) -> int:
    # Conservative estimate for serialized IEEE-754 float list elements (~20 bytes/num)
    return n_floats * 20


class AnalysisService:
    """Runs v0.1 signal analysis with resource limits and persistent provenance."""

    def __init__(
        self,
        settings: Settings,
        datasets: DatasetService,
        provenance: ProvenanceStorage,
    ) -> None:
        self._settings = settings
        self._datasets = datasets
        self._provenance = provenance

    def _select_channel(
        self, ds: SignalDataset, channel: int | str
    ) -> tuple[int, str, np.ndarray]:
        try:
            index, name = ds._resolve_channel_index(channel)
            arr = ds.select_channel(index)
            return index, name, arr
        except InvalidSignalDataError as exc:
            raise InvalidAnalysisRequestError(str(exc)) from exc

    def _record_success(
        self,
        *,
        analysis_id: str,
        record: DatasetRecord,
        analysis_type: AnalysisType,
        effective_parameters: dict[str, Any],
        canonical_result: dict[str, Any],
    ) -> None:
        source_deleted = not self._datasets.dataset_exists(record.dataset_id)
        prov = AnalysisRecord(
            analysis_id=analysis_id,
            dataset_id=record.dataset_id,
            dataset_sha256=record.sha256,
            analysis_type=analysis_type,
            effective_parameters=effective_parameters,
            load_options=record.load_options.model_dump(mode="json"),
            engine_version=astra.__version__,
            created_at_utc=_utc_now(),
            status="succeeded",
            result_sha256=sha256_canonical(canonical_result),
            error=None,
            source_dataset_deleted=source_deleted,
        )
        self._provenance.save_record(prov)

    def _record_failure(
        self,
        *,
        analysis_id: str,
        record: DatasetRecord,
        analysis_type: AnalysisType,
        effective_parameters: dict[str, Any],
        error: AstraAPIError,
    ) -> None:
        source_deleted = not self._datasets.dataset_exists(record.dataset_id)
        prov = AnalysisRecord(
            analysis_id=analysis_id,
            dataset_id=record.dataset_id,
            dataset_sha256=record.sha256,
            analysis_type=analysis_type,
            effective_parameters=effective_parameters,
            load_options=record.load_options.model_dump(mode="json"),
            engine_version=astra.__version__,
            created_at_utc=_utc_now(),
            status="failed",
            result_sha256=None,
            error={"code": error.error_code, "message": error.message},
            source_dataset_deleted=source_deleted,
        )
        self._provenance.save_record(prov)

    def get_analysis_record(self, analysis_id: str) -> AnalysisRecord:
        return self._provenance.get_record(analysis_id)

    def preview_dataset(
        self,
        dataset_id: str,
        *,
        channel: int | str = 0,
        offset: int = 0,
        limit: int = 1000,
    ) -> PreviewResponse:
        if offset < 0:
            raise InvalidAnalysisRequestError("offset must be >= 0.")
        if limit < 1:
            raise InvalidAnalysisRequestError("limit must be >= 1.")
        if limit > self._settings.max_preview_samples:
            raise ResourceLimitExceededError(
                f"Requested preview limit ({limit}) exceeds max_preview_samples "
                f"({self._settings.max_preview_samples}).",
                details={
                    "limit": limit,
                    "max_preview_samples": self._settings.max_preview_samples,
                },
            )

        record, ds = self._datasets.load_dataset(dataset_id)
        if offset >= ds.num_samples:
            raise InvalidAnalysisRequestError(
                f"offset ({offset}) must be strictly less than total samples ({ds.num_samples})."
            )

        channel_index, channel_name, arr = self._select_channel(ds, channel)
        end = min(offset + limit, ds.num_samples)
        window = arr[offset:end]

        samples_out: list[float | None] = []
        non_finite_indices: list[int] = []
        for rel_idx, val in enumerate(window.tolist()):
            if math.isfinite(val):
                samples_out.append(float(val))
            else:
                samples_out.append(None)
                non_finite_indices.append(offset + rel_idx)

        if ds.sampling_rate_hz is not None:
            times = [float((offset + i) / ds.sampling_rate_hz) for i in range(window.size)]
            time_unit = "s"
        else:
            times = [float(offset + i) for i in range(window.size)]
            time_unit = "samples"

        return PreviewResponse(
            dataset_id=record.dataset_id,
            channel_index=channel_index,
            channel_name=channel_name,
            num_channels=ds.num_channels,
            total_samples=ds.num_samples,
            offset=offset,
            returned_samples=len(samples_out),
            sampling_rate_hz=ds.sampling_rate_hz,
            duration_s=ds.duration_s,
            units=ds.units,
            samples=samples_out,
            non_finite_indices=non_finite_indices,
            times=times,
            time_unit=time_unit,
        )

    def run_fft(self, dataset_id: str, request: FFTRequest) -> FFTResponse:
        record, ds = self._datasets.load_dataset(dataset_id)
        analysis_id = str(uuid.uuid4())
        effective_params: dict[str, Any] = {
            "channel": request.channel,
            "window": request.window,
            "n_fft": request.n_fft if request.n_fft is not None else ds.num_samples,
            "remove_mean": request.remove_mean,
        }
        try:
            channel_index, channel_name, arr = self._select_channel(ds, request.channel)
            effective_params["channel_index"] = channel_index
            effective_params["channel_name"] = channel_name

            n_fft = effective_params["n_fft"]
            if n_fft > self._settings.max_fft_size:
                raise ResourceLimitExceededError(
                    f"n_fft ({n_fft}) exceeds max_fft_size ({self._settings.max_fft_size}).",
                    details={"n_fft": n_fft, "max_fft_size": self._settings.max_fft_size},
                )
            n_bins = n_fft // 2 + 1
            if n_bins > self._settings.max_response_bins:
                raise ResourceLimitExceededError(
                    f"FFT output bin count ({n_bins}) exceeds max_response_bins "
                    f"({self._settings.max_response_bins}).",
                    details={"n_bins": n_bins, "max_response_bins": self._settings.max_response_bins},
                )
            if _estimate_json_bytes(2 * n_bins) > self._settings.max_response_bytes:
                raise ResourceLimitExceededError(
                    "Estimated FFT JSON response exceeds max_response_bytes."
                )

            spec = compute_fft_spectrum(
                arr,
                sampling_rate_hz=ds.sampling_rate_hz,
                window=request.window,
                n_fft=request.n_fft,
                remove_mean=request.remove_mean,
                amplitude_unit=ds.units,
            )

            effective_params.update(
                {
                    "n_samples": spec.n_samples,
                    "n_fft": spec.n_fft,
                    "window": spec.window_name,
                    "sampling_rate_hz": spec.sampling_rate_hz,
                    "frequency_unit": spec.frequency_unit,
                    "amplitude_unit": spec.amplitude_unit,
                }
            )
            freqs_list = spec.frequencies.tolist()
            amps_list = spec.amplitudes.tolist()
            notes = [
                "Single-sided amplitude spectrum normalized by window coherent gain.",
                "Zero padding refines bin_spacing without improving physical frequency_resolution.",
            ]
            if spec.sampling_rate_hz is None:
                notes.append("Sampling rate is unknown; frequencies are reported in cycles/sample.")

            canonical_result = {
                "analysis_type": "fft",
                "frequencies": freqs_list,
                "amplitudes": amps_list,
                "frequency_unit": spec.frequency_unit,
                "amplitude_unit": spec.amplitude_unit,
                "n_samples": spec.n_samples,
                "n_fft": spec.n_fft,
                "coherent_gain": spec.coherent_gain,
                "frequency_resolution": spec.frequency_resolution,
                "bin_spacing": spec.bin_spacing,
            }
            self._record_success(
                analysis_id=analysis_id,
                record=record,
                analysis_type="fft",
                effective_parameters=effective_params,
                canonical_result=canonical_result,
            )
            return FFTResponse(
                analysis_id=analysis_id,
                dataset_id=record.dataset_id,
                channel_index=channel_index,
                channel_name=channel_name,
                frequencies=freqs_list,
                amplitudes=amps_list,
                frequency_unit=spec.frequency_unit,
                amplitude_unit=spec.amplitude_unit,
                sampling_rate_hz=spec.sampling_rate_hz,
                n_samples=spec.n_samples,
                n_fft=spec.n_fft,
                zero_padded=spec.zero_padded,
                window_name=spec.window_name,
                coherent_gain=spec.coherent_gain,
                frequency_resolution=spec.frequency_resolution,
                bin_spacing=spec.bin_spacing,
                effective_parameters=effective_params,
                scientific_notes=notes,
            )
        except AstraAPIError as exc:
            self._record_failure(
                analysis_id=analysis_id,
                record=record,
                analysis_type="fft",
                effective_parameters=effective_params,
                error=exc,
            )
            raise
        except (ValueError, OverflowError) as exc:
            api_err = InvalidAnalysisRequestError(str(exc))
            self._record_failure(
                analysis_id=analysis_id,
                record=record,
                analysis_type="fft",
                effective_parameters=effective_params,
                error=api_err,
            )
            raise api_err from exc

    def run_peaks(self, dataset_id: str, request: PeaksRequest) -> PeaksResponse:
        record, ds = self._datasets.load_dataset(dataset_id)
        analysis_id = str(uuid.uuid4())
        effective_params: dict[str, Any] = {
            "channel": request.channel,
            "window": request.window,
            "n_fft": request.n_fft if request.n_fft is not None else ds.num_samples,
            "remove_mean": request.remove_mean,
            "max_peaks": request.max_peaks,
            "min_height": request.min_height,
            "min_prominence": request.min_prominence,
            "min_distance": request.min_distance,
            "exclude_dc": request.exclude_dc,
        }
        try:
            channel_index, channel_name, arr = self._select_channel(ds, request.channel)
            effective_params["channel_index"] = channel_index
            effective_params["channel_name"] = channel_name

            n_fft = effective_params["n_fft"]
            if n_fft > self._settings.max_fft_size:
                raise ResourceLimitExceededError(
                    f"n_fft ({n_fft}) exceeds max_fft_size ({self._settings.max_fft_size})."
                )
            if request.max_peaks is not None and request.max_peaks > self._settings.max_peaks_limit:
                raise ResourceLimitExceededError(
                    f"max_peaks ({request.max_peaks}) exceeds max_peaks_limit "
                    f"({self._settings.max_peaks_limit})."
                )

            spec = compute_fft_spectrum(
                arr,
                sampling_rate_hz=ds.sampling_rate_hz,
                window=request.window,
                n_fft=request.n_fft,
                remove_mean=request.remove_mean,
                amplitude_unit=ds.units,
            )
            peaks = find_spectral_peaks(
                spec,
                max_peaks=request.max_peaks,
                min_height=request.min_height,
                min_prominence=request.min_prominence,
                min_distance=request.min_distance,
                exclude_dc=request.exclude_dc,
            )

            effective_params.update(
                {
                    "n_samples": spec.n_samples,
                    "n_fft": spec.n_fft,
                    "window": spec.window_name,
                    "sampling_rate_hz": spec.sampling_rate_hz,
                    "frequency_unit": spec.frequency_unit,
                }
            )
            peak_items = [
                PeakItem(
                    frequency=p.frequency,
                    amplitude=p.amplitude,
                    bin_index=p.bin_index,
                    frequency_unit=p.frequency_unit,
                )
                for p in peaks
            ]
            canonical_result = {
                "analysis_type": "peaks",
                "peaks": [item.model_dump(mode="json") for item in peak_items],
                "frequency_unit": spec.frequency_unit,
                "amplitude_unit": spec.amplitude_unit,
                "frequency_resolution": spec.frequency_resolution,
                "bin_spacing": spec.bin_spacing,
            }
            self._record_success(
                analysis_id=analysis_id,
                record=record,
                analysis_type="peaks",
                effective_parameters=effective_params,
                canonical_result=canonical_result,
            )
            return PeaksResponse(
                analysis_id=analysis_id,
                dataset_id=record.dataset_id,
                channel_index=channel_index,
                channel_name=channel_name,
                peaks=peak_items,
                peak_count=len(peak_items),
                frequency_unit=spec.frequency_unit,
                amplitude_unit=spec.amplitude_unit,
                sampling_rate_hz=spec.sampling_rate_hz,
                frequency_resolution=spec.frequency_resolution,
                bin_spacing=spec.bin_spacing,
                effective_parameters=effective_params,
            )
        except AstraAPIError as exc:
            self._record_failure(
                analysis_id=analysis_id,
                record=record,
                analysis_type="peaks",
                effective_parameters=effective_params,
                error=exc,
            )
            raise
        except (ValueError, OverflowError) as exc:
            api_err = InvalidAnalysisRequestError(str(exc))
            self._record_failure(
                analysis_id=analysis_id,
                record=record,
                analysis_type="peaks",
                effective_parameters=effective_params,
                error=api_err,
            )
            raise api_err from exc

    def run_welch(self, dataset_id: str, request: WelchRequest) -> WelchResponse:
        record, ds = self._datasets.load_dataset(dataset_id)
        analysis_id = str(uuid.uuid4())
        resolved_nperseg = (
            request.nperseg if request.nperseg is not None else min(256, ds.num_samples)
        )
        resolved_noverlap = (
            request.noverlap if request.noverlap is not None else resolved_nperseg // 2
        )
        resolved_nfft = request.n_fft if request.n_fft is not None else resolved_nperseg
        effective_params: dict[str, Any] = {
            "channel": request.channel,
            "window": request.window,
            "nperseg": resolved_nperseg,
            "noverlap": resolved_noverlap,
            "n_fft": resolved_nfft,
            "detrend": request.detrend,
        }
        try:
            channel_index, channel_name, arr = self._select_channel(ds, request.channel)
            effective_params["channel_index"] = channel_index
            effective_params["channel_name"] = channel_name

            if resolved_nperseg > self._settings.max_welch_nperseg:
                raise ResourceLimitExceededError(
                    f"nperseg ({resolved_nperseg}) exceeds max_welch_nperseg "
                    f"({self._settings.max_welch_nperseg})."
                )
            if resolved_nfft > self._settings.max_welch_nfft:
                raise ResourceLimitExceededError(
                    f"n_fft ({resolved_nfft}) exceeds max_welch_nfft "
                    f"({self._settings.max_welch_nfft})."
                )
            n_bins = resolved_nfft // 2 + 1
            if n_bins > self._settings.max_response_bins:
                raise ResourceLimitExceededError(
                    f"Welch output bin count ({n_bins}) exceeds max_response_bins "
                    f"({self._settings.max_response_bins})."
                )

            psd_res = compute_psd_welch(
                arr,
                sampling_rate_hz=ds.sampling_rate_hz,
                window=request.window,
                nperseg=request.nperseg,
                noverlap=request.noverlap,
                n_fft=request.n_fft,
                detrend=request.detrend,
                amplitude_unit=ds.units,
            )
            effective_params.update(
                {
                    "n_samples": psd_res.n_samples,
                    "nperseg": psd_res.nperseg,
                    "noverlap": psd_res.noverlap,
                    "n_fft": psd_res.n_fft,
                    "window": psd_res.window_name,
                    "sampling_rate_hz": psd_res.sampling_rate_hz,
                    "frequency_unit": psd_res.frequency_unit,
                    "psd_unit": psd_res.psd_unit,
                }
            )
            freqs_list = psd_res.frequencies.tolist()
            psd_list = psd_res.psd.tolist()
            notes = [
                "Welch PSD uses scaling='density' (power per unit frequency), distinct from FFT amplitude spectrum."
            ]
            if psd_res.sampling_rate_hz is None:
                notes.append("Sampling rate is unknown; frequencies are reported in cycles/sample.")

            canonical_result = {
                "analysis_type": "welch",
                "frequencies": freqs_list,
                "psd": psd_list,
                "frequency_unit": psd_res.frequency_unit,
                "psd_unit": psd_res.psd_unit,
                "nperseg": psd_res.nperseg,
                "noverlap": psd_res.noverlap,
                "n_fft": psd_res.n_fft,
            }
            self._record_success(
                analysis_id=analysis_id,
                record=record,
                analysis_type="welch",
                effective_parameters=effective_params,
                canonical_result=canonical_result,
            )
            return WelchResponse(
                analysis_id=analysis_id,
                dataset_id=record.dataset_id,
                channel_index=channel_index,
                channel_name=channel_name,
                frequencies=freqs_list,
                psd=psd_list,
                frequency_unit=psd_res.frequency_unit,
                psd_unit=psd_res.psd_unit,
                sampling_rate_hz=psd_res.sampling_rate_hz,
                n_samples=psd_res.n_samples,
                nperseg=psd_res.nperseg,
                noverlap=psd_res.noverlap,
                n_fft=psd_res.n_fft,
                window_name=psd_res.window_name,
                effective_parameters=effective_params,
                scientific_notes=notes,
            )
        except AstraAPIError as exc:
            self._record_failure(
                analysis_id=analysis_id,
                record=record,
                analysis_type="welch",
                effective_parameters=effective_params,
                error=exc,
            )
            raise
        except (ValueError, OverflowError) as exc:
            api_err = InvalidAnalysisRequestError(str(exc))
            self._record_failure(
                analysis_id=analysis_id,
                record=record,
                analysis_type="welch",
                effective_parameters=effective_params,
                error=api_err,
            )
            raise api_err from exc

    def run_stft(self, dataset_id: str, request: STFTRequest) -> STFTResponse:
        record, ds = self._datasets.load_dataset(dataset_id)
        analysis_id = str(uuid.uuid4())
        resolved_nperseg = (
            request.nperseg if request.nperseg is not None else min(256, ds.num_samples)
        )
        resolved_noverlap = (
            request.noverlap if request.noverlap is not None else resolved_nperseg // 2
        )
        resolved_nfft = request.n_fft if request.n_fft is not None else resolved_nperseg
        effective_params: dict[str, Any] = {
            "channel": request.channel,
            "window": request.window,
            "nperseg": resolved_nperseg,
            "noverlap": resolved_noverlap,
            "n_fft": resolved_nfft,
            "detrend": request.detrend,
            "boundary": request.boundary,
            "padded": request.padded,
            "scaling": "spectrum",
        }
        try:
            channel_index, channel_name, arr = self._select_channel(ds, request.channel)
            effective_params["channel_index"] = channel_index
            effective_params["channel_name"] = channel_name

            if resolved_nperseg > self._settings.max_stft_nperseg:
                raise ResourceLimitExceededError(
                    f"nperseg ({resolved_nperseg}) exceeds max_stft_nperseg "
                    f"({self._settings.max_stft_nperseg})."
                )
            if resolved_nfft > self._settings.max_stft_nfft:
                raise ResourceLimitExceededError(
                    f"n_fft ({resolved_nfft}) exceeds max_stft_nfft "
                    f"({self._settings.max_stft_nfft})."
                )

            if resolved_nperseg >= 2 and 0 <= resolved_noverlap < resolved_nperseg and resolved_nperseg <= ds.num_samples:
                est_freqs = resolved_nfft // 2 + 1
                est_times = _estimate_stft_frames(
                    ds.num_samples,
                    resolved_nperseg,
                    resolved_noverlap,
                    boundary=request.boundary,
                    padded=request.padded,
                )
                est_cells = est_freqs * est_times
                if est_cells > self._settings.max_stft_cells:
                    raise ResourceLimitExceededError(
                        f"Estimated STFT matrix size ({est_freqs}x{est_times}={est_cells} cells) "
                        f"exceeds max_stft_cells ({self._settings.max_stft_cells}).",
                        details={
                            "estimated_freqs": est_freqs,
                            "estimated_times": est_times,
                            "estimated_cells": est_cells,
                            "max_stft_cells": self._settings.max_stft_cells,
                        },
                    )
                if _estimate_json_bytes(est_cells + est_freqs + est_times) > self._settings.max_response_bytes:
                    raise ResourceLimitExceededError(
                        "Estimated STFT JSON response exceeds max_response_bytes."
                    )

            stft_res = compute_spectrogram(
                arr,
                sampling_rate_hz=ds.sampling_rate_hz,
                window=request.window,
                nperseg=request.nperseg,
                noverlap=request.noverlap,
                n_fft=request.n_fft,
                detrend=request.detrend,
                boundary=request.boundary,
                padded=request.padded,
            )

            actual_cells = int(stft_res.magnitude.size)
            if actual_cells > self._settings.max_stft_cells:
                raise ResourceLimitExceededError(
                    f"STFT matrix size ({actual_cells} cells) exceeds max_stft_cells "
                    f"({self._settings.max_stft_cells})."
                )

            effective_params.update(
                {
                    "n_samples": stft_res.n_samples,
                    "nperseg": stft_res.nperseg,
                    "noverlap": stft_res.noverlap,
                    "hop_size": stft_res.hop_size,
                    "n_fft": stft_res.n_fft,
                    "window": stft_res.window_name,
                    "sampling_rate_hz": stft_res.sampling_rate_hz,
                    "frequency_unit": stft_res.frequency_unit,
                    "time_unit": stft_res.time_unit,
                }
            )
            freqs_list = stft_res.frequencies.tolist()
            times_list = stft_res.times.tolist()
            mag_list = stft_res.magnitude.tolist()
            shape = [int(stft_res.magnitude.shape[0]), int(stft_res.magnitude.shape[1])]
            notes = [
                "STFT magnitude uses SciPy scaling='spectrum' (not identical to single-sided FFT peak amplitude)."
            ]
            if stft_res.sampling_rate_hz is None:
                notes.append(
                    "Sampling rate is unknown; axes use cycles/sample and samples."
                )

            canonical_result = {
                "analysis_type": "stft",
                "frequencies": freqs_list,
                "times": times_list,
                "magnitude": mag_list,
                "shape": shape,
                "frequency_unit": stft_res.frequency_unit,
                "time_unit": stft_res.time_unit,
                "scaling": "spectrum",
            }
            self._record_success(
                analysis_id=analysis_id,
                record=record,
                analysis_type="stft",
                effective_parameters=effective_params,
                canonical_result=canonical_result,
            )
            return STFTResponse(
                analysis_id=analysis_id,
                dataset_id=record.dataset_id,
                channel_index=channel_index,
                channel_name=channel_name,
                frequencies=freqs_list,
                times=times_list,
                magnitude=mag_list,
                shape=shape,
                frequency_unit=stft_res.frequency_unit,
                time_unit=stft_res.time_unit,
                sampling_rate_hz=stft_res.sampling_rate_hz,
                n_samples=stft_res.n_samples,
                nperseg=stft_res.nperseg,
                noverlap=stft_res.noverlap,
                hop_size=stft_res.hop_size,
                n_fft=stft_res.n_fft,
                window_name=stft_res.window_name,
                boundary=stft_res.boundary,
                padded=stft_res.padded,
                scaling="spectrum",
                effective_parameters=effective_params,
                scientific_notes=notes,
            )
        except AstraAPIError as exc:
            self._record_failure(
                analysis_id=analysis_id,
                record=record,
                analysis_type="stft",
                effective_parameters=effective_params,
                error=exc,
            )
            raise
        except (ValueError, OverflowError) as exc:
            api_err = InvalidAnalysisRequestError(str(exc))
            self._record_failure(
                analysis_id=analysis_id,
                record=record,
                analysis_type="stft",
                effective_parameters=effective_params,
                error=api_err,
            )
            raise api_err from exc

    def run_features(self, dataset_id: str, request: FeaturesRequest) -> FeaturesResponse:
        record, ds = self._datasets.load_dataset(dataset_id)
        analysis_id = str(uuid.uuid4())
        effective_params: dict[str, Any] = {
            "channel": request.channel,
            "window": request.window,
            "n_fft": request.n_fft if request.n_fft is not None else ds.num_samples,
            "remove_mean": request.remove_mean,
            "exclude_dc": request.exclude_dc,
        }
        try:
            channel_index, channel_name, arr = self._select_channel(ds, request.channel)
            effective_params["channel_index"] = channel_index
            effective_params["channel_name"] = channel_name

            n_fft = effective_params["n_fft"]
            if n_fft > self._settings.max_fft_size:
                raise ResourceLimitExceededError(
                    f"n_fft ({n_fft}) exceeds max_fft_size ({self._settings.max_fft_size})."
                )

            feats = extract_features(
                arr,
                sampling_rate_hz=ds.sampling_rate_hz,
                window=request.window,
                n_fft=request.n_fft,
                remove_mean=request.remove_mean,
                exclude_dc=request.exclude_dc,
                units=ds.units,
            )
            features_dict = feats.to_dict()
            effective_params.update(
                {
                    "n_samples": feats.sample_count,
                    "sampling_rate_hz": feats.sampling_rate_hz,
                    "frequency_unit": feats.frequency_unit,
                    "units": feats.units,
                }
            )
            notes = [
                "Discrete-time energy is sum(x^2) in signal_unit^2 * sample, not Joules.",
                "duration_s follows the sample-interval convention N / fs when fs is known.",
            ]
            if feats.sampling_rate_hz is None:
                notes.append(
                    "Sampling rate is unknown; duration_s is null and spectral frequencies use cycles/sample."
                )

            canonical_result = {
                "analysis_type": "features",
                "features": features_dict,
            }
            self._record_success(
                analysis_id=analysis_id,
                record=record,
                analysis_type="features",
                effective_parameters=effective_params,
                canonical_result=canonical_result,
            )
            return FeaturesResponse(
                analysis_id=analysis_id,
                dataset_id=record.dataset_id,
                channel_index=channel_index,
                channel_name=channel_name,
                features=features_dict,
                effective_parameters=effective_params,
                scientific_notes=notes,
            )
        except AstraAPIError as exc:
            self._record_failure(
                analysis_id=analysis_id,
                record=record,
                analysis_type="features",
                effective_parameters=effective_params,
                error=exc,
            )
            raise
        except (ValueError, OverflowError) as exc:
            api_err = InvalidAnalysisRequestError(str(exc))
            self._record_failure(
                analysis_id=analysis_id,
                record=record,
                analysis_type="features",
                effective_parameters=effective_params,
                error=api_err,
            )
            raise api_err from exc
