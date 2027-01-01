"""Service layer connecting FastAPI to ASTRA v0.4 dedispersion and folding engines."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from astra.astronomy import (
    DedispersedCube,
    DedispersedTimeSeries,
    FoldedProfile,
    MetadataConflictError,
    MetadataValidationError,
    ObservationError,
    ObservationMode,
    ProcessingCompatibilityError,
    PsrfitsReader,
    ReaderRegistry,
    SigprocFilterbankReader,
    StructuralValidationError,
    compute_integer_shifts,
    dedisperse_observation,
    fold_product,
)

from app.config import Settings
from app.errors import (
    InvalidAnalysisRequestError,
    ObservationNotFoundError,
    ProcessingIncompatibleError,
    ProductNotFoundError,
    ResourceLimitExceededError,
)
from app.storage.datasets import validate_uuid
from app.schemas.products import (
    DedisperseRequest,
    FoldRequest,
    ProcessingProductRecord,
    ProductDataSliceResponse,
    ProductDeleteResponse,
    ProductListResponse,
    ProductProvenanceRecord,
    ProductType,
)
from app.storage.observations import ObservationStorage
from app.storage.products import ProductStorage


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, np.ndarray):
        return [_json_safe(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


class ProcessingService:
    """Synchronous v0.4 dedispersion, folding, and product retrieval with strict preflight limits."""

    def __init__(
        self,
        settings: Settings,
        observation_storage: ObservationStorage,
        product_storage: ProductStorage,
    ) -> None:
        self._settings = settings
        self._obs_storage = observation_storage
        self._product_storage = product_storage
        self._registry = ReaderRegistry()
        self._registry.register(SigprocFilterbankReader)
        self._registry.register(PsrfitsReader)

    def _preflight_dedisp_output(
        self,
        *,
        n_time: int,
        n_if: int,
        n_pol: int,
        n_chan: int,
        freqs: np.ndarray,
        tsamp_s: float,
        req: DedisperseRequest,
    ) -> None:
        ref_freq_val = (
            float("inf")
            if req.ref_freq_mhz == "inf"
            else req.ref_freq_mhz
        )
        shifts = compute_integer_shifts(
            freqs, req.dm_pc_cm3, tsamp_s, ref_freq_mhz=ref_freq_val
        )
        head_trim = max(0, -int(np.min(shifts)))
        tail_trim = max(0, int(np.max(shifts)))
        n_time_out = int(n_time) - head_trim - tail_trim
        if n_time_out <= 0:
            raise InvalidAnalysisRequestError(
                f"Observation length ({n_time} samples) is too short for dispersion shift span "
                f"[{int(np.min(shifts))}, {int(np.max(shifts))}]."
            )

        itemsize = 8 if req.output_dtype == "float64" else 4
        if req.output_mode == "timeseries":
            est_elements = n_time_out * int(n_if) * int(n_pol)
            # data (itemsize) + weight_sum (float64=8) + valid_mask (bool=1)
            bytes_per_elem = itemsize + 9
        else:
            est_elements = n_time_out * int(n_if) * int(n_pol) * int(n_chan)
            # data (itemsize) + valid_mask (bool=1)
            bytes_per_elem = itemsize + 1

        est_bytes = est_elements * bytes_per_elem

        if est_elements > self._settings.max_product_elements:
            raise ResourceLimitExceededError(
                f"Estimated dedispersion output ({est_elements} elements) exceeds "
                f"max_product_elements ({self._settings.max_product_elements}).",
                details={
                    "estimated_elements": est_elements,
                    "max_product_elements": self._settings.max_product_elements,
                },
            )
        if est_bytes > self._settings.max_product_bytes:
            raise ResourceLimitExceededError(
                f"Estimated dedispersion output ({est_bytes} bytes) exceeds "
                f"max_product_bytes ({self._settings.max_product_bytes} bytes).",
                details={
                    "estimated_bytes": est_bytes,
                    "max_product_bytes": self._settings.max_product_bytes,
                },
            )

    def dedisperse(
        self,
        observation_id: str,
        req: DedisperseRequest,
    ) -> ProcessingProductRecord:
        obs_rec = self._obs_storage.get_metadata(observation_id)
        obs_path = self._obs_storage.file_path(obs_rec.stored_filename)
        if not obs_path.is_file():
            raise InvalidAnalysisRequestError(
                f"Source observation file for '{observation_id}' is unavailable."
            )

        try:
            reader_cls = self._registry.resolve(obs_path)
            reader = reader_cls(obs_path)
        except ObservationError as exc:
            raise ProcessingIncompatibleError(str(exc)) from exc

        try:
            ds = reader.inspect()
            if ds.mode != ObservationMode.SEARCH:
                raise ProcessingIncompatibleError(
                    f"Dedispersion requires ObservationMode.SEARCH, got {ds.mode!r}."
                )
            if ds.time_axis is None or ds.time_axis.tsamp_s is None:
                raise ProcessingIncompatibleError(
                    "Observation is missing a valid sampling interval (time_axis.tsamp_s)."
                )
            if not ds.freq_axis.is_known:
                raise ProcessingIncompatibleError(
                    "Observation is missing known frequency channel coordinates."
                )
            if ds.freq_axis.is_subint_dependent:
                raise ProcessingIncompatibleError(
                    "Subintegration-dependent frequency grids are unsupported in v0.4.0."
                )
            freqs = ds.freq_axis.get_centers()
            assert freqs is not None
            n_time, n_if, n_pol, n_chan = ds.shape

            # Preflight element & byte limits BEFORE allocating or running dedispersion
            self._preflight_dedisp_output(
                n_time=n_time,
                n_if=n_if,
                n_pol=n_pol,
                n_chan=n_chan,
                freqs=freqs,
                tsamp_s=ds.time_axis.tsamp_s,
                req=req,
            )

            ref_freq_val = (
                float("inf") if req.ref_freq_mhz == "inf" else req.ref_freq_mhz
            )
            weights_arr = (
                np.asarray(req.channel_weights, dtype=np.float64)
                if req.channel_weights is not None
                else None
            )
            out_dt = np.float64 if req.output_dtype == "float64" else np.float32

            result = dedisperse_observation(
                reader,
                req.dm_pc_cm3,
                ref_freq_mhz=ref_freq_val,
                channel_weights=weights_arr,
                output_mode=req.output_mode,
                edge_policy=req.edge_policy,
                block_size=req.block_size,
                output_dtype=out_dt,
            )
        except (ProcessingIncompatibleError, ResourceLimitExceededError, InvalidAnalysisRequestError):
            raise
        except (ProcessingCompatibilityError,) as exc:
            raise ProcessingIncompatibleError(str(exc)) from exc
        except (MetadataValidationError, StructuralValidationError, MetadataConflictError) as exc:
            raise InvalidAnalysisRequestError(str(exc)) from exc
        except ObservationError as exc:
            raise ProcessingIncompatibleError(str(exc)) from exc
        finally:
            reader.close()

        return self._product_storage.save_product(
            result,
            source_observation_id=obs_rec.observation_id,
            source_sha256=obs_rec.sha256,
        )

    def fold(self, product_id: str, req: FoldRequest) -> ProcessingProductRecord:
        # Enforce n_bin limit BEFORE loading parent product or allocating accumulators
        if req.n_bin > self._settings.max_fold_bins:
            raise ResourceLimitExceededError(
                f"Requested n_bin ({req.n_bin}) exceeds max_fold_bins ({self._settings.max_fold_bins}).",
                details={
                    "n_bin": req.n_bin,
                    "max_fold_bins": self._settings.max_fold_bins,
                },
            )

        parent_meta = self._product_storage.get_metadata(product_id)
        if parent_meta.product_type not in ("dedispersed_timeseries", "dedispersed_cube"):
            raise ProcessingIncompatibleError(
                f"Folding requires a dedispersed_timeseries or dedispersed_cube parent, "
                f"got {parent_meta.product_type!r}."
            )
        if parent_meta.tsamp_s is None:
            raise ProcessingIncompatibleError("Parent product is missing tsamp_s.")

        # Preflight output shape & memory using arbitrary-precision Python ints
        n_time = int(parent_meta.shape[0])
        if req.subint_duration_s is None:
            n_subint = 1
        else:
            samples_per_subint = int(math.floor(req.subint_duration_s / parent_meta.tsamp_s))
            if samples_per_subint < 1:
                raise InvalidAnalysisRequestError(
                    f"subint_duration_s ({req.subint_duration_s} s) is smaller than "
                    f"tsamp_s ({parent_meta.tsamp_s} s)."
                )
            n_full = n_time // samples_per_subint
            rem = n_time % samples_per_subint
            if req.drop_incomplete_subint:
                if n_full < 1:
                    raise InvalidAnalysisRequestError(
                        "Input length is shorter than one full subintegration."
                    )
                n_subint = n_full
            else:
                n_subint = n_full + (1 if rem > 0 else 0)

        spatial = math.prod(int(d) for d in parent_meta.shape[1:])
        est_elements = n_subint * spatial * int(req.n_bin)
        # data (float64=8) + weight_sum (8) + counts (int64=8) + valid_mask (bool=1)
        est_bytes = est_elements * 25
        if est_elements > self._settings.max_product_elements:
            raise ResourceLimitExceededError(
                f"Estimated folded profile ({est_elements} elements) exceeds "
                f"max_product_elements ({self._settings.max_product_elements}).",
                details={
                    "estimated_elements": est_elements,
                    "max_product_elements": self._settings.max_product_elements,
                },
            )
        if est_bytes > self._settings.max_product_bytes:
            raise ResourceLimitExceededError(
                f"Estimated folded profile ({est_bytes} bytes) exceeds "
                f"max_product_bytes ({self._settings.max_product_bytes} bytes).",
                details={
                    "estimated_bytes": est_bytes,
                    "max_product_bytes": self._settings.max_product_bytes,
                },
            )

        parent_obj, parent_rec = self._product_storage.load_product(product_id)
        parent_prov = self._product_storage.get_provenance(product_id)
        assert isinstance(parent_obj, (DedispersedTimeSeries, DedispersedCube))

        try:
            folded = fold_product(
                parent_obj,
                req.period_s,
                req.n_bin,
                p_dot=req.p_dot,
                reference_offset_s=req.reference_offset_s,
                subint_duration_s=req.subint_duration_s,
                drop_incomplete_subint=req.drop_incomplete_subint,
                normalization=req.normalization,
                block_size=req.block_size,
            )
        except ProcessingCompatibilityError as exc:
            raise ProcessingIncompatibleError(str(exc)) from exc
        except (MetadataValidationError, StructuralValidationError, MetadataConflictError) as exc:
            raise InvalidAnalysisRequestError(str(exc)) from exc

        return self._product_storage.save_product(
            folded,
            source_observation_id=parent_rec.source_observation_id,
            source_sha256=parent_prov.source_sha256,
            parent_product_id=parent_rec.product_id,
            parent_payload_sha256=parent_rec.payload_sha256,
        )

    def list_products(
        self,
        *,
        product_type: ProductType | None = None,
        source_observation_id: str | None = None,
    ) -> ProductListResponse:
        obs_filter: str | None = None
        if source_observation_id is not None:
            try:
                obs_filter = validate_uuid(source_observation_id, label="source_observation_id")
            except ValueError as exc:
                raise InvalidAnalysisRequestError(
                    f"Invalid source_observation_id: expected a valid UUID, got {source_observation_id!r}."
                ) from exc
        records = self._product_storage.list_metadata(
            product_type=product_type,
            source_observation_id=obs_filter,
        )
        return ProductListResponse(products=records, count=len(records))

    def get_product(self, product_id: str) -> ProcessingProductRecord:
        return self._product_storage.get_metadata(product_id)

    def get_provenance(self, product_id: str) -> ProductProvenanceRecord:
        prov = self._product_storage.get_provenance(product_id)
        obs_deleted = prov.source_observation_deleted
        if not obs_deleted and prov.source_observation_id is not None:
            try:
                obs_prov = self._obs_storage.get_provenance(prov.source_observation_id)
                obs_deleted = bool(obs_prov.source_observation_deleted)
            except ObservationNotFoundError:
                pass
        parent_deleted = prov.parent_product_deleted
        if not parent_deleted and prov.parent_product_id is not None:
            try:
                parent_prov = self._product_storage.get_provenance(prov.parent_product_id)
                parent_deleted = bool(parent_prov.product_deleted)
            except ProductNotFoundError:
                pass
        if obs_deleted != prov.source_observation_deleted or parent_deleted != prov.parent_product_deleted:
            return prov.model_copy(
                update={
                    "source_observation_deleted": obs_deleted,
                    "parent_product_deleted": parent_deleted,
                }
            )
        return prov

    def get_product_data(
        self,
        product_id: str,
        *,
        start: int = 0,
        count: int = 64,
    ) -> ProductDataSliceResponse:
        if start < 0:
            raise InvalidAnalysisRequestError("start must be >= 0.")
        if count < 1:
            raise InvalidAnalysisRequestError("count must be >= 1.")

        meta = self._product_storage.get_metadata(product_id)
        total_axis0 = int(meta.shape[0])
        if start >= total_axis0:
            raise InvalidAnalysisRequestError(
                f"start ({start}) is out of range for axis 0 length ({total_axis0})."
            )
        actual_count = min(int(count), total_axis0 - int(start))
        tail_elems = math.prod(int(d) for d in meta.shape[1:])
        slice_elements = actual_count * tail_elems
        if slice_elements > self._settings.max_product_response_elements:
            raise ResourceLimitExceededError(
                f"Requested slice ({slice_elements} elements) exceeds "
                f"max_product_response_elements ({self._settings.max_product_response_elements}).",
                details={
                    "requested_elements": slice_elements,
                    "max_product_response_elements": self._settings.max_product_response_elements,
                },
            )

        obj, rec = self._product_storage.load_product(product_id)
        sl = slice(start, start + actual_count)
        data_slice = obj.data[sl]

        valid_slice: list[Any] | None = None
        weight_slice: list[Any] | None = None
        counts_slice: list[Any] | None = None
        phase_centers: list[float] | None = None
        subint_durs: list[float] | None = None

        if isinstance(obj, DedispersedTimeSeries):
            if obj.valid_mask is not None:
                valid_slice = _json_safe(obj.valid_mask[sl])
            if obj.weight_sum is not None:
                weight_slice = _json_safe(obj.weight_sum[sl])
        elif isinstance(obj, DedispersedCube):
            if obj.valid_mask is not None:
                vm = obj.valid_mask
                valid_slice = _json_safe(vm[sl] if vm.ndim == 4 else vm)
        elif isinstance(obj, FoldedProfile):
            if obj.valid_mask is not None:
                valid_slice = _json_safe(obj.valid_mask[sl])
            if obj.weight_sum is not None:
                weight_slice = _json_safe(obj.weight_sum[sl])
            if obj.counts is not None:
                counts_slice = _json_safe(obj.counts[sl])
            if obj.phase_centers is not None:
                phase_centers = _json_safe(obj.phase_centers)
            if obj.subint_durations_s is not None:
                subint_durs = _json_safe(obj.subint_durations_s[sl])

        resp = ProductDataSliceResponse(
            product_id=rec.product_id,
            product_type=rec.product_type,
            axis_names=list(obj.axis_names),
            start=start,
            count=actual_count,
            shape=[int(d) for d in data_slice.shape],
            dtype=str(data_slice.dtype),
            data_units=rec.data_units,
            data=_json_safe(data_slice),
            valid_mask=valid_slice,
            weight_sum=weight_slice,
            counts=counts_slice,
            phase_centers=phase_centers,
            subint_durations_s=subint_durs,
        )

        # Enforce actual serialized JSON response byte limit (strict allow_nan=False)
        serialized = json.dumps(
            resp.model_dump(mode="json"), separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        if len(serialized) > self._settings.max_response_bytes:
            raise ResourceLimitExceededError(
                f"Serialized response ({len(serialized)} bytes) exceeds "
                f"max_response_bytes ({self._settings.max_response_bytes} bytes).",
                details={
                    "response_bytes": len(serialized),
                    "max_response_bytes": self._settings.max_response_bytes,
                },
            )
        return resp

    def delete_product(self, product_id: str) -> ProductDeleteResponse:
        self._product_storage.delete_product(product_id)
        return ProductDeleteResponse(product_id=product_id, deleted=True, provenance_retained=True)
