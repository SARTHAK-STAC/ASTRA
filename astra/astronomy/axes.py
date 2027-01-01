"""Lazy time, frequency, and phase-bin axis representations for ASTRA v0.3."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from astra.astronomy.errors import MetadataValidationError
from astra.astronomy.metadata import FrequencyOrder


@dataclass(frozen=True)
class FrequencyAxis:
    """Frequency channel coordinates supporting shared and per-subint grids.

    - Shared uniform grid: specify ``fch1_mhz``, ``foff_mhz``, and ``n_chan``.
    - Shared explicit grid: specify 1D ``centers_mhz`` of shape ``(n_chan,)``.
    - Subint-dependent grid: specify 2D ``centers_mhz`` of shape ``(n_subint, n_chan)``.
    - Unknown grid: leave ``fch1_mhz``, ``foff_mhz``, and ``centers_mhz`` as ``None``.
    """

    n_chan: int
    unit: str = "MHz"
    fch1_mhz: float | None = None
    foff_mhz: float | None = None
    centers_mhz: np.ndarray | None = None
    channel_bandwidth_mhz: float | None = None
    order: FrequencyOrder = FrequencyOrder.UNKNOWN
    is_subint_dependent: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.n_chan, bool) or not isinstance(self.n_chan, int) or self.n_chan < 1:
            raise MetadataValidationError(f"n_chan must be a positive integer, got {self.n_chan!r}.")
        if not isinstance(self.unit, str) or not self.unit.strip():
            raise MetadataValidationError(f"unit must be a non-empty string, got {self.unit!r}.")

        if self.centers_mhz is not None:
            raw = np.asarray(self.centers_mhz, dtype=np.float64)
            if raw.ndim == 1:
                if raw.size != self.n_chan:
                    raise MetadataValidationError(
                        f"1D centers_mhz length ({raw.size}) must match n_chan ({self.n_chan})."
                    )
                subint_dep = False
                ref_row = raw
            elif raw.ndim == 2:
                if raw.shape[1] != self.n_chan or raw.shape[0] < 1:
                    raise MetadataValidationError(
                        f"2D centers_mhz shape {raw.shape} is incompatible with n_chan ({self.n_chan})."
                    )
                subint_dep = True
                ref_row = raw[0]
            else:
                raise MetadataValidationError(
                    f"centers_mhz must be 1D or 2D, got {raw.ndim}D with shape {raw.shape}."
                )
            if not np.all(np.isfinite(raw)):
                raise MetadataValidationError("centers_mhz contains non-finite values.")

            raw_bytes = raw.astype(np.float64, copy=False).tobytes(order="C")
            frozen = np.frombuffer(raw_bytes, dtype=np.float64).reshape(raw.shape)
            inferred_order = _infer_order(ref_row)
            object.__setattr__(self, "centers_mhz", frozen)
            object.__setattr__(self, "is_subint_dependent", subint_dep)
            if self.order == FrequencyOrder.UNKNOWN:
                object.__setattr__(self, "order", inferred_order)
            return

        # Uniform specification (optional)
        if self.fch1_mhz is not None or self.foff_mhz is not None:
            if self.fch1_mhz is not None and (
                isinstance(self.fch1_mhz, bool) or not np.isfinite(self.fch1_mhz)
            ):
                raise MetadataValidationError(f"fch1_mhz must be finite, got {self.fch1_mhz!r}.")
            if self.foff_mhz is not None and (
                isinstance(self.foff_mhz, bool) or not np.isfinite(self.foff_mhz)
            ):
                raise MetadataValidationError(f"foff_mhz must be finite, got {self.foff_mhz!r}.")
            if self.n_chan > 1 and self.foff_mhz == 0.0:
                raise MetadataValidationError("foff_mhz cannot be 0.0 when n_chan > 1.")

            if self.channel_bandwidth_mhz is None and self.foff_mhz is not None:
                object.__setattr__(self, "channel_bandwidth_mhz", abs(float(self.foff_mhz)))

            if self.order == FrequencyOrder.UNKNOWN:
                if self.n_chan == 1:
                    object.__setattr__(self, "order", FrequencyOrder.SINGLE)
                elif self.foff_mhz is not None:
                    object.__setattr__(
                        self,
                        "order",
                        FrequencyOrder.ASCENDING if self.foff_mhz > 0 else FrequencyOrder.DESCENDING,
                    )

    @property
    def is_known(self) -> bool:
        if self.centers_mhz is not None:
            return True
        if self.fch1_mhz is None:
            return False
        return self.n_chan == 1 or self.foff_mhz is not None

    def get_centers(self, subint_index: int | None = None) -> np.ndarray | None:
        """Materialize channel center frequencies lazily (read-only copy)."""
        if self.centers_mhz is not None:
            if self.is_subint_dependent:
                if subint_index is None:
                    raise MetadataValidationError(
                        "subint_index is required for a subintegration-dependent frequency grid."
                    )
                if subint_index < 0 or subint_index >= self.centers_mhz.shape[0]:
                    raise MetadataValidationError(
                        f"subint_index {subint_index} out of range for {self.centers_mhz.shape[0]} subints."
                    )
                out = self.centers_mhz[subint_index].copy()
            else:
                out = self.centers_mhz.copy()
            out.setflags(write=False)
            return out

        if not self.is_known:
            return None
        assert self.fch1_mhz is not None
        step = 0.0 if self.n_chan == 1 else float(self.foff_mhz)  # type: ignore[arg-type]
        out = self.fch1_mhz + np.arange(self.n_chan, dtype=np.float64) * step
        out.setflags(write=False)
        return out


def _infer_order(freqs: np.ndarray) -> FrequencyOrder:
    if freqs.size == 1:
        return FrequencyOrder.SINGLE
    diffs = np.diff(freqs)
    if np.all(diffs > 0.0):
        med = float(np.median(diffs))
        return (
            FrequencyOrder.ASCENDING
            if np.allclose(diffs, med, rtol=1e-6, atol=0.0)
            else FrequencyOrder.NONUNIFORM
        )
    if np.all(diffs < 0.0):
        med = float(np.median(diffs))
        return (
            FrequencyOrder.DESCENDING
            if np.allclose(diffs, med, rtol=1e-6, atol=0.0)
            else FrequencyOrder.NONUNIFORM
        )
    return FrequencyOrder.NONUNIFORM


@dataclass(frozen=True)
class TimeAxis:
    """Lazy relative time-offset axis for uniformly sampled search-mode observations."""

    n_samples: int
    tsamp_s: float | None = None
    unit: str = "s"

    def __post_init__(self) -> None:
        if isinstance(self.n_samples, bool) or not isinstance(self.n_samples, int) or self.n_samples < 1:
            raise MetadataValidationError(f"n_samples must be a positive integer, got {self.n_samples!r}.")
        if self.tsamp_s is not None and (
            isinstance(self.tsamp_s, bool) or not np.isfinite(self.tsamp_s) or self.tsamp_s <= 0.0
        ):
            raise MetadataValidationError(
                f"tsamp_s must be strictly positive and finite, got {self.tsamp_s!r}."
            )

    @property
    def duration_s(self) -> float | None:
        return float(self.n_samples * self.tsamp_s) if self.tsamp_s is not None else None

    def slice_offsets(self, start: int = 0, count: int | None = None) -> np.ndarray | None:
        """Compute relative time offsets in seconds lazily for ``[start, start + count)``."""
        if self.tsamp_s is None:
            return None
        if start < 0 or start >= self.n_samples:
            raise MetadataValidationError(f"start ({start}) out of range [0, {self.n_samples}).")
        n = self.n_samples - start if count is None else count
        if n < 0 or start + n > self.n_samples:
            raise MetadataValidationError(
                f"Requested time slice [{start}, {start + n}) exceeds n_samples ({self.n_samples})."
            )
        out = np.arange(start, start + n, dtype=np.float64) * float(self.tsamp_s)
        out.setflags(write=False)
        return out
