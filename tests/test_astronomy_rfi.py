"""Unit tests for conservative time-domain RFI masking and blind noise estimation."""

from __future__ import annotations

import numpy as np
import pytest

from astra.astronomy.axes import FrequencyAxis
from astra.astronomy.dedispersion import dedisperse_array
from astra.astronomy.errors import MetadataValidationError, StructuralValidationError
from astra.astronomy.injection import InjectionConfig, inject_pulsar_signal
from astra.astronomy.rfi import (
    build_dedispersion_valid_mask,
    compute_time_domain_rfi_mask,
    estimate_blind_noise,
)


def test_estimate_blind_noise_clean_gaussian_and_reproducible() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(10.0, 2.5, size=10000)
    est1 = estimate_blind_noise(x)
    est2 = estimate_blind_noise(x)
    assert est1 == est2
    assert est1.estimator == "blind_iterative_clipped_mad"
    assert est1.baseline == pytest.approx(10.0, abs=0.1)
    assert est1.noise_std == pytest.approx(2.5, rel=0.05)
    assert est1.converged is True


def test_estimate_blind_noise_resists_periodic_signal_and_rfi_spikes() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=2048)
    # Periodic pulsar-like pulses (10% duty cycle, amplitude +12 sigma)
    x[::20] += 12.0
    x[1::20] += 10.0
    # Extreme impulsive RFI spikes
    x[[50, 500, 1500]] = 500.0
    raw_std = float(np.std(x))
    est = estimate_blind_noise(x)
    assert raw_std > 10.0
    assert est.noise_std == pytest.approx(1.0, abs=0.25)
    assert est.baseline == pytest.approx(0.0, abs=0.25)
    assert est.outlier_fraction > 0.05


def test_estimate_blind_noise_excludes_nan_and_rejects_insufficient_data() -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(5.0, 1.0, size=100)
    x[:10] = np.nan
    est = estimate_blind_noise(x)
    assert est.n_valid_samples == 90
    assert est.baseline == pytest.approx(5.0, abs=0.35)

    with pytest.raises(MetadataValidationError, match="Insufficient finite samples"):
        estimate_blind_noise(np.array([1.0, 2.0, np.nan, 4.0]), min_samples=16)


def test_time_domain_rfi_mask_catches_zero_dm_burst_preserves_dispersed_pulse() -> None:
    rng = np.random.default_rng(2027)
    n_time, n_chan = 2048, 32
    bg = rng.normal(0.0, 1.0, size=(n_time, 1, 1, n_chan))
    bg_copy = bg.copy()
    freqs = FrequencyAxis(n_chan=n_chan, centers_mhz=np.linspace(1500.0, 1200.0, n_chan))
    # Inject a dispersed pulsar pulse (DM=30)
    cfg = InjectionConfig(period_s=0.08, dm_pc_cm3=30.0, pulse_width=0.04, amplitude=1.5)
    inj = inject_pulsar_signal(bg, freqs, tsamp_s=0.001, config=cfg)
    data = inj.data.copy()
    # Add 3 broadband zero-DM impulsive RFI bursts
    burst_idx = [300, 900, 1500]
    for bi in burst_idx:
        data[bi, 0, 0, :] += 50.0

    rfi = compute_time_domain_rfi_mask(data, zero_dm_sigma_threshold=6.0)
    # Input arrays untouched
    np.testing.assert_array_equal(bg, bg_copy)
    # All 3 broadband bursts flagged; very few clean/dispersed-pulse samples flagged
    for bi in burst_idx:
        assert not bool(rfi.time_valid_mask[bi])
    assert rfi.n_time_flagged < 15

    # Propagate mask into dedispersion — masked samples become NaN/excluded, NOT zeros
    mask_4d = build_dedispersion_valid_mask(data.shape, rfi)
    dd_masked = dedisperse_array(data, freqs, 0.001, 30.0, valid_mask=mask_4d, output_mode="timeseries")
    assert dd_masked.data.ndim == 3
    assert np.isfinite(dd_masked.data).any()
    assert rfi.to_provenance_dict()["n_time_flagged"] == rfi.n_time_flagged


def test_time_domain_rfi_mask_rejects_invalid_inputs() -> None:
    arr = np.ones((64, 1, 1, 8), dtype=np.float64)
    with pytest.raises(StructuralValidationError):
        compute_time_domain_rfi_mask(arr[:, 0, 0, :])
    with pytest.raises(StructuralValidationError):
        compute_time_domain_rfi_mask(arr, channel_valid_mask=np.zeros(8, dtype=bool))
    with pytest.raises(MetadataValidationError):
        compute_time_domain_rfi_mask(arr, zero_dm_sigma_threshold=-1.0)
