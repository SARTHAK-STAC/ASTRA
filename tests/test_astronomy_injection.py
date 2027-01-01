"""Deterministic unit tests for ASTRA v0.5 synthetic pulsar injection engine."""

from __future__ import annotations

import numpy as np
import pytest

from astra.astronomy.axes import FrequencyAxis
from astra.astronomy.dedispersion import dedisperse_array
from astra.astronomy.errors import MetadataValidationError, StructuralValidationError
from astra.astronomy.folding import fold_product
from astra.astronomy.injection import (
    InjectedObservation,
    InjectionConfig,
    PulseComponent,
    evaluate_pulse_profile,
    inject_pulsar_signal,
)


def test_pulse_shapes_peak_normalized_and_reproducible() -> None:
    phases = np.linspace(0.0, 1.0, 256, endpoint=False)
    for shape in ("gaussian", "narrow_gaussian", "broad_gaussian", "multi_component"):
        cfg = InjectionConfig(period_s=0.05, dm_pc_cm3=2.0, pulse_shape=shape, amplitude=1.0)
        prof = evaluate_pulse_profile(phases, cfg)
        assert np.all(np.isfinite(prof))
        assert np.isclose(np.max(prof), 1.0)
        assert np.min(prof) >= 0.0

    # Custom multi-component profile
    custom = InjectionConfig(
        period_s=0.05,
        dm_pc_cm3=0.0,
        pulse_shape="multi_component",
        amplitude=2.0,
        phase0=0.2,
        components=(
            PulseComponent(0.0, 0.03, 1.0),
            PulseComponent(0.4, 0.04, 0.6),
        ),
    )
    prof_c = evaluate_pulse_profile(phases, custom)
    assert np.isclose(prof_c[int(round(0.2 * 256))], 1.0, atol=0.05)
    assert np.isclose(prof_c[int(round(0.6 * 256))], 0.6, atol=0.05)


def test_injection_preserves_original_and_is_deterministic() -> None:
    rng = np.random.default_rng(1)
    src = rng.normal(0.0, 1.0, size=(300, 1, 1, 8))
    src_copy = src.copy()
    freqs = np.linspace(1500.0, 1400.0, 8)
    freq_axis = FrequencyAxis(n_chan=8, centers_mhz=freqs)
    cfg = InjectionConfig(
        period_s=0.05,
        dm_pc_cm3=3.0,
        amplitude=5.0,
        phase0=0.3,
        seed=42,
        add_noise_std=0.1,
    )

    inj1 = inject_pulsar_signal(src, freq_axis, 1e-3, cfg)
    inj2 = inject_pulsar_signal(src, freq_axis, 1e-3, cfg)
    assert isinstance(inj1, InjectedObservation)
    assert np.array_equal(src, src_copy)  # original NEVER mutated
    assert np.array_equal(inj1.data, inj2.data)  # deterministic with seed
    assert not inj1.data.flags.writeable
    with pytest.raises(ValueError, match="WRITEABLE"):
        inj1.data.setflags(write=True)


def test_injection_roundtrips_through_v04_dedispersion_and_folding() -> None:
    n_time = 1000
    tsamp = 1e-3
    freqs = np.linspace(1500.0, 1300.0, 16)
    freq_axis = FrequencyAxis(n_chan=16, centers_mhz=freqs)
    period = 0.05
    dm = 4.0
    cfg = InjectionConfig(
        period_s=period,
        dm_pc_cm3=dm,
        pulse_width=0.04,
        amplitude=10.0,
        phase0=0.25,
    )
    bg = np.zeros((n_time, 1, 1, 16), dtype=np.float64)
    inj = inject_pulsar_signal(bg, freq_axis, tsamp, cfg)

    dd = dedisperse_array(inj.data, freq_axis, tsamp, dm, output_mode="timeseries")
    prof = fold_product(dd, period, 64, normalization="mean")
    peak_phase = float(prof.phase_centers[int(np.nanargmax(prof.data[0, 0, 0]))])
    assert abs(peak_phase - 0.25) < 0.03
    # Integer-sample dedispersion retains ±0.5-sample residual smearing across channels,
    # slightly broadening a 2-sample-wide Gaussian peak (~8.75 vs 10.0).
    assert np.isclose(np.nanmax(prof.data[0, 0, 0]), 10.0, rtol=0.15)


def test_target_snr_and_validation_errors() -> None:
    rng = np.random.default_rng(9)
    bg = rng.normal(0.0, 2.0, size=(200, 1, 1, 16))
    freqs = np.linspace(1500.0, 1400.0, 16)
    freq_axis = FrequencyAxis(n_chan=16, centers_mhz=freqs)
    cfg = InjectionConfig(period_s=0.04, dm_pc_cm3=1.0, target_snr=8.0)
    inj = inject_pulsar_signal(bg, freq_axis, 1e-3, cfg)
    assert inj.provenance.requested_snr == 8.0
    assert inj.provenance.measured_pre_fold_snr is not None
    assert np.isclose(inj.provenance.measured_pre_fold_snr, 8.0, rtol=1e-6)

    # Zero-variance background rejects target_snr
    with pytest.raises(MetadataValidationError, match="zero-variance"):
        inject_pulsar_signal(np.zeros((20, 1, 1, 4)), FrequencyAxis(n_chan=4, centers_mhz=freqs[:4]), 1e-3, cfg)

    # Conflicting amplitude & target_snr, invalid period/DM/width/seed
    with pytest.raises(MetadataValidationError):
        InjectionConfig(period_s=0.05, dm_pc_cm3=1.0, amplitude=1.0, target_snr=5.0)
    with pytest.raises(MetadataValidationError):
        InjectionConfig(period_s=0.0, dm_pc_cm3=1.0, amplitude=1.0)
    with pytest.raises(MetadataValidationError):
        InjectionConfig(period_s=0.05, dm_pc_cm3=-1.0, amplitude=1.0)
    with pytest.raises(MetadataValidationError):
        InjectionConfig(period_s=0.05, dm_pc_cm3=1.0, pulse_width=1.5, amplitude=1.0)
    with pytest.raises(MetadataValidationError):
        InjectionConfig(period_s=0.05, dm_pc_cm3=1.0, amplitude=1.0, seed=-1)
    with pytest.raises(StructuralValidationError):
        inject_pulsar_signal(np.zeros((20, 4)), freq_axis, 1e-3, InjectionConfig(period_s=0.05, dm_pc_cm3=0.0, amplitude=0.0))


def test_bandpass_robust_mad_ignores_static_bandpass_and_rfi() -> None:
    rng = np.random.default_rng(123)
    n_time, n_chan = 1000, 16
    # Base white noise sigma=1.0 per channel
    bg = rng.normal(0.0, 1.0, size=(n_time, 1, 1, n_chan))
    # Huge static bandpass slope (0..5000) + 1 severe RFI channel (sigma=100)
    bg += np.linspace(0.0, 5000.0, n_chan)[None, None, None, :]
    bg[:, :, :, 7] = rng.normal(0.0, 100.0, size=(n_time, 1, 1))
    freqs = np.linspace(1500.0, 1300.0, n_chan)
    freq_axis = FrequencyAxis(n_chan=n_chan, centers_mhz=freqs)

    cfg_old = InjectionConfig(period_s=0.05, dm_pc_cm3=1.0, target_snr=5.0, snr_calibration="global_std")
    cfg_new = InjectionConfig(period_s=0.05, dm_pc_cm3=1.0, target_snr=5.0, snr_calibration="bandpass_robust_mad")
    inj_old = inject_pulsar_signal(bg, freq_axis, 1e-3, cfg_old)
    inj_new = inject_pulsar_signal(bg, freq_axis, 1e-3, cfg_new)

    # Ideal amplitude for 15 good white-noise channels (sigma=1.0) at target_snr=5.0 is ~5.0 / sqrt(15) = 1.29
    expected_amp = 5.0 / np.sqrt(15.0)
    assert np.isclose(inj_new.provenance.amplitude_used, expected_amp, rtol=0.15)
    assert inj_new.provenance.parameters["n_flagged_rfi_channels"] == 1
    assert inj_old.provenance.amplitude_used > 100.0 * inj_new.provenance.amplitude_used

    with pytest.raises(MetadataValidationError, match="snr_calibration"):
        InjectionConfig(period_s=0.05, dm_pc_cm3=1.0, target_snr=5.0, snr_calibration="unknown")  # type: ignore[arg-type]


def test_bandpass_robust_mad_matches_independent_calculation() -> None:
    """Verify bandpass_robust_mad amplitude matches an independent NumPy calculation."""
    rng = np.random.default_rng(123)
    n_time, n_chan = 2000, 16
    sigmas = np.linspace(1.0, 4.0, n_chan)
    bg = rng.normal(0.0, 1.0, size=(n_time, 1, 1, n_chan)) * sigmas[None, None, None, :]
    bg += np.linspace(100.0, 2000.0, n_chan)[None, None, None, :]  # static bandpass slope
    # Inject one dead channel (0 variance) and one extreme RFI channel (>5x median MAD)
    bg[:, 0, 0, 0] = 500.0
    bg[:, 0, 0, -1] = rng.normal(0.0, 500.0, size=n_time)
    freqs = FrequencyAxis(n_chan=n_chan, centers_mhz=np.linspace(1500.0, 1200.0, n_chan))

    ch_flat = bg.reshape(-1, n_chan)
    ch_med = np.median(ch_flat, axis=0)
    ch_mad = 1.4826 * np.median(np.abs(ch_flat - ch_med[None, :]), axis=0)
    good = (ch_mad > 0.0) & (ch_mad <= 5.0 * np.median(ch_mad))
    expected_eff_std = float(np.sqrt(np.sum(ch_mad[good] ** 2)) / np.sum(good))
    target_snr = 1.75
    expected_amp = target_snr * expected_eff_std

    cfg = InjectionConfig(
        period_s=0.05,
        dm_pc_cm3=10.0,
        target_snr=target_snr,
        snr_calibration="bandpass_robust_mad",
    )
    inj = inject_pulsar_signal(bg, freqs, tsamp_s=0.001, config=cfg)

    assert inj.provenance.parameters["n_dead_channels"] == 1
    assert inj.provenance.parameters["n_flagged_rfi_channels"] == 1
    assert inj.provenance.parameters["n_good_channels"] == n_chan - 2
    assert inj.provenance.parameters["bg_bandpass_effective_std"] == pytest.approx(expected_eff_std, rel=1e-12)
    assert inj.provenance.amplitude_used == pytest.approx(expected_amp, rel=1e-12)
    assert inj.provenance.measured_pre_fold_snr == pytest.approx(target_snr, rel=1e-12)


def test_zero_amplitude_injection_is_identity_and_negative_control() -> None:
    """Zero-amplitude injection leaves data bit-identical and classifies as negative_control."""
    from astra.astronomy.recovery import run_injection_recovery

    rng = np.random.default_rng(7)
    bg = rng.normal(10.0, 2.0, size=(1024, 1, 1, 16))
    freqs = FrequencyAxis(n_chan=16, centers_mhz=np.linspace(1500.0, 1200.0, 16))
    cfg = InjectionConfig(period_s=0.05, dm_pc_cm3=5.0, amplitude=0.0)
    inj = inject_pulsar_signal(bg, freqs, tsamp_s=0.001, config=cfg)
    assert np.array_equal(inj.data, bg)
    _, _, rep = run_injection_recovery(inj, cfg, n_bin=32)
    assert rep.metrics.classification == "negative_control"
    assert rep.metrics.injected_amplitude == 0.0
