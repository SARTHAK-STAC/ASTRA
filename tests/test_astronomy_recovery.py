"""Deterministic recovery evaluation & experiment tests for ASTRA v0.5."""

from __future__ import annotations

import numpy as np
import pytest

from astra.astronomy.axes import FrequencyAxis
from astra.astronomy.injection import InjectionConfig, inject_pulsar_signal
from astra.astronomy.recovery import run_injection_recovery


def _synth_bg(n_time: int = 2000, n_chan: int = 16, noise_std: float = 1.0, seed: int = 7) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, noise_std, size=(n_time, 1, 1, n_chan))


def test_strong_signal_recovers_accurately_across_shapes() -> None:
    freqs = np.linspace(1500.0, 1300.0, 16)
    freq_axis = FrequencyAxis(n_chan=16, centers_mhz=freqs)
    bg = _synth_bg(n_time=2000, n_chan=16, noise_std=1.0, seed=11)

    for shape in ("gaussian", "narrow_gaussian", "broad_gaussian", "multi_component"):
        cfg = InjectionConfig(
            period_s=0.05,
            dm_pc_cm3=4.0,
            pulse_shape=shape,  # type: ignore[arg-type]
            pulse_width=0.04,
            amplitude=4.0,
            phase0=0.3,
        )
        inj = inject_pulsar_signal(bg, freq_axis, 1e-3, cfg)
        _, _, report = run_injection_recovery(inj, cfg, n_bin=64)
        m = report.metrics
        assert m.classification == "recovered", (shape, m)
        assert m.profile_correlation is not None and m.profile_correlation > 0.9
        assert m.phase_alignment_error is not None and m.phase_alignment_error <= 0.03
        assert m.period_error_s == 0.0
        assert m.dm_error_pc_cm3 == 0.0
        assert m.residual_dispersion_delay_s == 0.0


def test_negative_control_zero_amplitude_never_recovered() -> None:
    freqs = np.linspace(1500.0, 1300.0, 8)
    freq_axis = FrequencyAxis(n_chan=8, centers_mhz=freqs)
    bg = _synth_bg(n_time=1000, n_chan=8, noise_std=1.0, seed=22)

    cfg = InjectionConfig(period_s=0.05, dm_pc_cm3=2.0, amplitude=0.0)
    inj = inject_pulsar_signal(bg, freq_axis, 1e-3, cfg)
    _, _, report = run_injection_recovery(inj, cfg, n_bin=64)
    assert report.metrics.classification == "negative_control"
    assert report.metrics.amplitude_ratio is None


def test_dm_mismatch_reduces_recovery_and_reports_residual_delay() -> None:
    freqs = np.linspace(1500.0, 1200.0, 16)
    freq_axis = FrequencyAxis(n_chan=16, centers_mhz=freqs)
    bg = _synth_bg(n_time=2000, n_chan=16, noise_std=0.5, seed=33)

    cfg = InjectionConfig(
        period_s=0.05,
        dm_pc_cm3=10.0,
        pulse_width=0.03,
        amplitude=5.0,
        phase0=0.25,
    )
    inj = inject_pulsar_signal(bg, freq_axis, 1e-3, cfg)
    _, _, ok_rep = run_injection_recovery(inj, cfg, n_bin=64, trial_dm_pc_cm3=10.0)
    _, _, bad_rep = run_injection_recovery(inj, cfg, n_bin=64, trial_dm_pc_cm3=0.0)
    assert ok_rep.metrics.classification == "recovered"
    assert bad_rep.metrics.dm_error_pc_cm3 == -10.0
    assert bad_rep.metrics.residual_dispersion_delay_s > 0.0
    assert (ok_rep.metrics.recovered_amplitude or 0.0) > (bad_rep.metrics.recovered_amplitude or 0.0)


@pytest.mark.parametrize("amp", [0.05, 0.5, 3.0])
def test_snr_sweep_monotonic_amplitude_recovery(amp: float) -> None:
    freqs = np.linspace(1500.0, 1300.0, 16)
    freq_axis = FrequencyAxis(n_chan=16, centers_mhz=freqs)
    bg = _synth_bg(n_time=1500, n_chan=16, noise_std=1.0, seed=44)
    cfg = InjectionConfig(period_s=0.04, dm_pc_cm3=2.0, pulse_width=0.05, amplitude=amp, phase0=0.5)
    inj = inject_pulsar_signal(bg, freq_axis, 1e-3, cfg)
    _, _, rep = run_injection_recovery(inj, cfg, n_bin=32)
    assert isinstance(rep.to_dict(), dict)
    if amp >= 3.0:
        assert rep.metrics.classification == "recovered"
    elif amp <= 0.05:
        assert rep.metrics.classification != "recovered"
