"""Fast deterministic unit tests for ASTRA v0.5 Stage 2 sensitivity experiments."""

from __future__ import annotations

import json
import pytest

from astra.astronomy.errors import MetadataValidationError
from astra.astronomy.experiments import (
    run_channel_resolution_experiment,
    run_dm_sensitivity_experiment,
    run_duration_sensitivity_experiment,
    run_negative_control_experiment,
    run_snr_sensitivity_experiment,
    run_width_sensitivity_experiment,
    wilson_confidence_interval,
)


def test_wilson_confidence_interval_bounds_and_errors() -> None:
    lo0, hi0 = wilson_confidence_interval(0, 10)
    assert lo0 == 0.0 and 0.0 < hi0 < 0.35

    lo1, hi1 = wilson_confidence_interval(10, 10)
    assert hi1 == 1.0 and 0.65 < lo1 < 1.0

    lom, him = wilson_confidence_interval(5, 10)
    assert lom < 0.5 < him

    with pytest.raises(MetadataValidationError):
        wilson_confidence_interval(0, 0)
    with pytest.raises(MetadataValidationError):
        wilson_confidence_interval(11, 10)
    with pytest.raises(MetadataValidationError):
        wilson_confidence_interval(True, 10)  # type: ignore[arg-type]


def test_snr_experiment_reproducible_and_seed_independent() -> None:
    r1 = run_snr_sensitivity_experiment((1.0, 10.0), n_trials=2, seed=42, n_time=600, n_chan=8)
    r2 = run_snr_sensitivity_experiment((1.0, 10.0), n_trials=2, seed=42, n_time=600, n_chan=8)
    r3 = run_snr_sensitivity_experiment((1.0, 10.0), n_trials=2, seed=99, n_time=600, n_chan=8)

    assert [s.recovery_fraction for s in r1.summaries] == [s.recovery_fraction for s in r2.summaries]
    assert [t.profile_correlation for t in r1.trials] == [t.profile_correlation for t in r2.trials]
    assert [t.seed for t in r1.trials] != [t.seed for t in r3.trials]
    # JSON serializable
    json.dumps(r1.to_dict(), allow_nan=False)


def test_all_sensitivity_experiments_and_negative_controls() -> None:
    r_dm = run_dm_sensitivity_experiment((0.0, 20.0), n_trials=2, seed=1, n_chan=8)
    assert len(r_dm.summaries) == 2

    r_w = run_width_sensitivity_experiment((0.02, 0.15), n_trials=2, seed=2, n_time=600, n_chan=8)
    assert len(r_w.summaries) == 2

    r_dur = run_duration_sensitivity_experiment((0.25, 0.5), n_trials=2, seed=3, n_chan=8)
    assert len(r_dur.summaries) == 2

    r_ch = run_channel_resolution_experiment((4, 8), n_trials=2, seed=4, n_time=600)
    assert len(r_ch.summaries) == 2

    r_neg = run_negative_control_experiment(n_trials=3, seed=5, n_time=600, n_chan=8)
    assert r_neg.summaries[0].n_recovered == 0  # zero-amplitude never recovered
    assert r_neg.summaries[1].n_recovered == 0  # wrong period not falsely recovered


def test_invalid_experiment_configs_rejected() -> None:
    with pytest.raises(MetadataValidationError):
        run_snr_sensitivity_experiment((1.0,), n_trials=0)
    with pytest.raises(MetadataValidationError):
        run_dm_sensitivity_experiment(())
