"""ASTRA v0.5 Stage 4.2.2 — Time-Domain RFI Characterization & Blind Noise Validation.

Runs on the 30 non-overlapping 1-SUBINT windows (SUBINT1..30) of
``PDFB4_Search_J0437-4715.sf``, verifies SHA-256 before and after, and writes
ONLY to ``artifacts/experiments/stage4_2_2/``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

REPO_ROOT = Path("/mnt/c/projects/ASTRA")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from astra.astronomy import (
    InjectionConfig,
    PsrfitsReader,
    dedisperse_array,
    fold_product,
    inject_pulsar_signal,
    run_injection_recovery,
)
from astra.astronomy.experiments import wilson_confidence_interval
from astra.astronomy.injection import compute_rfi_channel_mask
from astra.astronomy.rfi import (
    build_dedispersion_valid_mask,
    compute_time_domain_rfi_mask,
    estimate_blind_noise,
)

OBS_PATH = Path.home() / "astra-validation" / "real_data" / "PDFB4_Search_J0437-4715.sf"
EXPECTED_SHA = "b3534d8d2dc522636e27b90126517ee564a1fb98752a19ba7b65b38c25f8c11d"
OUT_DIR = REPO_ROOT / "artifacts" / "experiments" / "stage4_2_2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SYNTH_PERIOD = 0.0373
SYNTH_DM = 25.0
N_WINDOWS = 30
NSBLK = 4096
MAD_TO_STD = 1.4826


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _compare_estimators(x: np.ndarray, true_std: float | None = None) -> dict:
    raw_med = float(np.median(x))
    raw_std = float(np.std(x))
    raw_mad = MAD_TO_STD * float(np.median(np.abs(x - raw_med)))
    blind = estimate_blind_noise(x, sigma_clip=3.0, max_iter=5, min_samples=16)
    out = {
        "raw_std": raw_std,
        "raw_mad": raw_mad,
        "blind_clipped_mad": blind.noise_std,
        "blind_baseline": blind.baseline,
        "blind_outlier_fraction": blind.outlier_fraction,
        "blind_converged": blind.converged,
    }
    if true_std is not None and true_std > 0:
        out["raw_std_bias_pct"] = 100.0 * (raw_std - true_std) / true_std
        out["raw_mad_bias_pct"] = 100.0 * (raw_mad - true_std) / true_std
        out["blind_bias_pct"] = 100.0 * (blind.noise_std - true_std) / true_std
    return out


def main() -> None:
    t0 = time.perf_counter()
    sha_before = _sha256(OBS_PATH)
    assert sha_before == EXPECTED_SHA

    with PsrfitsReader(OBS_PATH) as reader:
        ds = reader.inspect()
        tsamp = ds.time_axis.tsamp_s
        freqs = ds.freq_axis.get_centers()
        assert tsamp is not None and freqs is not None
        windows = [
            reader.read_block(
                start=(1 + w) * NSBLK, count=NSBLK, apply_scaling=True, apply_weights=False
            ).data.astype(np.float64)
            for w in range(N_WINDOWS)
        ]

    # --- 1. Time-domain RFI characterization across stacked SUBINT1..30 ---
    stacked = np.concatenate(windows, axis=0)  # (122880, 1, 1, 512)
    good_chan, dead_chan, rfi_chan = compute_rfi_channel_mask(stacked, mad_sigma_threshold=5.0)
    zero_dm_all = np.mean(stacked[:, 0, 0, :], axis=1)
    zero_dm_good = np.mean(stacked[:, 0, 0, good_chan], axis=1)
    z_est = estimate_blind_noise(zero_dm_good, sigma_clip=3.0, max_iter=5)
    z_abs = np.abs(zero_dm_good - z_est.baseline) / z_est.noise_std

    # Baseline drift and time-variable noise per 1-SUBINT window
    per_win_med = [float(np.median(np.mean(w[:, 0, 0, good_chan], axis=1))) for w in windows]
    per_win_mad = [
        MAD_TO_STD * float(np.median(np.abs(np.mean(w[:, 0, 0, good_chan], axis=1) - per_win_med[i])))
        for i, w in enumerate(windows)
    ]

    rfi_char = {
        "n_time_total": int(zero_dm_good.size),
        "n_chan_good": int(np.sum(good_chan)),
        "n_chan_dead": int(np.sum(dead_chan)),
        "n_chan_rfi": int(np.sum(rfi_chan)),
        "zero_dm_all_std": float(np.std(zero_dm_all)),
        "zero_dm_good_std": float(np.std(zero_dm_good)),
        "zero_dm_good_baseline": z_est.baseline,
        "zero_dm_good_clipped_mad_std": z_est.noise_std,
        "zero_dm_good_min_max": [float(np.min(zero_dm_good)), float(np.max(zero_dm_good))],
        "max_sigma_deviation": float(np.max(z_abs)),
        "counts_above_sigma": {
            f"{s}sigma": int(np.sum(z_abs > s)) for s in (4.0, 5.0, 6.0, 8.0)
        },
        "fraction_above_6sigma": float(np.mean(z_abs > 6.0)),
        "per_window_baseline_min_max": [float(np.min(per_win_med)), float(np.max(per_win_med))],
        "per_window_baseline_drift_range": float(np.max(per_win_med) - np.min(per_win_med)),
        "per_window_noise_min_max": [float(np.min(per_win_mad)), float(np.max(per_win_mad))],
    }

    # --- 2. Controlled blind-noise estimator comparison ---
    rng = np.random.default_rng(422)
    clean = rng.normal(10.0, 2.0, size=4096)
    periodic = clean.copy()
    periodic[::64] += 15.0
    periodic[1::64] += 12.0
    impulsive = clean.copy()
    impulsive[rng.choice(4096, size=20, replace=False)] += 200.0

    # Real Parkes dedispersed time series & blind folded profile (window 0, good 509 ch)
    dd_real = dedisperse_array(
        windows[0], ds.freq_axis, tsamp, SYNTH_DM,
        channel_weights=good_chan.astype(np.float64), output_mode="timeseries",
    )
    prof_real = fold_product(dd_real, SYNTH_PERIOD, 64, normalization="mean").data[0, 0, 0, :]

    noise_cmp = {
        "synthetic_clean_gaussian_true_2.0": _compare_estimators(clean, true_std=2.0),
        "synthetic_with_periodic_pulses_true_2.0": _compare_estimators(periodic, true_std=2.0),
        "synthetic_with_impulsive_rfi_true_2.0": _compare_estimators(impulsive, true_std=2.0),
        "real_parkes_win0_dedisp_ts": _compare_estimators(dd_real.data[:, 0, 0]),
        "real_parkes_win0_blind_folded_profile": _compare_estimators(prof_real),
    }

    # --- 3. Signal preservation check under 6.0-sigma zero-DM time masking (n=30) ---
    ref_freq = float(np.max(freqs))
    snrs = [0.5, 1.0, 2.0, 4.0]
    preservation = []
    for snr in snrs:
        rec_no_tmask, rec_with_tmask = [], []
        n_ok_no, n_ok_with = 0, 0
        flagged_fracs = []
        for wi, wd in enumerate(windows):
            cw = good_chan.astype(np.float64)
            cfg = InjectionConfig(
                period_s=SYNTH_PERIOD, dm_pc_cm3=SYNTH_DM, pulse_width=0.04,
                target_snr=snr, snr_calibration="bandpass_rfi_aware_std",
                phase0=(0.2 + 0.07 * wi) % 1.0, seed=6100 + wi,
            )
            inj = inject_pulsar_signal(wd, ds.freq_axis, tsamp, cfg, polarization=ds.polarization, channel_weights=cw)
            _, _, rep_no = run_injection_recovery(inj, cfg, n_bin=64, block_size=NSBLK)
            rec_no_tmask.append(rep_no.metrics.recovered_snr or 0.0)
            if rep_no.metrics.classification == "recovered":
                n_ok_no += 1

            rfi_m = compute_time_domain_rfi_mask(
                inj.data, channel_valid_mask=good_chan, zero_dm_sigma_threshold=6.0
            )
            flagged_fracs.append(rfi_m.flagged_time_fraction)
            mask_4d = build_dedispersion_valid_mask(inj.data.shape, rfi_m)
            dd_tm = dedisperse_array(
                inj.data, ds.freq_axis, tsamp, SYNTH_DM,
                ref_freq_mhz=ref_freq, channel_weights=cw, valid_mask=mask_4d,
                output_mode="timeseries", block_size=NSBLK,
            )
            prof_tm = fold_product(dd_tm, SYNTH_PERIOD, 64, normalization="mean", block_size=NSBLK)
            from astra.astronomy.recovery import evaluate_recovery
            rep_tm = evaluate_recovery(inj, prof_tm, cfg, applied_dm_pc_cm3=SYNTH_DM, applied_period_s=SYNTH_PERIOD)
            rec_with_tmask.append(rep_tm.metrics.recovered_snr or 0.0)
            if rep_tm.metrics.classification == "recovered":
                n_ok_with += 1

        lo_no, hi_no = wilson_confidence_interval(n_ok_no, N_WINDOWS)
        lo_tm, hi_tm = wilson_confidence_interval(n_ok_with, N_WINDOWS)
        preservation.append({
            "target_snr": snr,
            "mean_flagged_time_fraction": float(np.mean(flagged_fracs)),
            "no_tmask_mean_rec_snr": float(np.mean(rec_no_tmask)),
            "with_tmask_mean_rec_snr": float(np.mean(rec_with_tmask)),
            "mean_snr_delta_with_minus_no": float(np.mean(np.array(rec_with_tmask) - np.array(rec_no_tmask))),
            "no_tmask_recovered": f"{n_ok_no}/{N_WINDOWS}",
            "no_tmask_wilson_95_ci": [lo_no, hi_no],
            "with_tmask_recovered": f"{n_ok_with}/{N_WINDOWS}",
            "with_tmask_wilson_95_ci": [lo_tm, hi_tm],
        })

    sha_after = _sha256(OBS_PATH)
    assert sha_after == EXPECTED_SHA

    out = {
        "sha256_before": sha_before,
        "sha256_after": sha_after,
        "runtime_s": time.perf_counter() - t0,
        "rfi_characterization": rfi_char,
        "blind_noise_estimator_comparison": noise_cmp,
        "signal_preservation_check": preservation,
    }
    (OUT_DIR / "v0.5_stage4_2_2_results.json").write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print("STAGE4_2_2_DONE", round(out["runtime_s"], 2), "s sha_unchanged=", sha_before == sha_after)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
