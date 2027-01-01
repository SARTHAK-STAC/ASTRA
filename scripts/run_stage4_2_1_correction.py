"""ASTRA v0.5 Stage 4.2.1 — RFI Mask Propagation & Calibration Correction Experiments.

Runs on the 30 non-overlapping 1-SUBINT windows (SUBINT1..30) of
``PDFB4_Search_J0437-4715.sf``, verifies SHA-256 before and after, and
explicitly separates:
  1. RFI masking gain (``bandpass_robust_mad`` unmasked 512 ch vs masked 509 ch)
  2. Calibration scale correction (``bandpass_robust_mad`` masked vs ``bandpass_rfi_aware_std`` masked)

Also characterizes stability of ``bp_eff_mad / bp_eff_std`` across windows,
frequency quartiles, and alternative robust estimators (IQR / 1.34898).

Writes ONLY to ``artifacts/experiments/stage4_2_1/``.
"""
from __future__ import annotations

from collections import Counter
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
    inject_pulsar_signal,
    run_injection_recovery,
)
from astra.astronomy.experiments import wilson_confidence_interval
from astra.astronomy.injection import compute_rfi_channel_mask

OBS_PATH = Path.home() / "astra-validation" / "real_data" / "PDFB4_Search_J0437-4715.sf"
EXPECTED_SHA = "b3534d8d2dc522636e27b90126517ee564a1fb98752a19ba7b65b38c25f8c11d"
OUT_DIR = REPO_ROOT / "artifacts" / "experiments" / "stage4_2_1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SYNTH_PERIOD = 0.0373
SYNTH_DM = 25.0
N_WINDOWS = 30
NSBLK = 4096
MAD_TO_STD = 1.4826
IQR_TO_STD = 1.3489795


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _empirical_pre_fold_snr(
    injected_data: np.ndarray,
    bg_data: np.ndarray,
    freq_axis,
    tsamp: float,
    dm: float,
    ref_freq: float,
    channel_weights: np.ndarray | None,
) -> float:
    sig_only = injected_data - bg_data
    bg_ts = dedisperse_array(
        bg_data, freq_axis, tsamp, dm, ref_freq_mhz=ref_freq,
        channel_weights=channel_weights, output_mode="timeseries",
    ).data[:, 0, 0]
    sig_ts = dedisperse_array(
        sig_only, freq_axis, tsamp, dm, ref_freq_mhz=ref_freq,
        channel_weights=channel_weights, output_mode="timeseries",
    ).data[:, 0, 0]
    noise_ts = MAD_TO_STD * float(np.median(np.abs(bg_ts - np.median(bg_ts))))
    if noise_ts <= 0.0:
        return 0.0
    return float(np.max(sig_ts)) / noise_ts


def _run_condition(
    windows: list[np.ndarray],
    window_masks: list[np.ndarray],
    freq_axis,
    freqs: np.ndarray,
    polarization,
    tsamp: float,
    *,
    mode: str,
    use_mask: bool,
    target_snr: float | None,
    amplitude: float | None,
    pulse_width: float,
    dm: float,
    seed_base: int,
) -> dict:
    amps, emp_snrs, rec_snrs, corrs, p_errs, dm_errs = [], [], [], [], [], []
    classes: Counter[str] = Counter()
    n_rec = 0
    ref_freq = float(np.max(freqs))

    for wi, wd in enumerate(windows):
        cw = window_masks[wi].astype(np.float64) if use_mask else None
        cfg = InjectionConfig(
            period_s=SYNTH_PERIOD,
            dm_pc_cm3=dm,
            pulse_width=pulse_width,
            target_snr=target_snr,
            amplitude=amplitude,
            snr_calibration=mode,
            phase0=(0.2 + 0.07 * wi) % 1.0,
            seed=seed_base + wi,
        )
        inj = inject_pulsar_signal(
            wd, freq_axis, tsamp, cfg, polarization=polarization, channel_weights=cw
        )
        _, _, rep = run_injection_recovery(inj, cfg, n_bin=64, block_size=NSBLK)
        amps.append(inj.provenance.amplitude_used)
        emp_snrs.append(_empirical_pre_fold_snr(inj.data, wd, freq_axis, tsamp, dm, ref_freq, cw))
        rec_snrs.append(rep.metrics.recovered_snr if rep.metrics.recovered_snr is not None else 0.0)
        corrs.append(rep.metrics.profile_correlation if rep.metrics.profile_correlation is not None else 0.0)
        p_errs.append(rep.metrics.period_error_s)
        dm_errs.append(rep.metrics.dm_error_pc_cm3)
        classes[rep.metrics.classification] += 1
        if rep.metrics.classification == "recovered":
            n_rec += 1

    n = len(windows)
    lo, hi = wilson_confidence_interval(n_rec, n)
    return {
        "mode": mode,
        "masked": use_mask,
        "requested_snr": target_snr,
        "amplitude": amplitude,
        "pulse_width": pulse_width,
        "dm_pc_cm3": dm,
        "n_trials": n,
        "n_recovered": n_rec,
        "recovery_fraction": n_rec / n,
        "ci_low": lo,
        "ci_high": hi,
        "mean_amp": float(np.mean(amps)),
        "mean_empirical_pre_fold_snr": float(np.mean(emp_snrs)),
        "std_empirical_pre_fold_snr": float(np.std(emp_snrs)),
        "mean_recovered_snr": float(np.mean(rec_snrs)),
        "std_recovered_snr": float(np.std(rec_snrs)),
        "mean_correlation": float(np.mean(corrs)),
        "mean_period_error_s": float(np.mean(p_errs)),
        "mean_dm_error_pc_cm3": float(np.mean(dm_errs)),
        "classification_counts": dict(classes),
    }


def _linfit(x: np.ndarray, y: np.ndarray) -> dict:
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r_squared": 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0,
        "max_abs_residual": float(np.max(np.abs(resid))),
    }


def main() -> None:
    t0 = time.perf_counter()
    sha_before = _sha256(OBS_PATH)
    assert sha_before == EXPECTED_SHA, f"SHA mismatch before: {sha_before}"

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

    # Single explicit reproducible channel mask from the shared helper
    window_masks = []
    flagged_per_window = []
    for wd in windows:
        good, _, _ = compute_rfi_channel_mask(wd, mad_sigma_threshold=5.0)
        window_masks.append(good)
        flagged_per_window.append([int(i) for i in np.flatnonzero(~good).tolist()])

    # --- 1. MAD / std ratio stability across frequency quartiles & estimators ---
    stacked = np.concatenate([w[:, 0, 0, :] for w in windows], axis=0)
    good_s, _, _ = compute_rfi_channel_mask(stacked[:, None, None, :], mad_sigma_threshold=5.0)
    ch_med_s = np.median(stacked, axis=0)
    ch_mad_s = MAD_TO_STD * np.median(np.abs(stacked - ch_med_s[None, :]), axis=0)
    ch_iqr_s = (np.percentile(stacked, 75, axis=0) - np.percentile(stacked, 25, axis=0)) / IQR_TO_STD
    ch_std_s = np.std(stacked, axis=0)

    quartile_stability = []
    for qi in range(4):
        sl = slice(qi * 128, (qi + 1) * 128)
        mg = good_s[sl]
        eff_mad = float(np.sqrt(np.sum(ch_mad_s[sl][mg] ** 2)) / np.sum(mg))
        eff_iqr = float(np.sqrt(np.sum(ch_iqr_s[sl][mg] ** 2)) / np.sum(mg))
        eff_std = float(np.sqrt(np.sum(ch_std_s[sl][mg] ** 2)) / np.sum(mg))
        quartile_stability.append({
            "quartile": qi,
            "freq_range_mhz": [float(np.min(freqs[sl])), float(np.max(freqs[sl]))],
            "n_good": int(np.sum(mg)),
            "mad_over_std": eff_mad / eff_std,
            "iqr_over_std": eff_iqr / eff_std,
        })

    # Per-window MAD/std stability
    win_mad_std_ratios = []
    win_iqr_std_ratios = []
    for wd, gm in zip(windows, window_masks):
        w2 = wd[:, 0, 0, :]
        wm = MAD_TO_STD * np.median(np.abs(w2 - np.median(w2, axis=0, keepdims=True)), axis=0)
        wiqr = (np.percentile(w2, 75, axis=0) - np.percentile(w2, 25, axis=0)) / IQR_TO_STD
        ws = np.std(w2, axis=0)
        em = float(np.sqrt(np.sum(wm[gm] ** 2)) / np.sum(gm))
        ei = float(np.sqrt(np.sum(wiqr[gm] ** 2)) / np.sum(gm))
        es = float(np.sqrt(np.sum(ws[gm] ** 2)) / np.sum(gm))
        win_mad_std_ratios.append(em / es)
        win_iqr_std_ratios.append(ei / es)

    stability = {
        "stacked_flagged_channels": [int(i) for i in np.flatnonzero(~good_s).tolist()],
        "per_window_flagged_unique": sorted({tuple(f) for f in flagged_per_window}),
        "stacked_masked_mad_over_std": float(
            (np.sqrt(np.sum(ch_mad_s[good_s] ** 2)) / np.sum(good_s))
            / (np.sqrt(np.sum(ch_std_s[good_s] ** 2)) / np.sum(good_s))
        ),
        "stacked_unmasked_mad_over_std": float(
            (np.sqrt(np.sum(ch_mad_s ** 2)) / ch_mad_s.size)
            / (np.sqrt(np.sum(ch_std_s ** 2)) / ch_std_s.size)
        ),
        "stacked_masked_iqr_over_std": float(
            (np.sqrt(np.sum(ch_iqr_s[good_s] ** 2)) / np.sum(good_s))
            / (np.sqrt(np.sum(ch_std_s[good_s] ** 2)) / np.sum(good_s))
        ),
        "per_window_mad_over_std": {
            "mean": float(np.mean(win_mad_std_ratios)),
            "std": float(np.std(win_mad_std_ratios)),
            "min": float(np.min(win_mad_std_ratios)),
            "max": float(np.max(win_mad_std_ratios)),
        },
        "per_window_iqr_over_std": {
            "mean": float(np.mean(win_iqr_std_ratios)),
            "std": float(np.std(win_iqr_std_ratios)),
            "min": float(np.min(win_iqr_std_ratios)),
            "max": float(np.max(win_iqr_std_ratios)),
        },
        "frequency_quartiles": quartile_stability,
    }

    # --- 2. Zero-amplitude controls (unmasked vs masked) ---
    zero_unmasked = _run_condition(
        windows, window_masks, ds.freq_axis, freqs, ds.polarization, tsamp,
        mode="bandpass_robust_mad", use_mask=False, target_snr=None, amplitude=0.0,
        pulse_width=0.04, dm=SYNTH_DM, seed_base=5000,
    )
    zero_masked = _run_condition(
        windows, window_masks, ds.freq_axis, freqs, ds.polarization, tsamp,
        mode="bandpass_rfi_aware_std", use_mask=True, target_snr=None, amplitude=0.0,
        pulse_width=0.04, dm=SYNTH_DM, seed_base=5000,
    )

    # --- 3. SNR sweep separating RFI masking vs calibration correction ---
    snrs = [0.25, 0.5, 1.0, 2.0, 4.0]
    mad_unmasked, mad_masked, std_masked = [], [], []
    for snr in snrs:
        mad_unmasked.append(_run_condition(
            windows, window_masks, ds.freq_axis, freqs, ds.polarization, tsamp,
            mode="bandpass_robust_mad", use_mask=False, target_snr=snr, amplitude=None,
            pulse_width=0.04, dm=SYNTH_DM, seed_base=5100,
        ))
        mad_masked.append(_run_condition(
            windows, window_masks, ds.freq_axis, freqs, ds.polarization, tsamp,
            mode="bandpass_robust_mad", use_mask=True, target_snr=snr, amplitude=None,
            pulse_width=0.04, dm=SYNTH_DM, seed_base=5100,
        ))
        std_masked.append(_run_condition(
            windows, window_masks, ds.freq_axis, freqs, ds.polarization, tsamp,
            mode="bandpass_rfi_aware_std", use_mask=True, target_snr=snr, amplitude=None,
            pulse_width=0.04, dm=SYNTH_DM, seed_base=5100,
        ))

    req_x = np.array(snrs, dtype=np.float64)
    linearity = {
        "mad_unmasked_empirical": _linfit(req_x, np.array([r["mean_empirical_pre_fold_snr"] for r in mad_unmasked])),
        "mad_masked_empirical": _linfit(req_x, np.array([r["mean_empirical_pre_fold_snr"] for r in mad_masked])),
        "rfi_aware_std_masked_empirical": _linfit(req_x, np.array([r["mean_empirical_pre_fold_snr"] for r in std_masked])),
        "rfi_aware_std_masked_recovered": _linfit(req_x, np.array([r["mean_recovered_snr"] for r in std_masked])),
    }

    # --- 4. Pulse-width and DM sweeps (masked, bandpass_rfi_aware_std, target_snr=1.0) ---
    width_sweep = [
        _run_condition(
            windows, window_masks, ds.freq_axis, freqs, ds.polarization, tsamp,
            mode="bandpass_rfi_aware_std", use_mask=True, target_snr=1.0, amplitude=None,
            pulse_width=w, dm=SYNTH_DM, seed_base=5200,
        )
        for w in (0.02, 0.04, 0.08, 0.16)
    ]
    dm_sweep = [
        _run_condition(
            windows, window_masks, ds.freq_axis, freqs, ds.polarization, tsamp,
            mode="bandpass_rfi_aware_std", use_mask=True, target_snr=1.0, amplitude=None,
            pulse_width=0.04, dm=d, seed_base=5300,
        )
        for d in (10.0, 25.0, 50.0, 100.0)
    ]

    sha_after = _sha256(OBS_PATH)
    assert sha_after == EXPECTED_SHA, f"SHA mismatch after: {sha_after}"

    out = {
        "sha256_before": sha_before,
        "sha256_after": sha_after,
        "runtime_s": time.perf_counter() - t0,
        "stability": stability,
        "zero_amplitude_unmasked": zero_unmasked,
        "zero_amplitude_masked": zero_masked,
        "snr_sweep_mad_unmasked": mad_unmasked,
        "snr_sweep_mad_masked": mad_masked,
        "snr_sweep_rfi_aware_std_masked": std_masked,
        "linearity": linearity,
        "pulse_width_sweep_masked": width_sweep,
        "dm_sweep_masked": dm_sweep,
    }
    (OUT_DIR / "v0.5_stage4_2_1_results.json").write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print("STAGE4_2_1_DONE", round(out["runtime_s"], 2), "s sha_unchanged=", sha_before == sha_after)
    print("STABILITY:", json.dumps(stability, indent=2))
    print("LINEARITY:", json.dumps(linearity, indent=2))
    print("MAD_UNMASKED:", [(r["requested_snr"], round(r["mean_amp"], 2), round(r["mean_empirical_pre_fold_snr"], 2), round(r["mean_recovered_snr"], 2), f"{r['n_recovered']}/{r['n_trials']}") for r in mad_unmasked])
    print("MAD_MASKED:", [(r["requested_snr"], round(r["mean_amp"], 2), round(r["mean_empirical_pre_fold_snr"], 2), round(r["mean_recovered_snr"], 2), f"{r['n_recovered']}/{r['n_trials']}") for r in mad_masked])
    print("STD_MASKED:", [(r["requested_snr"], round(r["mean_amp"], 2), round(r["mean_empirical_pre_fold_snr"], 2), round(r["mean_recovered_snr"], 2), f"{r['n_recovered']}/{r['n_trials']}") for r in std_masked])
    print("WIDTH:", [(r["pulse_width"], round(r["mean_recovered_snr"], 2), round(r["mean_correlation"], 3), f"{r['n_recovered']}/{r['n_trials']}") for r in width_sweep])
    print("DM:", [(r["dm_pc_cm3"], round(r["mean_recovered_snr"], 2), round(r["mean_correlation"], 3), f"{r['n_recovered']}/{r['n_trials']}") for r in dm_sweep])


if __name__ == "__main__":
    main()
