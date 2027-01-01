"""ASTRA v0.5 Stage 4.1 Extended — Bandpass Characterization & Full Calibration Validation.

Runs on 30 non-overlapping 1-SUBINT real Parkes windows (SUBINT1..30) from
``PDFB4_Search_J0437-4715.sf`` and writes extended results and plots to
``artifacts/experiments/stage4_1/`` without overwriting earlier Stage 2/3.1/4
artifacts or the earlier ``v0.5_stage4_1_results.json``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

OBS_PATH = Path.home() / "astra-validation" / "real_data" / "PDFB4_Search_J0437-4715.sf"
EXPECTED_SHA = "b3534d8d2dc522636e27b90126517ee564a1fb98752a19ba7b65b38c25f8c11d"
OUT_DIR = REPO_ROOT / "artifacts" / "experiments" / "stage4_1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SYNTH_PERIOD = 0.0373
SYNTH_DM = 25.0
N_WINDOWS = 30
NSBLK = 4096

BG, AX_BG, SPINE, GRID = "#050914", "#091020", "#22324F", "#18243D"
TEXT, MUTED, CYAN, BLUE, PURPLE, RED, GREEN = (
    "#E6EDF7", "#8EA0BC", "#38BDF8", "#60A5FA", "#A78BFA", "#F87171", "#34D399"
)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
})


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor(AX_BG)
    ax.grid(True, color=GRID, linestyle="--", linewidth=0.6, alpha=0.85)
    for sp in ax.spines.values():
        sp.set_edgecolor(SPINE)
        sp.set_linewidth(0.9)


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
) -> float:
    """Independently measure post-injection, pre-fold dedispersed SNR.

    Dedisperses the injected difference (exact added signal) and the raw
    background using the same DM/reference frequency, then computes:
        SNR_emp = peak(mean_good_chan(signal_dedisp)) / (1.4826 * MAD(mean_good_chan(bg_dedisp)))
    """
    sig_only = injected_data - bg_data
    bg_dd = dedisperse_array(bg_data, freq_axis, tsamp, dm, ref_freq_mhz=ref_freq, output_mode="cube").data
    sig_dd = dedisperse_array(sig_only, freq_axis, tsamp, dm, ref_freq_mhz=ref_freq, output_mode="cube").data
    # Per-channel robust MAD on background cube
    bg_2d = bg_dd[:, 0, 0, :]
    sig_2d = sig_dd[:, 0, 0, :]
    ch_med = np.median(bg_2d, axis=0)
    ch_mad = 1.4826 * np.median(np.abs(bg_2d - ch_med[None, :]), axis=0)
    med_mad = float(np.median(ch_mad))
    good = (ch_mad > 0.0) & (ch_mad <= 5.0 * med_mad)
    bg_ts = np.mean(bg_2d[:, good], axis=1)
    sig_ts = np.mean(sig_2d[:, good], axis=1)
    noise_ts = 1.4826 * float(np.median(np.abs(bg_ts - np.median(bg_ts))))
    if noise_ts <= 0.0:
        return 0.0
    return float(np.max(sig_ts)) / noise_ts


def _run_condition(
    windows: list[np.ndarray],
    freq_axis,
    freqs: np.ndarray,
    polarization,
    tsamp: float,
    *,
    mode: str,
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
        inj = inject_pulsar_signal(wd, freq_axis, tsamp, cfg, polarization=polarization)
        _, _, rep = run_injection_recovery(inj, cfg, n_bin=64, block_size=NSBLK)
        amps.append(inj.provenance.amplitude_used)
        emp_snrs.append(_empirical_pre_fold_snr(inj.data, wd, freq_axis, tsamp, dm, ref_freq))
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
        "std_amp": float(np.std(amps)),
        "mean_empirical_pre_fold_snr": float(np.mean(emp_snrs)),
        "std_empirical_pre_fold_snr": float(np.std(emp_snrs)),
        "mean_recovered_snr": float(np.mean(rec_snrs)),
        "std_recovered_snr": float(np.std(rec_snrs)),
        "mean_correlation": float(np.mean(corrs)),
        "mean_period_error_s": float(np.mean(p_errs)),
        "mean_dm_error_pc_cm3": float(np.mean(dm_errs)),
        "classification_counts": dict(classes),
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
        # 30 non-overlapping 1-SUBINT windows (SUBINT1..30; 4096 samples ~ 0.393 s each)
        windows = [
            reader.read_block(
                start=(1 + w) * NSBLK, count=NSBLK, apply_scaling=True, apply_weights=False
            ).data.astype(np.float64)
            for w in range(N_WINDOWS)
        ]

    # --- 1. Bandpass characterization across combined SUBINT1..30 ---
    stacked = np.concatenate([w[:, 0, 0, :] for w in windows], axis=0)  # (122880, 512)
    ch_mean = np.mean(stacked, axis=0)
    ch_med = np.median(stacked, axis=0)
    ch_std = np.std(stacked, axis=0)
    ch_mad = 1.4826 * np.median(np.abs(stacked - ch_med[None, :]), axis=0)
    global_std = float(np.std(stacked))
    med_mad = float(np.median(ch_mad))
    good = (ch_mad > 0.0) & (ch_mad <= 5.0 * med_mad)
    rfi_ch_idx = np.where(~good)[0]

    # Bandpass-normalized residuals: (x - ch_med) / ch_mad
    bp_norm = (stacked[:, good] - ch_med[None, good]) / ch_mad[None, good]
    bp_norm_ch_std = np.std(bp_norm, axis=0)
    bp_norm_global_std = float(np.std(bp_norm))
    bp_norm_global_mad = 1.4826 * float(np.median(np.abs(bp_norm - np.median(bp_norm))))

    # Effective broadband noise comparisons
    bp_eff_mad_std = float(np.sqrt(np.sum(ch_mad[good] ** 2)) / np.sum(good))
    bp_eff_rfi_std = float(np.sqrt(np.sum(ch_std[good] ** 2)) / np.sum(good))
    # Per-window global_std drift (shows time-variable baseline / RFI)
    per_win_global_std = [float(np.std(w)) for w in windows]
    per_win_mad_eff = []
    for w in windows:
        w2 = w[:, 0, 0, :]
        wm = 1.4826 * np.median(np.abs(w2 - np.median(w2, axis=0, keepdims=True)), axis=0)
        mg = (wm > 0.0) & (wm <= 5.0 * np.median(wm))
        per_win_mad_eff.append(float(np.sqrt(np.sum(wm[mg] ** 2)) / np.sum(mg)))

    char_summary = {
        "n_windows": N_WINDOWS,
        "samples_per_window": NSBLK,
        "total_samples": int(stacked.shape[0]),
        "n_channels": int(stacked.shape[1]),
        "n_good_channels": int(np.sum(good)),
        "n_flagged_channels": int(np.sum(~good)),
        "flagged_channel_indices": [int(i) for i in rfi_ch_idx],
        "flagged_channel_freqs_mhz": [float(freqs[i]) for i in rfi_ch_idx],
        "global_std": global_std,
        "global_std_over_sqrt_nchan": global_std / float(np.sqrt(stacked.shape[1])),
        "median_per_channel_std": float(np.median(ch_std)),
        "max_per_channel_std": float(np.max(ch_std)),
        "median_per_channel_mad_std": med_mad,
        "max_per_channel_mad_std": float(np.max(ch_mad)),
        "rfi_aware_effective_std": bp_eff_rfi_std,
        "bandpass_robust_mad_effective_std": bp_eff_mad_std,
        "amplitude_ratio_old_over_new": (global_std / float(np.sqrt(stacked.shape[1]))) / bp_eff_mad_std,
        "bandpass_normalized_global_std": bp_norm_global_std,
        "bandpass_normalized_global_mad_std": bp_norm_global_mad,
        "bandpass_normalized_median_ch_std": float(np.median(bp_norm_ch_std)),
        "bandpass_normalized_max_ch_std": float(np.max(bp_norm_ch_std)),
        "per_window_global_std_min_max": [float(np.min(per_win_global_std)), float(np.max(per_win_global_std))],
        "per_window_mad_eff_min_max": [float(np.min(per_win_mad_eff)), float(np.max(per_win_mad_eff))],
    }

    # --- 2. Zero-amplitude control ---
    zero_ctrl = _run_condition(
        windows, ds.freq_axis, freqs, ds.polarization, tsamp,
        mode="bandpass_robust_mad", target_snr=None, amplitude=0.0,
        pulse_width=0.04, dm=SYNTH_DM, seed_base=5000,
    )

    # --- 3. Old vs New calibration across injection strengths ---
    cmp_snrs = [0.25, 0.5, 1.0, 2.0, 4.0]
    cmp_old, cmp_new = [], []
    for snr in cmp_snrs:
        cmp_old.append(_run_condition(
            windows, ds.freq_axis, freqs, ds.polarization, tsamp,
            mode="global_std", target_snr=snr, amplitude=None,
            pulse_width=0.04, dm=SYNTH_DM, seed_base=5100,
        ))
        cmp_new.append(_run_condition(
            windows, ds.freq_axis, freqs, ds.polarization, tsamp,
            mode="bandpass_robust_mad", target_snr=snr, amplitude=None,
            pulse_width=0.04, dm=SYNTH_DM, seed_base=5100,
        ))

    # --- 4. Linearity fit: requested target_snr vs empirical pre-fold SNR ---
    req_x = np.array(cmp_snrs, dtype=np.float64)
    emp_old_y = np.array([r["mean_empirical_pre_fold_snr"] for r in cmp_old], dtype=np.float64)
    emp_new_y = np.array([r["mean_empirical_pre_fold_snr"] for r in cmp_new], dtype=np.float64)
    def _linfit(x: np.ndarray, y: np.ndarray) -> dict:
        slope, intercept = np.polyfit(x, y, 1)
        yhat = slope * x + intercept
        ss_res = float(np.sum((y - yhat) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
        return {"slope": float(slope), "intercept": float(intercept), "r_squared": r2}

    linearity = {
        "global_std_empirical_vs_requested": _linfit(req_x, emp_old_y),
        "bandpass_robust_mad_empirical_vs_requested": _linfit(req_x, emp_new_y),
        "global_std_recovered_vs_requested": _linfit(req_x, np.array([r["mean_recovered_snr"] for r in cmp_old])),
        "bandpass_robust_mad_recovered_vs_requested": _linfit(req_x, np.array([r["mean_recovered_snr"] for r in cmp_new])),
    }

    # --- 5. Pulse-width sweep (bandpass_robust_mad, target_snr=1.0) ---
    widths = [0.02, 0.04, 0.08, 0.16]
    width_res = [
        _run_condition(
            windows, ds.freq_axis, freqs, ds.polarization, tsamp,
            mode="bandpass_robust_mad", target_snr=1.0, amplitude=None,
            pulse_width=w, dm=SYNTH_DM, seed_base=5200,
        )
        for w in widths
    ]

    # --- 6. Synthetic DM sweep (bandpass_robust_mad, target_snr=1.0) ---
    dms = [10.0, 25.0, 50.0, 100.0]
    dm_res = [
        _run_condition(
            windows, ds.freq_axis, freqs, ds.polarization, tsamp,
            mode="bandpass_robust_mad", target_snr=1.0, amplitude=None,
            pulse_width=0.04, dm=d, seed_base=5300,
        )
        for d in dms
    ]

    sha_after = _sha256(OBS_PATH)
    assert sha_after == EXPECTED_SHA, f"SHA mismatch after: {sha_after}"
    total_s = time.perf_counter() - t0

    bundle = {
        "sha256_before": sha_before,
        "sha256_after": sha_after,
        "dataset": "PDFB4_Search_J0437-4715.sf",
        "experiment_note": (
            "30 non-overlapping 1-SUBINT windows (SUBINT1..30) from a single Parkes "
            "observation containing real PSR J0437-4715 emission. Windows are non-overlapping "
            "in time but not statistically independent of slow baseline drift or persistent RFI."
        ),
        "bandpass_characterization": char_summary,
        "zero_amplitude_control": zero_ctrl,
        "comparison_global_std": cmp_old,
        "comparison_bandpass_robust_mad": cmp_new,
        "linearity_fits": linearity,
        "pulse_width_sweep": width_res,
        "dm_sweep": dm_res,
        "total_runtime_s": total_s,
    }
    out_json = OUT_DIR / "v0.5_stage4_1_extended_results.json"
    out_json.write_text(json.dumps(bundle, indent=2, allow_nan=False), encoding="utf-8")

    # --- Plot A: Bandpass characterization (2-panel) ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.8), dpi=160, facecolor=BG, sharex=True)
    _style(ax1)
    ax1.plot(freqs, ch_med, color=CYAN, linewidth=1.1, label="Per-channel median baseline")
    ax1.plot(freqs, ch_mean, color=PURPLE, linewidth=0.9, alpha=0.8, label="Per-channel mean baseline")
    for fi in char_summary["flagged_channel_freqs_mhz"]:
        ax1.axvline(fi, color=RED, alpha=0.45, linewidth=0.8, linestyle=":")
    ax1.set_ylabel("Intensity (arb. units)", fontsize=10)
    ax1.set_title("ASTRA Stage 4.1 | Parkes Bandpass Characterization (SUBINT1–30)", fontsize=12, fontweight="bold")
    ax1.legend(loc="upper right", facecolor="#0B1325", edgecolor=SPINE, fontsize=8.5, labelcolor=MUTED)

    _style(ax2)
    ax2.plot(freqs[good], bp_norm_ch_std, color=GREEN, linewidth=1.0, label=f"Bandpass-normalized ch. std (global={bp_norm_global_std:.2f})")
    ax2.axhline(1.0, color=CYAN, linestyle="--", linewidth=0.9, label="Ideal unit-variance Gaussian (1.0)")
    ax2.set_xlabel("Frequency (MHz)", fontsize=10)
    ax2.set_ylabel("Normalized std (x - med) / MAD", fontsize=10)
    ax2.legend(loc="upper right", facecolor="#0B1325", edgecolor=SPINE, fontsize=8.5, labelcolor=MUTED)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "bandpass_characterization.png", dpi=160, facecolor=BG)
    plt.close(fig)

    # --- Plot B: Requested vs. Empirically Measured Pre-Fold SNR ---
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160, facecolor=BG)
    _style(ax)
    ax.plot(cmp_snrs, emp_old_y, "o--", color=PURPLE, linewidth=1.6,
            label=f"global_std (slope={linearity['global_std_empirical_vs_requested']['slope']:.2f}, R²={linearity['global_std_empirical_vs_requested']['r_squared']:.5f})")
    ax.plot(cmp_snrs, emp_new_y, "s-", color=CYAN, linewidth=1.8,
            label=f"bandpass_robust_mad (slope={linearity['bandpass_robust_mad_empirical_vs_requested']['slope']:.2f}, R²={linearity['bandpass_robust_mad_empirical_vs_requested']['r_squared']:.5f})")
    ax.plot([0, 4.1], [0, 4.1], ":", color=MUTED, linewidth=1.0, label="1:1 reference line")
    ax.set_xlabel("Requested target_snr", fontsize=10.5)
    ax.set_ylabel("Empirical pre-fold dedispersed SNR", fontsize=10.5)
    ax.set_title("ASTRA Stage 4.1 | Requested vs. Empirically Measured SNR (n=30 windows)", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", facecolor="#0B1325", edgecolor=SPINE, fontsize=8.6, labelcolor=MUTED)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "requested_vs_measured_snr.png", dpi=160, facecolor=BG)
    plt.close(fig)

    print(f"STAGE4_1_EXT_DONE in {total_s:.2f}s sha_unchanged={sha_before == sha_after}")
    print("CHAR:", json.dumps(char_summary, indent=2))
    print("ZERO:", json.dumps(zero_ctrl, indent=2))
    print("LINEARITY:", json.dumps(linearity, indent=2))
    print("OLD:", [(r["requested_snr"], round(r["mean_amp"], 2), round(r["mean_empirical_pre_fold_snr"], 2), round(r["mean_recovered_snr"], 2), f"{r['n_recovered']}/{r['n_trials']}") for r in cmp_old])
    print("NEW:", [(r["requested_snr"], round(r["mean_amp"], 2), round(r["mean_empirical_pre_fold_snr"], 2), round(r["mean_recovered_snr"], 2), f"{r['n_recovered']}/{r['n_trials']}") for r in cmp_new])
    print("WIDTH:", [(r["pulse_width"], round(r["mean_recovered_snr"], 2), round(r["mean_correlation"], 3), f"{r['n_recovered']}/{r['n_trials']}") for r in width_res])
    print("DM:", [(r["dm_pc_cm3"], round(r["mean_recovered_snr"], 2), round(r["mean_correlation"], 3), f"{r['n_recovered']}/{r['n_trials']}") for r in dm_res])


if __name__ == "__main__":
    main()
