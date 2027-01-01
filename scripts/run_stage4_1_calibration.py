"""ASTRA v0.5 Stage 4.1 — Bandpass-Aware Noise Calibration vs. Global Std on Real Parkes Data.

Writes ONLY to ``artifacts/experiments/stage4_1/`` (preserves all earlier artifacts).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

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
BG, AX_BG, SPINE, GRID = "#050914", "#091020", "#22324F", "#18243D"
TEXT, MUTED, CYAN, BLUE, PURPLE = "#E6EDF7", "#8EA0BC", "#38BDF8", "#60A5FA", "#A78BFA"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED})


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


def main() -> None:
    t0 = time.perf_counter()
    sha_before = _sha256(OBS_PATH)
    assert sha_before == EXPECTED_SHA

    nsblk = 4096
    win_len = 4 * nsblk  # 16,384 samples ~ 1.57 s (~42 pulses)
    with PsrfitsReader(OBS_PATH) as reader:
        ds = reader.inspect()
        tsamp = ds.time_axis.tsamp_s
        freqs = ds.freq_axis.get_centers()
        assert tsamp is not None and freqs is not None
        # 6 distinct non-overlapping real windows (SUBINT1..24)
        windows = [
            reader.read_block(start=(1 + 4 * w) * nsblk, count=win_len, apply_scaling=True, apply_weights=False).data.astype(np.float64)
            for w in range(6)
        ]

    # Compare per-channel std vs robust MAD std on window 0
    w0 = windows[0][:, 0, 0, :]
    ch_std = np.std(w0, axis=0)
    ch_mad = 1.4826 * np.median(np.abs(w0 - np.median(w0, axis=0, keepdims=True)), axis=0)
    global_std = float(np.std(w0))
    med_mad = float(np.median(ch_mad))
    good = (ch_mad > 0.0) & (ch_mad <= 5.0 * med_mad)
    bp_eff_std = float(np.sqrt(np.sum(ch_mad[good] ** 2)) / np.sum(good))

    # Side-by-side old vs new calibration across target_snr values
    cmp_snrs = [0.25, 0.5, 1.0, 2.0, 4.0]
    cmp_old, cmp_new = [], []
    for snr in cmp_snrs:
        for mode, dest in [("global_std", cmp_old), ("bandpass_robust_mad", cmp_new)]:
            rec_snrs, amps, corrs, recs = [], [], [], []
            for wi, wd in enumerate(windows):
                cfg = InjectionConfig(
                    period_s=SYNTH_PERIOD, dm_pc_cm3=SYNTH_DM, pulse_width=0.04,
                    target_snr=snr, snr_calibration=mode, phase0=(0.2 + 0.11 * wi) % 1.0, seed=4500 + wi,
                )
                inj = inject_pulsar_signal(wd, ds.freq_axis, tsamp, cfg, polarization=ds.polarization)
                _, _, rep = run_injection_recovery(inj, cfg, n_bin=64, block_size=8192)
                amps.append(inj.provenance.amplitude_used)
                rec_snrs.append(rep.metrics.recovered_snr or 0.0)
                corrs.append(rep.metrics.profile_correlation or 0.0)
                recs.append(1 if rep.metrics.classification == "recovered" else 0)
            lo, hi = wilson_confidence_interval(sum(recs), len(recs))
            dest.append({
                "target_snr": snr, "mean_amp": float(np.mean(amps)),
                "mean_recovered_snr": float(np.mean(rec_snrs)),
                "mean_correlation": float(np.mean(corrs)),
                "n_recovered": sum(recs), "n_trials": len(recs),
                "recovery_fraction": sum(recs) / len(recs), "ci_low": lo, "ci_high": hi,
            })

    # Fine calibrated faint-signal sweep under bandpass_robust_mad
    fine_snrs = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0]
    fine_res = []
    for snr in fine_snrs:
        rec_snrs, corrs, recs = [], [], []
        for wi, wd in enumerate(windows):
            cfg = InjectionConfig(
                period_s=SYNTH_PERIOD, dm_pc_cm3=SYNTH_DM, pulse_width=0.04,
                target_snr=snr, snr_calibration="bandpass_robust_mad", phase0=(0.2 + 0.11 * wi) % 1.0, seed=4600 + wi,
            )
            inj = inject_pulsar_signal(wd, ds.freq_axis, tsamp, cfg, polarization=ds.polarization)
            _, _, rep = run_injection_recovery(inj, cfg, n_bin=64, block_size=8192)
            rec_snrs.append(rep.metrics.recovered_snr or 0.0)
            corrs.append(rep.metrics.profile_correlation or 0.0)
            recs.append(1 if rep.metrics.classification == "recovered" else 0)
        lo, hi = wilson_confidence_interval(sum(recs), len(recs))
        fine_res.append({
            "target_snr": snr, "n_recovered": sum(recs), "n_trials": len(recs),
            "recovery_fraction": sum(recs) / len(recs), "ci_low": lo, "ci_high": hi,
            "mean_recovered_snr": float(np.mean(rec_snrs)), "mean_correlation": float(np.mean(corrs)),
        })

    sha_after = _sha256(OBS_PATH)
    assert sha_after == EXPECTED_SHA
    total_s = time.perf_counter() - t0

    bundle = {
        "sha256_before": sha_before, "sha256_after": sha_after,
        "window0_stats": {
            "global_std": global_std,
            "global_std_over_sqrt_nchan": global_std / np.sqrt(512.0),
            "bandpass_effective_mad_std": bp_eff_std,
            "amplitude_ratio_old_over_new": (global_std / np.sqrt(512.0)) / bp_eff_std,
            "n_good_channels": int(np.sum(good)),
        },
        "comparison_global_std": cmp_old,
        "comparison_bandpass_robust_mad": cmp_new,
        "fine_calibrated_sweep": fine_res,
        "total_runtime_s": total_s,
    }
    (OUT_DIR / "v0.5_stage4_1_results.json").write_text(json.dumps(bundle, indent=2, allow_nan=False), encoding="utf-8")

    # Plot 1: Per-channel std vs robust MAD std
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160, facecolor=BG)
    _style(ax)
    ax.plot(freqs, ch_std, color=PURPLE, alpha=0.85, linewidth=1.0, label="Per-channel std")
    ax.plot(freqs, ch_mad, color=CYAN, alpha=0.9, linewidth=0.9, label="Per-channel robust MAD std")
    ax.axhline(global_std, color="#F87171", linestyle="--", linewidth=1.0, label=f"Global std ({global_std:.1f})")
    ax.set_xlabel("Frequency (MHz)", fontsize=10.5)
    ax.set_ylabel("Noise / variation (arb. units)", fontsize=10.5)
    ax.set_title("ASTRA Stage 4.1 | Parkes Bandpass & Channel Noise Comparison", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", facecolor="#0B1325", edgecolor=SPINE, fontsize=8.5, labelcolor=MUTED)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "bandpass_noise_comparison.png", dpi=160, facecolor=BG)
    plt.close(fig)

    # Plot 2: Old vs New calibration recovered SNR
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160, facecolor=BG)
    _style(ax)
    ax.plot(cmp_snrs, [r["mean_recovered_snr"] for r in cmp_old], "o--", color=PURPLE, linewidth=1.6, label="global_std (inflated by bandpass + RFI)")
    ax.plot(cmp_snrs, [r["mean_recovered_snr"] for r in cmp_new], "s-", color=CYAN, linewidth=1.8, label="bandpass_robust_mad (calibrated)")
    ax.set_xlabel("Requested target_snr", fontsize=10.5)
    ax.set_ylabel("Mean Recovered Folded SNR", fontsize=10.5)
    ax.set_title("ASTRA Stage 4.1 | Old vs. Bandpass-Aware SNR Calibration", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", facecolor="#0B1325", edgecolor=SPINE, fontsize=8.8, labelcolor=MUTED)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "old_vs_new_calibration.png", dpi=160, facecolor=BG)
    plt.close(fig)

    # Plot 3: Calibrated faint-signal recovery curve
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160, facecolor=BG)
    _style(ax)
    xs = np.array([r["target_snr"] for r in fine_res])
    ys = np.array([r["recovery_fraction"] for r in fine_res])
    ylo = np.maximum(0.0, np.array([r["recovery_fraction"] - r["ci_low"] for r in fine_res]))
    yhi = np.maximum(0.0, np.array([r["ci_high"] - r["recovery_fraction"] for r in fine_res]))
    ax.errorbar(xs, ys, yerr=[ylo, yhi], fmt="o-", color=CYAN, ecolor=BLUE, capsize=4, markersize=6, label="bandpass_robust_mad (95% Wilson CI, n=6 real windows)")
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("Calibrated target_snr (bandpass_robust_mad)", fontsize=10.5)
    ax.set_ylabel("Recovery probability", fontsize=10.5)
    ax.set_title("ASTRA Stage 4.1 | Real-Data Recovery vs. Calibrated SNR", fontsize=12, fontweight="bold")
    ax.legend(loc="best", facecolor="#0B1325", edgecolor=SPINE, fontsize=8.8, labelcolor=MUTED)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "calibrated_snr_recovery.png", dpi=160, facecolor=BG)
    plt.close(fig)

    print(f"STAGE4_1_DONE in {total_s:.2f}s sha_unchanged={sha_before == sha_after}")
    print("WINDOW0:", json.dumps(bundle["window0_stats"], indent=2))
    print("OLD:", [(r["target_snr"], round(r["mean_amp"], 2), round(r["mean_recovered_snr"], 2)) for r in cmp_old])
    print("NEW:", [(r["target_snr"], round(r["mean_amp"], 2), round(r["mean_recovered_snr"], 2)) for r in cmp_new])
    print("FINE:", [(r["target_snr"], f"{r['n_recovered']}/{r['n_trials']}", round(r["mean_recovered_snr"], 2)) for r in fine_res])


if __name__ == "__main__":
    main()
