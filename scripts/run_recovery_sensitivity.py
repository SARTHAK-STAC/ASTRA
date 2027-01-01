"""Run ASTRA v0.5 Stage 2 recovery sensitivity & completeness experiments and generate
publication-quality plots (saved to ``artifacts/experiments/``).

Measures known-parameter recovery only (NOT blind pulsar discovery).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from astra.astronomy.experiments import (
    ExperimentResult,
    run_channel_resolution_experiment,
    run_dm_sensitivity_experiment,
    run_duration_sensitivity_experiment,
    run_negative_control_experiment,
    run_snr_sensitivity_experiment,
    run_width_sensitivity_experiment,
)

OUT_DIR = REPO_ROOT / "artifacts" / "experiments"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BG = "#050914"
AX_BG = "#091020"
SPINE = "#22324F"
GRID = "#18243D"
TEXT = "#E6EDF7"
MUTED = "#8EA0BC"
CYAN = "#38BDF8"
BLUE = "#60A5FA"
PURPLE = "#A78BFA"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
)


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(AX_BG)
    ax.grid(True, color=GRID, linestyle="--", linewidth=0.6, alpha=0.85)
    for sp in ax.spines.values():
        sp.set_edgecolor(SPINE)
        sp.set_linewidth(0.9)


def _plot_recovery_curve(res: ExperimentResult, xlabel: str, title: str, out_name: str, *, log_x: bool = False) -> None:
    xs = np.array([s.parameter_value for s in res.summaries], dtype=np.float64)
    ys = np.array([s.recovery_fraction for s in res.summaries], dtype=np.float64)
    y_lo = np.maximum(0.0, np.array([s.recovery_fraction - s.ci_low for s in res.summaries], dtype=np.float64))
    y_hi = np.maximum(0.0, np.array([s.ci_high - s.recovery_fraction for s in res.summaries], dtype=np.float64))

    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=160, facecolor=BG)
    _style_ax(ax)
    ax.errorbar(
        xs, ys, yerr=[y_lo, y_hi],
        fmt="o-", color=CYAN, ecolor=BLUE, elinewidth=1.3, capsize=4, markersize=6,
        label=f"Recovery fraction (95% Wilson CI, n={res.n_trials_per_condition}/pt)",
    )
    ax.set_ylim(-0.05, 1.08)
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel("Recovery probability", fontsize=11)
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(loc="best", facecolor="#0B1325", edgecolor=SPINE, fontsize=8.8, labelcolor=MUTED)
    fig.text(
        0.125, 0.015,
        f"Known-parameter recovery (not blind discovery)  •  ASTRA v0.5 Stage 2  •  seed={res.seed}",
        fontsize=7.6, color=MUTED,
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(OUT_DIR / out_name, dpi=160, facecolor=BG)
    plt.close(fig)


def _plot_corr_vs_snr(res: ExperimentResult) -> None:
    xs = np.array([s.parameter_value for s in res.summaries], dtype=np.float64)
    ys = np.array([s.mean_correlation if s.mean_correlation is not None else np.nan for s in res.summaries])
    sd = np.array([s.std_correlation if s.std_correlation is not None else 0.0 for s in res.summaries])

    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=160, facecolor=BG)
    _style_ax(ax)
    ax.errorbar(xs, ys, yerr=sd, fmt="s-", color=PURPLE, ecolor=BLUE, elinewidth=1.3, capsize=4, markersize=6,
                label=f"Mean Pearson r ± 1σ (n={res.n_trials_per_condition}/pt)")
    ax.axhline(0.7, color=CYAN, linestyle=":", linewidth=1.0, label="Recovery threshold (r = 0.70)")
    ax.set_ylim(-0.2, 1.08)
    ax.set_xlabel("Target pre-fold SNR", fontsize=11)
    ax.set_ylabel("Profile Pearson correlation (r)", fontsize=11)
    ax.set_title("ASTRA | Profile Correlation vs. Target SNR", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(loc="best", facecolor="#0B1325", edgecolor=SPINE, fontsize=8.8, labelcolor=MUTED)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "correlation_vs_snr.png", dpi=160, facecolor=BG)
    plt.close(fig)


def _plot_error_distributions(snr_res: ExperimentResult, dm_res: ExperimentResult, neg_res: ExperimentResult) -> None:
    p_errs = [t.period_error_s for t in snr_res.trials] + [t.period_error_s for t in neg_res.trials if t.parameter_value == 1.0]
    dm_errs = [t.dm_error_pc_cm3 for t in dm_res.trials]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.8), dpi=160, facecolor=BG)
    _style_ax(ax1)
    ax1.hist(p_errs, bins=20, color=CYAN, edgecolor=BG, alpha=0.82)
    ax1.set_xlabel("Applied − Injected Period (s)", fontsize=10.5)
    ax1.set_ylabel("Trial count", fontsize=10.5)
    ax1.set_title("Period Error Distribution\n(SNR + Mismatch Controls)", fontsize=11, fontweight="bold")

    _style_ax(ax2)
    ax2.hist(dm_errs, bins=15, color=PURPLE, edgecolor=BG, alpha=0.82)
    ax2.set_xlabel("Applied − Injected DM (pc cm⁻³)", fontsize=10.5)
    ax2.set_ylabel("Trial count", fontsize=10.5)
    ax2.set_title("DM Error Distribution\n(Known-Parameter Sweep)", fontsize=11, fontweight="bold")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "error_distributions.png", dpi=160, facecolor=BG)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    res_snr = run_snr_sensitivity_experiment(n_trials=10, seed=2027)
    res_dm = run_dm_sensitivity_experiment(n_trials=8, seed=2028)
    res_w = run_width_sensitivity_experiment(n_trials=10, seed=2029)
    res_dur = run_duration_sensitivity_experiment(n_trials=10, seed=2030)
    res_ch = run_channel_resolution_experiment(n_trials=8, seed=2031)
    res_neg = run_negative_control_experiment(n_trials=20, seed=2032)
    total_s = time.perf_counter() - t0

    bundle = {
        "total_runtime_s": total_s,
        "experiments": {
            "snr": res_snr.to_dict(),
            "dm": res_dm.to_dict(),
            "width": res_w.to_dict(),
            "duration": res_dur.to_dict(),
            "channels": res_ch.to_dict(),
            "negative_controls": res_neg.to_dict(),
        },
    }
    json_path = OUT_DIR / "v0.5_stage2_results.json"
    json_path.write_text(json.dumps(bundle, indent=2, allow_nan=False), encoding="utf-8")

    _plot_recovery_curve(res_snr, "Target pre-fold SNR", "ASTRA | Recovery Probability vs. Target SNR", "recovery_vs_snr.png")
    _plot_recovery_curve(res_dm, "Dispersion Measure (pc cm⁻³)", "ASTRA | Recovery Probability vs. DM", "recovery_vs_dm.png")
    _plot_recovery_curve(res_w, "Pulse Width FWHM (phase fraction)", "ASTRA | Recovery Probability vs. Pulse Width", "recovery_vs_width.png")
    _plot_recovery_curve(res_dur, "Observation Duration (seconds)", "ASTRA | Recovery Probability vs. Observation Duration", "recovery_vs_duration.png")
    _plot_recovery_curve(res_ch, "Frequency Channels", "ASTRA | Recovery Probability vs. Frequency-Channel Count", "recovery_vs_channels.png", log_x=True)
    _plot_corr_vs_snr(res_snr)
    _plot_error_distributions(res_snr, res_dm, res_neg)

    print(f"COMPLETED in {total_s:.2f}s -> {json_path}")
    for label, res in [("SNR", res_snr), ("DM", res_dm), ("WIDTH", res_w), ("DUR", res_dur), ("CHAN", res_ch), ("NEG", res_neg)]:
        pts = [(s.parameter_value, f"{s.n_recovered}/{s.n_trials}", f"[{s.ci_low:.2f},{s.ci_high:.2f}]") for s in res.summaries]
        print(f"  {label}: {pts}")


if __name__ == "__main__":
    main()
