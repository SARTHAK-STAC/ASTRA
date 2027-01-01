"""Run ASTRA v0.5 Stage 3.1 refined sensitivity sweeps & broad-pulse comparison.

Writes ONLY to ``artifacts/experiments/stage3_1/`` (never overwrites Stage 2 artifacts).
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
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
    run_duration_sensitivity_experiment,
    run_snr_sensitivity_experiment,
    run_width_sensitivity_experiment,
)

OUT_DIR = REPO_ROOT / "artifacts" / "experiments" / "stage3_1"
OUT_DIR.mkdir(parents=True, exist_ok=True)
STAGE2_JSON = REPO_ROOT / "artifacts" / "experiments" / "v0.5_stage2_results.json"

BG, AX_BG, SPINE, GRID = "#050914", "#091020", "#22324F", "#18243D"
TEXT, MUTED, CYAN, BLUE, PURPLE = "#E6EDF7", "#8EA0BC", "#38BDF8", "#60A5FA", "#A78BFA"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED})


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor(AX_BG)
    ax.grid(True, color=GRID, linestyle="--", linewidth=0.6, alpha=0.85)
    for sp in ax.spines.values():
        sp.set_edgecolor(SPINE)
        sp.set_linewidth(0.9)


def _git_rev() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return None


def main() -> None:
    t0 = time.perf_counter()
    snr_vals = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 1.8, 2.0)
    res_snr = run_snr_sensitivity_experiment(snr_vals, n_trials=30, seed=3101)
    res_dur = run_duration_sensitivity_experiment((0.25, 0.5, 1.0, 2.0, 4.0), n_trials=30, seed=3102, target_snr=1.2)
    res_w = run_width_sensitivity_experiment((0.01, 0.02, 0.04, 0.08, 0.15, 0.25), n_trials=20, seed=3103, target_snr=6.0)
    total_s = time.perf_counter() - t0

    bundle = {
        "stage": "v0.5_stage3_1",
        "git_revision": _git_rev(),
        "total_runtime_s": total_s,
        "noise_estimator": "template_off_pulse_mad (template < 0.05) with iterative 3-sigma clipped_mad fallback",
        "recovery_criteria": {"snr_min": 6.0, "profile_correlation_min": 0.7, "phase_alignment_error_max": 0.1},
        "experiments": {
            "snr_refined": res_snr.to_dict(),
            "duration_refined": res_dur.to_dict(),
            "width_refined": res_w.to_dict(),
        },
    }
    json_path = OUT_DIR / "v0.5_stage3_1_results.json"
    json_path.write_text(json.dumps(bundle, indent=2, allow_nan=False), encoding="utf-8")

    # 1. Refined SNR sensitivity plot
    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=160, facecolor=BG)
    _style(ax)
    xs = np.array([s.parameter_value for s in res_snr.summaries])
    ys = np.array([s.recovery_fraction for s in res_snr.summaries])
    ylo = np.maximum(0.0, np.array([s.recovery_fraction - s.ci_low for s in res_snr.summaries]))
    yhi = np.maximum(0.0, np.array([s.ci_high - s.recovery_fraction for s in res_snr.summaries]))
    ax.errorbar(xs, ys, yerr=[ylo, yhi], fmt="o-", color=CYAN, ecolor=BLUE, elinewidth=1.3, capsize=4, markersize=6,
                label="Recovery fraction (95% Wilson CI, n=30/pt)")
    ax.axhline(0.5, color=PURPLE, linestyle=":", linewidth=1.0, label="50% completeness reference")
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("Target pre-fold SNR", fontsize=11)
    ax.set_ylabel("Recovery probability", fontsize=11)
    ax.set_title("ASTRA Stage 3.1 | Refined SNR Sensitivity (0.4–2.0, n=30/pt)", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(loc="best", facecolor="#0B1325", edgecolor=SPINE, fontsize=8.8, labelcolor=MUTED)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "refined_snr_sensitivity.png", dpi=160, facecolor=BG)
    plt.close(fig)

    # 2. Refined Duration sensitivity plot
    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=160, facecolor=BG)
    _style(ax)
    xs = np.array([s.parameter_value for s in res_dur.summaries])
    ys = np.array([s.recovery_fraction for s in res_dur.summaries])
    ylo = np.maximum(0.0, np.array([s.recovery_fraction - s.ci_low for s in res_dur.summaries]))
    yhi = np.maximum(0.0, np.array([s.ci_high - s.recovery_fraction for s in res_dur.summaries]))
    ax.errorbar(xs, ys, yerr=[ylo, yhi], fmt="s-", color=CYAN, ecolor=BLUE, elinewidth=1.3, capsize=4, markersize=6,
                label="target_snr=1.2 (95% Wilson CI, n=30/pt)")
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("Observation Duration (s)  [5, 10, 20, 40, 80 pulses at P=0.05 s]", fontsize=10.5)
    ax.set_ylabel("Recovery probability", fontsize=11)
    ax.set_title("ASTRA Stage 3.1 | Refined Duration Sensitivity (target_snr=1.2)", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(loc="best", facecolor="#0B1325", edgecolor=SPINE, fontsize=8.8, labelcolor=MUTED)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "refined_duration_sensitivity.png", dpi=160, facecolor=BG)
    plt.close(fig)

    # 3. Broad-pulse SNR before vs after comparison
    s2 = json.loads(STAGE2_JSON.read_text(encoding="utf-8"))["experiments"]["width"]["summaries"]
    wx = np.array([s["parameter_value"] for s in s2])
    wy_old = np.array([s["mean_recovered_snr"] for s in s2])
    wy_new = np.array([s.mean_recovered_snr for s in res_w.summaries])

    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=160, facecolor=BG)
    _style(ax)
    ax.plot(wx, wy_old, "o--", color=PURPLE, linewidth=1.6, markersize=6, label="Stage 2: global MAD (contaminated at broad width)")
    ax.plot(wx, wy_new, "s-", color=CYAN, linewidth=1.8, markersize=6, label="Stage 3.1: off-pulse MAD (template < 0.05)")
    ax.set_xlabel("Pulse Width FWHM (phase fraction)", fontsize=11)
    ax.set_ylabel("Mean Recovered Folded SNR", fontsize=11)
    ax.set_title("ASTRA Stage 3.1 | Broad-Pulse Noise Estimator Comparison", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(loc="best", facecolor="#0B1325", edgecolor=SPINE, fontsize=8.8, labelcolor=MUTED)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "broad_pulse_snr_comparison.png", dpi=160, facecolor=BG)
    plt.close(fig)

    print(f"STAGE3_1_COMPLETE in {total_s:.2f}s -> {json_path}")
    print("SNR_REFINED:", [(s.parameter_value, f"{s.n_recovered}/{s.n_trials}", f"[{s.ci_low:.2f},{s.ci_high:.2f}]", round(s.mean_recovered_snr or 0.0, 2)) for s in res_snr.summaries])
    print("DUR_REFINED:", [(s.parameter_value, f"{s.n_recovered}/{s.n_trials}", f"[{s.ci_low:.2f},{s.ci_high:.2f}]", round(s.mean_recovered_snr or 0.0, 2)) for s in res_dur.summaries])
    print("WIDTH_OLD_VS_NEW:", [(float(x), round(float(o), 2), round(float(n), 2)) for x, o, n in zip(wx, wy_old, wy_new)])


if __name__ == "__main__":
    main()
