"""ASTRA v0.5 Stage 4 — Real-Data Injection & Recovery Validation on Parkes
PDFB4_Search_J0437-4715.sf (read-only source; SHA-256 verified before and after).

Saves all JSON results and diagnostic plots to ``artifacts/experiments/stage4/``.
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
    compute_dispersion_delays_s,
    inject_pulsar_signal,
    run_injection_recovery,
)
from astra.astronomy.experiments import wilson_confidence_interval

OBS_PATH = Path.home() / "astra-validation" / "real_data" / "PDFB4_Search_J0437-4715.sf"
EXPECTED_SHA = "b3534d8d2dc522636e27b90126517ee564a1fb98752a19ba7b65b38c25f8c11d"
OUT_DIR = REPO_ROOT / "artifacts" / "experiments" / "stage4"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SYNTH_PERIOD = 0.0373  # clearly distinct from PSR J0437-4715 (5.757 ms)
SYNTH_DM = 25.0        # clearly distinct from J0437-4715 (~2.64 pc cm^-3)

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
    if not OBS_PATH.exists():
        raise FileNotFoundError(f"Real observation missing: {OBS_PATH}")

    t_start = time.perf_counter()
    sha_before = _sha256(OBS_PATH)
    assert sha_before == EXPECTED_SHA, f"SHA mismatch before: {sha_before}"

    with PsrfitsReader(OBS_PATH) as reader:
        ds = reader.inspect()
        n_time, n_if, n_pol, n_chan = ds.shape
        tsamp = ds.time_axis.tsamp_s
        freqs = ds.freq_axis.get_centers()
        assert tsamp is not None and freqs is not None

        # --- 1. Full dataset characterization (40 SUBINTs x 4096 samples) ---
        nsblk = 4096
        n_sub = n_time // nsblk
        sub_means = []
        sub_stds = []
        ch_sum = np.zeros(n_chan, dtype=np.float64)
        ch_sq = np.zeros(n_chan, dtype=np.float64)
        ch_cnt = 0
        for s in range(n_sub):
            b = reader.read_block(start=s * nsblk, count=nsblk, apply_scaling=True, apply_weights=False).data[:, 0, 0, :].astype(np.float64)
            sub_means.append(float(b.mean()))
            sub_stds.append(float(b.std()))
            ch_sum += b.sum(axis=0)
            ch_sq += (b * b).sum(axis=0)
            ch_cnt += b.shape[0]
        ch_mean = ch_sum / ch_cnt
        ch_var = np.maximum(0.0, ch_sq / ch_cnt - ch_mean * ch_mean)
        ch_std = np.sqrt(ch_var)
        med_ch_std = float(np.median(ch_std))
        dead_chans = [int(i) for i in np.flatnonzero(ch_std == 0.0)]
        rfi_chans = [int(i) for i in np.flatnonzero(ch_std > 5.0 * med_ch_std)]

        # --- 2. Pilot experiments on SUBINT1..SUBINT6 (24,576 samples, ~2.359 s) ---
        pilot_blk = reader.read_block(start=nsblk, count=6 * nsblk, apply_scaling=True, apply_weights=False)
        pilot_data = pilot_blk.data.astype(np.float64)
        pilot_pulses = (pilot_data.shape[0] * tsamp) / SYNTH_PERIOD

        pilot_specs = [
            ("zero_amp_control", InjectionConfig(period_s=SYNTH_PERIOD, dm_pc_cm3=SYNTH_DM, pulse_width=0.04, amplitude=0.0, phase0=0.4), None),
            ("strong_snr8", InjectionConfig(period_s=SYNTH_PERIOD, dm_pc_cm3=SYNTH_DM, pulse_width=0.04, target_snr=8.0, phase0=0.4, seed=4101), None),
            ("weak_snr2", InjectionConfig(period_s=SYNTH_PERIOD, dm_pc_cm3=SYNTH_DM, pulse_width=0.04, target_snr=2.0, phase0=0.4, seed=4102), None),
            ("wrong_period", InjectionConfig(period_s=SYNTH_PERIOD, dm_pc_cm3=SYNTH_DM, pulse_width=0.04, target_snr=8.0, phase0=0.4, seed=4103), SYNTH_PERIOD * 1.3713),
        ]
        pilot_results = {}
        pilot_profiles = {}
        for name, cfg, t_per in pilot_specs:
            inj = inject_pulsar_signal(
                pilot_data, ds.freq_axis, tsamp, cfg,
                polarization=ds.polarization, tstart_mjd=ds.tstart_mjd,
                source_observation_id="parkes-j0437-pilot",
            )
            _, _, rep = run_injection_recovery(inj, cfg, n_bin=64, trial_period_s=t_per, block_size=8192)
            pilot_results[name] = rep.metrics.to_dict()
            pilot_profiles[name] = {
                "phases": list(rep.phase_centers),
                "recovered": list(rep.recovered_profile),
                "expected": list(rep.expected_profile),
                "classification": rep.metrics.classification,
            }

        # --- 3. Controlled sensitivity sweeps across 6 distinct 4-SUBINT real windows (SUBINT1..24) ---
        win_len = 4 * nsblk
        windows = [
            reader.read_block(start=(1 + 4 * w) * nsblk, count=win_len, apply_scaling=True, apply_weights=False).data.astype(np.float64)
            for w in range(6)
        ]

    # Independent dispersion delay cross-check (pure formula)
    delay_hi_lo_s = 4148.808 * SYNTH_DM * (1.0 / (freqs[-1] ** 2) - 1.0 / (freqs[0] ** 2))
    astra_delays = compute_dispersion_delays_s(freqs, SYNTH_DM)
    delay_check_err = float(abs(float(astra_delays[-1] - astra_delays[0]) - delay_hi_lo_s))

    def _run_real_sweep(param_name: str, values: list[float], make_cfg: Any) -> list[dict[str, Any]]:
        out = []
        for val in values:
            recs = []
            corrs = []
            snrs = []
            for wi, wdata in enumerate(windows):
                cfg = make_cfg(val, wi)
                inj = inject_pulsar_signal(wdata, ds.freq_axis, tsamp, cfg, polarization=ds.polarization)
                _, _, rep = run_injection_recovery(inj, cfg, n_bin=64, block_size=8192)
                m = rep.metrics
                recs.append(1 if m.classification == "recovered" else 0)
                if m.profile_correlation is not None:
                    corrs.append(m.profile_correlation)
                if m.recovered_snr is not None:
                    snrs.append(m.recovered_snr)
            k = sum(recs)
            n = len(recs)
            lo, hi = wilson_confidence_interval(k, n)
            out.append({
                "parameter_name": param_name,
                "parameter_value": float(val),
                "n_trials": n,
                "n_recovered": k,
                "recovery_fraction": k / n,
                "ci_low": lo,
                "ci_high": hi,
                "mean_correlation": float(np.mean(corrs)) if corrs else None,
                "mean_recovered_snr": float(np.mean(snrs)) if snrs else None,
                "median_recovered_snr": float(np.median(snrs)) if snrs else None,
            })
        return out

    snr_sweep = _run_real_sweep(
        "target_snr", [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0],
        lambda v, wi: InjectionConfig(period_s=SYNTH_PERIOD, dm_pc_cm3=SYNTH_DM, pulse_width=0.04, target_snr=v, phase0=(0.2 + 0.11 * wi) % 1.0, seed=4200 + wi),
    )
    width_sweep = _run_real_sweep(
        "pulse_width_fwhm", [0.02, 0.04, 0.08, 0.15, 0.25],
        lambda v, wi: InjectionConfig(period_s=SYNTH_PERIOD, dm_pc_cm3=SYNTH_DM, pulse_width=v, target_snr=4.0, phase0=(0.2 + 0.11 * wi) % 1.0, seed=4300 + wi),
    )
    dm_sweep = _run_real_sweep(
        "dm_pc_cm3", [5.0, 15.0, 30.0, 60.0, 120.0],
        lambda v, wi: InjectionConfig(period_s=SYNTH_PERIOD, dm_pc_cm3=v, pulse_width=0.04, target_snr=5.0, phase0=(0.2 + 0.11 * wi) % 1.0, seed=4400 + wi),
    )

    sha_after = _sha256(OBS_PATH)
    assert sha_after == EXPECTED_SHA, f"SHA mismatch after: {sha_after}"
    total_s = time.perf_counter() - t_start

    bundle = {
        "dataset": {
            "filename": OBS_PATH.name,
            "sha256_before": sha_before,
            "sha256_after": sha_after,
            "shape": list(ds.shape),
            "tsamp_s": tsamp,
            "duration_s": n_time * tsamp,
            "freq_high_mhz": float(freqs[0]),
            "freq_low_mhz": float(freqs[-1]),
            "header_dm": ds.dispersion_measure,
            "overall_mean": float(ch_mean.mean()),
            "median_channel_std": med_ch_std,
            "dead_channels_count": len(dead_chans),
            "dead_channels_sample": dead_chans[:20],
            "rfi_channels_count": len(rfi_chans),
            "rfi_channels_sample": rfi_chans[:20],
            "subint0_mean": sub_means[0],
            "subint0_std": sub_stds[0],
            "subint_means_median": float(np.median(sub_means)),
            "subint_stds_median": float(np.median(sub_stds)),
        },
        "synthetic_signal": {
            "period_s": SYNTH_PERIOD,
            "dm_pc_cm3": SYNTH_DM,
            "pilot_pulses": pilot_pulses,
            "delay_check_err_s": delay_check_err,
        },
        "pilot": pilot_results,
        "sweeps": {"snr": snr_sweep, "width": width_sweep, "dm": dm_sweep},
        "total_runtime_s": total_s,
    }
    json_path = OUT_DIR / "v0.5_stage4_results.json"
    json_path.write_text(json.dumps(bundle, indent=2, allow_nan=False), encoding="utf-8")

    # Plot 1: Dataset characterization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160, facecolor=BG)
    _style(ax1)
    ax1.plot(np.arange(n_sub), sub_means, "o-", color=CYAN, markersize=3.5, linewidth=1.2)
    ax1.set_xlabel("SUBINT index", fontsize=10)
    ax1.set_ylabel("Mean intensity (arb. units)", fontsize=10)
    ax1.set_title("Per-SUBINT Baseline Mean\n(SUBINT0 step visible)", fontsize=11, fontweight="bold")
    _style(ax2)
    ax2.plot(freqs, ch_std, color=PURPLE, linewidth=0.9)
    ax2.axhline(5.0 * med_ch_std, color=CYAN, linestyle=":", linewidth=0.9, label=f"5× median std ({len(rfi_chans)} RFI ch)")
    ax2.set_xlabel("Frequency (MHz)", fontsize=10)
    ax2.set_ylabel("Channel std (arb. units)", fontsize=10)
    ax2.set_title(f"Per-Channel Std ({len(dead_chans)} dead ch)", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper right", facecolor="#0B1325", edgecolor=SPINE, fontsize=8, labelcolor=MUTED)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "dataset_characterization.png", dpi=160, facecolor=BG)
    plt.close(fig)

    # Plot 2: Pilot profile comparison
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), dpi=160, facecolor=BG)
    for ax, (name, pdata) in zip(axes.flat, pilot_profiles.items()):
        _style(ax)
        ph = np.array(pdata["phases"])
        rec = np.array([v if v is not None else np.nan for v in pdata["recovered"]])
        ax.plot(ph, rec, "o-", color=CYAN, markersize=2.8, linewidth=1.3)
        ax.set_title(f"{name}  [{pdata['classification']}]", fontsize=10, fontweight="bold")
        ax.set_xlabel("Pulse phase (0–1)", fontsize=9)
        ax.set_ylabel("Mean intensity (arb.)", fontsize=9)
    fig.suptitle("ASTRA Stage 4 | Pilot Real-Data Injection Profiles (Parkes J0437−4715 bg)", fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "pilot_profile_comparison.png", dpi=160, facecolor=BG)
    plt.close(fig)

    # Plot 3: 3-panel real-data sensitivity curves
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), dpi=160, facecolor=BG)
    for ax, (label, sweep, xl) in zip(
        axes,
        [("SNR", snr_sweep, "Target pre-fold SNR"), ("Width", width_sweep, "Pulse Width FWHM"), ("DM", dm_sweep, "DM (pc cm⁻³)")],
    ):
        _style(ax)
        xs = np.array([s["parameter_value"] for s in sweep])
        ys = np.array([s["recovery_fraction"] for s in sweep])
        ylo = np.maximum(0.0, np.array([s["recovery_fraction"] - s["ci_low"] for s in sweep]))
        yhi = np.maximum(0.0, np.array([s["ci_high"] - s["recovery_fraction"] for s in sweep]))
        ax.errorbar(xs, ys, yerr=[ylo, yhi], fmt="o-", color=CYAN, ecolor=BLUE, capsize=3.5, markersize=5)
        ax.set_ylim(-0.05, 1.08)
        ax.set_xlabel(xl, fontsize=10)
        ax.set_ylabel("Recovery probability", fontsize=10)
        ax.set_title(f"Real-Data {label} Sweep (n=6/pt)", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "real_data_sensitivity.png", dpi=160, facecolor=BG)
    plt.close(fig)

    print(f"STAGE4_DONE in {total_s:.2f}s sha_unchanged={sha_before == sha_after}")
    print(f"CHAR: dead={len(dead_chans)} rfi={len(rfi_chans)} sub0_mean={sub_means[0]:.1f} med_sub_mean={np.median(sub_means):.1f}")
    for k, v in pilot_results.items():
        print(f"  PILOT {k:18s}: cls={v['classification']:16s} r={v['profile_correlation']} snr={v['recovered_snr']} pk_err={v['peak_bin_error']}")
    for sname, sw in [("SNR", snr_sweep), ("WIDTH", width_sweep), ("DM", dm_sweep)]:
        print(f"  SWEEP {sname}:", [(s["parameter_value"], f"{s['n_recovered']}/{s['n_trials']}", round(s["mean_recovered_snr"] or 0.0, 2)) for s in sw])


if __name__ == "__main__":
    main()
