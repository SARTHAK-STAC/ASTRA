"""ASTRA v0.5 Stage 4.2 — Independent Bandpass Calibration Audit Script.

Does NOT modify any production module or earlier artifact.
Independently decomposes the Stage 4.1 calibration slope (1.261), measures
cross-channel correlation, temporal autocorrelation between adjacent windows,
block-bootstrap vs. Wilson confidence intervals, flagged-channel impact in
dedispersion, and pulse-width energy scaling.

Writes ONLY to ``artifacts/experiments/stage4_2/``.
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
    evaluate_pulse_profile,
    inject_pulsar_signal,
    run_injection_recovery,
)
from astra.astronomy.experiments import wilson_confidence_interval

OBS_PATH = Path.home() / "astra-validation" / "real_data" / "PDFB4_Search_J0437-4715.sf"
EXPECTED_SHA = "b3534d8d2dc522636e27b90126517ee564a1fb98752a19ba7b65b38c25f8c11d"
OUT_DIR = REPO_ROOT / "artifacts" / "experiments" / "stage4_2"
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


def _autocorr(x: np.ndarray, lag: int) -> float:
    xc = x - np.mean(x)
    denom = float(np.dot(xc, xc))
    if denom <= 0.0 or lag >= x.size:
        return 0.0
    return float(np.dot(xc[:-lag], xc[lag:]) / denom)


def _block_bootstrap_ci(y: np.ndarray, block_len: int, n_boot: int = 10000, seed: int = 4242) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = y.size
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    means = np.empty(n_boot, dtype=np.float64)
    y_circ = np.concatenate([y, y[:block_len]])
    for b in range(n_boot):
        idx = np.concatenate([np.arange(s, s + block_len) for s in starts[b]])[:n]
        means[b] = float(np.mean(y_circ[idx]))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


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

    ref_freq = float(np.max(freqs))

    # --- 1. Exact decomposition of the 1.261 calibration factor across all 30 windows ---
    rows = []
    rec_snr_at_1 = []
    rec_flag_at_1 = []
    rec_snr_no_rfi_at_1 = []
    bg_dd_mad_list = []
    bg_dd_std_list = []
    offdiag_corrs = []
    bp_eff_mad_list = []
    bp_eff_std_list = []
    all_chan_dd_mad_list = []

    for wi, wd in enumerate(windows):
        w2 = wd[:, 0, 0, :]
        # Independent per-channel calculations on raw window
        ch_med = np.median(w2, axis=0)
        ch_mad = MAD_TO_STD * np.median(np.abs(w2 - ch_med[None, :]), axis=0)
        ch_std = np.std(w2, axis=0)
        med_mad = float(np.median(ch_mad))
        good = (ch_mad > 0.0) & (ch_mad <= 5.0 * med_mad)
        n_good = int(np.sum(good))

        bp_eff_mad = float(np.sqrt(np.sum(ch_mad[good] ** 2)) / n_good)
        bp_eff_std = float(np.sqrt(np.sum(ch_std[good] ** 2)) / n_good)

        # Dedisperse background cube independently
        bg_dd = dedisperse_array(wd, ds.freq_axis, tsamp, SYNTH_DM, ref_freq_mhz=ref_freq, output_mode="cube").data[:, 0, 0, :]
        bg_ts_good = np.mean(bg_dd[:, good], axis=1)
        bg_ts_all = np.mean(bg_dd, axis=1)
        dd_good_std = float(np.std(bg_ts_good))
        dd_good_mad = MAD_TO_STD * float(np.median(np.abs(bg_ts_good - np.median(bg_ts_good))))
        dd_all_mad = MAD_TO_STD * float(np.median(np.abs(bg_ts_all - np.median(bg_ts_all))))

        # Cross-channel correlation on dedispersed good channels (sampled every 4th ch for speed)
        sub = bg_dd[:, good][:, ::4]
        corr_mat = np.corrcoef(sub, rowvar=False)
        iu = np.triu_indices(corr_mat.shape[0], k=1)
        offdiag_corrs.append(float(np.mean(corr_mat[iu])))

        # Inject at target_snr=1.0 using bandpass_robust_mad (same seed as Stage 4.1)
        cfg = InjectionConfig(
            period_s=SYNTH_PERIOD,
            dm_pc_cm3=SYNTH_DM,
            pulse_width=0.04,
            target_snr=1.0,
            snr_calibration="bandpass_robust_mad",
            phase0=(0.2 + 0.07 * wi) % 1.0,
            seed=5100 + wi,
        )
        inj = inject_pulsar_signal(wd, ds.freq_axis, tsamp, cfg, polarization=ds.polarization)
        amp_used = inj.provenance.amplitude_used
        sig_only = inj.data - wd
        sig_dd = dedisperse_array(sig_only, ds.freq_axis, tsamp, SYNTH_DM, ref_freq_mhz=ref_freq, output_mode="cube").data[:, 0, 0, :]
        sig_ts_good = np.mean(sig_dd[:, good], axis=1)
        peak_sig = float(np.max(sig_ts_good))
        snr_emp = peak_sig / dd_good_mad

        # Check recovery with default (all 512 channels, Stage 4.1) vs masking flagged channels
        _, _, rep_all = run_injection_recovery(inj, cfg, n_bin=64, block_size=NSBLK)
        # Also test passing channel_weights = 0 on flagged channels (masking RFI/edge channels)
        cw = np.where(good, 1.0, 0.0)
        inj_w = inject_pulsar_signal(
            wd, ds.freq_axis, tsamp, cfg, polarization=ds.polarization, channel_weights=cw
        )
        _, _, rep_masked = run_injection_recovery(inj_w, cfg, n_bin=64, block_size=NSBLK)

        f_peak = peak_sig / amp_used
        f_mad_vs_std = bp_eff_mad / bp_eff_std
        f_indep_vs_dd_std = bp_eff_std / dd_good_std
        f_dd_std_vs_mad = dd_good_std / dd_good_mad
        product = f_peak * f_mad_vs_std * f_indep_vs_dd_std * f_dd_std_vs_mad

        rows.append({
            "window": wi,
            "n_good": n_good,
            "bp_eff_mad": bp_eff_mad,
            "bp_eff_std": bp_eff_std,
            "dd_good_std": dd_good_std,
            "dd_good_mad": dd_good_mad,
            "dd_all_mad": dd_all_mad,
            "peak_sig_ratio": f_peak,
            "f_mad_vs_std": f_mad_vs_std,
            "f_indep_vs_dd_std": f_indep_vs_dd_std,
            "f_dd_std_vs_mad": f_dd_std_vs_mad,
            "product_check": product,
            "snr_emp": snr_emp,
            "rec_snr_all512": rep_all.metrics.recovered_snr,
            "rec_snr_masked509": rep_masked.metrics.recovered_snr,
        })
        bp_eff_mad_list.append(bp_eff_mad)
        bp_eff_std_list.append(bp_eff_std)
        bg_dd_mad_list.append(dd_good_mad)
        bg_dd_std_list.append(dd_good_std)
        all_chan_dd_mad_list.append(dd_all_mad)
        rec_snr_at_1.append(rep_all.metrics.recovered_snr or 0.0)
        rec_snr_no_rfi_at_1.append(rep_masked.metrics.recovered_snr or 0.0)
        rec_flag_at_1.append(1.0 if rep_all.metrics.classification == "recovered" else 0.0)

    def _stats(arr: list[float]) -> dict:
        a = np.asarray(arr, dtype=np.float64)
        return {
            "mean": float(np.mean(a)),
            "std": float(np.std(a)),
            "min": float(np.min(a)),
            "max": float(np.max(a)),
            "lag1_autocorr": _autocorr(a, 1),
            "lag2_autocorr": _autocorr(a, 2),
            "lag3_autocorr": _autocorr(a, 3),
        }

    # --- 2. Check stacked vs per-window MAD (finite-sample / quantization diagnostic) ---
    stacked = np.concatenate([w[:, 0, 0, :] for w in windows], axis=0)
    ch_med_s = np.median(stacked, axis=0)
    ch_mad_s = MAD_TO_STD * np.median(np.abs(stacked - ch_med_s[None, :]), axis=0)
    ch_std_s = np.std(stacked, axis=0)
    good_s = (ch_mad_s > 0.0) & (ch_mad_s <= 5.0 * float(np.median(ch_mad_s)))
    # Check per-channel discrete unique value counts (quantization check)
    uniq_counts = [int(np.unique(stacked[:, c]).size) for c in range(0, 512, 16)]

    # --- 3. Block-bootstrap vs Wilson CI at target_snr=1.0 (19/30 recovered) ---
    y_bin = np.asarray(rec_flag_at_1, dtype=np.float64)
    k_rec = int(np.sum(y_bin))
    wilson_lo, wilson_hi = wilson_confidence_interval(k_rec, N_WINDOWS)
    boot_cis = {
        f"block_{b}": list(_block_bootstrap_ci(y_bin, block_len=b))
        for b in (1, 2, 3, 5)
    }

    # --- 4. Pulse-width integral & matched-filter scaling check ---
    phases = np.linspace(0.0, 1.0, 4096, endpoint=False)
    width_theory = []
    for w in (0.02, 0.04, 0.08, 0.16):
        cfg_w = InjectionConfig(period_s=SYNTH_PERIOD, dm_pc_cm3=SYNTH_DM, pulse_width=w, amplitude=1.0)
        prof = evaluate_pulse_profile(phases, cfg_w)
        area = float(np.mean(prof))
        l2_norm = float(np.sqrt(np.mean(prof ** 2)))
        width_theory.append({
            "pulse_width_fwhm": w,
            "peak_amplitude": float(np.max(prof)),
            "duty_cycle_integral": area,
            "rms_profile_amplitude": l2_norm,
            "ratio_sqrt_w_vs_0_04": float(np.sqrt(w / 0.04)),
            "ratio_l2_vs_0_04": l2_norm / float(width_theory[1]["rms_profile_amplitude"]) if len(width_theory) > 1 else 1.0,
        })
    # Fix ratio_l2_vs_0_04 cleanly using index 1 (0.04)
    ref_l2 = width_theory[1]["rms_profile_amplitude"]
    for item in width_theory:
        item["ratio_l2_vs_0_04"] = item["rms_profile_amplitude"] / ref_l2

    sha_after = _sha256(OBS_PATH)
    assert sha_after == EXPECTED_SHA, f"SHA mismatch after: {sha_after}"

    audit = {
        "sha256_before": sha_before,
        "sha256_after": sha_after,
        "runtime_s": time.perf_counter() - t0,
        "factor_decomposition_summary": {
            "snr_emp_over_target_snr": _stats([r["snr_emp"] for r in rows]),
            "peak_sig_over_amp_used": _stats([r["peak_sig_ratio"] for r in rows]),
            "f_mad_vs_std_per_channel": _stats([r["f_mad_vs_std"] for r in rows]),
            "f_indep_vs_dd_std_cross_channel": _stats([r["f_indep_vs_dd_std"] for r in rows]),
            "f_dd_std_vs_mad_dedisp_ts": _stats([r["f_dd_std_vs_mad"] for r in rows]),
            "product_check": _stats([r["product_check"] for r in rows]),
        },
        "noise_scale_comparison": {
            "bp_eff_mad_1subint": _stats(bp_eff_mad_list),
            "bp_eff_std_1subint": _stats(bp_eff_std_list),
            "dd_good_std_1subint": _stats(bg_dd_std_list),
            "dd_good_mad_1subint": _stats(bg_dd_mad_list),
            "dd_all512_mad_1subint": _stats(all_chan_dd_mad_list),
            "mean_offdiag_channel_corr": _stats(offdiag_corrs),
            "stacked_30subint_bp_eff_mad": float(np.sqrt(np.sum(ch_mad_s[good_s] ** 2)) / np.sum(good_s)),
            "stacked_30subint_bp_eff_std": float(np.sqrt(np.sum(ch_std_s[good_s] ** 2)) / np.sum(good_s)),
            "sample_channel_unique_value_counts": uniq_counts,
        },
        "flagged_channel_recovery_impact_at_snr1": {
            "rec_snr_all512_stage4_1": _stats(rec_snr_at_1),
            "rec_snr_masked509_weighted": _stats(rec_snr_no_rfi_at_1),
            "mean_diff_masked_minus_all512": float(np.mean(np.array(rec_snr_no_rfi_at_1) - np.array(rec_snr_at_1))),
        },
        "temporal_dependence_and_ci": {
            "k_recovered_at_snr1": k_rec,
            "n_windows": N_WINDOWS,
            "wilson_95_ci": [wilson_lo, wilson_hi],
            "circular_block_bootstrap_95_ci": boot_cis,
            "binary_recovery_autocorr": _stats(rec_flag_at_1),
            "rec_snr_autocorr": _stats(rec_snr_at_1),
            "dd_good_mad_autocorr": _stats(bg_dd_mad_list),
        },
        "pulse_width_energy_analysis": width_theory,
    }
    (OUT_DIR / "v0.5_stage4_2_audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8")
    print("STAGE4_2_AUDIT_DONE", round(audit["runtime_s"], 2), "s sha_unchanged=", sha_before == sha_after)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
