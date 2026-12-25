"""Step 2.2B-1B (v0.7 Frozen + Implementation Notes): Read-Only Panoramic Audit & Go/No-Go Script.

Reads all 9 artifacts from `results/phase2/step2_2b1b_cmi_pilot/` without re-running experiments
and prints 7 structured audit sections + formal Go / No-Go gate evaluation.

Usage:
    python experiments/phase2/summarize_step2_2b1b_cmi_pilot.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RES_DIR = ROOT / "results" / "phase2" / "step2_2b1b_cmi_pilot"

REQUIRED_FILES = (
    "synth_calibration_30reps.csv",
    "synth_xor_oracle_sign_tests.csv",
    "synth_s1_s2linear_sign_tests.csv",
    "real_cmi_stability_summary.csv",
    "real_sentinel_bias_summary.csv",
    "real_sample_size_sensitivity.csv",
    "real_mi_vs_cmi_rank_shifts.csv",
    "real_z1_minpair_partners.csv",
    "run_meta.json",
)


def _banner(title: str) -> None:
    print("\n" + "=" * 112)
    print(title)
    print("=" * 112)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only panoramic audit for Step 2.2B-1B CMI Pilot (v0.7)")
    parser.add_argument("--res-dir", type=Path, default=DEFAULT_RES_DIR)
    args = parser.parse_args(argv)
    res_dir: Path = args.res_dir

    # ------------------------------------------------------------------
    # Audit 1: Artifact Completeness & Environment Check
    # ------------------------------------------------------------------
    _banner("[Audit 1] 9/9 Artifact Completeness, Environment & Read-Only Scope Audit")
    missing = [f for f in REQUIRED_FILES if not (res_dir / f).exists()]
    if missing:
        print(f"ERROR: Missing required output files in {res_dir}: {missing}")
        return 1

    meta = json.loads((res_dir / "run_meta.json").read_text(encoding="utf-8"))
    env = meta["environment"]
    cfg = meta["config"]
    print(f"Spec   : {meta['spec_version']} | Timestamp: {meta['timestamp']} | Elapsed: {meta['elapsed_sec']}s | Git: {meta['git_rev']}")
    print(f"Env    : Python={env['python_version']}, NumPy={env['numpy_version']}, SciPy={env['scipy_version']}, scikit-learn={env['scikit_learn_version']}")
    print(f"Config : synth_reps={cfg['synth_reps']} | k_cmi_grid={cfg['k_cmi_grid']} | e2_bins={cfg['e2_bin_grid']} | real_repeats={cfg['real_repeats_limit']}")

    dfs = {}
    for fname in REQUIRED_FILES:
        fpath = res_dir / fname
        size_kb = fpath.stat().st_size / 1024.0
        if fname.endswith(".csv"):
            df = pd.read_csv(fpath)
            dfs[fname] = df
            print(f"  [OK] {fname:<36s} | rows={len(df):6d} | size={size_kb:7.1f} KB")
        else:
            print(f"  [OK] {fname:<36s} | json        | size={size_kb:7.1f} KB")

    df_calib = dfs["synth_calibration_30reps.csv"]
    df_xor = dfs["synth_xor_oracle_sign_tests.csv"]
    df_s1s2 = dfs["synth_s1_s2linear_sign_tests.csv"]
    df_stab = dfs["real_cmi_stability_summary.csv"]
    df_sent = dfs["real_sentinel_bias_summary.csv"]
    df_sub = dfs["real_sample_size_sensitivity.csv"]
    df_shift = dfs["real_mi_vs_cmi_rank_shifts.csv"]
    df_part = dfs["real_z1_minpair_partners.csv"]

    # ------------------------------------------------------------------
    # Audit 2: Synthetic Ground-Truth S1 (Redundancy Collapse, Noise & Z1-MinPair Bias)
    # ------------------------------------------------------------------
    _banner("[Audit 2] Synthetic S1 (30 Independent Reps): Redundancy Collapse, High-Dim Noise & Z1-MinPair Bias")
    s1_e1 = df_calib[(df_calib["benchmark"] == "S1") & (df_calib["estimator"] == "E1")]
    for n_val in sorted(s1_e1["n_samples"].unique()):
        print(f"\n--- S1 (n={int(n_val)}, E1 k=5) ---")
        sub = s1_e1[s1_e1["n_samples"] == n_val]
        print(f"{'d':>3s} | {'Scheme':<11s} | {'X1_med':>7s} | {'X2_med':>7s} | {'X2/MI':>6s} | {'Nz_med':>8s} | {'Nz_pos':>7s} | {'dSel_X1':>8s} | {'X2->X1%':>7s}")
        for _, r in sub.iterrows():
            dsel_s = f"{r['z1_minpair_delta_sel_x1_median']:+8.4f}" if pd.notna(r["z1_minpair_delta_sel_x1_median"]) else f"{'--':>8s}"
            arg_s = f"{r['z1_minpair_x2_argmin_x1_pct']:6.1f}%" if pd.notna(r["z1_minpair_x2_argmin_x1_pct"]) else f"{'--':>7s}"
            sup_s = f"{r['x2_suppression_ratio_median']:6.3f}" if pd.notna(r["x2_suppression_ratio_median"]) else f"{'--':>6s}"
            print(
                f"{int(r['d_total']):3d} | {r['scheme']:<11s} | {r['x1_raw_median']:+7.4f} | "
                f"{r['x2_raw_median']:+7.4f} | {sup_s} | {r['noise_raw_median']:+8.4f} | "
                f"{r['noise_pos_mean']:7.4f} | {dsel_s} | {arg_s}"
            )

    # ------------------------------------------------------------------
    # Audit 3: Synthetic S2-Linear & S2-XOR (Incl. All Pre-Registered Holm Sign Tests)
    # ------------------------------------------------------------------
    _banner("[Audit 3] Pre-Registered Exact Paired Sign Tests (H1: P(D>0|D!=0) > 0.5) + Holm-Bonferroni")
    print("[Family 1] S2-XOR Oracle Synergy Detection (m = 5; median_d / iqr_d descriptive only):")
    cols_st = ["config_label", "n_pos", "n_neg", "n_zero", "n_eff", "pos_rep_ratio_total", "median_d", "iqr_d", "p_raw", "p_holm", "significant_holm"]
    print(df_xor[cols_st].to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    print("\n[S2-XOR Non-Oracle Descriptive Reference (E1 k=5)]:")
    xor_non = df_calib[(df_calib["benchmark"] == "S2-XOR") & (df_calib["scheme"] != "Oracle")]
    print(xor_non[["scheme", "x1_raw_mean", "x2_raw_mean", "x3_raw_mean", "noise_raw_mean", "xor_synergy_diff_raw_median"]].to_string(index=False, float_format=lambda x: f"{x:+.4f}"))

    print("\n[Family 2] S2-Linear Complementarity X3 > X2 (m = 9):")
    f2_df = df_s1s2[df_s1s2["family_name"] == "S2-Linear-Complementarity"]
    print(f2_df[cols_st].to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    print("\n[Family 3] S1 Redundancy Collapse X2 (MI - CMI > 0, m = 7 per (d, n)): Summary of Significant Configs")
    f3_df = df_s1s2[df_s1s2["family_name"].str.startswith("S1-RedundancyCollapse")]
    for fam, grp in f3_df.groupby("family_name", sort=False):
        n_sig = int(grp["significant_holm"].sum())
        min_ph = float(grp["p_holm"].min())
        max_ph = float(grp["p_holm"].max())
        non_sig = grp[~grp["significant_holm"]]["config_label"].tolist()
        print(f"  {fam:<34s} | Sig={n_sig}/{len(grp)} | p_holm=[{min_ph:.3g}, {max_ph:.3g}] | non_sig={non_sig}")

    # ------------------------------------------------------------------
    # Audit 4: Real Pilot (4 Datasets x 50 Folds) Stability, Coverage & Concentration
    # ------------------------------------------------------------------
    _banner("[Audit 4] Real Datasets (E1 k=5 Primary): Cross-Fold Stability, k-Sensitivity, Coverage & MI Shift")
    st5 = df_stab[(df_stab["estimator"] == "E1") & (df_stab["param"] == 5)]
    print(f"{'Dataset':<13s} | {'Scheme':<10s} | {'Spear':>6s} | {'MinSp':>6s} | {'Top50J':>6s} | {'k3v5':>6s} | {'k5v7':>6s} | {'Jit5':>6s} | {'vsMI':>6s} | {'NegR%':>6s} | {'Zero%':>6s} | {'Cov%':>6s} | {'ENF/d':>5s}")
    for _, r in st5.iterrows():
        print(
            f"{r['dataset']:<13s} | {r['scheme']:<10s} | {r['spearman_mean']:6.3f} | {r['spearman_min']:6.3f} | "
            f"{r['top50_jaccard_mean']:6.3f} | {r['param_sens_k3_vs_k5_spearman']:6.3f} | "
            f"{r['param_sens_k5_vs_k7_spearman']:6.3f} | {r['jitter_5seed_fold0_spearman_mean']:6.3f} | "
            f"{r['vs_mi_spearman_mean']:6.3f} | {r['neg_raw_pct_mean']:6.1f} | {r['zero_cmi_pct_mean']:6.1f} | "
            f"{r['effective_sample_coverage_pct_mean']:6.1f} | {r['enf_ratio_mean']:5.2f}"
        )

    print("\n[Cross-Estimator Family Reference: E2 Quantile-Binned (|Z|=1 Z1-TopCorr) vs E1(k=5)]")
    st_e2 = df_stab[df_stab["estimator"] == "E2"]
    print(f"{'Dataset':<13s} | {'B':>2s} | {'Spear50':>7s} | {'E1vE2_Sp':>8s} | {'E1vE2_Kd':>8s} | {'BinSkip%':>8s} | {'EffCov%':>7s} | {'RenormP':>7s} | {'OrigDenP':>8s} | {'RvsO_Sp':>7s}")
    for _, r in st_e2.iterrows():
        print(
            f"{r['dataset']:<13s} | {int(r['param']):2d} | {r['spearman_mean']:7.3f} | {r['e1_vs_e2_spearman_mean']:8.3f} | "
            f"{r['e1_vs_e2_kendall_mean']:8.3f} | {r['e2_bin_skip_rate_pct_mean']:8.2f} | "
            f"{r['e2_effective_sample_coverage_pct_mean']:7.2f} | {r['cmi_pos_mean']:7.4f} | "
            f"{r['e2_orig_denom_pos_mean']:8.4f} | {r['e2_renorm_vs_orig_spearman_mean']:7.3f}"
        )

    # ------------------------------------------------------------------
    # Audit 5: Sentinel Empirical Zero-Calibration & Upper-Half Rank Indicator (v0.7)
    # ------------------------------------------------------------------
    _banner("[Audit 5] Sentinel Empirical Zero-Calibration (UpperHalfHit; Empirical Gate <10%, NOT Statistical FPR)")
    se5 = df_sent[(df_sent["estimator"] == "E1") & (df_sent["param"] == 5)]
    print(f"{'Dataset':<13s} | {'Scheme':<10s} | {'EvtUH%':>6s} | {'FoldUH%':>7s} | {'dUH_MI':>7s} | {'PoolP':>5s} | {'SelN':>5s} | {'SelRatio':>8s} | {'BndTie%':>7s} | {'SentRaw(std)':>16s} | {'SentP95':>7s}")
    for _, r in se5.iterrows():
        raw_s = f"{r['sentinel_raw_mean']:+.4f}({r['sentinel_raw_std']:.4f})"
        print(
            f"{r['dataset']:<13s} | {r['scheme']:<10s} | {r['sentinel_event_upper_half_pct']:6.1f} | "
            f"{r['any_sentinel_fold_upper_half_pct']:7.1f} | {r['delta_upper_half_pct_vs_mi']:+7.1f} | "
            f"{r['pool_size_mean']:5.1f} | {r['actual_selected_count_mean']:5.2f} | "
            f"{r['actual_selected_ratio_mean']:8.4f} | {r['boundary_tie_event_pct']:7.1f} | "
            f"{raw_s:>16s} | {r['sentinel_pos_p95']:7.4f}"
        )

    # ------------------------------------------------------------------
    # Audit 6: Sample-Size Sensitivity (50% / 75% / 100%), Vehicle/BC Rank Shifts & Z1-MinPair Partners
    # ------------------------------------------------------------------
    _banner("[Audit 6] Sample-Size Sensitivity (Rep 0), Vehicle/BC MI->CMI Rank Shifts & Z1-MinPair Partners")
    sub_show = df_sub[df_sub["scheme"].isin(["Z0-MI", "Z1-TopCorr", "Z1-MinPair", "Z2-TopCorr", "ZFull"])]
    print("[Sample-Size Sensitivity (50% & 75% vs 100% Full Training Fold, E1 k=5)]:")
    print(f"{'Dataset':<13s} | {'Scheme':<10s} | {'Frac':>5s} | {'n_sub':>5s} | {'Sp_v100':>7s} | {'SentUH%':>7s} | {'SentRaw':>8s} | {'NegR%':>6s}")
    for _, r in sub_show[sub_show["fraction"] < 1.0].iterrows():
        print(
            f"{r['dataset']:<13s} | {r['scheme']:<10s} | {r['fraction']:5.2f} | {r['n_train_sub_mean']:5.1f} | "
            f"{r['vs_100pct_spearman_mean']:7.3f} | {r['sentinel_event_upper_half_pct']:7.1f} | "
            f"{r['sentinel_raw_mean']:+8.4f} | {r['neg_raw_pct_mean']:6.1f}"
        )

    for ds_focus in ("vehicle", "breast_cancer"):
        sub_sh = df_shift[(df_shift["dataset"] == ds_focus) & (df_shift["scheme"] == "Z1-TopCorr")]
        if not sub_sh.empty:
            print(f"\n[{ds_focus} | Z1-TopCorr (E1 k=5) Top-5 Risen vs Top-5 Dropped Features relative to Z0-MI]:")
            risen = sub_sh.sort_values("rank_shift_mi_minus_cmi", ascending=False).head(5)
            dropped = sub_sh.sort_values("rank_shift_mi_minus_cmi", ascending=True).head(5)
            print("  Risen   (potential complementary):", ", ".join(
                f"{r['feature_name']}({r['rank_mi_mean']:.1f}->{r['rank_cmi_mean']:.1f}, {r['rank_shift_mi_minus_cmi']:+.1f})"
                for _, r in risen.iterrows()
            ))
            print("  Dropped (potential redundant)    :", ", ".join(
                f"{r['feature_name']}({r['rank_mi_mean']:.1f}->{r['rank_cmi_mean']:.1f}, {r['rank_shift_mi_minus_cmi']:+.1f})"
                for _, r in dropped.iterrows()
            ))

    veh_part = df_part[df_part["dataset"] == "vehicle"].head(8)
    if not veh_part.empty:
        print("\n[vehicle | Z1-MinPair (E1 k=5) Top argmin Partners (first 8 features)]:")
        for _, r in veh_part.iterrows():
            print(f"  {r['feature_name']:<24s} -> {r['top3_partners_summary']}")

    # ------------------------------------------------------------------
    # Audit 7: Formal v0.7 Go / No-Go Gate Evaluation (E1 k=5 Schemes)
    # ------------------------------------------------------------------
    _banner("[Audit 7] Formal v0.7 Go / No-Go Gate Evaluation (Pure Reliability Criteria — Zero Classification Leakage)")
    core3 = ("iris", "breast_cancer", "vehicle")
    xor_pass_e1_k5 = bool(df_xor[df_xor["config_label"] == "E1(p=5)|Oracle"]["significant_holm"].iloc[0])
    print(f"Gate 1a (S2-XOR Oracle E1 k=5 Holm p < 0.05): {'PASS' if xor_pass_e1_k5 else 'FAIL'}")

    print(f"\n{'Scheme (E1 k=5)':<16s} | {'G2:Sent<10%&|raw|<=.03':<24s} | {'G3:Sp>=.70&k3v5>=.75':<22s} | {'G4:Veh vsMI<.99':<16s} | {'Sonar_Sp':>8s} | {'Sonar_UH%':>9s} | {'Verdict':<10s}")
    for sc in ("Z1-MinPair", "Z1-TopCorr", "Z2-TopCorr", "Z3-TopCorr", "ZFull"):
        s_core = st5[(st5["scheme"] == sc) & (st5["dataset"].isin(core3))]
        se_core = se5[(se5["scheme"] == sc) & (se5["dataset"].isin(core3))]
        g2 = bool(
            (se_core["sentinel_event_upper_half_pct"] < 10.0).all()
            and (se_core["sentinel_raw_mean"].abs() <= 0.03).all()
        )
        g3 = bool(
            (s_core["spearman_mean"] >= 0.70).all()
            and (s_core["param_sens_k3_vs_k5_spearman"] >= 0.75).all()
        )
        veh_vs_mi = float(st5[(st5["scheme"] == sc) & (st5["dataset"] == "vehicle")]["vs_mi_spearman_mean"].iloc[0])
        g4 = bool(np.isfinite(veh_vs_mi) and veh_vs_mi < 0.99)
        son_sp = float(st5[(st5["scheme"] == sc) & (st5["dataset"] == "sonar")]["spearman_mean"].iloc[0])
        son_uh = float(se5[(se5["scheme"] == sc) & (se5["dataset"] == "sonar")]["sentinel_event_upper_half_pct"].iloc[0])
        verdict = "CANDIDATE" if (xor_pass_e1_k5 and g2 and g3 and g4) else "NO-GO"
        print(
            f"{sc:<16s} | {'PASS' if g2 else 'FAIL':<24s} | {'PASS' if g3 else 'FAIL':<22s} | "
            f"{f'PASS ({veh_vs_mi:.3f})' if g4 else f'FAIL ({veh_vs_mi:.3f})':<16s} | "
            f"{son_sp:8.3f} | {son_uh:8.1f}% | {verdict:<10s}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())