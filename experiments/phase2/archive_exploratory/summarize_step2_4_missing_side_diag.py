"""Step 2.4 (v0.6 Frozen + Implementation Notes): Read-Only Panoramic Audit & Decision-Gate Script.

Reads all 10 artifacts from `results/phase2/step2_4_missing_side_diag/` without re-running experiments
and prints 7 structured diagnostic sections + objective Scenario A / B / C evidence summary.

Usage:
    python experiments/phase2/summarize_step2_4_missing_side_diag.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RES_DIR = ROOT / "results" / "phase2" / "step2_4_missing_side_diag"

REQUIRED_FILES = (
    "f2_missing_distribution.csv",
    "f2_missing_feature_profile.csv",
    "f2_stratified_oof_metrics.csv",
    "f2_stratified_performance_and_rel_diff.csv",
    "f2_partial_corr_control.csv",
    "f2_counterfactual_probe_query_clustered.csv",
    "f2_counterfactual_probe_event_desc.csv",
    "f3_heart_missing_diag.csv",
    "f3_heart_rel_diff_tests.csv",
    "run_meta.json",
)


def _banner(title: str) -> None:
    print("\n" + "=" * 116)
    print(title)
    print("=" * 116)


def _fmt(val: float, fmt: str = ".2f", suffix: str = "") -> str:
    if pd.isna(val):
        return "NaN"
    return f"{float(val):{fmt}}{suffix}"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only panoramic audit for Step 2.4 (v0.6 Frozen)")
    parser.add_argument("--res-dir", type=Path, default=DEFAULT_RES_DIR)
    args = parser.parse_args(argv)
    res_dir: Path = args.res_dir

    # ------------------------------------------------------------------
    # Audit 1: Artifact Completeness, Environment & Integrity Invariants
    # ------------------------------------------------------------------
    _banner("[Audit 1] 10/10 Artifact Completeness, Environment & Integrity Assertions")
    missing = [f for f in REQUIRED_FILES if not (res_dir / f).exists()]
    if missing:
        print(f"ERROR: Missing output files in {res_dir}: {missing}")
        return 1

    meta = json.loads((res_dir / "run_meta.json").read_text(encoding="utf-8"))
    env = meta["environment"]
    print(f"Spec : {meta['spec_version']} | Timestamp: {meta['timestamp']} | Elapsed: {meta['elapsed_sec']}s | Git: {meta['git_rev']}")
    print(f"Env  : Python={env['python_version']}, NumPy={env['numpy_version']}, SciPy={env['scipy_version']}, sklearn={env['scikit_learn_version']}")

    dfs = {}
    for fname in REQUIRED_FILES:
        fpath = res_dir / fname
        size_kb = fpath.stat().st_size / 1024.0
        if fname.endswith(".csv"):
            df = pd.read_csv(fpath)
            dfs[fname] = df
            print(f"  [OK] {fname:<44s} | rows={len(df):5d} | size={size_kb:7.1f} KB")
        else:
            print(f"  [OK] {fname:<44s} | json       | size={size_kb:7.1f} KB")

    df_dist = dfs["f2_missing_distribution.csv"]
    df_feat = dfs["f2_missing_feature_profile.csv"]
    df_oof = dfs["f2_stratified_oof_metrics.csv"]
    df_rel = dfs["f2_stratified_performance_and_rel_diff.csv"]
    df_part = dfs["f2_partial_corr_control.csv"]
    df_pq = dfs["f2_counterfactual_probe_query_clustered.csv"]
    df_pe = dfs["f2_counterfactual_probe_event_desc.csv"]
    df_h = dfs["f3_heart_missing_diag.csv"]
    df_h_rel = dfs["f3_heart_rel_diff_tests.csv"]

    max_two_sided_f2 = float(df_dist["two_sided_miss_dim_pct"].max())
    max_two_sided_f3 = float(df_h["two_sided_miss_dim_pct"].max())
    print(f"Integrity Check: max TwoSidedMissDim% F2={max_two_sided_f2:.6f}%, F3_Heart={max_two_sided_f3:.6f}% (must be 0.0%)")

    # ------------------------------------------------------------------
    # Audit 2: Module 1 — Missingness Distribution, Shell Size & Feature Morphology
    # ------------------------------------------------------------------
    _banner("[Audit 2] F2 Missingness Distribution, Orthogonal Shell Size & Feature Morphology (K=5 & K=20)")
    for k_show in (5, 20):
        print(f"\n--- F2 Distribution (K={k_show}) ---")
        sub = df_dist[df_dist["k"] == k_show]
        print(f"{'Dataset':<13s} | {'d':>2s} | {'Miss%':>6s} | {'P90%':>6s} | {'AnyM%':>6s} | {'EqDim%':>6s} | {'|Su|':>5s} | {'SmSh%':>6s} | {'ESS_M':>5s} | {'Gini':>5s} | {'Top3%':>6s} | {'r(|sk|)':>7s} | {'r(bnd)':>7s}")
        for _, r in sub.iterrows():
            print(
                f"{r['dataset']:<13s} | {int(r['d_eff']):2d} | {r['miss_side_pct_mean']:6.2f} | {r['miss_side_pct_p90']:6.2f} | "
                f"{r['any_miss_sample_pct']:6.1f} | {r['strict_two_sided_equal_dim_pct']:6.2f} | {r['s_uniq_mean']:5.2f} | "
                f"{r['small_unique_shell_pct']:6.1f} | {r['ess_multi_mean']:5.2f} | {r['feature_miss_gini']:5.2f} | "
                f"{_fmt(r['feature_miss_top3_share_pct'], '6.1f')} | {_fmt(r['feat_corr_miss_vs_abs_skew'], '+7.2f')} | {_fmt(r['feat_corr_miss_vs_bnd_mass'], '+7.2f')}"
            )

    # ------------------------------------------------------------------
    # Audit 3: Module 2 — Stratified OOF Performance (NoMiss vs HasMiss & LowMiss vs HighMiss, K=5)
    # ------------------------------------------------------------------
    _banner("[Audit 3] F2 Stratified OOF Performance at K=5 (NoMiss vs HasMiss; SNI-Multi vs kNN & DW-kNN)")
    oof5 = df_oof[df_oof["k"] == 5]
    print(f"{'Dataset':<13s} | {'Stratum':<8s} | {'Share%':>6s} | {'Multi_Acc':>9s} | {'kNN_Acc':>7s} | {'DW_Acc':>7s} | {'Multi_F1(v)':>11s} | {'Multi_LL':>8s} | {'kNN_LL':>7s} | {'DW_LL':>7s}")
    for ds in df_dist["dataset"].unique():
        for st in ("NoMiss", "HasMiss", "LowMiss", "HighMiss"):
            s_m = oof5[(oof5["dataset"] == ds) & (oof5["stratum"] == st) & (oof5["model"] == "SNI-Multi")].iloc[0]
            s_k = oof5[(oof5["dataset"] == ds) & (oof5["stratum"] == st) & (oof5["model"] == "kNN")].iloc[0]
            s_d = oof5[(oof5["dataset"] == ds) & (oof5["stratum"] == st) & (oof5["model"] == "DW-kNN")].iloc[0]
            f1_str = f"{s_m['macro_f1_mean']:6.2f}({int(s_m['valid_repeats_macro_f1']):2d})" if pd.notna(s_m["macro_f1_mean"]) else f"   NaN({int(s_m['valid_repeats_macro_f1']):2d})"
            print(
                f"{ds:<13s} | {st:<8s} | {s_m['sample_share_pct']:6.1f} | {_fmt(s_m['accuracy_mean'], '9.2f')} | "
                f"{_fmt(s_k['accuracy_mean'], '7.2f')} | {_fmt(s_d['accuracy_mean'], '7.2f')} | {f1_str:>11s} | "
                f"{_fmt(s_m['log_loss_mean'], '8.4f')} | {_fmt(s_k['log_loss_mean'], '7.4f')} | {_fmt(s_d['log_loss_mean'], '7.4f')}"
            )

    # ------------------------------------------------------------------
    # Audit 4: Module 3a — Observational Relative-Difference DiD Tests & Holm Families (F2)
    # ------------------------------------------------------------------
    _banner("[Audit 4] F2 Observational Relative-Difference DiD Tests (Nadeau & Bengio + Holm m=32 / m=64; Non-Causal)")
    print("Sign Convention: delta = Metric(SNI) - Metric(Ref); DisadvShift > 0 ALWAYS means extra SNI disadvantage in higher-missing stratum.")
    for contrast in ("HasMiss_vs_NoMiss", "HighMiss_vs_LowMiss"):
        print(f"\n--- Contrast: {contrast} (SNI-Multi vs kNN & DW-kNN; summarizing Holm p < 0.05 & direction counts across 32 dataset x K cells) ---")
        sub_c = df_rel[(df_rel["sni_model"] == "SNI-Multi") & (df_rel["contrast"] == contrast)]
        for ref_m in ("kNN", "DW-kNN"):
            for met in ("accuracy", "brier", "log_loss"):
                g = sub_c[(sub_c["ref_model"] == ref_m) & (sub_c["metric"] == met)]
                fin = g[g["p_raw"].notna()]
                n_disadv = int((fin["sni_disadvantage_shift"] > 0).sum())
                n_raw_disadv = int(((fin["p_raw"] < 0.05) & (fin["sni_disadvantage_shift"] > 0)).sum())
                n_holm32_disadv = int(((fin["p_holm_primary"] < 0.05) & (fin["sni_disadvantage_shift"] > 0)).sum())
                n_holm64_disadv = int(((fin["p_holm_merged_refs"] < 0.05) & (fin["sni_disadvantage_shift"] > 0)).sum())
                n_holm32_adv = int(((fin["p_holm_primary"] < 0.05) & (fin["sni_disadvantage_shift"] < 0)).sum())
                med_shift = float(fin["sni_disadvantage_shift"].median()) if len(fin) else np.nan
                print(
                    f"  SNI-Multi vs {ref_m:<6s} | {met:<8s} | valid={len(fin):2d}/32 | Disadv>0: {n_disadv:2d}/{len(fin):2d} | "
                    f"medShift={_fmt(med_shift, '+8.4f')} | pRaw<.05(Disadv)={n_raw_disadv:2d} | "
                    f"Holm32<.05(Disadv/Adv)={n_holm32_disadv:2d}/{n_holm32_adv:2d} | Holm64<.05(Disadv)={n_holm64_disadv:2d}"
                )
        sig_cells = sub_c[sub_c["p_holm_primary"] < 0.05].sort_values("p_holm_primary")
        if not sig_cells.empty:
            print("  Significant cells (p_holm_primary < 0.05):")
            for _, r in sig_cells.iterrows():
                print(
                    f"    {r['dataset']:<13s} K={int(r['k']):2d} | {r['ref_model']:<6s} | {r['metric']:<8s} | "
                    f"did={r['did_raw_mean']:+8.4f} | DisadvShift={r['sni_disadvantage_shift']:+8.4f} | "
                    f"nValidF={int(r['n_valid_folds']):2d} | p_raw={r['p_raw']:.3g} | p_H32={r['p_holm_primary']:.3g} | p_H64={r['p_holm_merged_refs']:.3g}"
                )
        else:
            print("  No cells reached p_holm_primary < 0.05; top-4 smallest p_raw cells for reference:")
            for _, r in sub_c.dropna(subset=["p_raw"]).sort_values("p_raw").head(4).iterrows():
                print(
                    f"    {r['dataset']:<13s} K={int(r['k']):2d} | {r['ref_model']:<6s} | {r['metric']:<8s} | "
                    f"did={r['did_raw_mean']:+8.4f} | DisadvShift={r['sni_disadvantage_shift']:+8.4f} | "
                    f"nValidF={int(r['n_valid_folds']):2d} | p_raw={r['p_raw']:.3g} | p_H32={r['p_holm_primary']:.3g}"
                )

    # ------------------------------------------------------------------
    # Audit 5: Module 3b — Confounding Control (Partial Spearman | dbar_K, | (dbar_K, |S_uniq|))
    # ------------------------------------------------------------------
    _banner("[Audit 5] F2 Partial Spearman Confounding Control at K=5 (SNI-Multi raw loss & SNI-Multi minus kNN / DW-kNN)")
    p5 = df_part[(df_part["k"] == 5) & (df_part["record_type"] == "partial_spearman")]
    for tgt, lbl in (
        ("SNI-Multi", "SNI-Multi Raw Loss vs MissSide%"),
        ("SNI-Multi_minus_kNN", "(SNI-Multi - kNN) Relative Loss vs MissSide%"),
        ("SNI-Multi_minus_DW-kNN", "(SNI-Multi - DW-kNN) Relative Loss vs MissSide%"),
    ):
        print(f"\n--- {lbl} (K=5; 10-repeat OOF mean) ---")
        sub_p = p5[p5["target_model"] == tgt]
        print(f"{'Dataset':<13s} | {'Err_raw':>7s} {'|dbar':>7s} {'|d,Su':>7s} | {'Br_raw':>7s} {'|dbar':>7s} {'|d,Su':>7s} | {'LL_raw':>7s} {'|dbar':>7s} {'|d,Su':>7s}")
        for ds in df_dist["dataset"].unique():
            re = sub_p[(sub_p["dataset"] == ds) & (sub_p["loss_metric"] == "error_01")].iloc[0]
            rb = sub_p[(sub_p["dataset"] == ds) & (sub_p["loss_metric"] == "brier")].iloc[0]
            rl = sub_p[(sub_p["dataset"] == ds) & (sub_p["loss_metric"] == "log_loss")].iloc[0]
            print(
                f"{ds:<13s} | {_fmt(re['spearman_raw_mean'], '+7.3f')} {_fmt(re['partial_spearman_dbar_mean'], '+7.3f')} {_fmt(re['partial_spearman_dbar_suniq_mean'], '+7.3f')} | "
                f"{_fmt(rb['spearman_raw_mean'], '+7.3f')} {_fmt(rb['partial_spearman_dbar_mean'], '+7.3f')} {_fmt(rb['partial_spearman_dbar_suniq_mean'], '+7.3f')} | "
                f"{_fmt(rl['spearman_raw_mean'], '+7.3f')} {_fmt(rl['partial_spearman_dbar_mean'], '+7.3f')} {_fmt(rl['partial_spearman_dbar_suniq_mean'], '+7.3f')}"
            )

    # ------------------------------------------------------------------
    # Audit 6: Module 4 — Counterfactual Probe (Primary Query-Clustered vs Descriptive Event-Level)
    # ------------------------------------------------------------------
    _banner("[Audit 6] F2 Read-Only Counterfactual Probe (PRIMARY: Query-Clustered; Potential Info Value ONLY)")
    for k_show in (5, 20):
        print(f"\n--- F2 Query-Clustered Primary Probe (K={k_show}) ---")
        sub_q = df_pq[df_pq["k"] == k_show]
        print(
            f"{'Dataset':<13s} | {'Loc%':>5s} | {'r_dK':>5s} | {'S0%':>5s} | {'PresAll':>7s} {'PresMaj':>7s} {'PrTie%':>6s} | "
            f"{'Out1%':>5s} | {'O1.5Av%':>7s} {'EmpQ':>5s} {'O1.5Maj':>7s} {'O1.5Tie':>7s} | {'O2.0Av%':>7s} {'O2.0Maj':>7s} | {'ErrR1.5':>7s}"
        )
        for _, r in sub_q.iterrows():
            print(
                f"{r['dataset']:<13s} | {_fmt(r['local_only_miss_pct'], '5.1f')} | {_fmt(r['r_dK_median'], '5.2f')} | "
                f"{_fmt(r['s0_shell_majority_match_pct'], '5.1f')} | {_fmt(r['present_side_all_cand_match_pct'], '7.1f')} "
                f"{_fmt(r['present_side_majority_match_pct'], '7.1f')} {_fmt(r['present_side_majority_tie_pct'], '6.1f')} | "
                f"{_fmt(r['outside_nearest_label_match_pct'], '5.1f')} | {_fmt(r['tau_1.5_bounded_outside_avail_pct'], '7.1f')} "
                f"{int(r['tau_1.5_query_empty_otau_count']):5d} {_fmt(r['tau_1.5_bounded_outside_majority_match_pct'], '7.1f')} "
                f"{_fmt(r['tau_1.5_bounded_outside_majority_tie_pct'], '7.1f')} | {_fmt(r['tau_2.0_bounded_outside_avail_pct'], '7.1f')} "
                f"{_fmt(r['tau_2.0_bounded_outside_majority_match_pct'], '7.1f')} | {_fmt(r['tau_1.5_error_rescue_bounded_majority_match_pct'], '7.1f')}"
            )

    print("\n[Zero-Denominator Audit (Query-Clustered, K=5) & Descriptive Event-Level EmptyOtauCount Check]:")
    sub_q5 = df_pq[df_pq["k"] == 5]
    sub_e5 = df_pe[df_pe["k"] == 5]
    for (_, rq), (_, re) in zip(sub_q5.iterrows(), sub_e5.iterrows()):
        print(
            f"  {rq['dataset']:<13s} | ZD(dK/dIn/1D)={_fmt(rq['zero_denom_dK_pct'], '4.1f')}/{_fmt(rq['zero_denom_dIn_pct'], '4.1f')}/{_fmt(rq['zero_denom_1D_pct'], '4.1f')}% | "
            f"Event O1.5(NonEmp/Emp)={int(re['tau_1.5_event_nonempty_otau_count']):5d}/{int(re['tau_1.5_event_empty_otau_count']):5d} | "
            f"Query O1.5(NonEmp/Emp)={int(rq['tau_1.5_query_nonempty_otau_count']):4d}/{int(rq['tau_1.5_query_empty_otau_count']):4d}"
        )

    # ------------------------------------------------------------------
    # Audit 7: F3 Heart (Mixed-Attribute) Strictly Isolated Table + Objective Decision Summary
    # ------------------------------------------------------------------
    _banner("[Audit 7] F3 Heart (Mixed-Attribute, Strictly Isolated from F2) & Objective Scenario Evidence Summary")
    print(f"{'K':>2s} | {'Miss%':>6s} | {'AnyM%':>6s} | {'|Su|':>5s} | {'Loc%':>5s} | {'r_dK':>5s} | {'PresMaj':>7s} | {'O1.5Av%':>7s} {'O1.5Maj':>7s} {'EmpQ':>4s} | {'M_NoM_Acc':>9s} {'M_Has_Acc':>9s} | {'k_Has_Acc':>9s}")
    for _, r in df_h.iterrows():
        print(
            f"{int(r['k']):2d} | {r['miss_side_pct_mean']:6.2f} | {r['any_miss_sample_pct']:6.1f} | {r['s_uniq_mean']:5.2f} | "
            f"{_fmt(r['qc_local_only_miss_pct'], '5.1f')} | {_fmt(r['qc_r_dK_median'], '5.2f')} | {_fmt(r['qc_present_side_majority_match_pct'], '7.1f')} | "
            f"{_fmt(r['qc_tau_1.5_bounded_outside_avail_pct'], '7.1f')} {_fmt(r['qc_tau_1.5_bounded_outside_majority_match_pct'], '7.1f')} "
            f"{int(r['qc_tau_1.5_query_empty_otau_count']):4d} | {_fmt(r['sni_multi_NoMiss_acc'], '9.2f')} "
            f"{_fmt(r['sni_multi_HasMiss_acc'], '9.2f')} | {_fmt(r['knn_HasMiss_acc'], '9.2f')}"
        )

    h_sig = df_h_rel[(df_h_rel["sni_model"] == "SNI-Multi") & (df_h_rel["p_holm_primary"] < 0.05)]
    print(f"\nF3 Heart Rel-Diff Holm (m=4) Significant Cells for SNI-Multi: {len(h_sig)}")
    if not h_sig.empty:
        for _, r in h_sig.iterrows():
            print(
                f"  Heart K={int(r['k']):2d} | {r['contrast']:<19s} | {r['ref_model']:<6s} | {r['metric']:<8s} | "
                f"DisadvShift={r['sni_disadvantage_shift']:+8.4f} | p_H4={r['p_holm_primary']:.3g} | p_H8={r['p_holm_merged_refs']:.3g}"
            )

    print("\n--- Objective F2 Evidence Summary for Scenario A / B / C Classification ---")
    rel_m = df_rel[df_rel["sni_model"] == "SNI-Multi"]
    acc_sig_disadv = int(((rel_m["metric"] == "accuracy") & (rel_m["p_holm_primary"] < 0.05) & (rel_m["sni_disadvantage_shift"] > 0)).sum())
    prob_sig_disadv = int(((rel_m["metric"].isin(["brier", "log_loss"])) & (rel_m["p_holm_primary"] < 0.05) & (rel_m["sni_disadvantage_shift"] > 0)).sum())
    pq5 = df_pq[df_pq["k"] == 5]
    out_gt_pres_15 = int((pq5["tau_1.5_bounded_outside_majority_match_pct"] >= pq5["present_side_majority_match_pct"]).sum())
    out_gt_pres_20 = int((pq5["tau_2.0_bounded_outside_majority_match_pct"] >= pq5["present_side_majority_match_pct"]).sum())
    print(f"  1) F2 SNI-Multi Holm(m=32) significant extra disadvantage cells: Accuracy={acc_sig_disadv}, Brier/LogLoss={prob_sig_disadv}")
    print(f"  2) F2 K=5 Query-Clustered LocalOnlyMiss% range: [{pq5['local_only_miss_pct'].min():.1f}%, {pq5['local_only_miss_pct'].max():.1f}%]")
    print(f"  3) F2 K=5 Query-Clustered O_1.5 Avail% range : [{pq5['tau_1.5_bounded_outside_avail_pct'].min():.1f}%, {pq5['tau_1.5_bounded_outside_avail_pct'].max():.1f}%]")
    print(f"  4) F2 K=5 datasets where BoundedOutsideMajorityMatch% >= PresentSideMajorityMatch%: tau=1.5 -> {out_gt_pres_15}/8, tau=2.0 -> {out_gt_pres_20}/8")
    print("  (Reminder: observational confounding control & counterfactual probe show potential info value ONLY, not causal proof.)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())