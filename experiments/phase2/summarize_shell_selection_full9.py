"""Read-Only Panoramic Summarizer for Full 9-Dataset Shell-Selection Verification.

Reads all 5 artifacts from `results/phase2/shell_selection_full9/` and prints:
1. Full F2 (8 pure-numeric datasets) Accuracy matrix across K=5, 10, 20, 30
2. F2 Holm-Bonferroni (m=32) significance tally vs SNI-Multi, kNN, DW-kNN, and anti-confounding SM-kNN-LCC
3. Cross-dataset F2 (N=8) Average Ranks & Friedman test at each K
4. Shell structural compression dynamics (|S_uniq|, ESS, Jaccard vs Orig, MeanDist)
5. Strictly isolated F3 Heart summary & Holm (m=4) tests

Usage:
    python experiments/phase2/summarize_shell_selection_full9.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RES_DIR = ROOT / "results" / "phase2" / "shell_selection_full9"


def _banner(title: str) -> None:
    print("\n" + "=" * 120)
    print(title)
    print("=" * 120)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only panoramic audit for Full-9 Shell-Selection Verification")
    parser.add_argument("--res-dir", type=Path, default=DEFAULT_RES_DIR)
    args = parser.parse_args(argv)
    res_dir: Path = args.res_dir

    meta = json.loads((res_dir / "run_meta.json").read_text(encoding="utf-8"))
    df_f2 = pd.read_csv(res_dir / "f2_summary.csv")
    df_f2p = pd.read_csv(res_dir / "f2_paired_tests_holm.csv")
    df_f3 = pd.read_csv(res_dir / "f3_heart_summary.csv")
    df_f3p = pd.read_csv(res_dir / "f3_heart_paired_tests_holm.csv")

    _banner(f"[Audit 1] {meta['spec_version']} | Elapsed: {meta['elapsed_sec']}s | Git: {meta['git_rev']}")
    f2_ds = list(meta["config"]["f2_datasets"])
    k_vals = list(meta["config"]["k_values"])

    # ------------------------------------------------------------------
    # Audit 2: F2 Full Accuracy Matrix (8 datasets x 4 K)
    # ------------------------------------------------------------------
    _banner("[Audit 2] F2 (8 Pure-Numeric Datasets) Accuracy (%) Matrix Across K = 5, 10, 20, 30")
    cols_show = [
        ("kNN", "kNN"),
        ("DW-kNN", "DW-kNN"),
        ("SNI-Multi", "SNI-M"),
        ("SNI-Set", "SNI-S"),
        ("JointSNI-Multi_lam0.35", "Jnt.35"),
        ("JointSNI-Multi_lam0.50", "Jnt.50"),
        ("LCC-W_g0.01", "LCCW01"),
        ("LCC-W_g0.05", "LCCW05"),
        ("LCC-W_g0.15", "LCCW15"),
        ("LCC-Set_g0.05", "LCCS05"),
        ("SM-kNN-LCC_g0.05", "SM-LCC"),
    ]
    hdr = f"{'Dataset':<13s} | {'K':>2s} | " + " | ".join(f"{short:>6s}" for _, short in cols_show) + " | dW01_M | dS05_SM"
    print(hdr)
    for ds in f2_ds:
        for k in k_vals:
            sub = df_f2[(df_f2["dataset"] == ds) & (df_f2["k"] == k)].set_index("model")
            vals = [f"{sub.loc[m, 'accuracy']:6.2f}" for m, _ in cols_show]
            dw01 = sub.loc["LCC-W_g0.01", "accuracy"] - sub.loc["SNI-Multi", "accuracy"]
            ds05 = sub.loc["LCC-Set_g0.05", "accuracy"] - sub.loc["SM-kNN-LCC_g0.05", "accuracy"]
            print(f"{ds:<13s} | {k:2d} | " + " | ".join(vals) + f" | {dw01:+6.2f} | {ds05:+7.2f}")

    # ------------------------------------------------------------------
    # Audit 3: F2 Holm-Bonferroni (m=32) Significance Summary
    # ------------------------------------------------------------------
    _banner("[Audit 3] F2 Paired Nadeau & Bengio + Holm-Bonferroni (m=32) Tally (Win/Loss Raw & Holm p<0.05)")
    focus_models = [
        "JointSNI-Multi_lam0.35", "JointSNI-Multi_lam0.50",
        "LCC-W_g0.01", "LCC-W_g0.05", "LCC-W_g0.15",
        "LCC-Set_g0.01", "LCC-Set_g0.05",
    ]
    for met in ("accuracy", "brier", "log_loss"):
        print(f"\n--- Metric: {met} (m=32 per (Model, Ref)) ---")
        print(f"{'Model':<24s} | {'Ref':<10s} | {'MeanDiff':>9s} | {'NomW/L':>7s} | {'RawImp/Deg':>10s} | {'HolmImp/Deg':>11s} | {'Min pH':>8s}")
        for m in focus_models:
            refs = ["SNI-Multi", "kNN", "DW-kNN"] + (["SM-kNN-LCC"] if m.startswith("LCC-") else [])
            for ref in refs:
                g = df_f2p[(df_f2p["model"] == m) & (df_f2p["ref_model"] == ref) & (df_f2p["metric"] == met)]
                if g.empty:
                    continue
                nw = int((g["direction"] == "improve").sum())
                nl = int((g["direction"] == "degrade").sum())
                ri = int(((g["p_raw"] < 0.05) & (g["direction"] == "improve")).sum())
                rd = int(((g["p_raw"] < 0.05) & (g["direction"] == "degrade")).sum())
                hi = int(((g["p_holm"] < 0.05) & (g["direction"] == "improve")).sum())
                hd = int(((g["p_holm"] < 0.05) & (g["direction"] == "degrade")).sum())
                min_ph = float(g["p_holm"].min())
                print(
                    f"{m:<24s} | {ref:<10s} | {g['mean_diff'].mean():+9.4f} | {nw:3d}/{nl:<3d} | "
                    f"{ri:4d}/{rd:<5d} | {hi:5d}/{hd:<5d} | {min_ph:8.4g}"
                )

    sig_acc = df_f2p[
        (df_f2p["metric"] == "accuracy")
        & (df_f2p["model"].isin(["LCC-W_g0.01", "LCC-W_g0.05", "LCC-Set_g0.05", "JointSNI-Multi_lam0.50"]))
        & (df_f2p["ref_model"].isin(["SNI-Multi", "kNN", "DW-kNN", "SM-kNN-LCC"]))
        & (df_f2p["p_holm"] < 0.05)
    ].sort_values(["model", "ref_model", "p_holm"])
    print(f"\n[Holm-Significant Accuracy Cells (p_holm < 0.05, total={len(sig_acc)})]:")
    for _, r in sig_acc.iterrows():
        print(
            f"  {r['model']:<22s} vs {r['ref_model']:<10s} | {r['dataset']:<13s} K={int(r['k']):2d} | "
            f"dAcc={r['mean_diff']:+6.2f}% ({r['direction']}) | p_raw={r['p_raw']:.3g} | p_holm={r['p_holm']:.4g}"
        )

    # ------------------------------------------------------------------
    # Audit 4: Cross-Dataset F2 (N=8) Average Ranks & Friedman Test
    # ------------------------------------------------------------------
    _banner("[Audit 4] Cross-Dataset F2 (N=8) Average Ranks (Lower = Better) & Friedman Test Across Core 8 Models")
    rank_models = ["kNN", "DW-kNN", "SNI-Multi", "SNI-Set", "JointSNI-Multi_lam0.35", "LCC-W_g0.01", "LCC-W_g0.05", "LCC-Set_g0.05"]
    for met, higher in (("accuracy", True), ("brier", False), ("log_loss", False)):
        print(f"\n--- Metric: {met} ---")
        print(f"{'K':>2s} | {'Fried_p':>8s} | " + " | ".join(f"{m[:10]:>10s}" for m in rank_models))
        for k in k_vals:
            mat = np.zeros((len(f2_ds), len(rank_models)), dtype=np.float64)
            for i, ds in enumerate(f2_ds):
                sub = df_f2[(df_f2["dataset"] == ds) & (df_f2["k"] == k)].set_index("model")
                for j, m in enumerate(rank_models):
                    mat[i, j] = float(sub.loc[m, met])
            rk = np.vstack([
                scipy_stats.rankdata(-mat[i] if higher else mat[i], method="average")
                for i in range(len(f2_ds))
            ])
            avg_rk = np.mean(rk, axis=0)
            _, p_fr = scipy_stats.friedmanchisquare(*[mat[:, j] for j in range(len(rank_models))])
            print(f"{k:2d} | {p_fr:8.4g} | " + " | ".join(f"{r:10.2f}" for r in avg_rk))

    # ------------------------------------------------------------------
    # Audit 5: F2 Shell Structural Compression & Selection Dynamics (K=20)
    # ------------------------------------------------------------------
    _banner("[Audit 5] F2 Shell Structural Dynamics at K=20 (|S_uniq| / ESS / Jaccard vs Orig / MeanDist)")
    k20 = df_f2[df_f2["k"] == 20]
    print(f"{'Dataset':<13s} | {'SNI |Su|/ESS':>12s} | {'Jnt35 |Su|/Jacc':>15s} | {'LCC01 |Su|/ESS/Jacc':>19s} | {'LCC05 |Su|/ESS/Jacc':>19s} | {'LCC05_mD vs SM_mD':>17s}")
    for ds in f2_ds:
        s = k20[k20["dataset"] == ds].set_index("model")
        print(
            f"{ds:<13s} | {s.loc['SNI-Multi','s_uniq']:5.2f}/{s.loc['SNI-Multi','ess']:5.2f} | "
            f"{s.loc['JointSNI-Multi_lam0.35','s_uniq']:5.2f}/{s.loc['JointSNI-Multi_lam0.35','jaccard_vs_orig']:5.3f}     | "
            f"{s.loc['LCC-W_g0.01','s_uniq']:5.2f}/{s.loc['LCC-W_g0.01','ess']:4.2f}/{s.loc['LCC-W_g0.01','jaccard_vs_orig']:5.3f}   | "
            f"{s.loc['LCC-W_g0.05','s_uniq']:5.2f}/{s.loc['LCC-W_g0.05','ess']:4.2f}/{s.loc['LCC-W_g0.05','jaccard_vs_orig']:5.3f}   | "
            f"{s.loc['LCC-W_g0.05','mean_shell_dist']:6.3f} vs {s.loc['SM-kNN-LCC_g0.05','mean_shell_dist']:6.3f}"
        )

    # ------------------------------------------------------------------
    # Audit 6: F3 Heart (Mixed-Attribute, Strictly Isolated)
    # ------------------------------------------------------------------
    _banner("[Audit 6] F3 Heart (Mixed-Attribute, Strictly Isolated) Summary & Holm (m=4)")
    h_models = ["kNN", "DW-kNN", "SNI-Multi", "SNI-Set", "TieSplitSNI-Multi_lam0.00", "LCC-W_g0.01", "LCC-Set_g0.01", "LCC-Set_g0.05", "SM-kNN-LCC_g0.05"]
    for k in k_vals:
        sub = df_f3[df_f3["k"] == k].set_index("model")
        print(f"--- Heart K={k} ---")
        for m in h_models:
            r = sub.loc[m]
            print(f"  {m:<26s} | Acc={r['accuracy']:6.2f} ({r['dAcc_vs_SNI_Multi']:+6.2f}) | Brier={r['brier']:.4f} | LogL={r['log_loss']:.4f} | |Su|={r['s_uniq']:5.2f} | Ag1NN={r['agree_1nn_pct']:5.1f}%")

    h_sig = df_f3p[(df_f3p["metric"] == "accuracy") & (df_f3p["ref_model"] == "SNI-Multi") & (df_f3p["p_holm"] < 0.05)]
    print(f"\nHeart Accuracy Holm (m=4) Significant vs SNI-Multi ({len(h_sig)} rows):")
    for _, r in h_sig.iterrows():
        print(f"  {r['model']:<26s} K={int(r['k']):2d} | dAcc={r['mean_diff']:+6.2f}% | p_raw={r['p_raw']:.3g} | p_holm={r['p_holm']:.4g}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
