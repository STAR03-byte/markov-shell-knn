"""Stage 3 Experiment: Cost-Sensitive KNN Inference (Bayes Minimum Risk) on Frozen LCC-Shell.

Strictly implements frozen specification `docs/lcc_shell_stage3_cost_sensitive_spec_v1.2_frozen.md`:
  - Datasets: F2 (8 pure-numeric: 4 binary + 4 multiclass) + isolated F3 (heart);
  - Folds: 50 folds (10 repeats x 5 stratified folds, n_test / n_train = 1/4);
  - Candidate K: {5, 10, 20, 30}; Asymmetric cost ratios: r in {2, 5, 10} (+ full r=1 audit);
  - Models: 8 formal models + 1 independent training-fold baseline (`Const-MinRisk`,
    excluded from Friedman ranking);
  - Metrics: Dual `MeanCost` (50-fold equal-weight mean + 10-repeat OOF sample-weighted mean),
    `TotalCost_OOF`, `Target Recall` (fold & OOF), `Non-Target FPR` (fold & OOF), `CS-Accuracy`,
    and `Near-Tie` diagnostics;
  - Statistics: Nadeau & Bengio 50-fold corrected paired t-test (c_NB = 1/50 + 1/4 = 0.27, df=49),
    Holm-Bonferroni per (scene, cand, ref, r) [F2 m=32, F3 m=4] + cross-r strict appendix [m=96/12],
    and 6 independent auxiliary exploratory Friedman tests (8 formal models, K in {20,30} x r in {2,5,10})
    with Holm-Bonferroni correction across the 6 omnibus tests (m=6).

Saves all structured CSVs to `results/phase2/lcc_shell_stage3_cost_sensitive/` and supports `--log --note`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from msni import cost_sensitive as cs, datasets, lcc_shell, preprocessing, splits, stats
from sni.experiment_logger import log_experiment_run

DEFAULT_DATA_DIR = ROOT / "data" / "phase2"
DEFAULT_OUT_DIR = ROOT / "results" / "phase2" / "lcc_shell_stage3_cost_sensitive"

DATASET_ORDER: Tuple[str, ...] = (
    # F2 Binary (4)
    "breast_cancer",
    "ionosphere",
    "sonar",
    "pima",
    # F2 Multiclass (4)
    "iris",
    "wine",
    "glass",
    "vehicle",
    # F3 Isolated Binary (1)
    "heart",
)
F2_DATASETS: Tuple[str, ...] = ("breast_cancer", "ionosphere", "sonar", "pima", "iris", "wine", "glass", "vehicle")
F2_BINARY_DATASETS: Tuple[str, ...] = ("breast_cancer", "ionosphere", "sonar", "pima")
F2_MULTI_DATASETS: Tuple[str, ...] = ("iris", "wine", "glass", "vehicle")
F3_DATASETS: Tuple[str, ...] = ("heart",)

K_VALUES: Tuple[int, ...] = (5, 10, 20, 30)
COST_RATIOS: Tuple[int, ...] = (2, 5, 10)

CORE_5_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("LCC-CS_Lap0.25", "Direct-CS-kNN_Raw"),
    ("LCC-CS_Lap0.25", "Direct-CS-kNN_Lap1pc"),
    ("LCC-CS_Lap0.25", "DW-kNN-CS_Lap0.25"),
    ("LCC-CS_Lap0.25", "SNI-CS_Lap0.25"),
    ("LCC-CS_Lap0.25", "LCC-CS_Raw"),
)


def _eval_fold_worker(
    args: Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int],
) -> Dict[str, Any]:
    g_fold, rep_idx, te_idx, X_tr, y_tr, X_te, y_te, n_classes, target_id = args
    y_tr = np.asarray(y_tr, dtype=np.int64)
    y_te = np.asarray(y_te, dtype=np.int64)
    n_te = int(y_te.shape[0])

    cost_mats = {r: cs.build_cost_matrix(n_classes, target_id, float(r)) for r in COST_RATIOS}
    M01 = cs.build_cost_matrix(n_classes, target_id, 1.0)

    by_k: Dict[int, Dict[str, Any]] = {}
    r1_audit_by_k: Dict[int, Dict[str, Dict[str, int]]] = {}

    for k in K_VALUES:
        fold_prob = cs.compute_all_9_stage3_probabilities_on_fold(
            X_tr, y_tr, X_te, n_classes=n_classes, k=k
        )
        probas = fold_prob["probas"]
        tc = fold_prob["train_counts"]
        s21_refs = fold_prob["step21_ref_preds"]

        r1_k: Dict[str, Dict[str, int]] = {}
        for m_name in cs.ALL_9_MODELS:
            yp_r1, _, ties_r1 = cs.bayes_minimum_risk_predict(probas[m_name], M01, tc)
            yp_arg, ties_arg = cs.argmax_predict_unified(probas[m_name], tc)
            mismatch_unified = int(np.sum(yp_r1 != yp_arg)) + (0 if ties_r1 == ties_arg else 1)
            diff_step21 = int(np.sum(yp_r1 != s21_refs[m_name])) if m_name in s21_refs else 0
            r1_k[m_name] = {
                "n_queries": n_te,
                "r1_unified_mismatches": mismatch_unified,
                "r1_near_ties": int(ties_r1),
                "r1_diff_vs_step21_tiebreak": diff_step21,
            }
        r1_audit_by_k[k] = r1_k

        by_r: Dict[int, Dict[str, Any]] = {}
        for r in COST_RATIOS:
            M_r = cost_mats[r]
            m_metrics: Dict[str, Dict[str, float]] = {}
            m_preds: Dict[str, np.ndarray] = {}
            for m_name in cs.ALL_9_MODELS:
                yp, _, n_ties = cs.bayes_minimum_risk_predict(probas[m_name], M_r, tc)
                ev = cs.evaluate_cost_sensitive_predictions(y_te, yp, M_r, target_id)
                ev["n_near_ties"] = float(n_ties)
                ev["n_queries"] = float(n_te)
                m_metrics[m_name] = ev
                m_preds[m_name] = yp
            by_r[r] = {"metrics": m_metrics, "preds": m_preds}
        by_k[k] = by_r

    return {
        "global_fold_id": g_fold,
        "repeat_idx": rep_idx,
        "te_idx": te_idx,
        "by_k": by_k,
        "r1_audit": r1_audit_by_k,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 3: Cost-Sensitive KNN Inference on Frozen LCC-Shell (v1.2-Frozen)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--repeats", type=int, default=None, help="Optional repeat cap for smoke test (default: full 10 repeats / 50 folds)")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--log", action="store_true", help="Append run summary to docs/auto_run_log.md & results/run_history.jsonl")
    parser.add_argument("--note", type=str, default="", help="Optional note for auto-logger")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, int(args.workers))

    print("=" * 126)
    print(f"[Stage 3 v1.2-Frozen] Cost-Sensitive KNN Inference (9 datasets x 50 folds x 4 K x r in {{2,5,10}}, workers={n_workers})")
    print("=" * 126)

    summary_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []
    r1_rows: List[Dict[str, Any]] = []

    for ds_key in DATASET_ORDER:
        tds = time.perf_counter()
        ds = datasets.load_verified_dataset(ds_key, args.data_dir)
        spec = cs.verify_dataset_target_spec(ds_key, ds.class_names, ds.y)
        fa, _ = splits.load_verified_splits(ds_key, args.data_dir)
        n_total = int(ds.X.shape[0])
        n_repeats = int(fa.shape[0]) if args.repeats is None else min(int(args.repeats), int(fa.shape[0]))
        n_folds_total = n_repeats * int(fa.shape[1])

        jobs = []
        for g_fold, rep_idx, _, tr_idx, te_idx in splits.iter_folds(fa, repeats_limit=args.repeats):
            prep = preprocessing.FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
            X_tr_f = prep.fit_transform(ds.X[tr_idx])
            X_te_f = prep.transform(ds.X[te_idx])
            jobs.append((
                int(g_fold), int(rep_idx), te_idx,
                X_tr_f, ds.y[tr_idx], X_te_f, ds.y[te_idx],
                spec.n_classes, spec.target_class_id,
            ))

        if n_workers == 1:
            fouts = [_eval_fold_worker(j) for j in jobs]
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                fouts = list(pool.map(_eval_fold_worker, jobs))
        fouts.sort(key=lambda d: d["global_fold_id"])

        for k in K_VALUES:
            for m_name in cs.ALL_9_MODELS:
                nq_tot = sum(fo["r1_audit"][k][m_name]["n_queries"] for fo in fouts)
                mis_u = sum(fo["r1_audit"][k][m_name]["r1_unified_mismatches"] for fo in fouts)
                ties_u = sum(fo["r1_audit"][k][m_name]["r1_near_ties"] for fo in fouts)
                diff_s21 = sum(fo["r1_audit"][k][m_name]["r1_diff_vs_step21_tiebreak"] for fo in fouts)
                assert mis_u == 0, f"CRITICAL: r=1 unified degeneracy failed on {ds_key}/K={k}/{m_name} ({mis_u})"
                r1_rows.append({
                    "scene": spec.scene,
                    "group": spec.group,
                    "dataset": ds_key,
                    "k": k,
                    "model": m_name,
                    "n_queries": nq_tot,
                    "r1_unified_mismatches": mis_u,
                    "r1_near_ties": ties_u,
                    "r1_diff_vs_step21_tiebreak": diff_s21,
                })

            for r in COST_RATIOS:
                M_r = cs.build_cost_matrix(spec.n_classes, spec.target_class_id, float(r))
                for m_name in cs.ALL_9_MODELS:
                    f_mc = np.array([fo["by_k"][k][r]["metrics"][m_name]["mean_cost"] for fo in fouts], dtype=np.float64)
                    f_rec = np.array([fo["by_k"][k][r]["metrics"][m_name]["target_recall"] for fo in fouts], dtype=np.float64)
                    f_fpr = np.array([fo["by_k"][k][r]["metrics"][m_name]["non_target_fpr"] for fo in fouts], dtype=np.float64)
                    f_acc = np.array([fo["by_k"][k][r]["metrics"][m_name]["cs_accuracy"] for fo in fouts], dtype=np.float64)
                    n_ties_tot = int(sum(fo["by_k"][k][r]["metrics"][m_name]["n_near_ties"] for fo in fouts))
                    n_q_tot = int(sum(fo["by_k"][k][r]["metrics"][m_name]["n_queries"] for fo in fouts))

                    oof_preds_list = []
                    for rep in range(n_repeats):
                        yp_oof = np.empty(n_total, dtype=np.int64)
                        for fo in fouts:
                            if fo["repeat_idx"] == rep:
                                yp_oof[fo["te_idx"]] = fo["by_k"][k][r]["preds"][m_name]
                        oof_preds_list.append(yp_oof)
                    oof_res = cs.summarize_oof_repeats(ds.y, oof_preds_list, M_r, spec.target_class_id)

                    ddof_f = 1 if n_folds_total > 1 else 0
                    summary_rows.append({
                        "scene": spec.scene,
                        "group": spec.group,
                        "dataset": ds_key,
                        "target_class_id": spec.target_class_id,
                        "target_class_name": spec.expected_class_name,
                        "k": k,
                        "cost_ratio": r,
                        "model": m_name,
                        "mean_cost_fold": float(np.mean(f_mc)),
                        "mean_cost_fold_std": float(np.std(f_mc, ddof=ddof_f)),
                        "mean_cost_oof": oof_res["mean_cost_oof"],
                        "mean_cost_oof_std": oof_res["mean_cost_oof_std"],
                        "total_cost_oof": oof_res["total_cost_oof"],
                        "total_cost_oof_std": oof_res["total_cost_oof_std"],
                        "target_recall_fold": float(np.nanmean(f_rec)),
                        "target_recall_fold_std": float(np.nanstd(f_rec, ddof=ddof_f)),
                        "target_recall_oof": oof_res["target_recall_oof"],
                        "non_target_fpr_fold": float(np.nanmean(f_fpr)),
                        "non_target_fpr_oof": oof_res["non_target_fpr_oof"],
                        "cs_accuracy_fold": float(np.mean(f_acc)),
                        "cs_accuracy_fold_std": float(np.std(f_acc, ddof=ddof_f)),
                        "n_near_ties": n_ties_tot,
                        "n_queries": n_q_tot,
                        "near_tie_pct": 100.0 * float(n_ties_tot) / float(n_q_tot),
                    })

                for cand_m, ref_m in CORE_5_PAIRS:
                    v_c = np.array([fo["by_k"][k][r]["metrics"][cand_m]["mean_cost"] for fo in fouts], dtype=np.float64)
                    v_r = np.array([fo["by_k"][k][r]["metrics"][ref_m]["mean_cost"] for fo in fouts], dtype=np.float64)
                    nb = stats.nadeau_bengio_corrected_t_test(v_c, v_r, n_splits=5)
                    if n_folds_total == 50:
                        assert np.isclose(nb["correction_factor"], 0.27, atol=1e-12)
                    md = float(nb["mean_diff"])
                    direction = "tie" if abs(md) < 1e-12 else ("improve" if md < 0.0 else "degrade")
                    paired_rows.append({
                        "scene": spec.scene,
                        "group": spec.group,
                        "dataset": ds_key,
                        "k": k,
                        "cost_ratio": r,
                        "cand_model": cand_m,
                        "ref_model": ref_m,
                        "n_folds": int(nb["n_folds"]),
                        "correction_factor": float(nb["correction_factor"]),
                        "mean_diff_cost": md,
                        "std_diff_cost": float(nb["std_diff"]),
                        "t_stat": float(nb["t_stat"]),
                        "p_raw": float(nb["p_value"]),
                        "direction": direction,
                    })

        print(f"  -> [{spec.group:<9s}] {ds_key:<14s} (target={spec.target_class_id}:{spec.expected_class_name}) done in {time.perf_counter() - tds:5.2f}s")

    df_sum = pd.DataFrame(summary_rows)
    df_pair = pd.DataFrame(paired_rows)
    df_r1 = pd.DataFrame(r1_rows)

    df_pair["p_holm_family"] = np.nan
    for _, grp in df_pair.groupby(["scene", "cand_model", "ref_model", "cost_ratio"]):
        df_pair.loc[grp.index, "p_holm_family"] = stats.holm_bonferroni_adjust(grp["p_raw"].values)

    df_pair["p_holm_cross_r"] = np.nan
    for _, grp in df_pair.groupby(["scene", "cand_model", "ref_model"]):
        df_pair.loc[grp.index, "p_holm_cross_r"] = stats.holm_bonferroni_adjust(grp["p_raw"].values)

    fried_rows: List[Dict[str, Any]] = []
    for r in COST_RATIOS:
        for k in (20, 30):
            mat = np.zeros((len(F2_DATASETS), len(cs.FORMAL_8_MODELS)), dtype=np.float64)
            for i, ds_k in enumerate(F2_DATASETS):
                sub = df_sum[
                    (df_sum["dataset"] == ds_k) & (df_sum["k"] == k) & (df_sum["cost_ratio"] == r)
                ].set_index("model")
                for j, m_name in enumerate(cs.FORMAL_8_MODELS):
                    mat[i, j] = float(sub.loc[m_name, "mean_cost_fold"])
            rk = np.vstack([scipy_stats.rankdata(mat[i], method="average") for i in range(len(F2_DATASETS))])
            stat_f, p_f = scipy_stats.friedmanchisquare(*[mat[:, j] for j in range(len(cs.FORMAL_8_MODELS))])
            row_f: Dict[str, Any] = {
                "cost_ratio": r,
                "k": k,
                "n_datasets": len(F2_DATASETS),
                "n_models": len(cs.FORMAL_8_MODELS),
                "friedman_stat": float(stat_f),
                "p_raw": float(p_f),
            }
            avg_rks = np.mean(rk, axis=0)
            for j, m_name in enumerate(cs.FORMAL_8_MODELS):
                row_f[f"rank_{m_name}"] = float(avg_rks[j])
            fried_rows.append(row_f)

    df_fried = pd.DataFrame(fried_rows)
    df_fried["p_holm_6"] = stats.holm_bonferroni_adjust(df_fried["p_raw"].values)

    df_sum.to_csv(args.out_dir / "stage3_cs_summary.csv", index=False)
    df_pair.to_csv(args.out_dir / "stage3_cs_paired_holm.csv", index=False)
    df_fried.to_csv(args.out_dir / "stage3_cs_friedman_8models.csv", index=False)
    df_r1.to_csv(args.out_dir / "stage3_r1_compat_audit.csv", index=False)

    print("\n" + "=" * 126)
    print("[Check 0] Full-Scale r=1 Degeneracy & Step 2.1 Tie-Break Compatibility Audit (All 9 ds x 50 folds x 4 K x 9 models)")
    print("=" * 126)
    tot_r1_q = int(df_r1["n_queries"].sum())
    tot_r1_mis = int(df_r1["r1_unified_mismatches"].sum())
    tot_r1_ties = int(df_r1["r1_near_ties"].sum())
    tot_s21_diff = int(df_r1["r1_diff_vs_step21_tiebreak"].sum())
    print(f"  Total model-queries audited : {tot_r1_q}")
    print(f"  r=1 vs unified argmax diffs : {tot_r1_mis} (MUST BE 0)")
    print(f"  r=1 near-ties counted       : {tot_r1_ties} ({100.0 * tot_r1_ties / tot_r1_q:.4f}%)")
    print(f"  r=1 diffs vs Step 2.1 rule  : {tot_s21_diff} ({100.0 * tot_s21_diff / tot_r1_q:.4f}%)")

    log_r5_rows: List[List[str]] = []
    log_pair_rows: List[List[str]] = []

    print("\n" + "=" * 126)
    print("[Stage 3 Report 1] F2 (8 ds x 4 K = 32 cells) Mean Summary Across All 9 Models by Cost Ratio r")
    print("=" * 126)
    for r in COST_RATIOS:
        print(f"\n--- Cost Ratio r = {r} (F2 All=32 cells | F2-Bin=16 | F2-Multi=16 | F3-Heart=4) ---")
        print(
            f"{'Model':<21s} | {'F2_MC_Fld':>9s} | {'F2_MC_OOF':>9s} | {'Bin_MC':>7s} | {'Mul_MC':>7s} | "
            f"{'Hrt_MC':>7s} | {'TgtRec%':>7s} | {'FPR%':>6s} | {'CSAcc%':>6s} | {'Tie%':>6s}"
        )
        sub_r = df_sum[df_sum["cost_ratio"] == r]
        for m_name in cs.ALL_9_MODELS:
            g_f2 = sub_r[(sub_r["scene"] == "F2") & (sub_r["model"] == m_name)]
            g_bin = sub_r[(sub_r["group"] == "binary_f2") & (sub_r["model"] == m_name)]
            g_mul = sub_r[(sub_r["group"] == "multi_f2") & (sub_r["model"] == m_name)]
            g_hrt = sub_r[(sub_r["scene"] == "F3_Heart") & (sub_r["model"] == m_name)]
            row_str = [
                m_name,
                f"{g_f2['mean_cost_fold'].mean():.4f}",
                f"{g_f2['mean_cost_oof'].mean():.4f}",
                f"{g_bin['mean_cost_fold'].mean():.4f}",
                f"{g_mul['mean_cost_fold'].mean():.4f}",
                f"{g_hrt['mean_cost_fold'].mean():.4f}",
                f"{g_f2['target_recall_oof'].mean():.2f}",
                f"{g_f2['non_target_fpr_oof'].mean():.2f}",
                f"{g_f2['cs_accuracy_fold'].mean():.2f}",
                f"{g_f2['near_tie_pct'].mean():.3f}",
            ]
            if r == 5:
                log_r5_rows.append(row_str)
            print(
                f"{m_name:<21s} | {row_str[1]:>9s} | {row_str[2]:>9s} | {row_str[3]:>7s} | {row_str[4]:>7s} | "
                f"{row_str[5]:>7s} | {row_str[6]:>7s} | {row_str[7]:>6s} | {row_str[8]:>6s} | {row_str[9]:>6s}"
            )

    print("\n" + "=" * 126)
    print("[Stage 3 Report 2] Paired 50-Fold Nadeau & Bengio (c_NB=0.27, df=49) MeanCost Summary (Negative dCost = Better)")
    print("=" * 126)
    for r in COST_RATIOS:
        print(f"\n--- Cost Ratio r = {r} ---")
        print(
            f"  {'Comparison':<39s} | {'F2 dCost (W/L/T)':>21s} | {'Holm(32)':>8s} | {'Holm(96)':>8s} | "
            f"{'Bin(16)':>16s} | {'Mul(16)':>16s} | {'Heart(4)':>15s}"
        )
        for cand_m, ref_m in CORE_5_PAIRS:
            g_f2 = df_pair[
                (df_pair["scene"] == "F2") & (df_pair["cost_ratio"] == r)
                & (df_pair["cand_model"] == cand_m) & (df_pair["ref_model"] == ref_m)
            ]
            g_bin = g_f2[g_f2["group"] == "binary_f2"]
            g_mul = g_f2[g_f2["group"] == "multi_f2"]
            g_hrt = df_pair[
                (df_pair["scene"] == "F3_Heart") & (df_pair["cost_ratio"] == r)
                & (df_pair["cand_model"] == cand_m) & (df_pair["ref_model"] == ref_m)
            ]
            w = int((g_f2["direction"] == "improve").sum())
            l = int((g_f2["direction"] == "degrade").sum())
            t = int((g_f2["direction"] == "tie").sum())
            hi32 = int(((g_f2["p_holm_family"] < 0.05) & (g_f2["direction"] == "improve")).sum())
            hd32 = int(((g_f2["p_holm_family"] < 0.05) & (g_f2["direction"] == "degrade")).sum())
            hi96 = int(((g_f2["p_holm_cross_r"] < 0.05) & (g_f2["direction"] == "improve")).sum())
            hd96 = int(((g_f2["p_holm_cross_r"] < 0.05) & (g_f2["direction"] == "degrade")).sum())

            wb, lb = int((g_bin["direction"] == "improve").sum()), int((g_bin["direction"] == "degrade").sum())
            wm, lm = int((g_mul["direction"] == "improve").sum()), int((g_mul["direction"] == "degrade").sum())
            wh, lh = int((g_hrt["direction"] == "improve").sum()), int((g_hrt["direction"] == "degrade").sum())
            hih = int(((g_hrt["p_holm_family"] < 0.05) & (g_hrt["direction"] == "improve")).sum())
            hdh = int(((g_hrt["p_holm_family"] < 0.05) & (g_hrt["direction"] == "degrade")).sum())

            lbl = f"{cand_m} vs {ref_m}"
            f2_txt = f"{g_f2['mean_diff_cost'].mean():+.4f} ({w:2d}W/{l:2d}L/{t:1d}T)"
            h32_txt = f"{hi32:2d}/{hd32:<2d}"
            h96_txt = f"{hi96:2d}/{hd96:<2d}"
            bin_txt = f"{g_bin['mean_diff_cost'].mean():+.4f} ({wb:2d}W/{lb:2d}L)"
            mul_txt = f"{g_mul['mean_diff_cost'].mean():+.4f} ({wm:2d}W/{lm:2d}L)"
            hrt_txt = f"{g_hrt['mean_diff_cost'].mean():+.4f} ({wh}W/{lh}L,H={hih}/{hdh})"
            log_pair_rows.append([f"r={r} | {lbl}", f2_txt, f"{hi32}/{hd32}", f"{hi96}/{hd96}", bin_txt, mul_txt, hrt_txt])
            print(f"  {lbl:<39s} | {f2_txt:>21s} | {h32_txt:>8s} | {h96_txt:>8s} | {bin_txt:>16s} | {mul_txt:>16s} | {hrt_txt:>15s}")

    print("\n" + "=" * 126)
    print("[Stage 3 Report 3] Per-Dataset Spotlight at K=20, r=5 (All 9 Datasets: MeanCost_Fold / TargetRec_OOF% / FPR_OOF%)")
    print("=" * 126)
    spot_models = (
        "Const-MinRisk", "Direct-CS-kNN_Raw", "Direct-CS-kNN_Lap1pc",
        "DW-kNN-CS_Lap0.25", "SNI-CS_Lap0.25", "LCC-CS_Raw", "LCC-CS_Lap0.25",
    )
    s20_5 = df_sum[(df_sum["k"] == 20) & (df_sum["cost_ratio"] == 5)]
    print(f"{'Dataset':<13s} | {'Grp':<6s} | {'Model':<21s} | {'MC_Fold':>7s} | {'MC_OOF':>7s} | {'TgtRec%':>7s} | {'FPR%':>6s} | {'CSAcc%':>6s} | {'Ties':>4s}")
    for ds_k in DATASET_ORDER:
        sub = s20_5[s20_5["dataset"] == ds_k]
        grp_tag = sub.iloc[0]["group"][:6]
        for m_name in spot_models:
            row = sub[sub["model"] == m_name].iloc[0]
            print(
                f"{ds_k:<13s} | {grp_tag:<6s} | {m_name:<21s} | {row['mean_cost_fold']:7.4f} | {row['mean_cost_oof']:7.4f} | "
                f"{row['target_recall_oof']:7.2f} | {row['non_target_fpr_oof']:6.2f} | {row['cs_accuracy_fold']:6.2f} | {int(row['n_near_ties']):4d}"
            )
        print("-" * 102)

    print("\n" + "=" * 126)
    print("[Stage 3 Report 4] Auxiliary Exploratory Friedman Average Ranks (8 Formal Models ONLY, Excl. Const-MinRisk; F2 N=8)")
    print("=" * 126)
    short_names = ("DirRaw", "DirL1c", "kNN.25", "DW.25", "SNIRaw", "SNI.25", "LCCRaw", "LCC.25")
    print(f"  {'r':>2s} | {'K':>2s} | {'p_raw':>8s} | {'p_Holm6':>8s} | " + " | ".join(f"{sn:>7s}" for sn in short_names))
    log_fried_rows = []
    for _, rf in df_fried.iterrows():
        rks = [f"{rf[f'rank_{m}']:.2f}" for m in cs.FORMAL_8_MODELS]
        log_fried_rows.append([str(int(rf["cost_ratio"])), str(int(rf["k"])), f"{rf['p_raw']:.4g}", f"{rf['p_holm_6']:.4g}"] + rks)
        print(
            f"  {int(rf['cost_ratio']):2d} | {int(rf['k']):2d} | {rf['p_raw']:8.4g} | {rf['p_holm_6']:8.4g} | "
            + " | ".join(f"{rk:>7s}" for rk in rks)
        )

    elapsed = time.perf_counter() - t0
    if args.log:
        md_path = log_experiment_run(
            repo_root=ROOT,
            title="Stage 3 Cost-Sensitive KNN Inference on Frozen LCC-Shell (v1.2-Frozen)",
            script_name="experiments/phase2/run_stage3_cost_sensitive.py",
            config={
                "datasets": "F2(4bin+4multi)+F3(heart)",
                "K": list(K_VALUES),
                "cost_ratios": list(COST_RATIOS),
                "lcc_gamma": lcc_shell.DEFAULT_LCC_GAMMA,
                "smooth_alpha": cs.STAGE2_FROZEN_SMOOTH_ALPHA,
                "nb_correction_factor": 0.27,
                "r1_unified_mismatches": tot_r1_mis,
                "r1_diff_vs_step21": tot_s21_diff,
                "elapsed_s": f"{elapsed:.2f}",
            },
            tables=[
                {
                    "subtitle": "Cost Ratio r=5 Summary Across All 9 Models (F2, Binary, Multi, Heart)",
                    "headers": ["Model", "F2_MC_Fold", "F2_MC_OOF", "Bin_MC", "Mul_MC", "Heart_MC", "TgtRec%", "FPR%", "CSAcc%", "Tie%"],
                    "rows": log_r5_rows,
                },
                {
                    "subtitle": "Paired 50-Fold Nadeau & Bengio (c_NB=0.27) MeanCost Summary Across r in {2,5,10}",
                    "headers": ["r | Comparison", "F2 dCost (W/L/T)", "Holm(32)", "Holm(96)", "Bin(16)", "Mul(16)", "Heart(4)"],
                    "rows": log_pair_rows,
                },
                {
                    "subtitle": "Auxiliary Exploratory Friedman Ranks (8 Formal Models Only, Holm m=6)",
                    "headers": ["r", "K", "p_raw", "p_Holm6"] + list(short_names),
                    "rows": log_fried_rows,
                },
            ],
            note=args.note or "Stage 3 v1.2-Frozen full 9-dataset cost-sensitive Bayes Minimum Risk experiment.",
        )
        print(f"\n[Auto-Logger] Appended Stage 3 run log -> {md_path} (+ results/run_history.jsonl)")

    print(f"\n=== Stage 3 Cost-Sensitive Experiment Complete in {elapsed:.2f}s | CSVs -> {args.out_dir} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())