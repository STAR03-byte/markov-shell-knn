"""Step 2.4 (v0.6 Frozen + Implementation Notes): Read-Only One-Sided Shell Missingness Diagnostic Runner.

Strictly read-only diagnostic runner for ORIGINAL frozen SNI (Track B: minmax_01 + euclidean, tol = 0.0).
Does NOT implement any shell-filling algorithm, does NOT use GG/RNG, and does NOT modify `src/sni/`
or any Step 2.1 frozen module.

Outputs written to `results/phase2/step2_4_missing_side_diag/` (10 files = 8 protocol files + 2 clean companion tables):
1. `f2_missing_distribution.csv`
2. `f2_missing_feature_profile.csv`
3. `f2_stratified_oof_metrics.csv`              (F2 4-model x 5-stratum OOF Accuracy, Macro-F1, Brier, Log-Loss)
4. `f2_stratified_performance_and_rel_diff.csv` (F2 Nadeau-Bengio DiD tests + Holm primary m=32 & merged-ref m=64)
5. `f2_partial_corr_control.csv`                (F2 Spearman & partial Spearman | dbar_K, | (dbar_K, S_uniq) + dbar tertiles)
6. `f2_counterfactual_probe_query_clustered.csv`(F2 primary query-clustered probe with QueryEmptyOtauCount)
7. `f2_counterfactual_probe_event_desc.csv`     (F2 descriptive unclustered event-level probe with EventEmptyOtauCount)
8. `f3_heart_missing_diag.csv`                  (F3 Heart strictly isolated summary: dist + OOF + partial corr + probe)
9. `f3_heart_rel_diff_tests.csv`                (F3 Heart strictly isolated Nadeau-Bengio DiD + Holm m=4 / m=8)
10. `run_meta.json`

Usage:
    python experiments/phase2/run_step2_4_missing_side_diag.py --log
    python experiments/phase2/run_step2_4_missing_side_diag.py --workers 4 --log --note "Step 2.4 v0.6 full diag"
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy
import sklearn

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from msni import datasets, missing_side_diag as msd, preprocessing, splits

SPEC_VERSION = "Step 2.4 v0.6 Frozen + Implementation Notes"
DEFAULT_OUT_DIR = ROOT / "results" / "phase2" / "step2_4_missing_side_diag"
DEFAULT_DATA_DIR = ROOT / "data" / "phase2"


# ---------------------------------------------------------------------------
# Worker: Evaluate One Fold Across All 4 Frozen K Values
# ---------------------------------------------------------------------------

def _run_fold_all_k_worker(
    args: Tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, Tuple[int, ...]],
) -> Dict[str, Any]:
    g_fold, rep_idx, fold_idx, te_idx, X_tr, y_tr, X_te, y_te, n_classes, k_values = args

    feat_morph = msd.compute_train_feature_morphology(X_tr)
    by_k: Dict[int, Dict[str, Any]] = {}

    for k in k_values:
        res = msd.evaluate_fold_missing_side_diag(
            X_train=X_tr,
            y_train=y_tr,
            X_test=X_te,
            y_test=y_te,
            n_classes=n_classes,
            k=k,
            tau_grid=msd.DEFAULT_TAU_GRID,
        )
        st = res["structure"]
        by_k[k] = {
            "d_eff": st.d_eff,
            "k_eff": st.k_eff,
            "m1": st.m1_one_sided_dims,
            "m2": st.m2_two_sided_dims,
            "miss_side_pct": st.miss_side_pct,
            "any_miss": st.any_miss_sample,
            "s_slots": st.s_slots,
            "s_uniq": st.s_uniq,
            "shell_cov": st.shell_coverage_ratio,
            "small_shell": st.small_unique_shell,
            "empty_shell": st.empty_shell,
            "ess_multi": st.ess_multi,
            "ess_set": st.ess_set,
            "dbar_k": st.dbar_k,
            "two_sided_miss_dim_pct": res["missing_summary"]["two_sided_miss_dim_pct"],
            "strict_two_sided_equal_dim_pct": res["missing_summary"]["strict_two_sided_equal_dim_pct"],
            "feature_one_sided_miss_rate": res["feature_one_sided_miss_rate"],
            "y_preds": res["y_preds"],
            "per_sample_losses": res["per_sample_losses"],
            "probe_events": res["probe"]["event_records"],
            "probe_queries": res["probe"]["query_records"],
        }

    return {
        "global_fold_id": g_fold,
        "repeat_idx": rep_idx,
        "fold_idx": fold_idx,
        "test_idx": te_idx,
        "y_test": y_te,
        "feature_morphology": feat_morph,
        "by_k": by_k,
    }


# ---------------------------------------------------------------------------
# Dataset-Level Aggregator Across All 50 Folds (10 Repeats OOF)
# ---------------------------------------------------------------------------

def _nanmean_std(vals: Sequence[float]) -> Tuple[float, float, int]:
    arr = np.asarray(vals, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    n = int(fin.size)
    if n == 0:
        return np.nan, np.nan, 0
    ddof = 1 if n > 1 else 0
    return float(np.mean(fin)), float(np.std(fin, ddof=ddof)), n


def _aggregate_dataset(
    scene: str,
    ds_key: str,
    display_name: str,
    n_samples: int,
    n_classes: int,
    feature_names: Sequence[str],
    fold_outputs: List[Dict[str, Any]],
    k_values: Tuple[int, ...],
) -> Dict[str, List[Dict[str, Any]]]:
    fold_outputs = sorted(fold_outputs, key=lambda d: d["global_fold_id"])
    repeats = sorted({fo["repeat_idx"] for fo in fold_outputs})
    n_folds = len(fold_outputs)
    d_eff = len(feature_names)

    # Training-fold feature marginal morphology (averaged across all 50 folds)
    skew_mean = np.mean(np.vstack([fo["feature_morphology"]["feat_skew"] for fo in fold_outputs]), axis=0)
    bnd_mean = np.mean(np.vstack([fo["feature_morphology"]["feat_boundary_mass_pct"] for fo in fold_outputs]), axis=0)
    uniq_mean = np.mean(np.vstack([fo["feature_morphology"]["feat_unique_ratio"] for fo in fold_outputs]), axis=0)

    dist_rows: List[Dict[str, Any]] = []
    feat_rows: List[Dict[str, Any]] = []
    oof_rows: List[Dict[str, Any]] = []
    rel_diff_rows: List[Dict[str, Any]] = []
    partial_rows: List[Dict[str, Any]] = []
    probe_q_rows: List[Dict[str, Any]] = []
    probe_e_rows: List[Dict[str, Any]] = []

    for k in k_values:
        # 1) Distribution & feature profile across all 50 folds
        all_ms_pct = np.concatenate([fo["by_k"][k]["miss_side_pct"] for fo in fold_outputs])
        all_m1 = np.concatenate([fo["by_k"][k]["m1"] for fo in fold_outputs])
        all_any = np.concatenate([fo["by_k"][k]["any_miss"] for fo in fold_outputs])
        all_slots = np.concatenate([fo["by_k"][k]["s_slots"] for fo in fold_outputs])
        all_suniq = np.concatenate([fo["by_k"][k]["s_uniq"] for fo in fold_outputs])
        all_cov = np.concatenate([fo["by_k"][k]["shell_cov"] for fo in fold_outputs])
        all_small = np.concatenate([fo["by_k"][k]["small_shell"] for fo in fold_outputs])
        all_empty = np.concatenate([fo["by_k"][k]["empty_shell"] for fo in fold_outputs])
        all_ess_m = np.concatenate([fo["by_k"][k]["ess_multi"] for fo in fold_outputs])
        all_ess_s = np.concatenate([fo["by_k"][k]["ess_set"] for fo in fold_outputs])
        two_sided_pct = float(np.mean([fo["by_k"][k]["two_sided_miss_dim_pct"] for fo in fold_outputs]))
        strict_eq_pct = float(np.mean([fo["by_k"][k]["strict_two_sided_equal_dim_pct"] for fo in fold_outputs]))

        feat_miss_mat = np.vstack([fo["by_k"][k]["feature_one_sided_miss_rate"] for fo in fold_outputs])
        feat_miss_mean = np.mean(feat_miss_mat, axis=0)
        feat_miss_std = np.std(feat_miss_mat, axis=0, ddof=1 if n_folds > 1 else 0)
        gini_feat = msd.compute_gini_nonnegative(feat_miss_mean)
        tot_fm = float(np.sum(feat_miss_mean))
        top3_share = (
            100.0 * float(np.sum(np.sort(feat_miss_mean)[::-1][: min(3, d_eff)])) / tot_fm
            if tot_fm > 0.0 else np.nan
        )

        corr_miss_abs_skew = msd.safe_spearman(feat_miss_mean, np.abs(skew_mean))
        corr_miss_bnd = msd.safe_spearman(feat_miss_mean, bnd_mean)
        corr_miss_uniq = msd.safe_spearman(feat_miss_mean, uniq_mean)

        dist_rows.append({
            "scene": scene,
            "dataset": ds_key,
            "display_name": display_name,
            "n_samples": n_samples,
            "d_eff": d_eff,
            "n_classes": n_classes,
            "k": k,
            "n_folds": n_folds,
            "n_repeats": len(repeats),
            "miss_side_pct_mean": float(np.mean(all_ms_pct)),
            "miss_side_pct_std": float(np.std(all_ms_pct, ddof=1)),
            "miss_side_pct_median": float(np.median(all_ms_pct)),
            "miss_side_pct_p90": float(np.percentile(all_ms_pct, 90)),
            "miss_side_pct_max": float(np.max(all_ms_pct)),
            "any_miss_sample_pct": 100.0 * float(np.mean(all_any)),
            "m1_mean": float(np.mean(all_m1)),
            "two_sided_miss_dim_pct": two_sided_pct,
            "strict_two_sided_equal_dim_pct": strict_eq_pct,
            "s_slots_mean": float(np.mean(all_slots)),
            "s_uniq_mean": float(np.mean(all_suniq)),
            "shell_coverage_ratio_mean": float(np.mean(all_cov)),
            "small_unique_shell_pct": 100.0 * float(np.mean(all_small)),
            "empty_shell_pct": 100.0 * float(np.mean(all_empty)),
            "ess_multi_mean": float(np.nanmean(all_ess_m)),
            "ess_set_mean": float(np.nanmean(all_ess_s)),
            "feature_miss_gini": gini_feat,
            "feature_miss_top3_share_pct": top3_share,
            "feat_corr_miss_vs_abs_skew": corr_miss_abs_skew,
            "feat_corr_miss_vs_bnd_mass": corr_miss_bnd,
            "feat_corr_miss_vs_uniq_ratio": corr_miss_uniq,
        })

        for a in range(d_eff):
            feat_rows.append({
                "scene": scene,
                "dataset": ds_key,
                "k": k,
                "feature_idx": a,
                "feature_name": feature_names[a],
                "one_sided_miss_rate_mean_pct": float(feat_miss_mean[a]),
                "one_sided_miss_rate_std_pct": float(feat_miss_std[a]),
                "feat_skew_mean": float(skew_mean[a]),
                "feat_boundary_mass_pct": float(bnd_mean[a]),
                "feat_unique_ratio": float(uniq_mean[a]),
            })

        # 2) Assemble 10 Repeat OOF arrays (strictly zero-leakage geometric strata)
        rep_med_pos_m1: Dict[int, float] = {}
        oof_store: Dict[Tuple[str, str], Dict[str, List[float]]] = {}
        for m_name in msd.ALL_DIAG_MODELS:
            for st_name in ("All", "NoMiss", "HasMiss", "LowMiss", "HighMiss"):
                oof_store[(m_name, st_name)] = {
                    "n_samples": [], "accuracy": [], "macro_f1": [], "brier": [], "log_loss": [],
                }

        pcorr_targets: List[Tuple[str, str, str]] = []
        for m_name in msd.ALL_DIAG_MODELS:
            for l_name in ("error_01", "brier", "log_loss"):
                pcorr_targets.append((m_name, "raw_loss", l_name))
        for sni_m in msd.SNI_MODELS:
            for ref_m in msd.REF_MODELS:
                for l_name in ("error_01", "brier", "log_loss"):
                    pcorr_targets.append((f"{sni_m}_minus_{ref_m}", "rel_diff", l_name))
        pcorr_reps: Dict[Tuple[str, str, str], Dict[str, List[float]]] = {
            t: {"raw_sp": [], "part_dbar": [], "part_dbar_suniq": []} for t in pcorr_targets
        }
        tertile_reps: Dict[str, Dict[str, List[float]]] = {
            t: {
                "n_nomiss": [], "n_hasmiss": [],
                "sni_multi_minus_knn_acc_nomiss": [], "sni_multi_minus_knn_acc_hasmiss": [],
                "sni_multi_minus_knn_brier_nomiss": [], "sni_multi_minus_knn_brier_hasmiss": [],
                "sni_multi_minus_knn_ll_nomiss": [], "sni_multi_minus_knn_ll_hasmiss": [],
                "sni_multi_minus_dw_acc_nomiss": [], "sni_multi_minus_dw_acc_hasmiss": [],
                "sni_multi_minus_dw_ll_nomiss": [], "sni_multi_minus_dw_ll_hasmiss": [],
            }
            for t in ("Near", "Mid", "Far")
        }

        for r in repeats:
            r_folds = [fo for fo in fold_outputs if fo["repeat_idx"] == r]
            y_oof = np.empty(n_samples, dtype=np.int64)
            m1_oof = np.empty(n_samples, dtype=np.int64)
            ms_oof = np.empty(n_samples, dtype=np.float64)
            dbar_oof = np.empty(n_samples, dtype=np.float64)
            suniq_oof = np.empty(n_samples, dtype=np.float64)
            yp_oof = {m: np.empty(n_samples, dtype=np.int64) for m in msd.ALL_DIAG_MODELS}
            loss_oof = {
                m: {ln: np.empty(n_samples, dtype=np.float64) for ln in ("accuracy", "error_01", "brier", "log_loss")}
                for m in msd.ALL_DIAG_MODELS
            }

            for fo in r_folds:
                ti = fo["test_idx"]
                bk = fo["by_k"][k]
                y_oof[ti] = fo["y_test"]
                m1_oof[ti] = bk["m1"]
                ms_oof[ti] = bk["miss_side_pct"]
                dbar_oof[ti] = bk["dbar_k"]
                suniq_oof[ti] = bk["s_uniq"].astype(np.float64)
                for m in msd.ALL_DIAG_MODELS:
                    yp_oof[m][ti] = bk["y_preds"][m]
                    for ln in ("accuracy", "error_01", "brier", "log_loss"):
                        loss_oof[m][ln][ti] = bk["per_sample_losses"][m][ln]

            strata_r = msd.assign_missing_strata(m1_oof)
            rep_med_pos_m1[r] = float(strata_r["median_pos_m1"][0])
            strata_masks = {
                "All": np.ones(n_samples, dtype=bool),
                "NoMiss": strata_r["NoMiss"],
                "HasMiss": strata_r["HasMiss"],
                "LowMiss": strata_r["LowMiss"],
                "HighMiss": strata_r["HighMiss"],
            }

            for m_name in msd.ALL_DIAG_MODELS:
                for st_name, mask in strata_masks.items():
                    cnt = int(np.sum(mask))
                    oof_store[(m_name, st_name)]["n_samples"].append(float(cnt))
                    if cnt > 0:
                        oof_store[(m_name, st_name)]["accuracy"].append(float(np.mean(loss_oof[m_name]["accuracy"][mask])))
                        oof_store[(m_name, st_name)]["macro_f1"].append(
                            msd.safe_stratified_macro_f1(y_oof[mask], yp_oof[m_name][mask], n_classes=n_classes)
                        )
                        oof_store[(m_name, st_name)]["brier"].append(float(np.mean(loss_oof[m_name]["brier"][mask])))
                        oof_store[(m_name, st_name)]["log_loss"].append(float(np.mean(loss_oof[m_name]["log_loss"][mask])))
                    else:
                        oof_store[(m_name, st_name)]["accuracy"].append(np.nan)
                        oof_store[(m_name, st_name)]["macro_f1"].append(np.nan)
                        oof_store[(m_name, st_name)]["brier"].append(np.nan)
                        oof_store[(m_name, st_name)]["log_loss"].append(np.nan)

            # Partial Spearman on repeat r OOF
            for target in pcorr_targets:
                m_tag, kind, l_name = target
                if kind == "raw_loss":
                    y_vec = loss_oof[m_tag][l_name]
                else:
                    sni_m, ref_m = m_tag.split("_minus_")
                    y_vec = loss_oof[sni_m][l_name] - loss_oof[ref_m][l_name]
                pcorr_reps[target]["raw_sp"].append(msd.safe_spearman(ms_oof, y_vec))
                pcorr_reps[target]["part_dbar"].append(msd.compute_partial_spearman(ms_oof, y_vec, [dbar_oof]))
                pcorr_reps[target]["part_dbar_suniq"].append(
                    msd.compute_partial_spearman(ms_oof, y_vec, [dbar_oof, suniq_oof])
                )

            # dbar_K tertile stratified SNI-Multi vs kNN / DW-kNN (NoMiss vs HasMiss)
            tert_masks = msd.assign_dbar_tertiles(dbar_oof)
            d_knn_acc = loss_oof["SNI-Multi"]["accuracy"] - loss_oof["kNN"]["accuracy"]
            d_knn_br = loss_oof["SNI-Multi"]["brier"] - loss_oof["kNN"]["brier"]
            d_knn_ll = loss_oof["SNI-Multi"]["log_loss"] - loss_oof["kNN"]["log_loss"]
            d_dw_acc = loss_oof["SNI-Multi"]["accuracy"] - loss_oof["DW-kNN"]["accuracy"]
            d_dw_ll = loss_oof["SNI-Multi"]["log_loss"] - loss_oof["DW-kNN"]["log_loss"]
            for t_name, t_mask in tert_masks.items():
                nm = t_mask & strata_r["NoMiss"]
                hm = t_mask & strata_r["HasMiss"]
                tertile_reps[t_name]["n_nomiss"].append(float(np.sum(nm)))
                tertile_reps[t_name]["n_hasmiss"].append(float(np.sum(hm)))
                tertile_reps[t_name]["sni_multi_minus_knn_acc_nomiss"].append(float(np.mean(d_knn_acc[nm])) if np.any(nm) else np.nan)
                tertile_reps[t_name]["sni_multi_minus_knn_acc_hasmiss"].append(float(np.mean(d_knn_acc[hm])) if np.any(hm) else np.nan)
                tertile_reps[t_name]["sni_multi_minus_knn_brier_nomiss"].append(float(np.mean(d_knn_br[nm])) if np.any(nm) else np.nan)
                tertile_reps[t_name]["sni_multi_minus_knn_brier_hasmiss"].append(float(np.mean(d_knn_br[hm])) if np.any(hm) else np.nan)
                tertile_reps[t_name]["sni_multi_minus_knn_ll_nomiss"].append(float(np.mean(d_knn_ll[nm])) if np.any(nm) else np.nan)
                tertile_reps[t_name]["sni_multi_minus_knn_ll_hasmiss"].append(float(np.mean(d_knn_ll[hm])) if np.any(hm) else np.nan)
                tertile_reps[t_name]["sni_multi_minus_dw_acc_nomiss"].append(float(np.mean(d_dw_acc[nm])) if np.any(nm) else np.nan)
                tertile_reps[t_name]["sni_multi_minus_dw_acc_hasmiss"].append(float(np.mean(d_dw_acc[hm])) if np.any(hm) else np.nan)
                tertile_reps[t_name]["sni_multi_minus_dw_ll_nomiss"].append(float(np.mean(d_dw_ll[nm])) if np.any(nm) else np.nan)
                tertile_reps[t_name]["sni_multi_minus_dw_ll_hasmiss"].append(float(np.mean(d_dw_ll[hm])) if np.any(hm) else np.nan)

        # Emit stratified OOF rows
        for m_name in msd.ALL_DIAG_MODELS:
            for st_name in ("All", "NoMiss", "HasMiss", "LowMiss", "HighMiss"):
                d_st = oof_store[(m_name, st_name)]
                acc_m, acc_s, acc_n = _nanmean_std(d_st["accuracy"])
                f1_m, f1_s, f1_n = _nanmean_std(d_st["macro_f1"])
                br_m, br_s, _ = _nanmean_std(d_st["brier"])
                ll_m, ll_s, _ = _nanmean_std(d_st["log_loss"])
                oof_rows.append({
                    "scene": scene,
                    "dataset": ds_key,
                    "k": k,
                    "model": m_name,
                    "stratum": st_name,
                    "n_repeats_total": len(repeats),
                    "n_samples_per_rep_mean": float(np.mean(d_st["n_samples"])),
                    "sample_share_pct": 100.0 * float(np.mean(d_st["n_samples"])) / float(n_samples),
                    "valid_repeats_acc": acc_n,
                    "accuracy_mean": acc_m,
                    "accuracy_std": acc_s,
                    "valid_repeats_macro_f1": f1_n,
                    "macro_f1_mean": f1_m,
                    "macro_f1_std": f1_s,
                    "brier_mean": br_m,
                    "brier_std": br_s,
                    "log_loss_mean": ll_m,
                    "log_loss_std": ll_s,
                })

        # 3) Per-fold relative-difference DiD & Nadeau & Bengio corrected paired t-tests
        for sni_m in msd.SNI_MODELS:
            for ref_m in msd.REF_MODELS:
                for metric_name in msd.PERF_METRICS_FOLD:
                    for contrast in msd.STRATUM_CONTRASTS:
                        dids = np.full(n_folds, np.nan, dtype=np.float64)
                        d_hi_list = np.full(n_folds, np.nan, dtype=np.float64)
                        d_lo_list = np.full(n_folds, np.nan, dtype=np.float64)

                        for idx_f, fo in enumerate(fold_outputs):
                            bk = fo["by_k"][k]
                            m1_f = bk["m1"]
                            med_r = rep_med_pos_m1[fo["repeat_idx"]]
                            if contrast == "HasMiss_vs_NoMiss":
                                hi_mask = (m1_f >= 1)
                                lo_mask = (m1_f == 0)
                            else:
                                hi_mask = (m1_f > med_r) if np.isfinite(med_r) else np.zeros_like(m1_f, dtype=bool)
                                lo_mask = (m1_f >= 1) & (m1_f <= med_r) if np.isfinite(med_r) else np.zeros_like(m1_f, dtype=bool)

                            if np.any(hi_mask) and np.any(lo_mask):
                                delta_vec = bk["per_sample_losses"][sni_m][metric_name] - bk["per_sample_losses"][ref_m][metric_name]
                                d_hi = float(np.mean(delta_vec[hi_mask]))
                                d_lo = float(np.mean(delta_vec[lo_mask]))
                                d_hi_list[idx_f] = d_hi
                                d_lo_list[idx_f] = d_lo
                                dids[idx_f] = d_hi - d_lo

                        nb = msd.nadeau_bengio_corrected_t_test_valid_folds(dids, n_splits=5)
                        did_raw = nb["mean_diff"]
                        disadv_shift = msd.compute_sni_disadvantage_shift(metric_name, did_raw)
                        rel_diff_rows.append({
                            "scene": scene,
                            "dataset": ds_key,
                            "k": k,
                            "sni_model": sni_m,
                            "ref_model": ref_m,
                            "metric": metric_name,
                            "contrast": contrast,
                            "n_total_folds": nb["n_total_folds"],
                            "n_valid_folds": nb["n_valid_folds"],
                            "delta_high_stratum_mean": float(np.nanmean(d_hi_list)) if np.any(np.isfinite(d_hi_list)) else np.nan,
                            "delta_low_stratum_mean": float(np.nanmean(d_lo_list)) if np.any(np.isfinite(d_lo_list)) else np.nan,
                            "did_raw_mean": did_raw,
                            "did_raw_std": nb["std_diff"],
                            "sni_disadvantage_shift": disadv_shift,
                            "corrected_se": nb["corrected_se"],
                            "t_stat": nb["t_stat"],
                            "p_raw": nb["p_raw"],
                            "ci_low": nb["ci_low"],
                            "ci_high": nb["ci_high"],
                        })

        # Emit partial Spearman & dbar tertile rows
        for target in pcorr_targets:
            m_tag, kind, l_name = target
            raw_m, raw_s, _ = _nanmean_std(pcorr_reps[target]["raw_sp"])
            pd_m, pd_s, _ = _nanmean_std(pcorr_reps[target]["part_dbar"])
            pds_m, pds_s, _ = _nanmean_std(pcorr_reps[target]["part_dbar_suniq"])
            partial_rows.append({
                "scene": scene,
                "dataset": ds_key,
                "k": k,
                "record_type": "partial_spearman",
                "target_model": m_tag,
                "target_kind": kind,
                "loss_metric": l_name,
                "tertile": "ALL",
                "spearman_raw_mean": raw_m,
                "spearman_raw_std": raw_s,
                "partial_spearman_dbar_mean": pd_m,
                "partial_spearman_dbar_std": pd_s,
                "partial_spearman_dbar_suniq_mean": pds_m,
                "partial_spearman_dbar_suniq_std": pds_s,
                "n_nomiss_mean": np.nan,
                "n_hasmiss_mean": np.nan,
                "sni_multi_minus_knn_acc_nomiss": np.nan,
                "sni_multi_minus_knn_acc_hasmiss": np.nan,
                "sni_multi_minus_knn_brier_nomiss": np.nan,
                "sni_multi_minus_knn_brier_hasmiss": np.nan,
                "sni_multi_minus_knn_ll_nomiss": np.nan,
                "sni_multi_minus_knn_ll_hasmiss": np.nan,
                "sni_multi_minus_dw_acc_nomiss": np.nan,
                "sni_multi_minus_dw_acc_hasmiss": np.nan,
                "sni_multi_minus_dw_ll_nomiss": np.nan,
                "sni_multi_minus_dw_ll_hasmiss": np.nan,
            })

        for t_name in ("Near", "Mid", "Far"):
            trd = tertile_reps[t_name]
            partial_rows.append({
                "scene": scene,
                "dataset": ds_key,
                "k": k,
                "record_type": "dbar_tertile",
                "target_model": "SNI-Multi",
                "target_kind": "tertile_check",
                "loss_metric": "multi",
                "tertile": t_name,
                "spearman_raw_mean": np.nan,
                "spearman_raw_std": np.nan,
                "partial_spearman_dbar_mean": np.nan,
                "partial_spearman_dbar_std": np.nan,
                "partial_spearman_dbar_suniq_mean": np.nan,
                "partial_spearman_dbar_suniq_std": np.nan,
                "n_nomiss_mean": float(np.mean(trd["n_nomiss"])),
                "n_hasmiss_mean": float(np.mean(trd["n_hasmiss"])),
                "sni_multi_minus_knn_acc_nomiss": _nanmean_std(trd["sni_multi_minus_knn_acc_nomiss"])[0],
                "sni_multi_minus_knn_acc_hasmiss": _nanmean_std(trd["sni_multi_minus_knn_acc_hasmiss"])[0],
                "sni_multi_minus_knn_brier_nomiss": _nanmean_std(trd["sni_multi_minus_knn_brier_nomiss"])[0],
                "sni_multi_minus_knn_brier_hasmiss": _nanmean_std(trd["sni_multi_minus_knn_brier_hasmiss"])[0],
                "sni_multi_minus_knn_ll_nomiss": _nanmean_std(trd["sni_multi_minus_knn_ll_nomiss"])[0],
                "sni_multi_minus_knn_ll_hasmiss": _nanmean_std(trd["sni_multi_minus_knn_ll_hasmiss"])[0],
                "sni_multi_minus_dw_acc_nomiss": _nanmean_std(trd["sni_multi_minus_dw_acc_nomiss"])[0],
                "sni_multi_minus_dw_acc_hasmiss": _nanmean_std(trd["sni_multi_minus_dw_acc_hasmiss"])[0],
                "sni_multi_minus_dw_ll_nomiss": _nanmean_std(trd["sni_multi_minus_dw_ll_nomiss"])[0],
                "sni_multi_minus_dw_ll_hasmiss": _nanmean_std(trd["sni_multi_minus_dw_ll_hasmiss"])[0],
            })

        # 4) Counterfactual probe aggregation: primary query-clustered vs descriptive event-level
        all_q_recs = [qr for fo in fold_outputs for qr in fo["by_k"][k]["probe_queries"]]
        all_e_recs = [er for fo in fold_outputs for er in fo["by_k"][k]["probe_events"]]

        qc = msd.aggregate_counterfactual_query_clustered(all_q_recs, tau_grid=msd.DEFAULT_TAU_GRID)
        qc_row = {"scene": scene, "dataset": ds_key, "k": k, "n_folds": n_folds}
        qc_row.update(qc)
        probe_q_rows.append(qc_row)

        ev = msd.aggregate_counterfactual_event_descriptive(all_e_recs, tau_grid=msd.DEFAULT_TAU_GRID)
        ev_row = {"scene": scene, "dataset": ds_key, "k": k, "n_folds": n_folds}
        ev_row.update(ev)
        probe_e_rows.append(ev_row)

    return {
        "dist_rows": dist_rows,
        "feat_rows": feat_rows,
        "oof_rows": oof_rows,
        "rel_diff_rows": rel_diff_rows,
        "partial_rows": partial_rows,
        "probe_q_rows": probe_q_rows,
        "probe_e_rows": probe_e_rows,
    }


# ---------------------------------------------------------------------------
# Self-Contained Auto-Run Logger (Zero src/sni/ Import)
# ---------------------------------------------------------------------------

def _get_git_rev(repo_root: Path) -> str:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=repo_root, stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo_root, stderr=subprocess.DEVNULL, text=True
        ).strip()
        return f"{commit}{'-dirty' if dirty else ''}"
    except Exception:
        return "unknown"


def _append_auto_run_log(
    repo_root: Path,
    title: str,
    script_rel: str,
    config: Dict[str, Any],
    tables: List[Dict[str, Any]],
    note: str = "",
) -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    git_rev = _get_git_rev(repo_root)

    results_dir = repo_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / "run_history.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({
            "timestamp": timestamp,
            "git_rev": git_rev,
            "title": title,
            "script": script_rel,
            "config": config,
            "tables": tables,
            "note": note,
        }, ensure_ascii=False) + "\n")

    docs_dir = repo_root / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    md_path = docs_dir / "auto_run_log.md"
    if not md_path.exists():
        md_path.write_text("# 实验自动运行日志（Auto Run Log）\n\n", encoding="utf-8")

    cfg_str = ", ".join(f"`{k}={v}`" for k, v in config.items())
    lines = [
        f"## [{timestamp}] {title}",
        f"- **脚本**：`{script_rel}` | **Git**：`{git_rev}`",
        f"- **配置**：{cfg_str}",
    ]
    if note:
        lines.append(f"- **备注**：{note}")
    lines.append("")
    for tbl in tables:
        lines.append(f"### {tbl['subtitle']}")
        headers = tbl["headers"]
        lines.append("| " + " | ".join(str(h) for h in headers) + " |")
        lines.append("| " + " | ".join(":---:" for _ in headers) + " |")
        for row in tbl["rows"]:
            lines.append("| " + " | ".join(str(c) for c in row) + " |")
        lines.append("")
    lines.append("---\n")
    with md_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return md_path


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Step 2.4 (v0.6 Frozen) Read-Only Missing-Side Diagnostics")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--repeats", type=int, default=None, help="Limit CV repeats (None = full 10 repeats = 50 folds)")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="Parallel worker processes")
    parser.add_argument("--log", action="store_true", help="Append summary to docs/auto_run_log.md")
    parser.add_argument("--note", type=str, default="", help="Optional note for auto_run_log.md")
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, int(args.workers))
    k_values = msd.BASELINE_KS

    print(f"[{SPEC_VERSION}] Starting read-only missing-side diagnostics | workers={n_workers} | K={list(k_values)}")

    f2_dist: List[Dict[str, Any]] = []
    f2_feat: List[Dict[str, Any]] = []
    f2_oof: List[Dict[str, Any]] = []
    f2_rel: List[Dict[str, Any]] = []
    f2_part: List[Dict[str, Any]] = []
    f2_pq: List[Dict[str, Any]] = []
    f2_pe: List[Dict[str, Any]] = []

    f3_summary_rows: List[Dict[str, Any]] = []
    f3_rel: List[Dict[str, Any]] = []
    datasets_audit: Dict[str, Any] = {}

    all_scene_ds = [("F2", k) for k in msd.F2_DATASETS] + [("F3_Heart", k) for k in msd.F3_DATASETS]

    for scene, ds_key in all_scene_ds:
        t_ds0 = time.perf_counter()
        ds = datasets.load_verified_dataset(ds_key, args.data_dir)
        fa, _ = splits.load_verified_splits(ds_key, args.data_dir)
        n_samples = int(ds.X.shape[0])
        n_classes = int(len(ds.class_names))

        fold_jobs = []
        d_eff_set = set()
        kept_names_ref: Optional[List[str]] = None

        for g_fold, rep_idx, f_idx, tr_idx, te_idx in splits.iter_folds(fa, repeats_limit=args.repeats):
            prep = preprocessing.FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
            X_tr_f = prep.fit_transform(ds.X[tr_idx])
            X_te_f = prep.transform(ds.X[te_idx])
            d_eff_set.add(int(X_tr_f.shape[1]))
            if kept_names_ref is None:
                flog = prep.get_fold_feature_log() if hasattr(prep, "get_fold_feature_log") else {}
                dropped = set(flog.get("dropped_cols", []))
                if len(ds.feature_names) - len(dropped) == X_tr_f.shape[1]:
                    kept_names_ref = [str(nm) for i, nm in enumerate(ds.feature_names) if i not in dropped]
                else:
                    kept_names_ref = [f"f{i}" for i in range(X_tr_f.shape[1])]
            fold_jobs.append((
                int(g_fold), int(rep_idx), int(f_idx), te_idx,
                X_tr_f, ds.y[tr_idx], X_te_f, ds.y[te_idx], n_classes, k_values,
            ))

        if len(d_eff_set) != 1:
            raise ValueError(f"Varying d_eff across folds on {ds_key}: {d_eff_set}")
        assert kept_names_ref is not None

        if n_workers == 1:
            fold_outputs = [_run_fold_all_k_worker(j) for j in fold_jobs]
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                fold_outputs = list(pool.map(_run_fold_all_k_worker, fold_jobs))

        agg = _aggregate_dataset(
            scene=scene,
            ds_key=ds_key,
            display_name=getattr(ds, "display_name", ds_key),
            n_samples=n_samples,
            n_classes=n_classes,
            feature_names=kept_names_ref,
            fold_outputs=fold_outputs,
            k_values=k_values,
        )

        if scene == "F2":
            f2_dist.extend(agg["dist_rows"])
            f2_feat.extend(agg["feat_rows"])
            f2_oof.extend(agg["oof_rows"])
            f2_rel.extend(agg["rel_diff_rows"])
            f2_part.extend(agg["partial_rows"])
            f2_pq.extend(agg["probe_q_rows"])
            f2_pe.extend(agg["probe_e_rows"])
        else:
            f3_rel.extend(agg["rel_diff_rows"])
            for d_r, pq_r, pe_r in zip(agg["dist_rows"], agg["probe_q_rows"], agg["probe_e_rows"]):
                k_val = d_r["k"]
                h_row = dict(d_r)
                for st_n in ("NoMiss", "HasMiss", "LowMiss", "HighMiss"):
                    for m_n, short_m in (("SNI-Multi", "sni_multi"), ("SNI-Set", "sni_set"), ("kNN", "knn"), ("DW-kNN", "dwknn")):
                        rec_oof = next(r for r in agg["oof_rows"] if r["k"] == k_val and r["model"] == m_n and r["stratum"] == st_n)
                        h_row[f"{short_m}_{st_n}_acc"] = rec_oof["accuracy_mean"]
                        h_row[f"{short_m}_{st_n}_f1"] = rec_oof["macro_f1_mean"]
                        h_row[f"{short_m}_{st_n}_ll"] = rec_oof["log_loss_mean"]
                for l_n in ("error_01", "brier", "log_loss"):
                    rec_p = next(
                        r for r in agg["partial_rows"]
                        if r["k"] == k_val and r["record_type"] == "partial_spearman"
                        and r["target_model"] == "SNI-Multi_minus_kNN" and r["loss_metric"] == l_n
                    )
                    h_row[f"pcorr_multi_vs_knn_{l_n}_raw"] = rec_p["spearman_raw_mean"]
                    h_row[f"pcorr_multi_vs_knn_{l_n}_dbar"] = rec_p["partial_spearman_dbar_mean"]
                    h_row[f"pcorr_multi_vs_knn_{l_n}_dbar_suniq"] = rec_p["partial_spearman_dbar_suniq_mean"]
                for pk, pv in pq_r.items():
                    if pk not in ("scene", "dataset", "k", "n_folds", "aggregation_unit"):
                        h_row[f"qc_{pk}"] = pv
                for tk in ("tau_1.5", "tau_2.0"):
                    h_row[f"ev_{tk}_event_nonempty_otau_count"] = pe_r[f"{tk}_event_nonempty_otau_count"]
                    h_row[f"ev_{tk}_event_empty_otau_count"] = pe_r[f"{tk}_event_empty_otau_count"]
                f3_summary_rows.append(h_row)

        datasets_audit[ds_key] = {
            "scene": scene,
            "n_samples": n_samples,
            "d_eff": int(next(iter(d_eff_set))),
            "n_classes": n_classes,
            "n_folds_evaluated": len(fold_jobs),
        }
        print(f"  -> [{scene:<8s}] {ds_key:<14s} done in {time.perf_counter() - t_ds0:5.2f}s (d_eff={datasets_audit[ds_key]['d_eff']}, folds={len(fold_jobs)})")

    # Apply pre-registered Holm-Bonferroni families strictly separately to F2 and F3 Heart
    f2_rel_adj = msd.apply_step24_holm_families(f2_rel)
    f3_rel_adj = msd.apply_step24_holm_families(f3_rel)

    df_f2_dist = pd.DataFrame(f2_dist)
    df_f2_feat = pd.DataFrame(f2_feat)
    df_f2_oof = pd.DataFrame(f2_oof)
    df_f2_rel = pd.DataFrame(f2_rel_adj)
    df_f2_part = pd.DataFrame(f2_part)
    df_f2_pq = pd.DataFrame(f2_pq)
    df_f2_pe = pd.DataFrame(f2_pe)
    df_f3_sum = pd.DataFrame(f3_summary_rows)
    df_f3_rel = pd.DataFrame(f3_rel_adj)

    df_f2_dist.to_csv(out_dir / "f2_missing_distribution.csv", index=False)
    df_f2_feat.to_csv(out_dir / "f2_missing_feature_profile.csv", index=False)
    df_f2_oof.to_csv(out_dir / "f2_stratified_oof_metrics.csv", index=False)
    df_f2_rel.to_csv(out_dir / "f2_stratified_performance_and_rel_diff.csv", index=False)
    df_f2_part.to_csv(out_dir / "f2_partial_corr_control.csv", index=False)
    df_f2_pq.to_csv(out_dir / "f2_counterfactual_probe_query_clustered.csv", index=False)
    df_f2_pe.to_csv(out_dir / "f2_counterfactual_probe_event_desc.csv", index=False)
    df_f3_sum.to_csv(out_dir / "f3_heart_missing_diag.csv", index=False)
    df_f3_rel.to_csv(out_dir / "f3_heart_rel_diff_tests.csv", index=False)

    elapsed = time.perf_counter() - t_start
    output_files = [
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
    ]
    meta = {
        "spec_version": SPEC_VERSION,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "elapsed_sec": round(elapsed, 3),
        "git_rev": _get_git_rev(ROOT),
        "environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "pandas_version": pd.__version__,
            "scikit_learn_version": sklearn.__version__,
        },
        "config": {
            "track": "Track B (minmax_01 + euclidean, tol=0.0)",
            "k_values": list(k_values),
            "tau_grid": list(msd.DEFAULT_TAU_GRID),
            "small_unique_shell_threshold": msd.SMALL_UNIQUE_SHELL_THRESHOLD,
            "repeats_limit": args.repeats,
            "workers": n_workers,
            "f2_datasets": list(msd.F2_DATASETS),
            "f3_datasets": list(msd.F3_DATASETS),
            "sign_convention": "delta = Metric(SNI) - Metric(Ref); sni_disadvantage_shift > 0 always means extra SNI disadvantage in higher-missing stratum",
            "holm_scopes": {
                "f2_primary": "per (F2, metric, contrast, sni_model, ref_model) across 8 datasets x 4 K (nominal m=32)",
                "f2_merged_refs": "per (F2, metric, contrast, sni_model) merging kNN+DW-kNN (nominal m=64)",
                "f3_heart_primary": "per (F3_Heart, metric, contrast, sni_model, ref_model) across 4 K (nominal m=4)",
                "f3_heart_merged_refs": "per (F3_Heart, metric, contrast, sni_model) merging kNN+DW-kNN (nominal m=8)",
            },
        },
        "datasets_audit": datasets_audit,
        "output_files": output_files,
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== {SPEC_VERSION} Complete in {elapsed:.2f}s | {len(output_files)}/{len(output_files)} files saved -> {out_dir} ===")

    if args.log:
        k5_dist = df_f2_dist[df_f2_dist["k"] == 5].merge(
            df_f2_pq[df_f2_pq["k"] == 5][
                ["dataset", "local_only_miss_pct", "tau_1.5_bounded_outside_avail_pct",
                 "present_side_majority_match_pct", "tau_1.5_bounded_outside_majority_match_pct", "r_dK_median"]
            ],
            on="dataset",
            how="left",
        )
        rows_md = [
            [
                r["dataset"],
                f"{r['miss_side_pct_mean']:.2f}%",
                f"{r['any_miss_sample_pct']:.1f}%",
                f"{r['s_uniq_mean']:.2f}",
                f"{r['local_only_miss_pct']:.1f}%",
                f"{r['tau_1.5_bounded_outside_avail_pct']:.1f}%",
                f"{r['present_side_majority_match_pct']:.1f}%",
                f"{r['tau_1.5_bounded_outside_majority_match_pct']:.1f}%" if pd.notna(r["tau_1.5_bounded_outside_majority_match_pct"]) else "NaN",
                f"{r['r_dK_median']:.2f}",
            ]
            for _, r in k5_dist.iterrows()
        ]
        log_path = _append_auto_run_log(
            repo_root=ROOT,
            title="Step 2.4 (v0.6 Frozen) Read-Only One-Sided Shell Missingness Diagnostics",
            script_rel="experiments/phase2/run_step2_4_missing_side_diag.py",
            config={
                "track": "Track B (tol=0.0)",
                "k_values": list(k_values),
                "repeats": args.repeats if args.repeats is not None else "full_10(50folds)",
                "elapsed_s": round(elapsed, 2),
            },
            tables=[{
                "subtitle": "F2 (K=5) Missingness Distribution & Query-Clustered Counterfactual Probe Snapshot",
                "headers": ["Dataset", "MissSide%", "AnyMiss%", "|S_uniq|", "LocalOnly%", "O1.5_Avail%", "PresMaj%", "O1.5_Maj%", "r_dK_med"],
                "rows": rows_md,
            }],
            note=args.note,
        )
        print(f"[Auto-Log] Appended summary -> {log_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())