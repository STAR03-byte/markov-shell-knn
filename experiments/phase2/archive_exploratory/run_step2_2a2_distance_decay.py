"""
Step 2.2A-2: 样本级逆距离衰减 (*-Dist) 独立消融与分层统计检验入口。

严格遵守最终冻结版规范 v1.3：
- 沿用 Step 2.1 Track B 冻结协议 (minmax_01 + euclidean, 相同 5x10 折划分与 SHA-256 数据)；
- 容差锁定为 DEFAULT_SHELL_TOL = tol_base = 0.0；
- 独立评估主要研究对象 {SNI-Multi-Dist, SNI-Set-Dist} 与交互观察对象 {SNI-DimCap-Dist}；
- 8 个纯数值数据集与混合属性 Heart 严格分表与独立检验，完整输出 F2 (m=64)、F3 (m=8) 与 F2+F3 (m=72)；
- 支持 --log 与 --note 自动写入 docs/auto_run_log.md 与 results/run_history.jsonl。
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sni.experiment_logger import log_experiment_run
from msni.baselines import evaluate_baselines_on_fold, find_exact_k_neighbors
from msni.datasets import DAILY_DATASET_KEYS, load_verified_dataset
from msni.dimcap import (
    DEFAULT_SHELL_TOL,
    SNIDimCapClassifier,
    extract_shell_slots,
    summarize_vote_share_vector,
)
from msni.distance_decay import DistanceDecayShellClassifier
from msni.metrics import compute_accuracy, compute_macro_f1, evaluate_predictions
from msni.preprocessing import FoldPreprocessor
from msni.splits import iter_folds, load_verified_splits
from msni.stats import (
    benjamini_hochberg_adjust,
    friedman_holm_posthoc,
    holm_bonferroni_adjust,
    nadeau_bengio_corrected_ci,
    nadeau_bengio_corrected_t_test,
)

ALL_ALGOS = (
    "kNN",
    "DW-kNN",
    "SNI-Multi",
    "SNI-Set",
    "SNI-DimCap",
    "SNI-Multi-Dist",
    "SNI-Set-Dist",
    "SNI-DimCap-Dist",
)
DIST_SPECS: Tuple[Tuple[str, str, str, str], ...] = (
    ("SNI-Multi-Dist", "multi_dist", "SNI-Multi", "primary_confirmatory"),
    ("SNI-Set-Dist", "set_dist", "SNI-Set", "primary_confirmatory"),
    ("SNI-DimCap-Dist", "dimcap_dist", "SNI-DimCap", "exploratory_interaction"),
)
METRICS_SPEC: Tuple[Tuple[str, bool], ...] = (
    ("accuracy", True),
    ("macro_f1", True),
    ("brier", False),
    ("log_loss", False),
)


def _detect_pct_scales() -> Tuple[float, float]:
    y_dummy = np.array([0, 1], dtype=np.int64)
    acc_scale = 1.0 if compute_accuracy(y_dummy, y_dummy) > 1.5 else 100.0
    f1_scale = 1.0 if compute_macro_f1(y_dummy, y_dummy) > 1.5 else 100.0
    return acc_scale, f1_scale


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _mean_std(values: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return float("nan"), float("nan")
    m = float(np.mean(valid))
    s = float(np.std(valid, ddof=1)) if valid.size > 1 else 0.0
    return m, s


def _direction_label(delta: float, higher_is_better: bool, tol: float = 1e-12) -> str:
    if np.isnan(delta) or abs(delta) <= tol:
        return "tie"
    is_better = (delta > 0.0) if higher_is_better else (delta < 0.0)
    return "improved" if is_better else "degraded"


def _compute_wtl_counts(
    scores_ctrl: Sequence[float],
    scores_ref: Sequence[float],
    higher_is_better: bool,
    tol: float = 1e-9,
) -> Tuple[int, int, int]:
    wins = ties = losses = 0
    for a, b in zip(scores_ctrl, scores_ref):
        diff = (a - b) if higher_is_better else (b - a)
        if abs(diff) <= tol:
            ties += 1
        elif diff > 0.0:
            wins += 1
        else:
            losses += 1
    return wins, ties, losses


def run_ablation(
    data_dir: Path,
    dataset_keys: Sequence[str],
    k_values: Sequence[int],
    repeats_limit: int | None,
    tol: float,
) -> Dict[str, Any]:
    acc_scale, f1_scale = _detect_pct_scales()
    k_list = [int(k) for k in k_values]
    k_max = max(k_list)

    fold_rows: List[Dict[str, Any]] = []
    oof_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    mech_rows: List[Dict[str, Any]] = []

    fold_scores: Dict[Tuple[str, int, str, str], List[float]] = {}
    repeat_means: Dict[Tuple[str, int, str, str], float] = {}
    ds_info_map: Dict[str, Dict[str, Any]] = {}

    for key in dataset_keys:
        t_ds = time.perf_counter()
        ds = load_verified_dataset(key, data_dir)
        splits, split_meta = load_verified_splits(key, data_dir)
        n_samples, d_orig = ds.X.shape
        n_classes = int(len(ds.class_names))
        n_repeats_total = splits.shape[0]
        n_repeats = n_repeats_total if repeats_limit is None else min(int(repeats_limit), n_repeats_total)
        scenario = "heart_mixed" if key == "heart" else "pure_numeric"

        dataset_sha = str(ds.metadata.get("file_sha256", ""))
        split_sha = (
            str(split_meta.get("file_sha256", split_meta.get("sha256", "")))
            if isinstance(split_meta, dict)
            else ""
        )
        ds_info_map[key] = {
            "display_name": ds.display_name,
            "attribute_group": ds.attribute_group,
            "scenario": scenario,
            "n_samples": n_samples,
            "d_orig": d_orig,
            "n_classes": n_classes,
            "dataset_sha256": dataset_sha,
            "split_sha256": split_sha,
        }

        oof_preds: Dict[int, Dict[str, np.ndarray]] = {
            k: {a: np.empty((n_repeats, n_samples), dtype=np.int64) for a in ALL_ALGOS}
            for k in k_list
        }
        oof_proba: Dict[int, Dict[str, np.ndarray]] = {
            k: {a: np.empty((n_repeats, n_samples, n_classes), dtype=np.float64) for a in ALL_ALGOS}
            for k in k_list
        }

        mech_keys = (
            "s_uniq",
            "empty_shell",
            "zero_dist_active_count",
            "shell_to_k_ratio",
            "ess_before",
            "ess_after",
            "ess_delta",
            "ess_ratio",
            "ess_increased",
            "ess_decreased",
            "mean_shell_dist_before",
            "mean_shell_dist_after",
            "mean_shell_dist_ratio",
            "max_vote_share_before",
            "max_vote_share_after",
            "top_voter_is_1nn_before",
            "top_voter_is_1nn_after",
            "pred_changed",
            "proba_l1_diff",
        )
        oof_mech: Dict[int, Dict[str, Dict[str, np.ndarray]]] = {
            k: {
                algo_name: {
                    mk: np.full((n_repeats, n_samples), np.nan, dtype=np.float64)
                    for mk in mech_keys
                }
                for algo_name, _, _, _ in DIST_SPECS
            }
            for k in k_list
        }

        d_eff_list: List[int] = []
        for k in k_list:
            for algo in ALL_ALGOS:
                for mname, _ in METRICS_SPEC:
                    fold_scores[(key, k, algo, mname)] = []

        for gid, rep_idx, fold_idx, tr_idx, te_idx in iter_folds(splits, repeats_limit=n_repeats):
            prep = FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
            X_tr = prep.fit_transform(ds.X[tr_idx])
            X_te = prep.transform(ds.X[te_idx])
            y_tr = ds.y[tr_idx]
            y_te = ds.y[te_idx]
            d_eff = int(X_tr.shape[1])
            d_eff_list.append(d_eff)

            precomp_max = find_exact_k_neighbors(X_tr, X_te, k=k_max, metric="euclidean")

            for k in k_list:
                base_preds, _ = evaluate_baselines_on_fold(
                    X_tr,
                    y_tr,
                    X_te,
                    n_classes=n_classes,
                    k=k,
                    distance_metric="euclidean",
                    include_dw_knn=True,
                    precomputed_neighbors=precomp_max,
                )

                shell_res = extract_shell_slots(
                    X_tr,
                    X_te,
                    k=k,
                    distance_metric="euclidean",
                    tol=tol,
                    precomputed_neighbors=precomp_max,
                )

                clf_dc = SNIDimCapClassifier(k=k, distance_metric="euclidean", tol=tol)
                clf_dc.fit(X_tr, y_tr, n_classes=n_classes)
                proba_dc, pred_dc, _ = clf_dc.predict_proba_and_diag(
                    X_te, precomputed_neighbors=precomp_max
                )

                fold_algos: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
                    "kNN": base_preds["kNN"],
                    "DW-kNN": base_preds["DW-kNN"],
                    "SNI-Multi": base_preds["SNI-Multi"],
                    "SNI-Set": base_preds["SNI-Set"],
                    "SNI-DimCap": (pred_dc, proba_dc),
                }

                for algo_name, mode_name, base_ref_name, _ in DIST_SPECS:
                    clf_dist = DistanceDecayShellClassifier(
                        k=k, mode=mode_name, distance_metric="euclidean", tol=tol
                    ).fit(X_tr, y_tr, n_classes=n_classes)
                    pr_d, yp_d, d_diag = clf_dist.predict_proba_and_diag(
                        X_te, precomputed_neighbors=precomp_max, precomputed_shell=shell_res
                    )
                    fold_algos[algo_name] = (yp_d, pr_d)

                    ref_yp, ref_pr = fold_algos[base_ref_name]
                    non_empty = ~d_diag["empty_shell"]
                    ess_inc = np.full(X_te.shape[0], np.nan, dtype=np.float64)
                    ess_dec = np.full(X_te.shape[0], np.nan, dtype=np.float64)
                    if np.any(non_empty):
                        ess_inc[non_empty] = (d_diag["ess_delta"][non_empty] > 1e-12).astype(np.float64)
                        ess_dec[non_empty] = (d_diag["ess_delta"][non_empty] < -1e-12).astype(np.float64)

                    for mk in (
                        "s_uniq",
                        "empty_shell",
                        "zero_dist_active_count",
                        "shell_to_k_ratio",
                        "ess_before",
                        "ess_after",
                        "ess_delta",
                        "ess_ratio",
                        "mean_shell_dist_before",
                        "mean_shell_dist_after",
                        "mean_shell_dist_ratio",
                        "max_vote_share_before",
                        "max_vote_share_after",
                        "top_voter_is_1nn_before",
                        "top_voter_is_1nn_after",
                    ):
                        oof_mech[k][algo_name][mk][rep_idx, te_idx] = d_diag[mk].astype(np.float64)

                    oof_mech[k][algo_name]["ess_increased"][rep_idx, te_idx] = ess_inc
                    oof_mech[k][algo_name]["ess_decreased"][rep_idx, te_idx] = ess_dec
                    oof_mech[k][algo_name]["pred_changed"][rep_idx, te_idx] = (yp_d != ref_yp).astype(np.float64)
                    oof_mech[k][algo_name]["proba_l1_diff"][rep_idx, te_idx] = np.sum(
                        np.abs(pr_d - ref_pr), axis=1
                    )

                for algo in ALL_ALGOS:
                    yp, pr = fold_algos[algo]
                    oof_preds[k][algo][rep_idx, te_idx] = yp
                    oof_proba[k][algo][rep_idx, te_idx] = pr

                    ev = evaluate_predictions(y_te, yp, pr, log_loss_eps=1e-6)
                    acc_v = float(ev["accuracy"]) * acc_scale
                    f1_v = float(ev["macro_f1"]) * f1_scale
                    brier_v = float(ev["brier"])
                    ll_v = float(ev["log_loss"])

                    fold_scores[(key, k, algo, "accuracy")].append(acc_v)
                    fold_scores[(key, k, algo, "macro_f1")].append(f1_v)
                    fold_scores[(key, k, algo, "brier")].append(brier_v)
                    fold_scores[(key, k, algo, "log_loss")].append(ll_v)

                    fold_rows.append(
                        {
                            "dataset": key,
                            "display_name": ds.display_name,
                            "attribute_group": ds.attribute_group,
                            "scenario": scenario,
                            "K": k,
                            "global_fold_id": gid,
                            "repeat_idx": rep_idx,
                            "fold_idx": fold_idx,
                            "d_orig": d_orig,
                            "d_eff": d_eff,
                            "algo": algo,
                            "accuracy": acc_v,
                            "macro_f1": f1_v,
                            "brier": brier_v,
                            "log_loss": ll_v,
                            "tol": tol,
                        }
                    )

        d_eff_min, d_eff_max = min(d_eff_list), max(d_eff_list)

        for k in k_list:
            for algo in ALL_ALGOS:
                rep_vals: Dict[str, List[float]] = {m: [] for m, _ in METRICS_SPEC}
                for r in range(n_repeats):
                    ev = evaluate_predictions(
                        ds.y, oof_preds[k][algo][r], oof_proba[k][algo][r], log_loss_eps=1e-6
                    )
                    vals = {
                        "accuracy": float(ev["accuracy"]) * acc_scale,
                        "macro_f1": float(ev["macro_f1"]) * f1_scale,
                        "brier": float(ev["brier"]),
                        "log_loss": float(ev["log_loss"]),
                    }
                    for mname, v in vals.items():
                        rep_vals[mname].append(v)
                    oof_rows.append(
                        {
                            "dataset": key,
                            "display_name": ds.display_name,
                            "attribute_group": ds.attribute_group,
                            "scenario": scenario,
                            "K": k,
                            "repeat_idx": r,
                            "algo": algo,
                            "accuracy": vals["accuracy"],
                            "macro_f1": vals["macro_f1"],
                            "brier": vals["brier"],
                            "log_loss": vals["log_loss"],
                            "tol": tol,
                        }
                    )

                s_row: Dict[str, Any] = {
                    "dataset": key,
                    "display_name": ds.display_name,
                    "attribute_group": ds.attribute_group,
                    "scenario": scenario,
                    "K": k,
                    "algo": algo,
                    "n_repeats": n_repeats,
                    "d_orig": d_orig,
                    "d_eff_min": d_eff_min,
                    "d_eff_max": d_eff_max,
                }
                for mname, _ in METRICS_SPEC:
                    m_v, s_v = _mean_std(rep_vals[mname])
                    s_row[f"{mname}_mean"] = m_v
                    s_row[f"{mname}_std"] = s_v
                    repeat_means[(key, k, algo, mname)] = m_v
                s_row["tol"] = tol
                s_row["dataset_sha256"] = dataset_sha[:12]
                s_row["split_sha256"] = split_sha[:12]
                summary_rows.append(s_row)

            # 机制诊断汇总表（3 个 *-Dist 变体各自对照其无衰减基准）
            for algo_name, _, base_ref_name, role in DIST_SPECS:
                m_row: Dict[str, Any] = {
                    "dataset": key,
                    "display_name": ds.display_name,
                    "attribute_group": ds.attribute_group,
                    "scenario": scenario,
                    "K": k,
                    "algo": algo_name,
                    "base_ref": base_ref_name,
                    "study_role": role,
                    "n_repeats": n_repeats,
                    "tol": tol,
                }
                for mk, col_name, scale in (
                    ("s_uniq", "avg_s_uniq", 1.0),
                    ("empty_shell", "empty_shell_pct", 100.0),
                    ("zero_dist_active_count", "avg_zero_dist_active", 1.0),
                    ("shell_to_k_ratio", "shell_to_k_ratio", 1.0),
                    ("ess_before", "ess_before", 1.0),
                    ("ess_after", "ess_after", 1.0),
                    ("ess_delta", "ess_delta", 1.0),
                    ("ess_ratio", "ess_ratio", 1.0),
                    ("ess_increased", "ess_increased_pct", 100.0),
                    ("ess_decreased", "ess_decreased_pct", 100.0),
                    ("mean_shell_dist_before", "d_bar_w0", 1.0),
                    ("mean_shell_dist_after", "d_bar_w1", 1.0),
                    ("mean_shell_dist_ratio", "d_bar_ratio", 1.0),
                    ("top_voter_is_1nn_before", "top_voter_is_1nn_before_pct", 100.0),
                    ("top_voter_is_1nn_after", "top_voter_is_1nn_after_pct", 100.0),
                    ("pred_changed", "pred_diff_rate_pct", 100.0),
                    ("proba_l1_diff", "proba_l1_diff_mean", 1.0),
                ):
                    mat = oof_mech[k][algo_name][mk]
                    rep_m = [
                        float(np.nanmean(mat[r])) * scale if np.any(~np.isnan(mat[r])) else float("nan")
                        for r in range(n_repeats)
                    ]
                    mv, sv = _mean_std(rep_m)
                    m_row[f"{col_name}_mean"] = mv
                    m_row[f"{col_name}_std"] = sv

                for stage_key in ("before", "after"):
                    sh_mat = oof_mech[k][algo_name][f"max_vote_share_{stage_key}"]
                    rep_sh = [summarize_vote_share_vector(sh_mat[r]) for r in range(n_repeats)]
                    for skey in ("mean", "median", "p90", "pct_gt_50", "pct_gt_75"):
                        mv, sv = _mean_std([rs[skey] for rs in rep_sh])
                        m_row[f"max_vote_share_{stage_key}_{skey}_mean"] = mv
                        m_row[f"max_vote_share_{stage_key}_{skey}_std"] = sv

                mech_rows.append(m_row)

        print(f"  [OK] {key:<15s} ({scenario:<12s} | d_eff={d_eff_min}..{d_eff_max} | {time.perf_counter()-t_ds:.2f}s)")

    # =========================================================================
    # 配对统计检验：1) *-Dist vs 各自对应无距离衰减基准 (Multi / Set / DimCap)
    # =========================================================================
    paired_base_rows: List[Dict[str, Any]] = []
    for key in dataset_keys:
        info = ds_info_map[key]
        for k in k_list:
            for algo_name, _, base_ref_name, role in DIST_SPECS:
                for mname, hib in METRICS_SPEC:
                    a_scores = fold_scores[(key, k, algo_name, mname)]
                    b_scores = fold_scores[(key, k, base_ref_name, mname)]
                    t_res = nadeau_bengio_corrected_t_test(a_scores, b_scores, n_splits=5)
                    ci_lo, ci_hi = nadeau_bengio_corrected_ci(a_scores, b_scores, n_splits=5, confidence=0.95)
                    paired_base_rows.append(
                        {
                            "dataset": key,
                            "display_name": info["display_name"],
                            "scenario": info["scenario"],
                            "K": k,
                            "algo": algo_name,
                            "ref_algo": base_ref_name,
                            "study_role": role,
                            "metric": mname,
                            "higher_is_better": hib,
                            "is_primary_confirmatory_metric": (mname == "accuracy"),
                            "algo_oof_mean": repeat_means[(key, k, algo_name, mname)],
                            "ref_oof_mean": repeat_means[(key, k, base_ref_name, mname)],
                            "delta_mean": float(t_res["mean_diff"]),
                            "ci95_low": float(ci_lo),
                            "ci95_high": float(ci_hi),
                            "t_stat": float(t_res["t_stat"]),
                            "p_raw": float(t_res["p_value"]),
                            "direction": _direction_label(float(t_res["mean_diff"]), hib),
                            # 主确认性族: F2-2Var (m=64), F3-2Var (m=8), F2+F3-2Var (m=72)
                            "p_holm_f2_2var": float("nan"),
                            "p_bh_f2_2var": float("nan"),
                            "p_holm_f3_2var": float("nan"),
                            "p_bh_f3_2var": float("nan"),
                            "p_holm_f2_f3_2var": float("nan"),
                            "p_bh_f2_f3_2var": float("nan"),
                            # 探索性 DimCap-Dist 族: F2 (m=32), F3 (m=4), F2+F3 (m=36)
                            "p_holm_exploratory_scen": float("nan"),
                            "p_bh_exploratory_scen": float("nan"),
                            "p_holm_exploratory_comb": float("nan"),
                            "p_bh_exploratory_comb": float("nan"),
                        }
                    )

    def _apply_family(rows: List[Dict[str, Any]], indices: List[int], holm_col: str, bh_col: str) -> None:
        if not indices:
            return
        p_raws = [rows[idx]["p_raw"] for idx in indices]
        p_h = holm_bonferroni_adjust(p_raws)
        p_b = benjamini_hochberg_adjust(p_raws)
        for pos, idx in enumerate(indices):
            rows[idx][holm_col] = float(p_h[pos])
            rows[idx][bh_col] = float(p_b[pos])

    for mname, _ in METRICS_SPEC:
        # 2 个主要研究对象 {SNI-Multi-Dist, SNI-Set-Dist}
        idx_f2_2v = [
            i for i, r in enumerate(paired_base_rows)
            if r["metric"] == mname and r["study_role"] == "primary_confirmatory" and r["scenario"] == "pure_numeric"
        ]
        idx_f3_2v = [
            i for i, r in enumerate(paired_base_rows)
            if r["metric"] == mname and r["study_role"] == "primary_confirmatory" and r["scenario"] == "heart_mixed"
        ]
        idx_comb_2v = [
            i for i, r in enumerate(paired_base_rows)
            if r["metric"] == mname and r["study_role"] == "primary_confirmatory"
        ]
        _apply_family(paired_base_rows, idx_f2_2v, "p_holm_f2_2var", "p_bh_f2_2var")
        _apply_family(paired_base_rows, idx_f3_2v, "p_holm_f3_2var", "p_bh_f3_2var")
        _apply_family(paired_base_rows, idx_comb_2v, "p_holm_f2_f3_2var", "p_bh_f2_f3_2var")

        # 交互观察对象 {SNI-DimCap-Dist}
        idx_exp_f2 = [
            i for i, r in enumerate(paired_base_rows)
            if r["metric"] == mname and r["study_role"] == "exploratory_interaction" and r["scenario"] == "pure_numeric"
        ]
        idx_exp_f3 = [
            i for i, r in enumerate(paired_base_rows)
            if r["metric"] == mname and r["study_role"] == "exploratory_interaction" and r["scenario"] == "heart_mixed"
        ]
        idx_exp_comb = [
            i for i, r in enumerate(paired_base_rows)
            if r["metric"] == mname and r["study_role"] == "exploratory_interaction"
        ]
        _apply_family(paired_base_rows, idx_exp_f2, "p_holm_exploratory_scen", "p_bh_exploratory_scen")
        _apply_family(paired_base_rows, idx_exp_f3, "p_holm_exploratory_scen", "p_bh_exploratory_scen")
        _apply_family(paired_base_rows, idx_exp_comb, "p_holm_exploratory_comb", "p_bh_exploratory_comb")

    # =========================================================================
    # 配对统计检验：2) 主要研究对象 vs 强传统基线 {DW-kNN, kNN}
    # =========================================================================
    paired_knn_rows: List[Dict[str, Any]] = []
    for key in dataset_keys:
        info = ds_info_map[key]
        for k in k_list:
            for algo_name in ("SNI-Multi-Dist", "SNI-Set-Dist"):
                for ref_algo in ("DW-kNN", "kNN"):
                    for mname, hib in METRICS_SPEC:
                        a_scores = fold_scores[(key, k, algo_name, mname)]
                        b_scores = fold_scores[(key, k, ref_algo, mname)]
                        t_res = nadeau_bengio_corrected_t_test(a_scores, b_scores, n_splits=5)
                        ci_lo, ci_hi = nadeau_bengio_corrected_ci(a_scores, b_scores, n_splits=5, confidence=0.95)
                        paired_knn_rows.append(
                            {
                                "dataset": key,
                                "display_name": info["display_name"],
                                "scenario": info["scenario"],
                                "K": k,
                                "algo": algo_name,
                                "ref_algo": ref_algo,
                                "metric": mname,
                                "higher_is_better": hib,
                                "algo_oof_mean": repeat_means[(key, k, algo_name, mname)],
                                "ref_oof_mean": repeat_means[(key, k, ref_algo, mname)],
                                "delta_mean": float(t_res["mean_diff"]),
                                "ci95_low": float(ci_lo),
                                "ci95_high": float(ci_hi),
                                "t_stat": float(t_res["t_stat"]),
                                "p_raw": float(t_res["p_value"]),
                                "direction": _direction_label(float(t_res["mean_diff"]), hib),
                                "p_holm_f2_ref64": float("nan"),
                                "p_bh_f2_ref64": float("nan"),
                                "p_holm_f3_ref8": float("nan"),
                                "p_bh_f3_ref8": float("nan"),
                            }
                        )

    for mname, _ in METRICS_SPEC:
        _apply_family(
            paired_knn_rows,
            [i for i, r in enumerate(paired_knn_rows) if r["metric"] == mname and r["scenario"] == "pure_numeric"],
            "p_holm_f2_ref64",
            "p_bh_f2_ref64",
        )
        _apply_family(
            paired_knn_rows,
            [i for i, r in enumerate(paired_knn_rows) if r["metric"] == mname and r["scenario"] == "heart_mixed"],
            "p_holm_f3_ref8",
            "p_bh_f3_ref8",
        )

    # =========================================================================
    # 多数据集检验（仅 8 纯数值数据集，基于正态近似的 Bonferroni-Dunn 型控制算法比较）
    # =========================================================================
    pure_keys = [k for k in dataset_keys if k != "heart"]
    multi_rows: List[Dict[str, Any]] = []
    if len(pure_keys) >= 2:
        for k in k_list:
            for mname, hib in METRICS_SPEC:
                score_mat = np.array(
                    [
                        [repeat_means[(dkey, k, algo, mname)] for algo in ALL_ALGOS]
                        for dkey in pure_keys
                    ],
                    dtype=np.float64,
                )
                for ctrl_algo in ("SNI-Multi-Dist", "SNI-Set-Dist"):
                    fh = friedman_holm_posthoc(
                        score_mat,
                        algo_names=ALL_ALGOS,
                        control_algo=ctrl_algo,
                        higher_is_better=hib,
                        alpha=0.05,
                    )
                    ctrl_scores = score_mat[:, ALL_ALGOS.index(ctrl_algo)]
                    for pw in fh["pairwise"]:
                        other = pw["other_algo"]
                        other_scores = score_mat[:, ALL_ALGOS.index(other)]
                        w_raw, t_raw, l_raw = _compute_wtl_counts(ctrl_scores, other_scores, hib)
                        multi_rows.append(
                            {
                                "K": k,
                                "metric": mname,
                                "higher_is_better": hib,
                                "n_datasets": len(pure_keys),
                                "method": fh["method"],
                                "power_note": fh["power_note"],
                                "friedman_chi2": fh["friedman_stat"],
                                "friedman_p": fh["friedman_p"],
                                "iman_davenport_f": fh["iman_davenport_f"],
                                "iman_davenport_p": fh["iman_davenport_p"],
                                "omnibus_rejected": fh["omnibus_rejected"],
                                "control_algo": ctrl_algo,
                                "other_algo": other,
                                "control_avg_rank": pw["control_avg_rank"],
                                "other_avg_rank": pw["other_avg_rank"],
                                "rank_diff": pw["rank_diff"],
                                "se": fh["se"],
                                "z_stat": pw["z_stat"],
                                "p_raw": pw["p_raw"],
                                "p_holm": pw["p_holm"],
                                "posthoc_rejected": pw["rejected"],
                                "wtl_nominal": f"{w_raw}/{t_raw}/{l_raw}",
                            }
                        )

    return {
        "folds_r10_full": fold_rows,
        "oof_repeats_r10_full": oof_rows,
        "summary_r10_full": summary_rows,
        "mechanism_diagnostics_r10_full": mech_rows,
        "paired_tests_dist_vs_unweighted": paired_base_rows,
        "paired_tests_dist_vs_knn_dwknn": paired_knn_rows,
        "multidataset_bonferroni_dunn_holm": multi_rows,
    }


def _print_report(tables: Dict[str, Any], dataset_keys: Sequence[str], k_values: Sequence[int]) -> None:
    paired = tables["paired_tests_dist_vs_unweighted"]
    mech = tables["mechanism_diagnostics_r10_full"]
    summary = tables["summary_r10_full"]

    sum_map = {(r["dataset"], r["K"], r["algo"]): r for r in summary}
    pair_map = {(r["dataset"], r["K"], r["algo"], r["metric"]): r for r in paired}
    mech_map = {(r["dataset"], r["K"], r["algo"]): r for r in mech}

    print("\n" + "=" * 124)
    print("1) 主确认性指标 Accuracy: SNI-Multi-Dist vs SNI-Multi & SNI-Set-Dist vs SNI-Set (F2 m=64 / F3 m=8 / F2+F3 m=72)")
    print("=" * 124)
    print(
        f"{'Dataset':<13s} | {'Scen':<5s} | {'K':>2s} | {'Multi->M-Dist':<13s} | {'dAcc_M(pR/pSc/p72)':<22s} | "
        f"{'Set->S-Dist':<13s} | {'dAcc_S(pR/pSc/p72)':<22s} | {'DW-kNN':>6s} | {'kNN':>6s}"
    )
    for key in dataset_keys:
        for k in k_values:
            pm = pair_map[(key, k, "SNI-Multi-Dist", "accuracy")]
            ps = pair_map[(key, k, "SNI-Set-Dist", "accuracy")]
            p_sc_m = pm["p_holm_f2_2var"] if pm["scenario"] == "pure_numeric" else pm["p_holm_f3_2var"]
            p_sc_s = ps["p_holm_f2_2var"] if ps["scenario"] == "pure_numeric" else ps["p_holm_f3_2var"]
            tag = "PURE" if pm["scenario"] == "pure_numeric" else "HEART"
            m_str = f"{pm['ref_oof_mean']:5.2f}->{pm['algo_oof_mean']:5.2f}"
            s_str = f"{ps['ref_oof_mean']:5.2f}->{ps['algo_oof_mean']:5.2f}"
            dm_str = f"{pm['delta_mean']:+5.2f}({pm['p_raw']:.2f}/{p_sc_m:.2f}/{pm['p_holm_f2_f3_2var']:.2f})"
            ds_str = f"{ps['delta_mean']:+5.2f}({ps['p_raw']:.2f}/{p_sc_s:.2f}/{ps['p_holm_f2_f3_2var']:.2f})"
            dw_v = sum_map[(key, k, "DW-kNN")]["accuracy_mean"]
            kn_v = sum_map[(key, k, "kNN")]["accuracy_mean"]
            print(
                f"{key:<13s} | {tag:<5s} | {k:2d} | {m_str:<13s} | {dm_str:<22s} | "
                f"{s_str:<13s} | {ds_str:<22s} | {dw_v:6.2f} | {kn_v:6.2f}"
            )

    print("\n" + "=" * 124)
    print("2) 支持性指标 (Brier / Log-Loss) 与 交互观察对象 SNI-DimCap-Dist 摘要")
    print("=" * 124)
    print(
        f"{'Dataset':<13s} | {'K':>2s} | {'M-Dist dBrier/dLL (p72)':<28s} | "
        f"{'S-Dist dBrier/dLL (p72)':<28s} | {'DC->DC-Dist Acc (dAcc, p36)'}"
    )
    for key in dataset_keys:
        for k in k_values:
            bm = pair_map[(key, k, "SNI-Multi-Dist", "brier")]
            lm = pair_map[(key, k, "SNI-Multi-Dist", "log_loss")]
            bs = pair_map[(key, k, "SNI-Set-Dist", "brier")]
            ls = pair_map[(key, k, "SNI-Set-Dist", "log_loss")]
            ad = pair_map[(key, k, "SNI-DimCap-Dist", "accuracy")]
            m_cal = f"{bm['delta_mean']:+.4f}/{lm['delta_mean']:+.4f} ({min(bm['p_holm_f2_f3_2var'], lm['p_holm_f2_f3_2var']):.2f})"
            s_cal = f"{bs['delta_mean']:+.4f}/{ls['delta_mean']:+.4f} ({min(bs['p_holm_f2_f3_2var'], ls['p_holm_f2_f3_2var']):.2f})"
            dc_str = f"{ad['ref_oof_mean']:5.2f}->{ad['algo_oof_mean']:5.2f} ({ad['delta_mean']:+5.2f}, p36={ad['p_holm_exploratory_comb']:.2f})"
            print(f"{key:<13s} | {k:2d} | {m_cal:<28s} | {s_cal:<28s} | {dc_str}")

    print("\n" + "=" * 124)
    print("3) 机制诊断 (K=10 与 K=30): ESS_0 -> ESS_1 (Inc%/Dec%), d_bar_w0 -> d_bar_w1, MaxShare%, PredDiff%")
    print("=" * 124)
    print(
        f"{'Dataset':<13s} | {'K':>2s} | {'Algo':<14s} | {'ESS0->ESS1':<13s} | {'ESS Inc/Dec%':<13s} | "
        f"{'d_w0->d_w1':<13s} | {'Share0->1%':<13s} | {'PredDiff%'}"
    )
    for key in dataset_keys:
        for k in [x for x in (10, 30) if x in k_values]:
            for algo_name in ("SNI-Multi-Dist", "SNI-Set-Dist"):
                mr = mech_map[(key, k, algo_name)]
                ess_s = f"{mr['ess_before_mean']:4.2f}->{mr['ess_after_mean']:4.2f}"
                id_s = f"{mr['ess_increased_pct_mean']:4.1f}/{mr['ess_decreased_pct_mean']:4.1f}"
                dw_s = f"{mr['d_bar_w0_mean']:4.3f}->{mr['d_bar_w1_mean']:4.3f}"
                sh_s = f"{100*mr['max_vote_share_before_mean_mean']:4.1f}->{100*mr['max_vote_share_after_mean_mean']:4.1f}"
                print(
                    f"{key:<13s} | {k:2d} | {algo_name:<14s} | {ess_s:<13s} | {id_s:<13s} | "
                    f"{dw_s:<13s} | {sh_s:<13s} | {mr['pred_diff_rate_pct_mean']:6.2f}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2.2A-2 Sample-Level Inverse Distance Decay Ablation")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "phase2")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "phase2" / "step2_2a2_distance_decay",
    )
    parser.add_argument("--datasets", nargs="+", default=list(DAILY_DATASET_KEYS))
    parser.add_argument("--k-values", type=int, nargs="+", default=[5, 10, 20, 30])
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--tol", type=float, default=DEFAULT_SHELL_TOL)
    parser.add_argument("--log", action="store_true", help="将结果追加到 docs/auto_run_log.md")
    parser.add_argument("--note", type=str, default="", help="本次实验备注")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"[Step 2.2A-2] Running inverse distance decay (*-Dist) ablation (tol={args.tol}, K={args.k_values})...")
    tables = run_ablation(
        data_dir=args.data_dir,
        dataset_keys=args.datasets,
        k_values=args.k_values,
        repeats_limit=args.repeats,
        tol=args.tol,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        _write_csv(args.output_dir / f"{name}.csv", rows)

    elapsed = time.perf_counter() - t0
    meta = {
        "stage": "step2_2a2_inverse_distance_decay_ablation",
        "spec_version": "v1.3_final",
        "tol": float(args.tol),
        "datasets": list(args.datasets),
        "k_values": list(args.k_values),
        "repeats_limit": args.repeats,
        "elapsed_sec": round(elapsed, 3),
        "protocol": "Track B (minmax_01 + euclidean, 5x10 stratified CV seed=2026, kernel=1/d, no feature weights)",
    }
    (args.output_dir / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    _print_report(tables, args.datasets, args.k_values)
    print(f"\n[DONE] Saved 7 CSV tables + run_meta.json to {args.output_dir} in {elapsed:.2f}s.")

    if args.log:
        prim_rows = [
            r for r in tables["paired_tests_dist_vs_unweighted"]
            if r["metric"] == "accuracy" and r["study_role"] == "primary_confirmatory"
        ]
        tbl_acc = {
            "subtitle": "Step 2.2A-2 主确认性指标 Accuracy 对照 (Multi-Dist & Set-Dist, 5×10 折)",
            "headers": ["Dataset", "Scenario", "K", "Variant", "Base(%)", "Dist(%)", "Delta(%)", "p_raw", "p_Holm_Scen", "p_Holm_72"],
            "rows": [
                [
                    r["dataset"], r["scenario"], r["K"], r["algo"],
                    f"{r['ref_oof_mean']:.2f}", f"{r['algo_oof_mean']:.2f}",
                    f"{r['delta_mean']:+.2f}", f"{r['p_raw']:.4f}",
                    f"{(r['p_holm_f2_2var'] if r['scenario']=='pure_numeric' else r['p_holm_f3_2var']):.4f}",
                    f"{r['p_holm_f2_f3_2var']:.4f}",
                ]
                for r in prim_rows
            ],
        }
        p_log = log_experiment_run(
            repo_root=ROOT,
            title="Step 2.2A-2: 样本级逆距离衰减 (*-Dist) 独立消融 (9 数据集 × 4 K × 5×10 折)",
            script_name="experiments/phase2/run_step2_2a2_distance_decay.py",
            config={"datasets": len(args.datasets), "K": args.k_values, "repeats": args.repeats, "tol": args.tol, "kernel": "1/d"},
            tables=[tbl_acc],
            note=args.note,
        )
        print(f"[自动记录完成] {p_log}")


if __name__ == "__main__":
    main()