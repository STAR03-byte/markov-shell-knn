"""
Step 2.2A-1: Dimension-Capped Multiplicity (SNI-DimCap) 独立消融与分层统计检验入口。

严格遵守规范 v1.4：
- 沿用 Step 2.1 Track B 冻结协议 (minmax_01 + euclidean, 相同 5x10 折划分与 SHA-256 数据)；
- 容差锁定为 DEFAULT_SHELL_TOL = tol_base = 0.0；
- 显式不叠加逆距离衰减，不修改 src/sni/ 与 Step 2.1 既有模块；
- 8 个纯数值数据集与混合属性 Heart 严格分表与独立检验；
- 输出全部 7 类规范 CSV 至 results/phase2/step2_2a1_dimcap/：
  1. folds_r10_full.csv
  2. oof_repeats_r10_full.csv
  3. summary_r10_full.csv
  4. mechanism_diagnostics_r10_full.csv
  5. paired_tests_primary_dimcap_vs_multi.csv
  6. paired_tests_aux_dimcap_vs_others.csv
  7. multidataset_bonferroni_dunn_holm.csv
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
    summarize_vote_share_vector,
)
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

ALL_ALGOS = ("kNN", "DW-kNN", "SNI-Multi", "SNI-Set", "SNI-DimCap")
AUX_REFS = ("SNI-Set", "kNN", "DW-kNN")
METRICS_SPEC: Tuple[Tuple[str, bool], ...] = (
    ("accuracy", True),
    ("macro_f1", True),
    ("brier", False),
    ("log_loss", False),
)


def _detect_pct_scales() -> Tuple[float, float]:
    """运行时探测 metrics.py 内部 accuracy/macro_f1 是否为 [0, 1] 比例，以便统一换算为百分制展示。"""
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

    # 供配对检验使用: fold_scores[(dataset, K, algo, metric)] -> List[float] (length=50)
    fold_scores: Dict[Tuple[str, int, str, str], List[float]] = {}
    # 供多数据集检验使用: repeat_mean[(dataset, K, algo, metric)] -> float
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
            "s_slots_multi",
            "s_votes_dimcap",
            "double_slot_dims",
            "double_slot_dim_rate",
            "miss_sides",
            "miss_side_rate",
            "empty_shell",
            "max_vote_share_multi",
            "max_vote_share_dimcap",
            "max_vote_share_set",
            "top_voter_is_1nn_multi",
            "top_voter_is_1nn_dimcap",
            "shell_to_k_ratio",
            "pred_changed",
            "proba_l1_diff",
        )
        oof_mech: Dict[int, Dict[str, np.ndarray]] = {
            k: {mk: np.full((n_repeats, n_samples), np.nan, dtype=np.float64) for mk in mech_keys}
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

                clf_dc = SNIDimCapClassifier(k=k, distance_metric="euclidean", tol=tol)
                clf_dc.fit(X_tr, y_tr, n_classes=n_classes)
                proba_dc, pred_dc, s_diag = clf_dc.predict_proba_and_diag(
                    X_te, precomputed_neighbors=precomp_max
                )

                fold_algos: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
                    "kNN": base_preds["kNN"],
                    "DW-kNN": base_preds["DW-kNN"],
                    "SNI-Multi": base_preds["SNI-Multi"],
                    "SNI-Set": base_preds["SNI-Set"],
                    "SNI-DimCap": (pred_dc, proba_dc),
                }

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

                # 记录逐样本机制诊断（SNI-DimCap vs SNI-Multi）
                pred_multi, proba_multi = base_preds["SNI-Multi"]
                oof_mech[k]["s_uniq"][rep_idx, te_idx] = s_diag["s_uniq"].astype(np.float64)
                oof_mech[k]["s_slots_multi"][rep_idx, te_idx] = s_diag["s_slots_multi"].astype(np.float64)
                oof_mech[k]["s_votes_dimcap"][rep_idx, te_idx] = s_diag["s_votes_dimcap"].astype(np.float64)
                oof_mech[k]["double_slot_dims"][rep_idx, te_idx] = s_diag["double_slot_dims"].astype(np.float64)
                oof_mech[k]["double_slot_dim_rate"][rep_idx, te_idx] = (
                    s_diag["double_slot_dims"].astype(np.float64) / float(d_eff) if d_eff > 0 else np.nan
                )
                oof_mech[k]["miss_sides"][rep_idx, te_idx] = s_diag["miss_sides"].astype(np.float64)
                oof_mech[k]["miss_side_rate"][rep_idx, te_idx] = (
                    s_diag["miss_sides"].astype(np.float64) / float(2 * d_eff) if d_eff > 0 else np.nan
                )
                oof_mech[k]["empty_shell"][rep_idx, te_idx] = s_diag["empty_shell"].astype(np.float64)
                oof_mech[k]["max_vote_share_multi"][rep_idx, te_idx] = s_diag["max_vote_share_multi"]
                oof_mech[k]["max_vote_share_dimcap"][rep_idx, te_idx] = s_diag["max_vote_share_dimcap"]
                oof_mech[k]["max_vote_share_set"][rep_idx, te_idx] = s_diag["max_vote_share_set"]
                oof_mech[k]["top_voter_is_1nn_multi"][rep_idx, te_idx] = s_diag["top_voter_is_1nn_multi"]
                oof_mech[k]["top_voter_is_1nn_dimcap"][rep_idx, te_idx] = s_diag["top_voter_is_1nn_dimcap"]
                oof_mech[k]["shell_to_k_ratio"][rep_idx, te_idx] = s_diag["shell_to_k_ratio"]
                oof_mech[k]["pred_changed"][rep_idx, te_idx] = (pred_dc != pred_multi).astype(np.float64)
                oof_mech[k]["proba_l1_diff"][rep_idx, te_idx] = np.sum(
                    np.abs(proba_dc - proba_multi), axis=1
                )

        d_eff_min, d_eff_max = min(d_eff_list), max(d_eff_list)

        # OOF 重复级指标 & summary 汇总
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

            # 机制诊断汇总表（SNI-Multi vs SNI-DimCap）
            m_row: Dict[str, Any] = {
                "dataset": key,
                "display_name": ds.display_name,
                "attribute_group": ds.attribute_group,
                "scenario": scenario,
                "K": k,
                "n_repeats": n_repeats,
                "d_orig": d_orig,
                "d_eff_min": d_eff_min,
                "d_eff_max": d_eff_max,
                "tol": tol,
            }
            for mk, col_name, scale in (
                ("s_uniq", "avg_s_uniq", 1.0),
                ("s_slots_multi", "avg_s_slots_multi", 1.0),
                ("s_votes_dimcap", "avg_s_votes_dimcap", 1.0),
                ("double_slot_dims", "avg_double_slot_dims", 1.0),
                ("double_slot_dim_rate", "double_slot_dim_pct", 100.0),
                ("miss_sides", "avg_miss_sides", 1.0),
                ("miss_side_rate", "miss_side_pct", 100.0),
                ("empty_shell", "empty_shell_pct", 100.0),
                ("top_voter_is_1nn_multi", "top_voter_is_1nn_multi_pct", 100.0),
                ("top_voter_is_1nn_dimcap", "top_voter_is_1nn_dimcap_pct", 100.0),
                ("shell_to_k_ratio", "shell_to_k_ratio", 1.0),
                ("pred_changed", "pred_diff_rate_pct", 100.0),
                ("proba_l1_diff", "proba_l1_diff_mean", 1.0),
            ):
                mat = oof_mech[k][mk]
                rep_m = [
                    float(np.nanmean(mat[r])) * scale if np.any(~np.isnan(mat[r])) else float("nan")
                    for r in range(n_repeats)
                ]
                mv, sv = _mean_std(rep_m)
                m_row[f"{col_name}_mean"] = mv
                m_row[f"{col_name}_std"] = sv

            for variant in ("multi", "dimcap", "set"):
                sh_mat = oof_mech[k][f"max_vote_share_{variant}"]
                rep_sh = [summarize_vote_share_vector(sh_mat[r]) for r in range(n_repeats)]
                for skey in ("mean", "median", "p90", "pct_gt_50", "pct_gt_75"):
                    mv, sv = _mean_std([rs[skey] for rs in rep_sh])
                    m_row[f"max_vote_share_{variant}_{skey}_mean"] = mv
                    m_row[f"max_vote_share_{variant}_{skey}_std"] = sv

            m_row["delta_max_vote_share_mean"] = (
                m_row["max_vote_share_dimcap_mean_mean"] - m_row["max_vote_share_multi_mean_mean"]
            )
            m_row["delta_pct_gt_50"] = (
                m_row["max_vote_share_dimcap_pct_gt_50_mean"] - m_row["max_vote_share_multi_pct_gt_50_mean"]
            )
            mech_rows.append(m_row)

        print(f"  [OK] {key:<15s} ({scenario:<12s} | d_eff={d_eff_min}..{d_eff_max} | {time.perf_counter()-t_ds:.2f}s)")

    # =========================================================================
    # 配对统计检验：1) Primary (SNI-DimCap vs SNI-Multi)
    # =========================================================================
    primary_rows: List[Dict[str, Any]] = []
    for key in dataset_keys:
        info = ds_info_map[key]
        for k in k_list:
            for mname, hib in METRICS_SPEC:
                a_scores = fold_scores[(key, k, "SNI-DimCap", mname)]
                b_scores = fold_scores[(key, k, "SNI-Multi", mname)]
                t_res = nadeau_bengio_corrected_t_test(a_scores, b_scores, n_splits=5)
                ci_lo, ci_hi = nadeau_bengio_corrected_ci(a_scores, b_scores, n_splits=5, confidence=0.95)
                primary_rows.append(
                    {
                        "dataset": key,
                        "display_name": info["display_name"],
                        "scenario": info["scenario"],
                        "K": k,
                        "metric": mname,
                        "higher_is_better": hib,
                        "is_primary_confirmatory_metric": (mname == "accuracy"),
                        "ref_algo": "SNI-Multi",
                        "dimcap_oof_mean": repeat_means[(key, k, "SNI-DimCap", mname)],
                        "ref_oof_mean": repeat_means[(key, k, "SNI-Multi", mname)],
                        "delta_mean": float(t_res["mean_diff"]),
                        "ci95_low": float(ci_lo),
                        "ci95_high": float(ci_hi),
                        "t_stat": float(t_res["t_stat"]),
                        "p_raw": float(t_res["p_value"]),
                        "direction": _direction_label(float(t_res["mean_diff"]), hib),
                        # 占位待填充各层级多重比较校正值
                        "p_holm_f2_primary": float("nan"),
                        "p_bh_f2_primary": float("nan"),
                        "p_holm_f3_primary": float("nan"),
                        "p_bh_f3_primary": float("nan"),
                        "p_holm_f2_f3_combined": float("nan"),
                        "p_bh_f2_f3_combined": float("nan"),
                        "p_holm_f1_aux_stability": float("nan"),
                        "p_bh_f1_aux_stability": float("nan"),
                        "f1_role": "auxiliary_stability_only" if info["scenario"] == "pure_numeric" else "not_applicable",
                        "p_holm_f2_all_metrics": float("nan"),
                        "p_bh_f2_all_metrics": float("nan"),
                        "p_holm_f3_all_metrics": float("nan"),
                        "p_bh_f3_all_metrics": float("nan"),
                        "p_holm_f2_f3_all_metrics": float("nan"),
                        "p_bh_f2_f3_all_metrics": float("nan"),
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

    # 按单指标分别校正 F2-Primary (m=32), F3-Primary (m=4), F2+F3-Combined (m=36), F1-Aux (m=8)
    for mname, _ in METRICS_SPEC:
        idx_f2 = [i for i, r in enumerate(primary_rows) if r["metric"] == mname and r["scenario"] == "pure_numeric"]
        idx_f3 = [i for i, r in enumerate(primary_rows) if r["metric"] == mname and r["scenario"] == "heart_mixed"]
        idx_all = [i for i, r in enumerate(primary_rows) if r["metric"] == mname]
        _apply_family(primary_rows, idx_f2, "p_holm_f2_primary", "p_bh_f2_primary")
        _apply_family(primary_rows, idx_f3, "p_holm_f3_primary", "p_bh_f3_primary")
        _apply_family(primary_rows, idx_all, "p_holm_f2_f3_combined", "p_bh_f2_f3_combined")

        for k in k_list:
            idx_f1 = [
                i
                for i, r in enumerate(primary_rows)
                if r["metric"] == mname and r["scenario"] == "pure_numeric" and r["K"] == k
            ]
            _apply_family(primary_rows, idx_f1, "p_holm_f1_aux_stability", "p_bh_f1_aux_stability")

    # 跨 4 指标合并安全阀校正 (F2 m=128, F3 m=16, F2+F3 m=144)
    _apply_family(
        primary_rows,
        [i for i, r in enumerate(primary_rows) if r["scenario"] == "pure_numeric"],
        "p_holm_f2_all_metrics",
        "p_bh_f2_all_metrics",
    )
    _apply_family(
        primary_rows,
        [i for i, r in enumerate(primary_rows) if r["scenario"] == "heart_mixed"],
        "p_holm_f3_all_metrics",
        "p_bh_f3_all_metrics",
    )
    _apply_family(
        primary_rows,
        list(range(len(primary_rows))),
        "p_holm_f2_f3_all_metrics",
        "p_bh_f2_f3_all_metrics",
    )

    # =========================================================================
    # 配对统计检验：2) Auxiliary (SNI-DimCap vs {SNI-Set, kNN, DW-kNN}, 合并三组校正)
    # =========================================================================
    aux_rows: List[Dict[str, Any]] = []
    for key in dataset_keys:
        info = ds_info_map[key]
        for k in k_list:
            for ref_algo in AUX_REFS:
                for mname, hib in METRICS_SPEC:
                    a_scores = fold_scores[(key, k, "SNI-DimCap", mname)]
                    b_scores = fold_scores[(key, k, ref_algo, mname)]
                    t_res = nadeau_bengio_corrected_t_test(a_scores, b_scores, n_splits=5)
                    ci_lo, ci_hi = nadeau_bengio_corrected_ci(a_scores, b_scores, n_splits=5, confidence=0.95)
                    aux_rows.append(
                        {
                            "dataset": key,
                            "display_name": info["display_name"],
                            "scenario": info["scenario"],
                            "K": k,
                            "ref_algo": ref_algo,
                            "metric": mname,
                            "higher_is_better": hib,
                            "dimcap_oof_mean": repeat_means[(key, k, "SNI-DimCap", mname)],
                            "ref_oof_mean": repeat_means[(key, k, ref_algo, mname)],
                            "delta_mean": float(t_res["mean_diff"]),
                            "ci95_low": float(ci_lo),
                            "ci95_high": float(ci_hi),
                            "t_stat": float(t_res["t_stat"]),
                            "p_raw": float(t_res["p_value"]),
                            "direction": _direction_label(float(t_res["mean_diff"]), hib),
                            "p_holm_f2_aux": float("nan"),
                            "p_bh_f2_aux": float("nan"),
                            "p_holm_f3_aux": float("nan"),
                            "p_bh_f3_aux": float("nan"),
                            "p_holm_f2_aux_all_metrics": float("nan"),
                            "p_bh_f2_aux_all_metrics": float("nan"),
                            "p_holm_f3_aux_all_metrics": float("nan"),
                            "p_bh_f3_aux_all_metrics": float("nan"),
                        }
                    )

    for mname, _ in METRICS_SPEC:
        _apply_family(
            aux_rows,
            [i for i, r in enumerate(aux_rows) if r["metric"] == mname and r["scenario"] == "pure_numeric"],
            "p_holm_f2_aux",
            "p_bh_f2_aux",
        )
        _apply_family(
            aux_rows,
            [i for i, r in enumerate(aux_rows) if r["metric"] == mname and r["scenario"] == "heart_mixed"],
            "p_holm_f3_aux",
            "p_bh_f3_aux",
        )
    _apply_family(
        aux_rows,
        [i for i, r in enumerate(aux_rows) if r["scenario"] == "pure_numeric"],
        "p_holm_f2_aux_all_metrics",
        "p_bh_f2_aux_all_metrics",
    )
    _apply_family(
        aux_rows,
        [i for i, r in enumerate(aux_rows) if r["scenario"] == "heart_mixed"],
        "p_holm_f3_aux_all_metrics",
        "p_bh_f3_aux_all_metrics",
    )

    # =========================================================================
    # 多数据集检验（仅 8 个纯数值数据集，基于正态近似的 Bonferroni-Dunn 型控制算法比较）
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
                fh = friedman_holm_posthoc(
                    score_mat,
                    algo_names=ALL_ALGOS,
                    control_algo="SNI-DimCap",
                    higher_is_better=hib,
                    alpha=0.05,
                )
                ctrl_scores = score_mat[:, ALL_ALGOS.index("SNI-DimCap")]
                for pw in fh["pairwise"]:
                    other = pw["other_algo"]
                    other_scores = score_mat[:, ALL_ALGOS.index(other)]
                    w_raw, t_raw, l_raw = _compute_wtl_counts(ctrl_scores, other_scores, hib)

                    # 统计经对应 Holm 校正后在 8 数据集上的显著胜/平/负（仅供辅助对照）
                    w_sig = l_sig = 0
                    for dkey in pure_keys:
                        if other == "SNI-Multi":
                            match = [
                                r for r in primary_rows
                                if r["dataset"] == dkey and r["K"] == k and r["metric"] == mname
                            ][0]
                            p_adj = match["p_holm_f2_primary"]
                            d_dir = match["direction"]
                        else:
                            match = [
                                r for r in aux_rows
                                if r["dataset"] == dkey and r["K"] == k and r["metric"] == mname and r["ref_algo"] == other
                            ][0]
                            p_adj = match["p_holm_f2_aux"]
                            d_dir = match["direction"]
                        if np.isfinite(p_adj) and p_adj < 0.05:
                            if d_dir == "improved":
                                w_sig += 1
                            elif d_dir == "degraded":
                                l_sig += 1
                    t_sig = len(pure_keys) - w_sig - l_sig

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
                            "control_algo": "SNI-DimCap",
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
                            "wtl_holm_sig": f"{w_sig}/{t_sig}/{l_sig}",
                        }
                    )

    return {
        "folds_r10_full": fold_rows,
        "oof_repeats_r10_full": oof_rows,
        "summary_r10_full": summary_rows,
        "mechanism_diagnostics_r10_full": mech_rows,
        "paired_tests_primary_dimcap_vs_multi": primary_rows,
        "paired_tests_aux_dimcap_vs_others": aux_rows,
        "multidataset_bonferroni_dunn_holm": multi_rows,
    }


def _print_report(tables: Dict[str, Any], dataset_keys: Sequence[str], k_values: Sequence[int]) -> None:
    primary = tables["paired_tests_primary_dimcap_vs_multi"]
    mech = tables["mechanism_diagnostics_r10_full"]
    summary = tables["summary_r10_full"]
    multi = tables["multidataset_bonferroni_dunn_holm"]

    sum_map = {(r["dataset"], r["K"], r["algo"]): r for r in summary}
    prim_map = {(r["dataset"], r["K"], r["metric"]): r for r in primary}
    mech_map = {(r["dataset"], r["K"]): r for r in mech}

    print("\n" + "=" * 118)
    print("1) 主确认性指标 Accuracy 对照与 F2-Primary (m=32) / F3-Primary (m=4) / F2+F3 (m=36) 校正检验")
    print("=" * 118)
    print(
        f"{'Dataset':<14s} | {'Scen':<6s} | {'K':>2s} | {'SNI-Multi':<11s} | {'SNI-DimCap':<11s} | "
        f"{'SNI-Set':<11s} | {'kNN':<11s} | {'Delta':>7s} | {'95% CI':<17s} | {'p_raw':>7s} | {'p_Holm':>7s} | {'p_H36':>7s}"
    )
    for key in dataset_keys:
        for k in k_values:
            pr = prim_map[(key, k, "accuracy")]
            sm = sum_map[(key, k, "SNI-Multi")]
            sd = sum_map[(key, k, "SNI-DimCap")]
            ss = sum_map[(key, k, "SNI-Set")]
            sk = sum_map[(key, k, "kNN")]
            p_scen = pr["p_holm_f2_primary"] if pr["scenario"] == "pure_numeric" else pr["p_holm_f3_primary"]
            tag = "PURE" if pr["scenario"] == "pure_numeric" else "HEART"
            ci_str = f"[{pr['ci95_low']:+6.2f},{pr['ci95_high']:+6.2f}]"
            print(
                f"{key:<14s} | {tag:<6s} | {k:2d} | "
                f"{sm['accuracy_mean']:5.2f}±{sm['accuracy_std']:4.2f} | "
                f"{sd['accuracy_mean']:5.2f}±{sd['accuracy_std']:4.2f} | "
                f"{ss['accuracy_mean']:5.2f}±{ss['accuracy_std']:4.2f} | "
                f"{sk['accuracy_mean']:5.2f}±{sk['accuracy_std']:4.2f} | "
                f"{pr['delta_mean']:+7.2f} | {ci_str:<17s} | "
                f"{pr['p_raw']:7.4f} | {p_scen:7.4f} | {pr['p_holm_f2_f3_combined']:7.4f}"
            )

    print("\n" + "=" * 118)
    print("2) 支持性指标 (Macro-F1 / Brier / Log-Loss) 的 SNI-DimCap vs SNI-Multi 差值与单指标 Holm 校正 p 值")
    print("=" * 118)
    print(
        f"{'Dataset':<14s} | {'K':>2s} | {'dF1(p_raw/p_H)':<22s} | "
        f"{'dBrier(p_raw/p_H)':<24s} | {'dLogLoss(p_raw/p_H)':<24s}"
    )
    for key in dataset_keys:
        for k in k_values:
            rf = prim_map[(key, k, "macro_f1")]
            rb = prim_map[(key, k, "brier")]
            rl = prim_map[(key, k, "log_loss")]
            pf = rf["p_holm_f2_primary"] if rf["scenario"] == "pure_numeric" else rf["p_holm_f3_primary"]
            pb = rb["p_holm_f2_primary"] if rb["scenario"] == "pure_numeric" else rb["p_holm_f3_primary"]
            pl = rl["p_holm_f2_primary"] if rl["scenario"] == "pure_numeric" else rl["p_holm_f3_primary"]
            print(
                f"{key:<14s} | {k:2d} | "
                f"{rf['delta_mean']:+6.2f} ({rf['p_raw']:.3f}/{pf:.3f}) | "
                f"{rb['delta_mean']:+7.4f} ({rb['p_raw']:.3f}/{pb:.3f}) | "
                f"{rl['delta_mean']:+7.4f} ({rl['p_raw']:.3f}/{pl:.3f})"
            )

    print("\n" + "=" * 118)
    print("3) 机制诊断总表 (9 数据集 × 4 K): 双槽维占比、总票缩减、逐样本最大票权均值 / >50% 占比、预测变动率")
    print("=" * 118)
    print(
        f"{'Dataset':<14s} | {'K':>2s} | {'DblDim%':>7s} | {'Z_mul->Z_dc':<13s} | "
        f"{'ShareMul->DC%':<15s} | {'>50% Mul->DC%':<15s} | {'Top1NN M->DC%':<15s} | {'PredDiff%':>9s}"
    )
    for key in dataset_keys:
        for k in k_values:
            mr = mech_map[(key, k)]
            z_str = f"{mr['avg_s_slots_multi_mean']:5.1f}->{mr['avg_s_votes_dimcap_mean']:5.1f}"
            sh_str = f"{100*mr['max_vote_share_multi_mean_mean']:5.1f}->{100*mr['max_vote_share_dimcap_mean_mean']:5.1f}"
            g50_str = f"{100*mr['max_vote_share_multi_pct_gt_50_mean']:5.1f}->{100*mr['max_vote_share_dimcap_pct_gt_50_mean']:5.1f}"
            t1_str = f"{mr['top_voter_is_1nn_multi_pct_mean']:5.1f}->{mr['top_voter_is_1nn_dimcap_pct_mean']:5.1f}"
            print(
                f"{key:<14s} | {k:2d} | {mr['double_slot_dim_pct_mean']:7.2f} | {z_str:<13s} | "
                f"{sh_str:<15s} | {g50_str:<15s} | {t1_str:<15s} | {mr['pred_diff_rate_pct_mean']:9.2f}"
            )

    if multi:
        print("\n" + "=" * 118)
        print("4) 8 纯数值数据集跨数据集辅助分析 (Friedman + Iman-Davenport + 正态近似 Bonferroni-Dunn-Holm, 低功效辅助)")
        print("=" * 118)
        print(
            f"{'K':>2s} | {'Metric':<9s} | {'F_F':>6s} | {'p_F':>7s} | {'Omni':<5s} | "
            f"{'OtherAlgo':<10s} | {'Rk_DC':>5s} | {'Rk_Ot':>5s} | {'z':>6s} | {'p_Holm':>7s} | {'W/T/L(Nom)':<10s} | {'W/T/L(H)'}"
        )
        for r in multi:
            if r["metric"] != "accuracy" and r["other_algo"] != "SNI-Multi":
                continue
            print(
                f"{r['K']:2d} | {r['metric']:<9s} | {r['iman_davenport_f']:6.2f} | {r['iman_davenport_p']:7.4f} | "
                f"{str(r['omnibus_rejected']):<5s} | {r['other_algo']:<10s} | "
                f"{r['control_avg_rank']:5.2f} | {r['other_avg_rank']:5.2f} | {r['z_stat']:+6.2f} | "
                f"{r['p_holm']:7.4f} | {r['wtl_nominal']:<10s} | {r['wtl_holm_sig']}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2.2A-1 SNI-DimCap Independent Ablation")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "phase2")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "phase2" / "step2_2a1_dimcap",
    )
    parser.add_argument("--datasets", nargs="+", default=list(DAILY_DATASET_KEYS))
    parser.add_argument("--k-values", type=int, nargs="+", default=[5, 10, 20, 30])
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--tol", type=float, default=DEFAULT_SHELL_TOL)
    parser.add_argument("--log", action="store_true", help="将结果追加到 docs/auto_run_log.md")
    parser.add_argument("--note", type=str, default="", help="本次实验备注")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"[Step 2.2A-1] Running SNI-DimCap independent ablation (tol={args.tol}, K={args.k_values})...")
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
        "stage": "step2_2a1_sni_dimcap_ablation",
        "tol": float(args.tol),
        "datasets": list(args.datasets),
        "k_values": list(args.k_values),
        "repeats_limit": args.repeats,
        "elapsed_sec": round(elapsed, 3),
        "protocol": "Track B (minmax_01 + euclidean, 5x10 stratified CV seed=2026, no distance decay)",
    }
    (args.output_dir / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    _print_report(tables, args.datasets, args.k_values)
    print(f"\n[DONE] Saved 7 CSV tables + run_meta.json to {args.output_dir} in {elapsed:.2f}s.")
    if args.log:
        prim_acc = [r for r in tables["paired_tests_primary_dimcap_vs_multi"] if r["metric"] == "accuracy"]
        tbl_acc = {
            "subtitle": "SNI-DimCap vs SNI-Multi 主指标 Accuracy 对照",
            "headers": ["Dataset", "Scenario", "K", "SNI-Multi(%)", "SNI-DimCap(%)", "Delta(%)", "p_raw", "p_Holm"],
            "rows": [
                [r["dataset"], r["scenario"], r["K"], f"{r['ref_oof_mean']:.2f}", f"{r['dimcap_oof_mean']:.2f}",
                 f"{r['delta_mean']:+.2f}", f"{r['p_raw']:.4f}",
                 f"{(r['p_holm_f2_primary'] if r['scenario']=='pure_numeric' else r['p_holm_f3_primary']):.4f}"]
                for r in prim_acc
            ],
        }
        p_log = log_experiment_run(
            repo_root=ROOT,
            title="Step 2.2A-1: SNI-DimCap 独立消融",
            script_name="experiments/phase2/run_step2_2a1_dimcap.py",
            config={"datasets": len(args.datasets), "K": args.k_values, "repeats": args.repeats, "tol": args.tol},
            tables=[tbl_acc],
            note=args.note,
        )
        print(f"[自动记录完成] {p_log}")


if __name__ == "__main__":
    main()