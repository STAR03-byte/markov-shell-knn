"""Step 2.2C-Proto (v0.4 Final): Chained Sequential Attribute Filtering Experiment Runner.

Executes the strictly isolated exploratory prototype:
1. Core F2 evaluation (8 pure-numeric datasets, frozen 5x10 stratified CV, Track B):
   - 6 valid (selector, tie_policy, schedule) configs x 7 (K, k_min) pairs x 7 unique feature orders;
   - Same-fold frozen baselines (kNN, DW-kNN, SNI-Multi, SNI-Set) for K in {5, 10, 20, 30};
   - Per-sample SizeMatched-kNN control with repeat-paired delta statistics (Delta_r = Chained_r - SizeMatched_r);
   - Complete structural diagnostics, step shrinkage profiles, and strictly paired order-sensitivity (21 pairs).
2. Low-cost boundary observation (Heart Statlog, strictly separate single config):
   - Locked to K=20, k_min=5, nearest_1d, tie_cut, fixed_half, orig order on frozen 50 folds;
   - Includes SizeMatched-kNN paired comparison, same-fold baselines, 1-NN agreement rate, and metric limitation note.
3. Reproducibility metadata (run_meta.json):
   - Records Python & NumPy versions, SHA-256 dataset/split hashes, verified collision-free dataset sub-seeds,
     and exact generated feature permutations.

Does NOT modify src/sni/ or any frozen Step 2.1 module.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from msni import baselines, chained_filter as cf, datasets, metrics, preprocessing, splits


BASELINE_ALGOS: Tuple[str, ...] = ("kNN", "DW-kNN", "SNI-Multi", "SNI-Set")
BASELINE_KS: Tuple[int, ...] = (5, 10, 20, 30)
METRIC_KEYS: Tuple[str, ...] = ("accuracy", "macro_f1", "brier", "log_loss")


def _compute_metrics_dict(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray) -> Dict[str, float]:
    """Compute all 4 frozen Step 2.1 classification metrics directly via frozen functions."""
    return {
        "accuracy": float(metrics.compute_accuracy(y_true, y_pred)),
        "macro_f1": float(metrics.compute_macro_f1(y_true, y_pred)),
        "brier": float(metrics.compute_multiclass_brier(y_true, proba)),
        "log_loss": float(metrics.compute_clipped_log_loss(y_true, proba, eps=1e-6)),
    }


def _mean_std(vals: Sequence[float] | np.ndarray) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    ddof = 1 if arr.size > 1 else 0
    return float(np.mean(arr)), float(np.std(arr, ddof=ddof))


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _config_id(selector: str, tie_policy: str, schedule: str) -> str:
    return f"{selector}__{tie_policy}__{schedule}"


def run_core_f2_dataset(
    ds_key: str,
    data_dir: Path,
    repeats_limit: int | None = None,
) -> Dict[str, Any]:
    """Run full Step 2.2C-Proto matrix on one pure-numeric F2 dataset."""
    t_ds = time.perf_counter()
    ds = datasets.load_verified_dataset(ds_key, data_dir)
    fold_assignment, split_meta = splits.load_verified_splits(ds_key, data_dir)
    n_samples = ds.X.shape[0]
    n_classes = len(ds.class_names)
    n_repeats_total = fold_assignment.shape[0]
    n_repeats = n_repeats_total if repeats_limit is None else min(int(repeats_limit), n_repeats_total)

    # Check d_eff on fold 0 to generate shared 7 unique orders (assert constant d_eff across folds)
    _, _, _, tr0, te0 = next(splits.iter_folds(fold_assignment, repeats_limit=1))
    X_tr0, _, _ = preprocessing.preprocess_fold(
        ds.X[tr0], ds.X[te0], norm_mode="minmax_01", drop_zero_variance=True
    )
    d_eff_ref = int(X_tr0.shape[1])
    orders_dict = cf.generate_unique_feature_orders(ds_key, d_eff_ref, base_seed=cf.BASE_SEED)
    order_names = list(cf.ORDER_NAMES)
    order_arrays = [orders_dict[name] for name in order_names]
    n_orders = len(order_names)

    # Pre-allocate OOF storage for frozen baselines
    base_oof_pred: Dict[Tuple[int, str], np.ndarray] = {}
    base_oof_proba: Dict[Tuple[int, str], np.ndarray] = {}
    for k_b in BASELINE_KS:
        for algo in BASELINE_ALGOS:
            base_oof_pred[(k_b, algo)] = np.empty((n_repeats, n_samples), dtype=np.int64)
            base_oof_proba[(k_b, algo)] = np.empty((n_repeats, n_samples, n_classes), dtype=np.float64)

    # Pre-allocate OOF storage & accumulators for chained filter & SizeMatched-kNN
    chained_oof_pred: Dict[Tuple[str, int, int], np.ndarray] = {}
    chained_oof_proba: Dict[Tuple[str, int, int], np.ndarray] = {}
    matched_oof_pred: Dict[Tuple[str, int, int], np.ndarray] = {}
    matched_oof_proba: Dict[Tuple[str, int, int], np.ndarray] = {}

    diag_acc: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    pair_jacc_list: Dict[Tuple[str, int, int], List[np.ndarray]] = {}
    pair_flip_list: Dict[Tuple[str, int, int], List[np.ndarray]] = {}
    step_r_buckets: Dict[Tuple[str, int, int], List[List[np.ndarray]]] = {}

    for sel, tp, sch in cf.VALID_CONFIGS:
        cid = _config_id(sel, tp, sch)
        for k_val, k_min in cf.K_KMIN_GRID:
            key = (cid, k_val, k_min)
            chained_oof_pred[key] = np.empty((n_orders, n_repeats, n_samples), dtype=np.int64)
            chained_oof_proba[key] = np.empty((n_orders, n_repeats, n_samples, n_classes), dtype=np.float64)
            matched_oof_pred[key] = np.empty((n_orders, n_repeats, n_samples), dtype=np.int64)
            matched_oof_proba[key] = np.empty((n_orders, n_repeats, n_samples, n_classes), dtype=np.float64)

            diag_acc[key] = {
                "final_sizes": [],
                "retention_ratios": [],
                "stop_depths": [],
                "stop_depth_ratios": [],
                "early_stop": [],
                "r1_vals": [],
                "total_steps": 0,
                "sum_step_r": 0.0,
                "side_absent_steps": 0,
                "ceiling_plateau_steps": 0,
                "tie_expand_steps": 0 if (sel == "nearest_1d" and tp == "tie_keep") else None,
                "tie_skip_steps": 0 if (sel == "nearest_1d" and tp == "tie_keep") else None,
                "uni_miss_steps": 0 if (sel == "bilateral_balanced") else None,
            }
            pair_jacc_list[key] = []
            pair_flip_list[key] = []
            step_r_buckets[key] = [[] for _ in range(d_eff_ref)]

    # Main 5x10-fold loop: preprocess & compute K=30 neighbors ONCE per fold
    max_k = max(BASELINE_KS)
    for _, rep_idx, _, tr_idx, te_idx in splits.iter_folds(fold_assignment, repeats_limit=n_repeats):
        X_tr, X_te, _ = preprocessing.preprocess_fold(
            ds.X[tr_idx], ds.X[te_idx], norm_mode="minmax_01", drop_zero_variance=True
        )
        y_tr = ds.y[tr_idx]
        if X_tr.shape[1] != d_eff_ref:
            raise RuntimeError(
                f"Dataset {ds_key} changed d_eff from {d_eff_ref} to {X_tr.shape[1]} across folds!"
            )

        cand_idx_max, cand_dists_max = baselines.find_exact_k_neighbors(
            X_tr, X_te, k=max_k, metric="euclidean"
        )
        cand_diffs_max = X_tr[cand_idx_max] - X_te[:, None, :]

        # 1) Frozen baselines for K in {5, 10, 20, 30}
        for k_b in BASELINE_KS:
            preds_b, _ = baselines.evaluate_baselines_on_fold(
                X_tr,
                y_tr,
                X_te,
                n_classes=n_classes,
                k=k_b,
                distance_metric="euclidean",
                include_dw_knn=True,
                precomputed_neighbors=(cand_idx_max, cand_dists_max),
            )
            for algo in BASELINE_ALGOS:
                yp, pb = preds_b[algo]
                base_oof_pred[(k_b, algo)][rep_idx, te_idx] = yp
                base_oof_proba[(k_b, algo)][rep_idx, te_idx] = pb

        # 2) Chained filter + SizeMatched-kNN across 6 configs x 7 (K, k_min) x 7 orders
        for sel, tp, sch in cf.VALID_CONFIGS:
            cid = _config_id(sel, tp, sch)
            for k_val, k_min in cf.K_KMIN_GRID:
                key = (cid, k_val, k_min)
                acc = diag_acc[key]
                buckets = step_r_buckets[key]
                fold_masks: List[np.ndarray] = []
                fold_preds: List[np.ndarray] = []

                for oi, feat_ord in enumerate(order_arrays):
                    res = cf.run_chained_filter_fold(
                        X_train=X_tr,
                        y_train=y_tr,
                        X_query=X_te,
                        n_classes=n_classes,
                        k=k_val,
                        k_min=k_min,
                        feature_order=feat_ord,
                        selector=sel,
                        tie_policy=tp,
                        schedule=sch,
                        precomputed_neighbors=(cand_idx_max, cand_dists_max),
                        precomputed_cand_diffs=cand_diffs_max,
                        return_trace=False,
                    )
                    chained_oof_pred[key][oi, rep_idx, te_idx] = res.y_pred
                    chained_oof_proba[key][oi, rep_idx, te_idx] = res.proba
                    matched_oof_pred[key][oi, rep_idx, te_idx] = res.size_matched_y_pred
                    matched_oof_proba[key][oi, rep_idx, te_idx] = res.size_matched_proba

                    fold_masks.append(res.active_mask)
                    fold_preds.append(res.y_pred)

                    # Diagnostics accumulation
                    acc["final_sizes"].append(res.final_sizes)
                    acc["retention_ratios"].append(res.retention_ratios)
                    acc["stop_depths"].append(res.stop_depths)
                    acc["stop_depth_ratios"].append(res.stop_depth_ratios)
                    acc["early_stop"].append(res.early_stop)
                    acc["total_steps"] += int(np.sum(res.stop_depths))
                    acc["side_absent_steps"] += int(np.sum(res.side_absent_steps))
                    acc["ceiling_plateau_steps"] += int(np.sum(res.ceiling_plateau_steps))
                    if acc["tie_expand_steps"] is not None and res.tie_expand_steps is not None:
                        acc["tie_expand_steps"] += int(np.sum(res.tie_expand_steps))
                    if acc["tie_skip_steps"] is not None and res.tie_skip_steps is not None:
                        acc["tie_skip_steps"] += int(np.sum(res.tie_skip_steps))
                    if acc["uni_miss_steps"] is not None and res.uni_miss_steps is not None:
                        acc["uni_miss_steps"] += int(np.sum(res.uni_miss_steps))

                    if res.step_shrink_rates.shape[1] > 0:
                        r1 = res.step_shrink_rates[:, 0]
                        acc["r1_vals"].append(r1[~np.isnan(r1)])
                        valid_r = res.step_shrink_rates[~np.isnan(res.step_shrink_rates)]
                        acc["sum_step_r"] += float(np.sum(valid_r))
                        for t_idx in range(res.step_shrink_rates.shape[1]):
                            col = res.step_shrink_rates[:, t_idx]
                            valid_col = col[~np.isnan(col)]
                            if valid_col.size > 0:
                                buckets[t_idx].append(valid_col)

                # Strictly paired same-fold, same-sample Jaccard & Flip across 21 order pairs
                j_fold, f_fold = cf.compute_fold_order_pair_arrays(fold_masks, fold_preds)
                pair_jacc_list[key].append(j_fold)
                pair_flip_list[key].append(f_fold)

    # -----------------------------------------------------------------------
    # Assemble Output Rows for this Dataset
    # -----------------------------------------------------------------------
    perf_rows: List[Dict[str, Any]] = []
    sm_rows: List[Dict[str, Any]] = []
    diag_rows: List[Dict[str, Any]] = []
    order_sens_rows: List[Dict[str, Any]] = []
    step_profile_rows: List[Dict[str, Any]] = []

    y_true = ds.y

    # 1) Frozen baseline performance rows
    for k_b in BASELINE_KS:
        for algo in BASELINE_ALGOS:
            rep_metrics = [
                _compute_metrics_dict(
                    y_true,
                    base_oof_pred[(k_b, algo)][r],
                    base_oof_proba[(k_b, algo)][r],
                )
                for r in range(n_repeats)
            ]
            row: Dict[str, Any] = {
                "dataset": ds_key,
                "display_name": ds.display_name,
                "d_eff": d_eff_ref,
                "method_type": "baseline_frozen",
                "algo": algo,
                "selector": "",
                "tie_policy": "",
                "schedule": "",
                "K": k_b,
                "k_min": "",
                "order_name": "baseline",
                "n_repeats": n_repeats,
            }
            for mk in METRIC_KEYS:
                m_val, s_val = _mean_std([rm[mk] for rm in rep_metrics])
                row[f"{mk}_mean"] = m_val
                row[f"{mk}_std"] = s_val
            perf_rows.append(row)

    # 2) Chained filter, SizeMatched-kNN paired comparison, diagnostics, order sensitivity, shrink profile
    for sel, tp, sch in cf.VALID_CONFIGS:
        cid = _config_id(sel, tp, sch)
        for k_val, k_min in cf.K_KMIN_GRID:
            key = (cid, k_val, k_min)
            order_acc_means: List[float] = []

            for oi, ord_name in enumerate(order_names):
                ch_rep = [
                    _compute_metrics_dict(
                        y_true,
                        chained_oof_pred[key][oi, r],
                        chained_oof_proba[key][oi, r],
                    )
                    for r in range(n_repeats)
                ]
                sm_rep = [
                    _compute_metrics_dict(
                        y_true,
                        matched_oof_pred[key][oi, r],
                        matched_oof_proba[key][oi, r],
                    )
                    for r in range(n_repeats)
                ]

                ch_row: Dict[str, Any] = {
                    "dataset": ds_key,
                    "display_name": ds.display_name,
                    "d_eff": d_eff_ref,
                    "method_type": "chained",
                    "algo": cid,
                    "selector": sel,
                    "tie_policy": tp,
                    "schedule": sch,
                    "K": k_val,
                    "k_min": k_min,
                    "order_name": ord_name,
                    "n_repeats": n_repeats,
                }
                for mk in METRIC_KEYS:
                    m_val, s_val = _mean_std([rm[mk] for rm in ch_rep])
                    ch_row[f"{mk}_mean"] = m_val
                    ch_row[f"{mk}_std"] = s_val
                order_acc_means.append(ch_row["accuracy_mean"])
                perf_rows.append(ch_row)

                # Paired Chained vs SizeMatched-kNN comparison row (Delta_r = Chained_r - SizeMatched_r)
                sm_row: Dict[str, Any] = {
                    "dataset": ds_key,
                    "display_name": ds.display_name,
                    "d_eff": d_eff_ref,
                    "algo": cid,
                    "selector": sel,
                    "tie_policy": tp,
                    "schedule": sch,
                    "K": k_val,
                    "k_min": k_min,
                    "order_name": ord_name,
                    "n_repeats": n_repeats,
                }
                for mk in METRIC_KEYS:
                    ch_vals = [rm[mk] for rm in ch_rep]
                    sm_vals = [rm[mk] for rm in sm_rep]
                    cm, cs = _mean_std(ch_vals)
                    mm, ms = _mean_std(sm_vals)
                    delta = cf.compute_paired_repeat_delta(ch_vals, sm_vals)
                    sm_row[f"chained_{mk}_mean"] = cm
                    sm_row[f"chained_{mk}_std"] = cs
                    sm_row[f"matched_{mk}_mean"] = mm
                    sm_row[f"matched_{mk}_std"] = ms
                    sm_row[f"delta_{mk}_mean"] = delta["delta_mean"]
                    sm_row[f"delta_{mk}_std"] = delta["delta_std"]
                sm_rows.append(sm_row)

            # Structural diagnostics (pooled over all 7 orders x n_repeats OOF samples)
            acc = diag_acc[key]
            all_fs = np.concatenate(acc["final_sizes"])
            all_rho = np.concatenate(acc["retention_ratios"])
            all_sd = np.concatenate(acc["stop_depths"])
            all_sdr = np.concatenate(acc["stop_depth_ratios"])
            all_es = np.concatenate(acc["early_stop"])
            all_r1 = np.concatenate(acc["r1_vals"]) if acc["r1_vals"] else np.array([np.nan])

            fs_sum = cf.compute_final_size_summary(all_fs)
            rho_q1, rho_med, rho_q3 = np.percentile(all_rho, [25.0, 50.0, 75.0])
            tot_steps = acc["total_steps"]
            denom = float(tot_steps) if tot_steps > 0 else np.nan

            diag_rows.append({
                "dataset": ds_key,
                "display_name": ds.display_name,
                "d_eff": d_eff_ref,
                "algo": cid,
                "selector": sel,
                "tie_policy": tp,
                "schedule": sch,
                "K": k_val,
                "k_min": k_min,
                "n_oof_total_x_orders": int(all_fs.size),
                "total_executed_steps": int(tot_steps),
                "final_size_min": fs_sum["min"],
                "final_size_q1": fs_sum["q1"],
                "final_size_median": fs_sum["median"],
                "final_size_q3": fs_sum["q3"],
                "final_size_max": fs_sum["max"],
                "final_size_mean": fs_sum["mean"],
                "rho_mean": float(np.mean(all_rho)),
                "rho_q1": float(rho_q1),
                "rho_median": float(rho_med),
                "rho_q3": float(rho_q3),
                "mean_step_shrink_rate": float(acc["sum_step_r"] / denom) if tot_steps > 0 else np.nan,
                "mean_r1": float(np.mean(all_r1)),
                "avg_stop_depth": float(np.mean(all_sd)),
                "stop_depth_ratio": float(np.mean(all_sdr)),
                "early_stop_pct": 100.0 * float(np.mean(all_es)),
                "side_absent_pct": 100.0 * float(acc["side_absent_steps"] / denom) if tot_steps > 0 else np.nan,
                "ceiling_plateau_pct": 100.0 * float(acc["ceiling_plateau_steps"] / denom) if tot_steps > 0 else np.nan,
                "tie_expand_pct": (
                    100.0 * float(acc["tie_expand_steps"] / denom)
                    if (acc["tie_expand_steps"] is not None and tot_steps > 0)
                    else np.nan
                ),
                "tie_skip_pct": (
                    100.0 * float(acc["tie_skip_steps"] / denom)
                    if (acc["tie_skip_steps"] is not None and tot_steps > 0)
                    else np.nan
                ),
                "uni_miss_step_pct": (
                    100.0 * float(acc["uni_miss_steps"] / denom)
                    if (acc["uni_miss_steps"] is not None and tot_steps > 0)
                    else np.nan
                ),
            })

            # Order sensitivity (strictly paired 21 pairs across all OOF samples)
            all_jacc = np.concatenate(pair_jacc_list[key], axis=1)
            all_flip = np.concatenate(pair_flip_list[key], axis=1)
            os_sum = cf.summarize_order_sensitivity(all_jacc, all_flip, order_acc_means)
            order_sens_rows.append({
                "dataset": ds_key,
                "display_name": ds.display_name,
                "d_eff": d_eff_ref,
                "algo": cid,
                "selector": sel,
                "tie_policy": tp,
                "schedule": sch,
                "K": k_val,
                "k_min": k_min,
                "n_pairs": int(all_jacc.shape[0]),
                "n_oof_samples": int(all_jacc.shape[1]),
                "jaccard_mean": os_sum["jaccard_mean"],
                "jaccard_min": os_sum["jaccard_min"],
                "jaccard_std": os_sum["jaccard_std"],
                "pair_jaccard_mean": os_sum["pair_jaccard_mean"],
                "pair_jaccard_min": os_sum["pair_jaccard_min"],
                "pair_jaccard_std": os_sum["pair_jaccard_std"],
                "flip_mean_pct": 100.0 * os_sum["flip_mean"],
                "flip_max_pct": 100.0 * os_sum["flip_max"],
                "acc_order_range_pct": os_sum["acc_order_range"],
                "acc_order_std_pct": os_sum["acc_order_std"],
                "acc_7order_mean_pct": float(np.mean(order_acc_means)),
            })

            # Step shrinkage profile by depth t
            buckets = step_r_buckets[key]
            for t_idx, chunks in enumerate(buckets):
                if not chunks:
                    continue
                vals_t = np.concatenate(chunks)
                q25, med, q75 = np.percentile(vals_t, [25.0, 50.0, 75.0])
                step_profile_rows.append({
                    "dataset": ds_key,
                    "d_eff": d_eff_ref,
                    "algo": cid,
                    "selector": sel,
                    "tie_policy": tp,
                    "schedule": sch,
                    "K": k_val,
                    "k_min": k_min,
                    "step_t": t_idx + 1,
                    "n_active_obs": int(vals_t.size),
                    "mean_R_t": float(np.mean(vals_t)),
                    "std_R_t": float(np.std(vals_t, ddof=1 if vals_t.size > 1 else 0)),
                    "q25_R_t": float(q25),
                    "median_R_t": float(med),
                    "q75_R_t": float(q75),
                })

    elapsed = time.perf_counter() - t_ds
    return {
        "dataset": ds_key,
        "display_name": ds.display_name,
        "d_eff": d_eff_ref,
        "n_samples": n_samples,
        "n_classes": n_classes,
        "data_sha256": ds.metadata.get("file_sha256", ""),
        "split_sha256": split_meta.get("split_sha256", split_meta.get("file_sha256", "")),
        "orders": {k: v.tolist() for k, v in orders_dict.items()},
        "elapsed_sec": elapsed,
        "perf_rows": perf_rows,
        "sm_rows": sm_rows,
        "diag_rows": diag_rows,
        "order_sens_rows": order_sens_rows,
        "step_profile_rows": step_profile_rows,
    }


def run_heart_boundary_observation(
    data_dir: Path,
    repeats_limit: int | None = None,
) -> Dict[str, Any]:
    """Run strictly low-cost single-config boundary observation on Heart (Statlog)."""
    t0 = time.perf_counter()
    cfg = cf.HEART_BOUNDARY_CONFIG
    ds = datasets.load_verified_dataset(cfg["dataset"], data_dir)
    fold_assignment, split_meta = splits.load_verified_splits(cfg["dataset"], data_dir)
    n_samples = ds.X.shape[0]
    n_classes = len(ds.class_names)
    n_repeats_total = fold_assignment.shape[0]
    n_repeats = n_repeats_total if repeats_limit is None else min(int(repeats_limit), n_repeats_total)

    k_val = int(cfg["k"])
    k_min = int(cfg["k_min"])
    sel = str(cfg["selector"])
    tp = str(cfg["tie_policy"])
    sch = str(cfg["schedule"])

    oof_ch_pred = np.empty((n_repeats, n_samples), dtype=np.int64)
    oof_ch_proba = np.empty((n_repeats, n_samples, n_classes), dtype=np.float64)
    oof_sm_pred = np.empty((n_repeats, n_samples), dtype=np.int64)
    oof_sm_proba = np.empty((n_repeats, n_samples, n_classes), dtype=np.float64)
    oof_1nn_pred = np.empty((n_repeats, n_samples), dtype=np.int64)
    oof_1nn_proba = np.empty((n_repeats, n_samples, n_classes), dtype=np.float64)

    base_oof_pred = {a: np.empty((n_repeats, n_samples), dtype=np.int64) for a in BASELINE_ALGOS}
    base_oof_proba = {
        a: np.empty((n_repeats, n_samples, n_classes), dtype=np.float64) for a in BASELINE_ALGOS
    }

    fs_list: List[np.ndarray] = []
    rho_list: List[np.ndarray] = []
    sd_list: List[np.ndarray] = []
    es_list: List[np.ndarray] = []
    side_abs_total = 0
    steps_total = 0
    d_eff_ref = 0

    for _, rep_idx, _, tr_idx, te_idx in splits.iter_folds(fold_assignment, repeats_limit=n_repeats):
        X_tr, X_te, _ = preprocessing.preprocess_fold(
            ds.X[tr_idx], ds.X[te_idx], norm_mode="minmax_01", drop_zero_variance=True
        )
        y_tr = ds.y[tr_idx]
        d_eff_ref = int(X_tr.shape[1])
        orig_order = np.arange(d_eff_ref, dtype=np.int64)

        cand_idx, cand_dists = baselines.find_exact_k_neighbors(
            X_tr, X_te, k=k_val, metric="euclidean"
        )
        # 1-NN reference
        p1_dict, _ = baselines.evaluate_baselines_on_fold(
            X_tr, y_tr, X_te, n_classes=n_classes, k=1,
            distance_metric="euclidean", include_dw_knn=False,
            precomputed_neighbors=(cand_idx, cand_dists),
        )
        oof_1nn_pred[rep_idx, te_idx] = p1_dict["kNN"][0]
        oof_1nn_proba[rep_idx, te_idx] = p1_dict["kNN"][1]

        # Same-fold K=20 baselines
        pb_dict, _ = baselines.evaluate_baselines_on_fold(
            X_tr, y_tr, X_te, n_classes=n_classes, k=k_val,
            distance_metric="euclidean", include_dw_knn=True,
            precomputed_neighbors=(cand_idx, cand_dists),
        )
        for a in BASELINE_ALGOS:
            base_oof_pred[a][rep_idx, te_idx] = pb_dict[a][0]
            base_oof_proba[a][rep_idx, te_idx] = pb_dict[a][1]

        # Single locked chained config
        res = cf.run_chained_filter_fold(
            X_train=X_tr, y_train=y_tr, X_query=X_te, n_classes=n_classes,
            k=k_val, k_min=k_min, feature_order=orig_order,
            selector=sel, tie_policy=tp, schedule=sch,
            precomputed_neighbors=(cand_idx, cand_dists),
            return_trace=False,
        )
        oof_ch_pred[rep_idx, te_idx] = res.y_pred
        oof_ch_proba[rep_idx, te_idx] = res.proba
        oof_sm_pred[rep_idx, te_idx] = res.size_matched_y_pred
        oof_sm_proba[rep_idx, te_idx] = res.size_matched_proba

        fs_list.append(res.final_sizes)
        rho_list.append(res.retention_ratios)
        sd_list.append(res.stop_depths)
        es_list.append(res.early_stop)
        side_abs_total += int(np.sum(res.side_absent_steps))
        steps_total += int(np.sum(res.stop_depths))

    y_true = ds.y
    ch_rep = [_compute_metrics_dict(y_true, oof_ch_pred[r], oof_ch_proba[r]) for r in range(n_repeats)]
    sm_rep = [_compute_metrics_dict(y_true, oof_sm_pred[r], oof_sm_proba[r]) for r in range(n_repeats)]

    all_fs = np.concatenate(fs_list)
    fs_sum = cf.compute_final_size_summary(all_fs)
    all_rho = np.concatenate(rho_list)
    all_sd = np.concatenate(sd_list)
    all_es = np.concatenate(es_list)

    def _agree_1nn(pred_mat: np.ndarray) -> Tuple[float, float]:
        ag = [100.0 * float(np.mean(pred_mat[r] == oof_1nn_pred[r])) for r in range(n_repeats)]
        return _mean_std(ag)

    rows: List[Dict[str, Any]] = []

    def _make_row(
        algo_label: str,
        method_type: str,
        rep_m: List[Dict[str, float]],
        pred_mat: np.ndarray,
        paired_against_sm: bool = False,
        include_chain_diag: bool = False,
    ) -> Dict[str, Any]:
        ag_m, ag_s = _agree_1nn(pred_mat)
        row: Dict[str, Any] = {
            "observation_tag": "exploratory_boundary_observation",
            "dataset": cfg["dataset"],
            "display_name": ds.display_name,
            "d_eff": d_eff_ref,
            "K": k_val if algo_label != "1-NN" else 1,
            "k_min": k_min if method_type in ("chained", "size_matched_knn") else "",
            "order_name": cfg["order_name"] if method_type in ("chained", "size_matched_knn") else "baseline",
            "method_type": method_type,
            "algo": algo_label,
            "n_repeats": n_repeats,
            "agree_1nn_pct_mean": ag_m,
            "agree_1nn_pct_std": ag_s,
        }
        for mk in METRIC_KEYS:
            mv, sv = _mean_std([rm[mk] for rm in rep_m])
            row[f"{mk}_mean"] = mv
            row[f"{mk}_std"] = sv
        for mk in METRIC_KEYS:
            if paired_against_sm:
                d = cf.compute_paired_repeat_delta([rm[mk] for rm in ch_rep], [rm[mk] for rm in sm_rep])
                row[f"delta_vs_sizematched_{mk}_mean"] = d["delta_mean"]
                row[f"delta_vs_sizematched_{mk}_std"] = d["delta_std"]
            else:
                row[f"delta_vs_sizematched_{mk}_mean"] = np.nan
                row[f"delta_vs_sizematched_{mk}_std"] = np.nan
        if include_chain_diag:
            row.update({
                "final_size_min": fs_sum["min"],
                "final_size_q1": fs_sum["q1"],
                "final_size_median": fs_sum["median"],
                "final_size_q3": fs_sum["q3"],
                "final_size_max": fs_sum["max"],
                "final_size_mean": fs_sum["mean"],
                "rho_mean": float(np.mean(all_rho)),
                "avg_stop_depth": float(np.mean(all_sd)),
                "early_stop_pct": 100.0 * float(np.mean(all_es)),
                "side_absent_pct": 100.0 * float(side_abs_total / steps_total) if steps_total > 0 else np.nan,
            })
        else:
            row.update({
                "final_size_min": np.nan,
                "final_size_q1": np.nan,
                "final_size_median": np.nan,
                "final_size_q3": np.nan,
                "final_size_max": np.nan,
                "final_size_mean": np.nan,
                "rho_mean": np.nan,
                "avg_stop_depth": np.nan,
                "early_stop_pct": np.nan,
                "side_absent_pct": np.nan,
            })
        row["limitation_note"] = cf.HEART_LIMITATION_NOTE
        return row

    rows.append(_make_row(
        _config_id(sel, tp, sch), "chained", ch_rep, oof_ch_pred,
        paired_against_sm=True, include_chain_diag=True,
    ))
    rows.append(_make_row(
        "SizeMatched-kNN", "size_matched_knn", sm_rep, oof_sm_pred,
        paired_against_sm=False, include_chain_diag=False,
    ))
    r1nn = [_compute_metrics_dict(y_true, oof_1nn_pred[r], oof_1nn_proba[r]) for r in range(n_repeats)]
    rows.append(_make_row("1-NN", "baseline_frozen", r1nn, oof_1nn_pred))
    for a in BASELINE_ALGOS:
        ra = [_compute_metrics_dict(y_true, base_oof_pred[a][r], base_oof_proba[a][r]) for r in range(n_repeats)]
        rows.append(_make_row(a, "baseline_frozen", ra, base_oof_pred[a]))

    return {
        "dataset": cfg["dataset"],
        "d_eff": d_eff_ref,
        "data_sha256": ds.metadata.get("file_sha256", ""),
        "split_sha256": split_meta.get("split_sha256", split_meta.get("file_sha256", "")),
        "elapsed_sec": time.perf_counter() - t0,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 2.2C-Proto (v0.4 Final) Chained Filtering Prototype")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "phase2")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "phase2" / "step2_2c_chained_proto")
    parser.add_argument("--repeats-limit", type=int, default=None, help="Optional limit on repeats (e.g. 2 for smoke)")
    parser.add_argument("--datasets", nargs="*", default=list(cf.CORE_F2_DATASETS), help="Subset of F2 datasets")
    parser.add_argument("--skip-heart", action="store_true", help="Skip Heart boundary observation")
    parser.add_argument("--log", action="store_true", help="Append summary to docs/auto_run_log.md")
    parser.add_argument("--note", type=str, default="Step 2.2C-Proto v0.4 Chained Sequential Attribute Filtering")
    args = parser.parse_args()

    t_all = time.perf_counter()

    # Verify collision-free SHA-256 derived sub-seeds across all study datasets
    all_seeds = cf.verify_unique_dataset_seeds(cf.ALL_PROTO_DATASETS, base_seed=cf.BASE_SEED)
    print(f"[Seed Gate PASS] 9 unique SHA-256 sub-seeds verified (base_seed={cf.BASE_SEED}, numpy={np.__version__})")

    all_perf: List[Dict[str, Any]] = []
    all_sm: List[Dict[str, Any]] = []
    all_diag: List[Dict[str, Any]] = []
    all_os: List[Dict[str, Any]] = []
    all_step: List[Dict[str, Any]] = []
    meta_datasets: Dict[str, Any] = {}

    for ds_key in args.datasets:
        if ds_key not in cf.CORE_F2_DATASETS:
            raise ValueError(
                f"Core F2 runner only accepts pure-numeric datasets {cf.CORE_F2_DATASETS}, got {ds_key!r}. "
                f"Heart is strictly handled via its single-config boundary observation runner."
            )
        print(f"Running F2 core dataset: {ds_key} ...", flush=True)
        out = run_core_f2_dataset(ds_key, args.data_dir, repeats_limit=args.repeats_limit)
        all_perf.extend(out["perf_rows"])
        all_sm.extend(out["sm_rows"])
        all_diag.extend(out["diag_rows"])
        all_os.extend(out["order_sens_rows"])
        all_step.extend(out["step_profile_rows"])
        meta_datasets[ds_key] = {
            "role": "core_f2_pure_numeric",
            "d_eff": out["d_eff"],
            "n_samples": out["n_samples"],
            "n_classes": out["n_classes"],
            "data_sha256": out["data_sha256"],
            "split_sha256": out["split_sha256"],
            "derived_seed": all_seeds[ds_key],
            "orders": out["orders"],
            "elapsed_sec": round(out["elapsed_sec"], 3),
        }
        print(f"  -> {ds_key} done in {out['elapsed_sec']:.2f}s (d_eff={out['d_eff']})", flush=True)

    heart_rows: List[Dict[str, Any]] = []
    if not args.skip_heart:
        print("Running Heart low-cost single-config boundary observation ...", flush=True)
        h_out = run_heart_boundary_observation(args.data_dir, repeats_limit=args.repeats_limit)
        heart_rows = h_out["rows"]
        meta_datasets[cf.HEART_BOUNDARY_DATASET] = {
            "role": "exploratory_boundary_observation",
            "locked_config": cf.HEART_BOUNDARY_CONFIG,
            "d_eff": h_out["d_eff"],
            "data_sha256": h_out["data_sha256"],
            "split_sha256": h_out["split_sha256"],
            "derived_seed": all_seeds[cf.HEART_BOUNDARY_DATASET],
            "limitation_note": cf.HEART_LIMITATION_NOTE,
            "elapsed_sec": round(h_out["elapsed_sec"], 3),
        }
        print(f"  -> heart boundary observation done in {h_out['elapsed_sec']:.2f}s", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.out_dir / "core_f2_performance.csv", all_perf)
    _write_csv(args.out_dir / "core_f2_size_matched_comparison.csv", all_sm)
    _write_csv(args.out_dir / "core_f2_diagnostics.csv", all_diag)
    _write_csv(args.out_dir / "core_f2_order_sensitivity.csv", all_os)
    _write_csv(args.out_dir / "core_f2_step_shrink_profile.csv", all_step)
    if heart_rows:
        _write_csv(args.out_dir / "boundary_heart_observation.csv", heart_rows)

    total_elapsed = time.perf_counter() - t_all
    run_meta = {
        "spec_version": "Step 2.2C-Proto v0.4 Final (with 2 final confirmations)",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "reproducibility_scope": (
            "Feature permutations are deterministically reproducible under fixed environment "
            "and identical NumPy version; exact generated orders are recorded below."
        ),
        "base_seed": cf.BASE_SEED,
        "tol": cf.DEFAULT_CHAIN_TOL,
        "repeats_limit": args.repeats_limit,
        "core_f2_configs": [list(c) for c in cf.VALID_CONFIGS],
        "k_kmin_grid": [list(p) for p in cf.K_KMIN_GRID],
        "order_names": list(cf.ORDER_NAMES),
        "heart_boundary_config": cf.HEART_BOUNDARY_CONFIG,
        "all_study_seeds": all_seeds,
        "datasets": meta_datasets,
        "total_elapsed_sec": round(total_elapsed, 3),
    }
    with open(args.out_dir / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2, ensure_ascii=False)

    # Print concise terminal executive preview
    print("\n" + "=" * 96)
    print(f"Step 2.2C-Proto Complete in {total_elapsed:.2f}s | Output: {args.out_dir}")
    print("=" * 96)

    # Preview 1: Core F2 snapshot at K=20, k_min=5 (orig order vs SizeMatched vs frozen baselines)
    print("\n[Preview 1] Core F2 Snapshot at K=20, k_min=5 (order=orig, 10-repeat Acc% Mean±Std)")
    print(
        f"{'Dataset':14s} | {'kNN20':>11s} | {'SNI-M':>11s} | {'SNI-S':>11s} | "
        f"{'n1d_cut_h':>11s} | {'dSM(n1d_h)':>11s} | {'bi_cut_ad':>11s} | {'dSM(bi_ad)':>11s}"
    )
    base_map = {(r["dataset"], r["K"], r["algo"]): r for r in all_perf if r["method_type"] == "baseline_frozen"}
    sm_map = {(r["dataset"], r["algo"], r["K"], r["k_min"], r["order_name"]): r for r in all_sm}
    for ds_key in args.datasets:
        b_knn = base_map[(ds_key, 20, "kNN")]
        b_sm = base_map[(ds_key, 20, "SNI-Multi")]
        b_ss = base_map[(ds_key, 20, "SNI-Set")]
        c1 = sm_map[(ds_key, "nearest_1d__tie_cut__fixed_half", 20, 5, "orig")]
        c2 = sm_map[(ds_key, "bilateral_balanced__tie_cut__dim_adaptive", 20, 5, "orig")]
        print(
            f"{ds_key:14s} | "
            f"{b_knn['accuracy_mean']:5.2f}±{b_knn['accuracy_std']:4.2f} | "
            f"{b_sm['accuracy_mean']:5.2f}±{b_sm['accuracy_std']:4.2f} | "
            f"{b_ss['accuracy_mean']:5.2f}±{b_ss['accuracy_std']:4.2f} | "
            f"{c1['chained_accuracy_mean']:5.2f}±{c1['chained_accuracy_std']:4.2f} | "
            f"{c1['delta_accuracy_mean']:+5.2f}±{c1['delta_accuracy_std']:4.2f} | "
            f"{c2['chained_accuracy_mean']:5.2f}±{c2['chained_accuracy_std']:4.2f} | "
            f"{c2['delta_accuracy_mean']:+5.2f}±{c2['delta_accuracy_std']:4.2f}"
        )

    # Preview 2: Order sensitivity snapshot at K=20, k_min=5
    print("\n[Preview 2] Core F2 Order Sensitivity at K=20, k_min=5 (21 pairs, strictly paired)")
    print(
        f"{'Dataset':14s} | {'Config':36s} | {'JaccMean':>8s} | {'JaccMin':>7s} | "
        f"{'FlipMean%':>9s} | {'FlipMax%':>8s} | {'AccRng%':>7s}"
    )
    os_map = {(r["dataset"], r["algo"], r["K"], r["k_min"]): r for r in all_os}
    for ds_key in args.datasets:
        for cid in ("nearest_1d__tie_cut__fixed_half", "nearest_1d__tie_cut__dim_adaptive"):
            r = os_map[(ds_key, cid, 20, 5)]
            print(
                f"{ds_key:14s} | {cid:36s} | "
                f"{r['jaccard_mean']:8.4f} | {r['jaccard_min']:7.4f} | "
                f"{r['flip_mean_pct']:9.2f} | {r['flip_max_pct']:8.2f} | {r['acc_order_range_pct']:7.2f}"
            )

    # Preview 3: Heart boundary observation
    if heart_rows:
        print("\n[Preview 3] Heart Low-Cost Boundary Observation (K=20, k_min=5, orig — exploratory only)")
        print(
            f"{'Algo':34s} | {'Acc(%)':>11s} | {'MacroF1(%)':>11s} | "
            f"{'Brier':>11s} | {'LogLoss':>11s} | {'Agree1NN%':>10s}"
        )
        for r in heart_rows:
            print(
                f"{r['algo']:34s} | "
                f"{r['accuracy_mean']:5.2f}±{r['accuracy_std']:4.2f} | "
                f"{r['macro_f1_mean']:5.2f}±{r['macro_f1_std']:4.2f} | "
                f"{r['brier_mean']:5.4f}±{r['brier_std']:4.4f} | "
                f"{r['log_loss_mean']:5.4f}±{r['log_loss_std']:4.4f} | "
                f"{r['agree_1nn_pct_mean']:5.2f}±{r['agree_1nn_pct_std']:4.2f}"
            )

    if args.log:
        from sni.experiment_logger import log_experiment_run
        t_rows = []
        for ds_key in args.datasets:
            b_knn = base_map[(ds_key, 20, "kNN")]
            b_ss = base_map[(ds_key, 20, "SNI-Set")]
            c1 = sm_map[(ds_key, "nearest_1d__tie_cut__fixed_half", 20, 5, "orig")]
            c2 = sm_map[(ds_key, "nearest_1d__tie_cut__dim_adaptive", 20, 5, "orig")]
            r_os1 = os_map[(ds_key, "nearest_1d__tie_cut__fixed_half", 20, 5)]
            r_os2 = os_map[(ds_key, "nearest_1d__tie_cut__dim_adaptive", 20, 5)]
            t_rows.append([
                ds_key,
                f"{b_knn['accuracy_mean']:.2f}",
                f"{b_ss['accuracy_mean']:.2f}",
                f"{c1['chained_accuracy_mean']:.2f} ({c1['delta_accuracy_mean']:+.2f})",
                f"{c2['chained_accuracy_mean']:.2f} ({c2['delta_accuracy_mean']:+.2f})",
                f"{r_os1['jaccard_mean']:.3f} / {r_os1['flip_mean_pct']:.1f}%",
                f"{r_os2['jaccard_mean']:.3f} / {r_os2['flip_mean_pct']:.1f}%",
            ])
        p_log = log_experiment_run(
            repo_root=ROOT,
            title="Step 2.2C-Proto (v0.4): Chained Sequential Attribute Filtering Prototype (8 F2 + Heart Boundary)",
            script_name="experiments/phase2/run_step2_2c_chained_proto.py",
            config={
                "core_datasets": len(args.datasets),
                "configs": len(cf.VALID_CONFIGS),
                "k_kmin_pairs": len(cf.K_KMIN_GRID),
                "orders": len(cf.ORDER_NAMES),
                "repeats": args.repeats_limit or 10,
                "numpy_version": np.__version__,
                "heart_boundary": "single_config(K=20,k_min=5,n1d,tie_cut,fixed_half,orig)",
            },
            tables=[{
                "subtitle": "K=20, k_min=5 快照 (Chained Acc & 配对 SizeMatched 差值; 21对 Jaccard/Flip)",
                "headers": ["Dataset", "kNN20", "SNI-Set20", "n1d_half(dSM)", "n1d_adap(dSM)", "half J/F", "adap J/F"],
                "rows": t_rows,
            }],
            note=args.note,
        )
        print(f"\n[自动记录完成] 已追加实验日志至: {p_log}")


if __name__ == "__main__":
    main()