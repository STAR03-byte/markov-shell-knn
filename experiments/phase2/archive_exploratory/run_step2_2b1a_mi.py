"""Step 2.2B-1A (v0.3 Final): Marginal Mutual Information (MI) Stability &
Native Slot-Weighted SNI Independent Ablation Experiment Runner.

Strictly adheres to docs/step2_2b1a_mi_spec_v0.3_final.md:
- Scope: F2-only (8 pure-numeric datasets: iris, wine, breast_cancer, ionosphere,
  sonar, glass, vehicle, pima). Heart (Statlog) is strictly excluded.
- Zero-leakage fold-wise pipeline: FoldPreprocessor(minmax_01, drop_zero_variance=True)
  and mutual_info_classif(discrete_features=False) fitted strictly on training fold.
- Primary MI estimator: n_neighbors=3 (uniform across all 8 datasets);
  Sensitivity MI estimator: n_neighbors=5 (direction consistency check only).
- 7-model comparison matrix per (dataset, K in {5, 10, 20, 30}):
  {kNN, DW-kNN, SNI-Multi, SNI-Set, SNI-Multi-MI, SNI-Multi-PermMI, SNI-Multi-RandW}.
- PermMI exact 4-status classification (all_equal_degenerate, exhaustive_finite_enum,
  sampled_20_unique, sampling_capped_unique), decoupled exact finite mean paired tests
  + non-degenerate sensitivity analysis + 20-trajectory empirical distribution position.
- 4 pre-specified Holm-Bonferroni test families per metric (m=32, 32, 32, 96) plus
  conservative reference p_holm_all192.
- Outputs all 10 mandated files under results/phase2/step2_2b1a_mi/ and supports --log.
- Read-only isolation: NEVER modifies src/sni/ or any frozen Step 2.1 module.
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy
from scipy import stats as scipy_stats
import sklearn

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from msni import baselines, datasets, feature_mi as fmi, metrics, preprocessing, splits, stats


BASELINE_ALGOS: Tuple[str, ...] = ("kNN", "DW-kNN", "SNI-Multi", "SNI-Set")
ALL_7_MODELS: Tuple[str, ...] = (
    "kNN",
    "DW-kNN",
    "SNI-Multi",
    "SNI-Set",
    "SNI-Multi-MI",
    "SNI-Multi-PermMI",
    "SNI-Multi-RandW",
)
REF_6_MODELS: Tuple[str, ...] = (
    "SNI-Multi",
    "SNI-Multi-PermMI",
    "SNI-Multi-RandW",
    "SNI-Set",
    "kNN",
    "DW-kNN",
)
METRIC_SPECS: Tuple[Tuple[str, bool], ...] = (
    ("accuracy", True),
    ("macro_f1", True),
    ("brier", False),
    ("log_loss", False),
)
METRIC_KEYS: Tuple[str, ...] = tuple(m for m, _ in METRIC_SPECS)
METRIC_HIGHER_IS_BETTER: Dict[str, bool] = dict(METRIC_SPECS)

FAMILY_BY_REF: Dict[str, str] = {
    "SNI-Multi": "F2-Primary-vs-Multi",
    "SNI-Multi-PermMI": "F2-Dependency-vs-PermMI",
    "SNI-Multi-RandW": "F2-Control-vs-RandW",
    "SNI-Set": "F2-Aux-vs-External",
    "kNN": "F2-Aux-vs-External",
    "DW-kNN": "F2-Aux-vs-External",
}
JITTER_CHECK_DATASETS: Tuple[str, ...] = ("iris", "glass")
JITTER_CHECK_SEEDS: Tuple[int, ...] = (101, 202, 303, 404, 505)


def _compute_metrics_dict(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray,
) -> Dict[str, float]:
    """Compute all 4 frozen Step 2.1 classification metrics."""
    return {
        "accuracy": float(metrics.compute_accuracy(y_true, y_pred)),
        "macro_f1": float(metrics.compute_macro_f1(y_true, y_pred)),
        "brier": float(metrics.compute_multiclass_brier(y_true, proba)),
        "log_loss": float(metrics.compute_clipped_log_loss(y_true, proba, eps=1e-6)),
    }


def _mean_std(vals: Sequence[float] | np.ndarray) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return float("nan"), float("nan")
    ddof = 1 if valid.size > 1 else 0
    return float(np.mean(valid)), float(np.std(valid, ddof=ddof))


def _nanmean_safe(arr: np.ndarray) -> float:
    valid = arr[~np.isnan(arr)]
    return float(np.mean(valid)) if valid.size > 0 else float("nan")


def _nanpercentile_safe(arr: np.ndarray, q: float) -> float:
    valid = arr[~np.isnan(arr)]
    return float(np.percentile(valid, q)) if valid.size > 0 else float("nan")


def _direction_for_mi(delta_mean: float, higher_is_better: bool, tol: float = 1e-12) -> str:
    if np.isnan(delta_mean) or abs(delta_mean) <= tol:
        return "tie"
    improved = (delta_mean > tol) if higher_is_better else (delta_mean < -tol)
    return "improve" if improved else "degrade"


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


def _compute_jitter_seed_check(
    X_tr0: np.ndarray,
    y_tr0: np.ndarray,
    n_neighbors: int,
) -> Dict[str, float]:
    """Check MI rank stability across 5 distinct jitter seeds on fold 0."""
    mi_vecs = []
    for sd in JITTER_CHECK_SEEDS:
        res = fmi.estimate_fold_mi(X_tr0, y_tr0, n_neighbors=n_neighbors, random_state=sd)
        mi_vecs.append(res.mi_raw)
    rhos = []
    for i in range(len(mi_vecs)):
        for j in range(i + 1, len(mi_vecs)):
            if np.allclose(mi_vecs[i], mi_vecs[i][0]) and np.allclose(mi_vecs[j], mi_vecs[j][0]):
                rhos.append(1.0)
            else:
                r = float(scipy_stats.spearmanr(mi_vecs[i], mi_vecs[j]).statistic)
                rhos.append(0.0 if np.isnan(r) else r)
    return {
        "n_seeds": len(JITTER_CHECK_SEEDS),
        "n_pairs": len(rhos),
        "spearman_mean": float(np.mean(rhos)) if rhos else float("nan"),
        "spearman_min": float(np.min(rhos)) if rhos else float("nan"),
    }


def _summarize_per_class_keff(
    per_fold_keff: List[Dict[int, int]],
    per_fold_counts: List[Dict[int, int]],
) -> Dict[str, Any]:
    all_classes = sorted({int(c) for d in per_fold_keff for c in d.keys()})
    keff_range: Dict[str, List[int]] = {}
    count_range: Dict[str, List[int]] = {}
    for c in all_classes:
        ks = [int(d[c]) for d in per_fold_keff if c in d]
        ns = [int(d[c]) for d in per_fold_counts if c in d]
        keff_range[str(c)] = [min(ks), max(ks)] if ks else []
        count_range[str(c)] = [min(ns), max(ns)] if ns else []
    return {
        "per_class_k_effective_range": keff_range,
        "per_class_train_count_range": count_range,
    }


def run_f2_dataset(
    ds_key: str,
    data_dir: Path,
    k_values: Sequence[int],
    repeats_limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute full Step 2.2B-1A protocol on one F2 pure-numeric dataset."""
    t0 = time.perf_counter()
    ds = datasets.load_verified_dataset(ds_key, data_dir)
    fold_assignment, split_meta = splits.load_verified_splits(ds_key, data_dir)

    n_samples = int(ds.X.shape[0])
    n_orig_features = int(ds.X.shape[1])
    n_classes = int(len(ds.class_names))
    n_repeats_total = int(fold_assignment.shape[0])
    n_splits = int(np.max(fold_assignment)) + 1
    n_repeats = n_repeats_total if repeats_limit is None else min(int(repeats_limit), n_repeats_total)
    n_folds = n_repeats * n_splits
    k_list = [int(k) for k in k_values]
    k_max = max(k_list)
    m_draws = int(fmi.M_RANDOM_DRAWS)

    # Probe fold 0 for reference effective dimension & feature names
    _, _, _, tr0_idx, te0_idx = next(splits.iter_folds(fold_assignment, repeats_limit=1))
    prep0 = preprocessing.FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
    X_tr0 = prep0.fit_transform(ds.X[tr0_idx])
    log0 = prep0.get_fold_feature_log()
    d_eff_ref = int(log0["d_eff"])
    dropped0 = set(log0["dropped_cols"])
    kept_cols_ref = [c for c in range(n_orig_features) if c not in dropped0]
    kept_feat_names = [ds.feature_names[c] for c in kept_cols_ref]

    # Jitter-seed robustness check on iris and glass fold 0
    jitter_check: Optional[Dict[str, Any]] = None
    if ds_key in JITTER_CHECK_DATASETS:
        jitter_check = {
            "k_mi_3": _compute_jitter_seed_check(X_tr0, ds.y[tr0_idx], fmi.DEFAULT_N_NEIGHBORS),
            "k_mi_5": _compute_jitter_seed_check(X_tr0, ds.y[tr0_idx], fmi.SENSITIVITY_N_NEIGHBORS),
        }

    # Storage for MI raw / weights / diagnostics across folds for k_mi in {3, 5}
    mi_raw_mat = {
        fmi.DEFAULT_N_NEIGHBORS: np.empty((n_folds, d_eff_ref), dtype=np.float64),
        fmi.SENSITIVITY_N_NEIGHBORS: np.empty((n_folds, d_eff_ref), dtype=np.float64),
    }
    mi_weights_mat = {
        fmi.DEFAULT_N_NEIGHBORS: np.empty((n_folds, d_eff_ref), dtype=np.float64),
        fmi.SENSITIVITY_N_NEIGHBORS: np.empty((n_folds, d_eff_ref), dtype=np.float64),
    }
    mi_fold_meta: Dict[int, List[fmi.FoldMIResult]] = {
        fmi.DEFAULT_N_NEIGHBORS: [],
        fmi.SENSITIVITY_N_NEIGHBORS: [],
    }
    mi_per_fold_raw_rows: List[Dict[str, Any]] = []

    # PermMI fold-level status records (weight-only, independent of K)
    perm_statuses_by_fold: List[str] = []
    perm_u_g_by_fold: List[int] = []
    perm_u_max_by_fold: List[int] = []

    # Fold-level score arrays: (K, algo, metric) -> shape (n_folds,)
    fold_scores: Dict[Tuple[int, str, str], np.ndarray] = {
        (k, algo, mk): np.full(n_folds, np.nan, dtype=np.float64)
        for k in k_list
        for algo in ALL_7_MODELS
        for mk in METRIC_KEYS
    }
    # k_mi=5 sensitivity fold-level score arrays: (K, metric) -> shape (n_folds,)
    fold_scores_kmi5: Dict[Tuple[int, str], np.ndarray] = {
        (k, mk): np.full(n_folds, np.nan, dtype=np.float64)
        for k in k_list
        for mk in METRIC_KEYS
    }

    # OOF storage for deterministic 5 models + k_mi=5 sensitivity
    det_models = ("kNN", "DW-kNN", "SNI-Multi", "SNI-Set", "SNI-Multi-MI")
    oof_pred: Dict[Tuple[int, str], np.ndarray] = {
        (k, algo): np.empty((n_repeats, n_samples), dtype=np.int64)
        for k in k_list
        for algo in det_models
    }
    oof_proba: Dict[Tuple[int, str], np.ndarray] = {
        (k, algo): np.empty((n_repeats, n_samples, n_classes), dtype=np.float64)
        for k in k_list
        for algo in det_models
    }
    oof_pred_kmi5: Dict[int, np.ndarray] = {
        k: np.empty((n_repeats, n_samples), dtype=np.int64) for k in k_list
    }
    oof_proba_kmi5: Dict[int, np.ndarray] = {
        k: np.empty((n_repeats, n_samples, n_classes), dtype=np.float64) for k in k_list
    }

    # 20-trajectory OOF storage for PermMI & RandW
    traj_pred: Dict[Tuple[int, str], np.ndarray] = {
        (k, ctrl): np.empty((m_draws, n_repeats, n_samples), dtype=np.int64)
        for k in k_list
        for ctrl in ("SNI-Multi-PermMI", "SNI-Multi-RandW")
    }
    traj_proba: Dict[Tuple[int, str], np.ndarray] = {
        (k, ctrl): np.empty((m_draws, n_repeats, n_samples, n_classes), dtype=np.float64)
        for k in k_list
        for ctrl in ("SNI-Multi-PermMI", "SNI-Multi-RandW")
    }

    # Within-fold random control distribution summaries per (K, ctrl, metric)
    within_fold_ctrl_stds: Dict[Tuple[int, str, str], List[float]] = {
        (k, ctrl, mk): []
        for k in k_list
        for ctrl in ("SNI-Multi-PermMI", "SNI-Multi-RandW")
        for mk in METRIC_KEYS
    }
    within_fold_beat_rates: Dict[Tuple[int, str, str], List[float]] = {
        (k, ctrl, mk): []
        for k in k_list
        for ctrl in ("SNI-Multi-PermMI", "SNI-Multi-RandW")
        for mk in METRIC_KEYS
    }
    valid_traj_fold_counts: Dict[Tuple[int, str], int] = {
        (k, ctrl): 0
        for k in k_list
        for ctrl in ("SNI-Multi-PermMI", "SNI-Multi-RandW")
    }

    # Sample-level voting diagnostics accumulators per K
    vdiag_acc: Dict[int, Dict[str, List[np.ndarray]]] = {
        k: {
            "empty_shell": [],
            "zero_weight_fallback": [],
            "ess_0": [],
            "ess_1": [],
            "ess_1_nonfallback": [],
            "max_share_0": [],
            "max_share_1": [],
            "flip": [],
            "fix": [],
            "break": [],
        }
        for k in k_list
    }

    random_draws_rows: List[Dict[str, Any]] = []
    fold_detail_rows: List[Dict[str, Any]] = []

    # -----------------------------------------------------------------------
    # Main 5x10-fold loop (zero-leakage)
    # -----------------------------------------------------------------------
    for gid, rep_idx, fold_idx, tr_idx, te_idx in splits.iter_folds(
        fold_assignment, repeats_limit=n_repeats
    ):
        prep = preprocessing.FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
        X_tr = prep.fit_transform(ds.X[tr_idx])
        X_te = prep.transform(ds.X[te_idx])
        y_tr = ds.y[tr_idx]
        y_te = ds.y[te_idx]
        global_cc = np.bincount(y_tr, minlength=n_classes).astype(np.int64)

        flog = prep.get_fold_feature_log()
        if int(flog["d_eff"]) != d_eff_ref:
            raise RuntimeError(
                f"Dataset {ds_key} changed d_eff from {d_eff_ref} to {flog['d_eff']} on fold {gid}."
            )

        # 1) Estimate MI strictly on training fold for k_mi=3 (primary) and k_mi=5 (sensitivity)
        seed_mi = fmi.derive_fold_seed(ds_key, gid, "mi")
        mi_res_3 = fmi.estimate_fold_mi(
            X_tr, y_tr, n_neighbors=fmi.DEFAULT_N_NEIGHBORS, random_state=seed_mi
        )
        mi_res_5 = fmi.estimate_fold_mi(
            X_tr, y_tr, n_neighbors=fmi.SENSITIVITY_N_NEIGHBORS, random_state=seed_mi
        )

        for k_mi, mres in (
            (fmi.DEFAULT_N_NEIGHBORS, mi_res_3),
            (fmi.SENSITIVITY_N_NEIGHBORS, mi_res_5),
        ):
            mi_raw_mat[k_mi][gid] = mres.mi_raw
            mi_weights_mat[k_mi][gid] = mres.weights
            mi_fold_meta[k_mi].append(mres)

            pc_cnt_json = json.dumps(mres.per_class_train_counts, sort_keys=True)
            pc_keff_json = json.dumps(mres.per_class_k_effective, sort_keys=True)
            for a_idx in range(d_eff_ref):
                mi_per_fold_raw_rows.append(
                    {
                        "dataset": ds_key,
                        "display_name": ds.display_name,
                        "k_mi": int(k_mi),
                        "global_fold": int(gid),
                        "repeat": int(rep_idx),
                        "fold": int(fold_idx),
                        "feature_idx": int(a_idx),
                        "feature_name": kept_feat_names[a_idx],
                        "mi_raw": float(mres.mi_raw[a_idx]),
                        "weight": float(mres.weights[a_idx]),
                        "rank": float(mres.ranks[a_idx]),
                        "all_zero_fallback": bool(mres.all_zero_fallback),
                        "per_class_train_counts": pc_cnt_json,
                        "per_class_k_effective": pc_keff_json,
                        "min_train_class_count": int(mres.min_train_class_count),
                        "k_effective_min": int(mres.k_effective_min),
                        "k_clamped_any": bool(mres.k_clamped_any),
                        "k_over_min_class_pct": float(mres.k_over_min_class_pct),
                        "rare_class_locality_warning": bool(mres.rare_class_locality_warning),
                    }
                )

        # 2) Generate PermMI (exact 4-status) and RandW (M=20) controls for this fold
        seed_perm = fmi.derive_fold_seed(ds_key, gid, "perm_mi")
        seed_traj = fmi.derive_fold_seed(ds_key, gid, "perm_mi_traj")
        seed_rand = fmi.derive_fold_seed(ds_key, gid, "rand_w")

        perm_ctrl = fmi.generate_perm_mi_controls(mi_res_3.weights, seed_perm, m_draws=m_draws)
        u_g = int(perm_ctrl.n_unique)
        perm_statuses_by_fold.append(str(perm_ctrl.perm_status))
        perm_u_g_by_fold.append(u_g)
        perm_u_max_by_fold.append(int(perm_ctrl.u_max_theoretical))
        perm_traj_indices = fmi.sample_perm_mi_trajectory_indices(u_g, seed_traj, m_draws)

        rand_weights = fmi.generate_rand_weights(d_eff_ref, seed_rand, m_draws)

        # 3) Compute K=max_k exact frozen neighbors once per fold
        cand_idx_max, cand_dists_max = baselines.find_exact_k_neighbors(
            X_tr, X_te, k=k_max, metric="euclidean"
        )

        for k_val in k_list:
            k_eff = min(k_val, X_tr.shape[0])
            ci_k = cand_idx_max[:, :k_eff]
            cd_k = cand_dists_max[:, :k_eff]

            # 3a) Frozen Step 2.1 baselines (kNN, DW-kNN, SNI-Multi, SNI-Set)
            preds_b, _ = baselines.evaluate_baselines_on_fold(
                X_tr,
                y_tr,
                X_te,
                n_classes=n_classes,
                k=k_val,
                distance_metric="euclidean",
                include_dw_knn=True,
                precomputed_neighbors=(cand_idx_max, cand_dists_max),
            )
            for b_algo in BASELINE_ALGOS:
                yp_b, pb_b = preds_b[b_algo]
                oof_pred[(k_val, b_algo)][rep_idx, te_idx] = yp_b
                oof_proba[(k_val, b_algo)][rep_idx, te_idx] = pb_b
                m_b = _compute_metrics_dict(y_te, yp_b, pb_b)
                for mk in METRIC_KEYS:
                    fold_scores[(k_val, b_algo, mk)][gid] = m_b[mk]
                fold_detail_rows.append(
                    {
                        "dataset": ds_key,
                        "K": k_val,
                        "algo": b_algo,
                        "global_fold": int(gid),
                        "repeat": int(rep_idx),
                        "fold": int(fold_idx),
                        "accuracy": m_b["accuracy"],
                        "macro_f1": m_b["macro_f1"],
                        "brier": m_b["brier"],
                        "log_loss": m_b["log_loss"],
                        "perm_status": "",
                        "n_unique_weight_vectors": "",
                    }
                )

            yp_multi = preds_b["SNI-Multi"][0]

            # 3b) Extract frozen per-dim shell slots once per (fold, K)
            slots = fmi.extract_per_dim_slot_counts(X_tr, X_te, ci_k, cd_k)

            # 3c) Primary SNI-Multi-MI (k_mi=3)
            mi_pred = fmi.predict_slot_weighted_sni(
                slots,
                y_tr,
                n_classes,
                mi_res_3.weights,
                global_class_counts=global_cc,
                compute_diagnostics=True,
            )
            oof_pred[(k_val, "SNI-Multi-MI")][rep_idx, te_idx] = mi_pred.y_pred
            oof_proba[(k_val, "SNI-Multi-MI")][rep_idx, te_idx] = mi_pred.proba
            m_mi = _compute_metrics_dict(y_te, mi_pred.y_pred, mi_pred.proba)
            for mk in METRIC_KEYS:
                fold_scores[(k_val, "SNI-Multi-MI", mk)][gid] = m_mi[mk]
            fold_detail_rows.append(
                {
                    "dataset": ds_key,
                    "K": k_val,
                    "algo": "SNI-Multi-MI",
                    "global_fold": int(gid),
                    "repeat": int(rep_idx),
                    "fold": int(fold_idx),
                    "accuracy": m_mi["accuracy"],
                    "macro_f1": m_mi["macro_f1"],
                    "brier": m_mi["brier"],
                    "log_loss": m_mi["log_loss"],
                    "perm_status": "",
                    "n_unique_weight_vectors": "",
                }
            )

            # Voting dynamics vs SNI-Multi
            changed = mi_pred.y_pred != yp_multi
            multi_wrong = yp_multi != y_te
            mi_correct = mi_pred.y_pred == y_te
            multi_correct = yp_multi == y_te
            mi_wrong = mi_pred.y_pred != y_te

            acc_v = vdiag_acc[k_val]
            acc_v["empty_shell"].append(mi_pred.empty_shell.astype(np.float64))
            acc_v["zero_weight_fallback"].append(mi_pred.zero_weight_fallback.astype(np.float64))
            acc_v["ess_0"].append(mi_pred.ess_0)
            acc_v["ess_1"].append(mi_pred.ess_1)
            acc_v["ess_1_nonfallback"].append(mi_pred.ess_1_nonfallback)
            acc_v["max_share_0"].append(mi_pred.max_share_0)
            acc_v["max_share_1"].append(mi_pred.max_share_1)
            acc_v["flip"].append(changed.astype(np.float64))
            acc_v["fix"].append((multi_wrong & mi_correct).astype(np.float64))
            acc_v["break"].append((multi_correct & mi_wrong).astype(np.float64))

            # 3d) Sensitivity SNI-Multi-MI (k_mi=5)
            mi5_pred = fmi.predict_slot_weighted_sni(
                slots,
                y_tr,
                n_classes,
                mi_res_5.weights,
                global_class_counts=global_cc,
                compute_diagnostics=False,
            )
            oof_pred_kmi5[k_val][rep_idx, te_idx] = mi5_pred.y_pred
            oof_proba_kmi5[k_val][rep_idx, te_idx] = mi5_pred.proba
            m_mi5 = _compute_metrics_dict(y_te, mi5_pred.y_pred, mi5_pred.proba)
            for mk in METRIC_KEYS:
                fold_scores_kmi5[(k_val, mk)][gid] = m_mi5[mk]

            # 3e) Control 1: SNI-Multi-PermMI (exact 4-status handling)
            if perm_ctrl.perm_status == fmi.PERM_STATUS_ALL_EQUAL or u_g == 0:
                # Placeholder equal to MI for 50-fold alignment; triggers non-degenerate sensitivity analysis
                for mk in METRIC_KEYS:
                    fold_scores[(k_val, "SNI-Multi-PermMI", mk)][gid] = m_mi[mk]
                    within_fold_ctrl_stds[(k_val, "SNI-Multi-PermMI", mk)].append(float("nan"))
                    within_fold_beat_rates[(k_val, "SNI-Multi-PermMI", mk)].append(float("nan"))
                fold_detail_rows.append(
                    {
                        "dataset": ds_key,
                        "K": k_val,
                        "algo": "SNI-Multi-PermMI",
                        "global_fold": int(gid),
                        "repeat": int(rep_idx),
                        "fold": int(fold_idx),
                        "accuracy": m_mi["accuracy"],
                        "macro_f1": m_mi["macro_f1"],
                        "brier": m_mi["brier"],
                        "log_loss": m_mi["log_loss"],
                        "perm_status": str(perm_ctrl.perm_status),
                        "n_unique_weight_vectors": 0,
                    }
                )
            else:
                valid_traj_fold_counts[(k_val, "SNI-Multi-PermMI")] += 1
                draw_preds: List[np.ndarray] = []
                draw_probas: List[np.ndarray] = []
                draw_metrics: Dict[str, List[float]] = {mk: [] for mk in METRIC_KEYS}

                for u_idx in range(u_g):
                    w_perm = perm_ctrl.weights_list[u_idx]
                    p_res = fmi.predict_slot_weighted_sni(
                        slots,
                        y_tr,
                        n_classes,
                        w_perm,
                        global_class_counts=global_cc,
                        compute_diagnostics=False,
                    )
                    draw_preds.append(p_res.y_pred)
                    draw_probas.append(p_res.proba)
                    m_u = _compute_metrics_dict(y_te, p_res.y_pred, p_res.proba)
                    for mk in METRIC_KEYS:
                        draw_metrics[mk].append(m_u[mk])
                    random_draws_rows.append(
                        {
                            "dataset": ds_key,
                            "K": k_val,
                            "algo": "SNI-Multi-PermMI",
                            "global_fold": int(gid),
                            "repeat": int(rep_idx),
                            "fold": int(fold_idx),
                            "draw_idx": int(u_idx),
                            "perm_status": str(perm_ctrl.perm_status),
                            "n_unique_weight_vectors": int(u_g),
                            "accuracy": m_u["accuracy"],
                            "macro_f1": m_u["macro_f1"],
                            "brier": m_u["brier"],
                            "log_loss": m_u["log_loss"],
                        }
                    )

                # Fold paired score = exact finite mean across the U_g unique vectors
                f_mean_perm: Dict[str, float] = {}
                for mk, hib in METRIC_SPECS:
                    arr_u = np.asarray(draw_metrics[mk], dtype=np.float64)
                    f_mean_perm[mk] = float(np.mean(arr_u))
                    fold_scores[(k_val, "SNI-Multi-PermMI", mk)][gid] = f_mean_perm[mk]
                    std_u = float(np.std(arr_u, ddof=1)) if arr_u.size > 1 else 0.0
                    within_fold_ctrl_stds[(k_val, "SNI-Multi-PermMI", mk)].append(std_u)
                    beat_u = (
                        100.0 * float(np.mean(m_mi[mk] > arr_u))
                        if hib
                        else 100.0 * float(np.mean(m_mi[mk] < arr_u))
                    )
                    within_fold_beat_rates[(k_val, "SNI-Multi-PermMI", mk)].append(beat_u)

                fold_detail_rows.append(
                    {
                        "dataset": ds_key,
                        "K": k_val,
                        "algo": "SNI-Multi-PermMI",
                        "global_fold": int(gid),
                        "repeat": int(rep_idx),
                        "fold": int(fold_idx),
                        "accuracy": f_mean_perm["accuracy"],
                        "macro_f1": f_mean_perm["macro_f1"],
                        "brier": f_mean_perm["brier"],
                        "log_loss": f_mean_perm["log_loss"],
                        "perm_status": str(perm_ctrl.perm_status),
                        "n_unique_weight_vectors": int(u_g),
                    }
                )

                # Populate 20 trajectories using decoupled trajectory indices (with replacement if 1<=U_g<20)
                if perm_traj_indices is not None:
                    for m_idx in range(m_draws):
                        pick = int(perm_traj_indices[m_idx])
                        traj_pred[(k_val, "SNI-Multi-PermMI")][m_idx, rep_idx, te_idx] = draw_preds[pick]
                        traj_proba[(k_val, "SNI-Multi-PermMI")][m_idx, rep_idx, te_idx] = draw_probas[pick]

            # 3f) Control 2: SNI-Multi-RandW (M=20 continuous uniform normalized draws)
            valid_traj_fold_counts[(k_val, "SNI-Multi-RandW")] += 1
            rand_metrics: Dict[str, List[float]] = {mk: [] for mk in METRIC_KEYS}
            for m_idx in range(m_draws):
                w_rand = rand_weights[m_idx]
                r_res = fmi.predict_slot_weighted_sni(
                    slots,
                    y_tr,
                    n_classes,
                    w_rand,
                    global_class_counts=global_cc,
                    compute_diagnostics=False,
                )
                traj_pred[(k_val, "SNI-Multi-RandW")][m_idx, rep_idx, te_idx] = r_res.y_pred
                traj_proba[(k_val, "SNI-Multi-RandW")][m_idx, rep_idx, te_idx] = r_res.proba
                m_r = _compute_metrics_dict(y_te, r_res.y_pred, r_res.proba)
                for mk in METRIC_KEYS:
                    rand_metrics[mk].append(m_r[mk])
                random_draws_rows.append(
                    {
                        "dataset": ds_key,
                        "K": k_val,
                        "algo": "SNI-Multi-RandW",
                        "global_fold": int(gid),
                        "repeat": int(rep_idx),
                        "fold": int(fold_idx),
                        "draw_idx": int(m_idx),
                        "perm_status": "continuous_uniform_20",
                        "n_unique_weight_vectors": int(m_draws),
                        "accuracy": m_r["accuracy"],
                        "macro_f1": m_r["macro_f1"],
                        "brier": m_r["brier"],
                        "log_loss": m_r["log_loss"],
                    }
                )

            f_mean_rand: Dict[str, float] = {}
            for mk, hib in METRIC_SPECS:
                arr_r = np.asarray(rand_metrics[mk], dtype=np.float64)
                f_mean_rand[mk] = float(np.mean(arr_r))
                fold_scores[(k_val, "SNI-Multi-RandW", mk)][gid] = f_mean_rand[mk]
                within_fold_ctrl_stds[(k_val, "SNI-Multi-RandW", mk)].append(
                    float(np.std(arr_r, ddof=1)) if arr_r.size > 1 else 0.0
                )
                beat_r = (
                    100.0 * float(np.mean(m_mi[mk] > arr_r))
                    if hib
                    else 100.0 * float(np.mean(m_mi[mk] < arr_r))
                )
                within_fold_beat_rates[(k_val, "SNI-Multi-RandW", mk)].append(beat_r)

            fold_detail_rows.append(
                {
                    "dataset": ds_key,
                    "K": k_val,
                    "algo": "SNI-Multi-RandW",
                    "global_fold": int(gid),
                    "repeat": int(rep_idx),
                    "fold": int(fold_idx),
                    "accuracy": f_mean_rand["accuracy"],
                    "macro_f1": f_mean_rand["macro_f1"],
                    "brier": f_mean_rand["brier"],
                    "log_loss": f_mean_rand["log_loss"],
                    "perm_status": "continuous_uniform_20",
                    "n_unique_weight_vectors": int(m_draws),
                }
            )

    # -----------------------------------------------------------------------
    # Feature-level MI stability & concentration summaries
    # -----------------------------------------------------------------------
    perm_all_equal_mask = np.array(
        [s == fmi.PERM_STATUS_ALL_EQUAL for s in perm_statuses_by_fold], dtype=bool
    )
    perm_all_equal_pct = 100.0 * float(np.mean(perm_all_equal_mask))
    perm_exhaustive_pct = 100.0 * float(
        np.mean([s == fmi.PERM_STATUS_EXHAUSTIVE for s in perm_statuses_by_fold])
    )
    perm_capped_pct = 100.0 * float(
        np.mean([s == fmi.PERM_STATUS_CAPPED for s in perm_statuses_by_fold])
    )
    perm_u_arr = np.asarray(perm_u_g_by_fold, dtype=np.float64)
    has_any_perm_degenerate = bool(np.any(perm_all_equal_mask))

    k3_k5_sens = fmi.compute_k_mi_sensitivity_summary(
        mi_raw_mat[fmi.DEFAULT_N_NEIGHBORS],
        mi_raw_mat[fmi.SENSITIVITY_N_NEIGHBORS],
        mi_weights_mat[fmi.DEFAULT_N_NEIGHBORS],
        mi_weights_mat[fmi.SENSITIVITY_N_NEIGHBORS],
    )

    stability_rows: List[Dict[str, Any]] = []
    keff_audit_meta: Dict[str, Any] = {}
    for k_mi in (fmi.DEFAULT_N_NEIGHBORS, fmi.SENSITIVITY_N_NEIGHBORS):
        stab = fmi.compute_cross_fold_stability(
            mi_raw_mat[k_mi], include_top25=(d_eff_ref >= 30)
        )
        fmeta = mi_fold_meta[k_mi]
        enf_vals = [m.concentration["enf"] for m in fmeta]
        enf_ratio_vals = [m.concentration["enf_ratio"] for m in fmeta]
        max_w_vals = [m.concentration["max_weight_share"] for m in fmeta]
        zero_w_vals = [m.concentration["zero_weight_feat_pct"] for m in fmeta]
        ent_vals = [m.concentration["norm_entropy"] for m in fmeta]
        gini_vals = [m.concentration["gini"] for m in fmeta]
        all_zero_pct = 100.0 * float(np.mean([m.all_zero_fallback for m in fmeta]))
        k_clamped_pct = 100.0 * float(np.mean([m.k_clamped_any for m in fmeta]))
        min_cls_min = min(m.min_train_class_count for m in fmeta)
        keff_min_overall = min(m.k_effective_min for m in fmeta)
        k_over_max = max(m.k_over_min_class_pct for m in fmeta)
        rare_warn = any(m.rare_class_locality_warning for m in fmeta)
        keff_summary = _summarize_per_class_keff(
            [m.per_class_k_effective for m in fmeta],
            [m.per_class_train_counts for m in fmeta],
        )
        keff_audit_meta[f"k_mi_{k_mi}"] = {
            "min_train_class_count_min": int(min_cls_min),
            "k_effective_min_overall": int(keff_min_overall),
            "k_clamped_fold_pct": round(k_clamped_pct, 4),
            "k_over_min_class_pct_max": round(k_over_max, 4),
            "rare_class_locality_warning": bool(rare_warn),
            **keff_summary,
        }

        j_mean = float("nan")
        j_min = float("nan")
        if jitter_check is not None:
            j_entry = jitter_check[f"k_mi_{k_mi}"]
            j_mean = float(j_entry["spearman_mean"])
            j_min = float(j_entry["spearman_min"])

        stability_rows.append(
            {
                "dataset": ds_key,
                "display_name": ds.display_name,
                "k_mi": int(k_mi),
                "n_folds": int(n_folds),
                "d_eff": int(d_eff_ref),
                "n_classes": int(n_classes),
                "spearman_mean": float(stab["spearman_mean"]),
                "spearman_std": float(stab["spearman_std"]),
                "spearman_min": float(stab["spearman_min"]),
                "kendall_mean": float(stab["kendall_mean"]),
                "kendall_std": float(stab["kendall_std"]),
                "kendall_min": float(stab["kendall_min"]),
                "top50_jaccard_mean": float(stab["top50_jaccard_mean"]),
                "top50_jaccard_min": float(stab["top50_jaccard_min"]),
                "top25_jaccard_mean": float(stab["top25_jaccard_mean"]),
                "top25_jaccard_min": float(stab["top25_jaccard_min"]),
                "enf_mean": float(np.mean(enf_vals)),
                "enf_std": float(np.std(enf_vals, ddof=1 if len(enf_vals) > 1 else 0)),
                "enf_ratio_mean": float(np.mean(enf_ratio_vals)),
                "max_weight_share_mean": float(np.mean(max_w_vals)),
                "max_weight_share_max": float(np.max(max_w_vals)),
                "zero_weight_feat_pct_mean": float(np.mean(zero_w_vals)),
                "norm_entropy_mean": float(np.mean(ent_vals)),
                "gini_mean": float(np.mean(gini_vals)),
                "all_zero_mi_fold_pct": float(all_zero_pct),
                "min_train_class_count_min": int(min_cls_min),
                "k_effective_min_overall": int(keff_min_overall),
                "k_clamped_fold_pct": float(k_clamped_pct),
                "k_over_min_class_pct_max": float(k_over_max),
                "rare_class_locality_warning": bool(rare_warn),
                "per_class_k_effective_range": json.dumps(
                    keff_summary["per_class_k_effective_range"], sort_keys=True
                ),
                "perm_mi_unique_vectors_mean": float(np.mean(perm_u_arr)) if k_mi == fmi.DEFAULT_N_NEIGHBORS else float("nan"),
                "perm_mi_unique_vectors_min": float(np.min(perm_u_arr)) if k_mi == fmi.DEFAULT_N_NEIGHBORS else float("nan"),
                "perm_mi_unique_vectors_max": float(np.max(perm_u_arr)) if k_mi == fmi.DEFAULT_N_NEIGHBORS else float("nan"),
                "perm_mi_all_equal_degenerate_fold_pct": float(perm_all_equal_pct) if k_mi == fmi.DEFAULT_N_NEIGHBORS else float("nan"),
                "perm_mi_exhaustive_finite_enum_fold_pct": float(perm_exhaustive_pct) if k_mi == fmi.DEFAULT_N_NEIGHBORS else float("nan"),
                "perm_mi_sampling_capped_fold_pct": float(perm_capped_pct) if k_mi == fmi.DEFAULT_N_NEIGHBORS else float("nan"),
                "spearman_k3_k5_mean": float(k3_k5_sens["spearman_k3_k5_mean"]),
                "spearman_k3_k5_min": float(k3_k5_sens["spearman_k3_k5_min"]),
                "max_abs_weight_diff_k3_k5": float(k3_k5_sens["max_abs_weight_diff"]),
                "jitter_seed_spearman_mean": j_mean,
                "jitter_seed_spearman_min": j_min,
            }
        )

    # -----------------------------------------------------------------------
    # OOF Repeat Metrics & Summary (7 models) + Trajectory Empirical Position
    # -----------------------------------------------------------------------
    y_true = ds.y
    oof_repeat_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    oof_summary_map: Dict[Tuple[int, str, str], Tuple[float, float]] = {}
    traj_oof_dist_pos: Dict[Tuple[int, str, str], Dict[str, float]] = {}
    kmi5_oof_summary: Dict[Tuple[int, str], Tuple[float, float]] = {}

    for k_val in k_list:
        # 5 deterministic models
        for algo in det_models:
            rep_metrics = [
                _compute_metrics_dict(
                    y_true,
                    oof_pred[(k_val, algo)][r],
                    oof_proba[(k_val, algo)][r],
                )
                for r in range(n_repeats)
            ]
            for r in range(n_repeats):
                oof_repeat_rows.append(
                    {
                        "dataset": ds_key,
                        "K": k_val,
                        "algo": algo,
                        "repeat": int(r),
                        **rep_metrics[r],
                    }
                )
            srow: Dict[str, Any] = {
                "dataset": ds_key,
                "display_name": ds.display_name,
                "d_eff": int(d_eff_ref),
                "K": k_val,
                "algo": algo,
                "n_repeats": int(n_repeats),
            }
            for mk in METRIC_KEYS:
                mv, sv = _mean_std([rm[mk] for rm in rep_metrics])
                srow[f"{mk}_mean"] = mv
                srow[f"{mk}_std"] = sv
                oof_summary_map[(k_val, algo, mk)] = (mv, sv)
            summary_rows.append(srow)

        # k_mi=5 sensitivity OOF summary
        rep_m5 = [
            _compute_metrics_dict(
                y_true,
                oof_pred_kmi5[k_val][r],
                oof_proba_kmi5[k_val][r],
            )
            for r in range(n_repeats)
        ]
        for mk in METRIC_KEYS:
            kmi5_oof_summary[(k_val, mk)] = _mean_std([rm[mk] for rm in rep_m5])

        # 2 random control models (PermMI & RandW)
        for ctrl in ("SNI-Multi-PermMI", "SNI-Multi-RandW"):
            ctrl_traj_valid = (ctrl == "SNI-Multi-RandW") or (not has_any_perm_degenerate)
            if ctrl_traj_valid:
                # Shape (m_draws, n_repeats) per metric
                traj_rep_scores: Dict[str, np.ndarray] = {
                    mk: np.empty((m_draws, n_repeats), dtype=np.float64) for mk in METRIC_KEYS
                }
                for m_idx in range(m_draws):
                    for r in range(n_repeats):
                        mm = _compute_metrics_dict(
                            y_true,
                            traj_pred[(k_val, ctrl)][m_idx, r],
                            traj_proba[(k_val, ctrl)][m_idx, r],
                        )
                        for mk in METRIC_KEYS:
                            traj_rep_scores[mk][m_idx, r] = mm[mk]

                # Per-repeat score = mean across the 20 trajectories
                for r in range(n_repeats):
                    oof_repeat_rows.append(
                        {
                            "dataset": ds_key,
                            "K": k_val,
                            "algo": ctrl,
                            "repeat": int(r),
                            **{mk: float(np.mean(traj_rep_scores[mk][:, r])) for mk in METRIC_KEYS},
                        }
                    )
                srow = {
                    "dataset": ds_key,
                    "display_name": ds.display_name,
                    "d_eff": int(d_eff_ref),
                    "K": k_val,
                    "algo": ctrl,
                    "n_repeats": int(n_repeats),
                }
                for mk, hib in METRIC_SPECS:
                    rep_means_ctrl = np.mean(traj_rep_scores[mk], axis=0)
                    mv, sv = _mean_std(rep_means_ctrl)
                    srow[f"{mk}_mean"] = mv
                    srow[f"{mk}_std"] = sv
                    oof_summary_map[(k_val, ctrl, mk)] = (mv, sv)

                    # 20 trajectories' 10-repeat OOF means -> empirical distribution position
                    traj_10rep_means = np.mean(traj_rep_scores[mk], axis=1)
                    mi_oof_mean = oof_summary_map[(k_val, "SNI-Multi-MI", mk)][0]
                    traj_oof_dist_pos[(k_val, ctrl, mk)] = fmi.compute_empirical_distribution_position(
                        mi_oof_mean, traj_10rep_means, higher_is_better=hib
                    )
                summary_rows.append(srow)
            else:
                # Any all_equal_degenerate fold -> full 50-fold OOF trajectory metrics strictly NaN
                rep_fold_means: Dict[str, List[float]] = {mk: [] for mk in METRIC_KEYS}
                for r in range(n_repeats):
                    sl = slice(r * n_splits, (r + 1) * n_splits)
                    row_r: Dict[str, Any] = {
                        "dataset": ds_key,
                        "K": k_val,
                        "algo": ctrl,
                        "repeat": int(r),
                    }
                    for mk in METRIC_KEYS:
                        val_r = float(np.mean(fold_scores[(k_val, ctrl, mk)][sl]))
                        rep_fold_means[mk].append(val_r)
                        row_r[mk] = val_r
                    oof_repeat_rows.append(row_r)
                srow = {
                    "dataset": ds_key,
                    "display_name": ds.display_name,
                    "d_eff": int(d_eff_ref),
                    "K": k_val,
                    "algo": ctrl,
                    "n_repeats": int(n_repeats),
                }
                for mk in METRIC_KEYS:
                    mv, sv = _mean_std(rep_fold_means[mk])
                    srow[f"{mk}_mean"] = mv
                    srow[f"{mk}_std"] = sv
                    oof_summary_map[(k_val, ctrl, mk)] = (mv, sv)
                    traj_oof_dist_pos[(k_val, ctrl, mk)] = {
                        "ctrl_draw_mean": float("nan"),
                        "ctrl_draw_std": float("nan"),
                        "mi_beat_draw_rate_pct": float("nan"),
                        "mi_vs_ctrl_percentile": float("nan"),
                        "mi_vs_ctrl_zscore": float("nan"),
                    }
                summary_rows.append(srow)

    # -----------------------------------------------------------------------
    # Voting Diagnostics Summary Table (per K)
    # -----------------------------------------------------------------------
    all_zero_mi_k3_pct = 100.0 * float(
        np.mean([m.all_zero_fallback for m in mi_fold_meta[fmi.DEFAULT_N_NEIGHBORS]])
    )
    voting_diag_rows: List[Dict[str, Any]] = []
    for k_val in k_list:
        av = vdiag_acc[k_val]
        empty_all = np.concatenate(av["empty_shell"])
        zwfb_all = np.concatenate(av["zero_weight_fallback"])
        ess0_all = np.concatenate(av["ess_0"])
        ess1_all = np.concatenate(av["ess_1"])
        ess1_nf_all = np.concatenate(av["ess_1_nonfallback"])
        ms0_all = np.concatenate(av["max_share_0"])
        ms1_all = np.concatenate(av["max_share_1"])
        flip_all = np.concatenate(av["flip"])
        fix_all = np.concatenate(av["fix"])
        brk_all = np.concatenate(av["break"])

        valid_ess = (~np.isnan(ess0_all)) & (~np.isnan(ess1_all))
        delta_ess_all = np.where(valid_ess, ess1_all - ess0_all, np.nan)
        ess_gt_pct = (
            100.0 * float(np.mean(ess1_all[valid_ess] > ess0_all[valid_ess]))
            if np.any(valid_ess)
            else float("nan")
        )

        voting_diag_rows.append(
            {
                "dataset": ds_key,
                "K": int(k_val),
                "n_oof_total": int(empty_all.size),
                "empty_shell_pct": 100.0 * float(np.mean(empty_all)),
                "zero_weight_shell_fallback_pct": 100.0 * float(np.mean(zwfb_all)),
                "all_zero_mi_fold_pct": float(all_zero_mi_k3_pct),
                "ess_0_mean": _nanmean_safe(ess0_all),
                "ess_1_mean": _nanmean_safe(ess1_all),
                "ess_1_nonfallback_mean": _nanmean_safe(ess1_nf_all),
                "delta_ess_mean": _nanmean_safe(delta_ess_all),
                "ess_1_gt_ess_0_pct": float(ess_gt_pct),
                "max_vote_share_0_mean": _nanmean_safe(ms0_all),
                "max_vote_share_0_median": _nanpercentile_safe(ms0_all, 50.0),
                "max_vote_share_0_p90": _nanpercentile_safe(ms0_all, 90.0),
                "max_vote_share_1_mean": _nanmean_safe(ms1_all),
                "max_vote_share_1_median": _nanpercentile_safe(ms1_all, 50.0),
                "max_vote_share_1_p90": _nanpercentile_safe(ms1_all, 90.0),
                "flip_vs_multi_pct": 100.0 * float(np.mean(flip_all)),
                "fix_vs_multi_pct": 100.0 * float(np.mean(fix_all)),
                "break_vs_multi_pct": 100.0 * float(np.mean(brk_all)),
                "perm_mi_unique_vectors_mean": float(np.mean(perm_u_arr)),
                "perm_mi_unique_vectors_min": float(np.min(perm_u_arr)),
                "perm_mi_unique_vectors_max": float(np.max(perm_u_arr)),
                "perm_mi_all_equal_degenerate_fold_pct": float(perm_all_equal_pct),
                "perm_mi_exhaustive_finite_enum_fold_pct": float(perm_exhaustive_pct),
                "perm_mi_sampling_capped_fold_pct": float(perm_capped_pct),
            }
        )

    elapsed = time.perf_counter() - t0
    return {
        "dataset": ds_key,
        "display_name": ds.display_name,
        "d_eff": int(d_eff_ref),
        "n_samples": int(n_samples),
        "n_classes": int(n_classes),
        "n_repeats": int(n_repeats),
        "n_splits": int(n_splits),
        "n_folds": int(n_folds),
        "data_sha256": ds.metadata.get("file_sha256", ""),
        "split_sha256": split_meta.get("split_sha256", split_meta.get("file_sha256", "")),
        "elapsed_sec": float(elapsed),
        "keff_audit": keff_audit_meta,
        "jitter_check": jitter_check,
        "perm_all_equal_mask": perm_all_equal_mask,
        "has_any_perm_degenerate": has_any_perm_degenerate,
        "mi_per_fold_raw_rows": mi_per_fold_raw_rows,
        "stability_rows": stability_rows,
        "fold_detail_rows": fold_detail_rows,
        "oof_repeat_rows": oof_repeat_rows,
        "summary_rows": summary_rows,
        "random_draws_rows": random_draws_rows,
        "voting_diag_rows": voting_diag_rows,
        "fold_scores": fold_scores,
        "fold_scores_kmi5": fold_scores_kmi5,
        "oof_summary_map": oof_summary_map,
        "kmi5_oof_summary": kmi5_oof_summary,
        "within_fold_ctrl_stds": within_fold_ctrl_stds,
        "within_fold_beat_rates": within_fold_beat_rates,
        "valid_traj_fold_counts": valid_traj_fold_counts,
        "traj_oof_dist_pos": traj_oof_dist_pos,
    }


def build_paired_tests_and_kmi5_tables(
    ds_results: List[Dict[str, Any]],
    k_values: Sequence[int],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Assemble f2_paired_tests_primary_and_controls.csv & f2_sensitivity_kmi5.csv
    with exact 4-family Holm-Bonferroni correction, p_holm_all192, and non-degenerate
    PermMI sensitivity consistency evaluation."""
    k_list = [int(k) for k in k_values]
    paired_rows: List[Dict[str, Any]] = []
    kmi5_rows: List[Dict[str, Any]] = []

    for mk, hib in METRIC_SPECS:
        metric_rows: List[Dict[str, Any]] = []
        for dres in ds_results:
            ds_key = dres["dataset"]
            n_splits = int(dres["n_splits"])
            non_deg_mask = ~dres["perm_all_equal_mask"]
            n_valid_non_deg = int(np.sum(non_deg_mask))

            for k_val in k_list:
                a_mi = dres["fold_scores"][(k_val, "SNI-Multi-MI", mk)]
                mi_oof_m, mi_oof_s = dres["oof_summary_map"][(k_val, "SNI-Multi-MI", mk)]

                for ref_algo in REF_6_MODELS:
                    b_ref = dres["fold_scores"][(k_val, ref_algo, mk)]
                    ref_oof_m, ref_oof_s = dres["oof_summary_map"][(k_val, ref_algo, mk)]
                    tres = stats.nadeau_bengio_corrected_t_test(a_mi, b_ref, n_splits=n_splits)
                    ci_lo, ci_hi = stats.nadeau_bengio_corrected_ci(
                        a_mi, b_ref, n_splits=n_splits, confidence=0.95
                    )

                    # Non-degenerate fold sensitivity for PermMI
                    nd_delta = float("nan")
                    nd_p_raw = float("nan")
                    nd_n_valid: Any = ""
                    if ref_algo == "SNI-Multi-PermMI":
                        nd_n_valid = int(n_valid_non_deg)
                        if not dres["has_any_perm_degenerate"]:
                            nd_delta = float(tres["mean_diff"])
                            nd_p_raw = float(tres["p_value"])
                        elif n_valid_non_deg >= 2:
                            nd_t = stats.nadeau_bengio_corrected_t_test(
                                a_mi[non_deg_mask], b_ref[non_deg_mask], n_splits=n_splits
                            )
                            nd_delta = float(nd_t["mean_diff"])
                            nd_p_raw = float(nd_t["p_value"])

                    # Empirical distribution position fields (for PermMI & RandW)
                    if ref_algo in ("SNI-Multi-PermMI", "SNI-Multi-RandW"):
                        wf_stds = np.asarray(
                            dres["within_fold_ctrl_stds"][(k_val, ref_algo, mk)],
                            dtype=np.float64,
                        )
                        wf_beats = np.asarray(
                            dres["within_fold_beat_rates"][(k_val, ref_algo, mk)],
                            dtype=np.float64,
                        )
                        valid_stds = wf_stds[~np.isnan(wf_stds)]
                        wf_std_mean = float(np.mean(valid_stds)) if valid_stds.size else float("nan")
                        wf_std_max = float(np.max(valid_stds)) if valid_stds.size else float("nan")
                        wf_beat_mean = _nanmean_safe(wf_beats)
                        n_valid_traj = int(dres["valid_traj_fold_counts"][(k_val, ref_algo)])
                        epos = dres["traj_oof_dist_pos"][(k_val, ref_algo, mk)]
                    else:
                        wf_std_mean = float("nan")
                        wf_std_max = float("nan")
                        wf_beat_mean = float("nan")
                        n_valid_traj = 0
                        epos = {
                            "ctrl_draw_mean": float("nan"),
                            "ctrl_draw_std": float("nan"),
                            "mi_beat_draw_rate_pct": float("nan"),
                            "mi_vs_ctrl_percentile": float("nan"),
                            "mi_vs_ctrl_zscore": float("nan"),
                        }

                    metric_rows.append(
                        {
                            "metric": mk,
                            "higher_is_better": bool(hib),
                            "family": FAMILY_BY_REF[ref_algo],
                            "family_size": 0,  # filled below
                            "dataset": ds_key,
                            "K": int(k_val),
                            "ref_algo": ref_algo,
                            "mi_oof_mean": float(mi_oof_m),
                            "mi_oof_std": float(mi_oof_s),
                            "ref_oof_mean": float(ref_oof_m),
                            "ref_oof_std": float(ref_oof_s),
                            "delta_fold_mean": float(tres["mean_diff"]),
                            "delta_fold_std": float(tres["std_diff"]),
                            "ci95_low": float(ci_lo),
                            "ci95_high": float(ci_hi),
                            "t_stat": float(tres["t_stat"]),
                            "p_raw": float(tres["p_value"]),
                            "p_holm_family": float("nan"),
                            "p_holm_all192": float("nan"),
                            "significant_holm_family": False,
                            "direction_for_mi": _direction_for_mi(float(tres["mean_diff"]), hib),
                            "non_degenerate_n_valid_folds": nd_n_valid,
                            "non_degenerate_delta_mean": float(nd_delta),
                            "non_degenerate_p_raw": float(nd_p_raw),
                            "non_degenerate_sensitivity_p_holm": float("nan"),
                            "perm_attribution_status": "",
                            "within_fold_ctrl_std_mean": wf_std_mean,
                            "within_fold_ctrl_std_max": wf_std_max,
                            "fold_mi_beat_draw_rate_pct": wf_beat_mean,
                            "n_valid_traj_folds": int(n_valid_traj),
                            "ctrl_oof_draw_mean": float(epos["ctrl_draw_mean"]),
                            "ctrl_oof_draw_std": float(epos["ctrl_draw_std"]),
                            "mi_beat_draw_rate_pct": float(epos["mi_beat_draw_rate_pct"]),
                            "mi_vs_ctrl_percentile": float(epos["mi_vs_ctrl_percentile"]),
                            "mi_vs_ctrl_zscore": float(epos["mi_vs_ctrl_zscore"]),
                        }
                    )

        # Apply Holm-Bonferroni within each of the 4 independent families
        fam_indices: Dict[str, List[int]] = {}
        for idx, r in enumerate(metric_rows):
            fam_indices.setdefault(r["family"], []).append(idx)

        for fam_name, idxs in fam_indices.items():
            p_arr = [metric_rows[i]["p_raw"] for i in idxs]
            p_adj = stats.holm_bonferroni_adjust(p_arr)
            for pos, i in enumerate(idxs):
                metric_rows[i]["family_size"] = int(len(idxs))
                metric_rows[i]["p_holm_family"] = float(p_adj[pos])
                metric_rows[i]["significant_holm_family"] = bool(
                    np.isfinite(p_adj[pos]) and (p_adj[pos] < 0.05)
                )

            # Non-degenerate sensitivity Holm correction for F2-Dependency-vs-PermMI
            if fam_name == "F2-Dependency-vs-PermMI":
                nd_p_arr = [metric_rows[i]["non_degenerate_p_raw"] for i in idxs]
                nd_p_adj = stats.holm_bonferroni_adjust(nd_p_arr)
                for pos, i in enumerate(idxs):
                    r = metric_rows[i]
                    r["non_degenerate_sensitivity_p_holm"] = float(nd_p_adj[pos])
                    r["perm_attribution_status"] = str(
                        fmi.evaluate_perm_attribution_consistency(
                            r["delta_fold_mean"],
                            r["p_holm_family"],
                            r["non_degenerate_delta_mean"],
                            r["non_degenerate_sensitivity_p_holm"],
                            int(r["non_degenerate_n_valid_folds"]),
                            alpha=0.05,
                        )
                    )

        # Conservative reference: joint Holm across all 192 comparisons in this metric
        p_all = [r["p_raw"] for r in metric_rows]
        p_all_adj = stats.holm_bonferroni_adjust(p_all)
        for i, r in enumerate(metric_rows):
            r["p_holm_all192"] = float(p_all_adj[i])

        paired_rows.extend(metric_rows)

        # Sensitivity k_mi=5 table for this metric
        k5_metric_rows: List[Dict[str, Any]] = []
        for dres in ds_results:
            ds_key = dres["dataset"]
            n_splits = int(dres["n_splits"])
            for k_val in k_list:
                a_k3 = dres["fold_scores"][(k_val, "SNI-Multi-MI", mk)]
                a_k5 = dres["fold_scores_kmi5"][(k_val, mk)]
                b_multi = dres["fold_scores"][(k_val, "SNI-Multi", mk)]

                t_k5_vs_multi = stats.nadeau_bengio_corrected_t_test(a_k5, b_multi, n_splits=n_splits)
                t_k3_vs_multi = stats.nadeau_bengio_corrected_t_test(a_k3, b_multi, n_splits=n_splits)
                t_k5_vs_k3 = stats.nadeau_bengio_corrected_t_test(a_k5, a_k3, n_splits=n_splits)

                dir_k3 = _direction_for_mi(float(t_k3_vs_multi["mean_diff"]), hib)
                dir_k5 = _direction_for_mi(float(t_k5_vs_multi["mean_diff"]), hib)
                k3_m, k3_s = dres["oof_summary_map"][(k_val, "SNI-Multi-MI", mk)]
                k5_m, k5_s = dres["kmi5_oof_summary"][(k_val, mk)]
                mu_m, mu_s = dres["oof_summary_map"][(k_val, "SNI-Multi", mk)]

                k5_metric_rows.append(
                    {
                        "metric": mk,
                        "higher_is_better": bool(hib),
                        "dataset": ds_key,
                        "K": int(k_val),
                        "sni_multi_oof_mean": float(mu_m),
                        "sni_multi_oof_std": float(mu_s),
                        "kmi3_oof_mean": float(k3_m),
                        "kmi3_oof_std": float(k3_s),
                        "kmi5_oof_mean": float(k5_m),
                        "kmi5_oof_std": float(k5_s),
                        "delta_kmi3_vs_multi_fold_mean": float(t_k3_vs_multi["mean_diff"]),
                        "delta_kmi5_vs_multi_fold_mean": float(t_k5_vs_multi["mean_diff"]),
                        "delta_kmi5_vs_kmi3_fold_mean": float(t_k5_vs_k3["mean_diff"]),
                        "p_raw_kmi5_vs_multi": float(t_k5_vs_multi["p_value"]),
                        "p_holm_kmi5_vs_multi": float("nan"),
                        "p_raw_kmi5_vs_kmi3": float(t_k5_vs_k3["p_value"]),
                        "direction_kmi3_vs_multi": dir_k3,
                        "direction_kmi5_vs_multi": dir_k5,
                        "direction_consistent_with_kmi3": bool(dir_k3 == dir_k5),
                    }
                )

        p5_adj = stats.holm_bonferroni_adjust([r["p_raw_kmi5_vs_multi"] for r in k5_metric_rows])
        for i, r in enumerate(k5_metric_rows):
            r["p_holm_kmi5_vs_multi"] = float(p5_adj[i])
        kmi5_rows.extend(k5_metric_rows)

    return paired_rows, kmi5_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Step 2.2B-1A (v0.3 Final): Marginal MI Stability & Slot-Weighted SNI Ablation"
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "phase2")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results" / "phase2" / "step2_2b1a_mi",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=list(fmi.F2_DATASETS),
        help="Pure-numeric F2 datasets (Heart strictly excluded).",
    )
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=list(fmi.BASELINE_KS),
    )
    parser.add_argument(
        "--repeats-limit",
        type=int,
        default=None,
        help="Optional repeat cap for smoke tests (default: full 10 repeats = 50 folds).",
    )
    parser.add_argument(
        "--log",
        action="store_true",
        help="Append concise experiment summary to docs/auto_run_log.md.",
    )
    parser.add_argument(
        "--note",
        type=str,
        default="Step 2.2B-1A (v0.3 Final): Marginal MI Stability & Native Slot-Weighted SNI (F2 8 datasets x 4 K x 5x10 folds)",
    )
    args = parser.parse_args()

    # Enforce strict F2-only exclusion of Heart
    for dk in args.datasets:
        if dk not in fmi.F2_DATASETS:
            raise ValueError(
                f"Step 2.2B-1A is strictly F2-only {fmi.F2_DATASETS}. "
                f"Rejected dataset {dk!r} (Heart is explicitly excluded)."
            )

    t_all = time.perf_counter()
    n_folds_expected = (args.repeats_limit or 10) * 5
    fmi.verify_unique_fold_seeds(args.datasets, n_folds_expected)
    print(
        f"[Seed Gate PASS] Unique SHA-256 fold seeds verified for {len(args.datasets)} F2 datasets "
        f"x {n_folds_expected} folds x 4 tags (base_seed={fmi.BASE_SEED})."
    )

    ds_results: List[Dict[str, Any]] = []
    all_mi_raw: List[Dict[str, Any]] = []
    all_stability: List[Dict[str, Any]] = []
    all_folds: List[Dict[str, Any]] = []
    all_oof_repeats: List[Dict[str, Any]] = []
    all_summary: List[Dict[str, Any]] = []
    all_random_draws: List[Dict[str, Any]] = []
    all_voting_diag: List[Dict[str, Any]] = []
    meta_datasets: Dict[str, Any] = {}

    for ds_key in args.datasets:
        print(f"Running F2 dataset: {ds_key} ...", flush=True)
        dres = run_f2_dataset(
            ds_key=ds_key,
            data_dir=args.data_dir,
            k_values=args.k_values,
            repeats_limit=args.repeats_limit,
        )
        ds_results.append(dres)
        all_mi_raw.extend(dres["mi_per_fold_raw_rows"])
        all_stability.extend(dres["stability_rows"])
        all_folds.extend(dres["fold_detail_rows"])
        all_oof_repeats.extend(dres["oof_repeat_rows"])
        all_summary.extend(dres["summary_rows"])
        all_random_draws.extend(dres["random_draws_rows"])
        all_voting_diag.extend(dres["voting_diag_rows"])

        meta_datasets[ds_key] = {
            "display_name": dres["display_name"],
            "d_eff": dres["d_eff"],
            "n_samples": dres["n_samples"],
            "n_classes": dres["n_classes"],
            "n_repeats": dres["n_repeats"],
            "n_folds": dres["n_folds"],
            "data_sha256": dres["data_sha256"],
            "split_sha256": dres["split_sha256"],
            "keff_audit": dres["keff_audit"],
            "jitter_check": dres["jitter_check"],
            "elapsed_sec": round(dres["elapsed_sec"], 3),
        }
        print(
            f"  -> {ds_key} done in {dres['elapsed_sec']:.2f}s "
            f"(d_eff={dres['d_eff']}, folds={dres['n_folds']})",
            flush=True,
        )

    all_paired, all_kmi5 = build_paired_tests_and_kmi5_tables(ds_results, args.k_values)

    # Write all 10 mandated output files
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output_files = [
        "mi_per_fold_raw.csv",
        "mi_feature_stability_summary.csv",
        "f2_folds_r10_full.csv",
        "f2_oof_repeats_r10_full.csv",
        "f2_summary_r10_full.csv",
        "f2_random_draws_detail.csv",
        "f2_paired_tests_primary_and_controls.csv",
        "f2_voting_diagnostics.csv",
        "f2_sensitivity_kmi5.csv",
        "run_meta.json",
    ]
    _write_csv(args.out_dir / "mi_per_fold_raw.csv", all_mi_raw)
    _write_csv(args.out_dir / "mi_feature_stability_summary.csv", all_stability)
    _write_csv(args.out_dir / "f2_folds_r10_full.csv", all_folds)
    _write_csv(args.out_dir / "f2_oof_repeats_r10_full.csv", all_oof_repeats)
    _write_csv(args.out_dir / "f2_summary_r10_full.csv", all_summary)
    _write_csv(args.out_dir / "f2_random_draws_detail.csv", all_random_draws)
    _write_csv(args.out_dir / "f2_paired_tests_primary_and_controls.csv", all_paired)
    _write_csv(args.out_dir / "f2_voting_diagnostics.csv", all_voting_diag)
    _write_csv(args.out_dir / "f2_sensitivity_kmi5.csv", all_kmi5)

    total_elapsed = time.perf_counter() - t_all
    run_meta = {
        "spec_version": "Step 2.2B-1A v0.3 Final",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "scikit_learn_version": sklearn.__version__,
        "reproducibility_scope": (
            "Exact reproducibility holds under fixed Python/NumPy/SciPy/scikit-learn versions "
            "due to mutual_info_classif internal 1e-10 Gaussian jitter and NumPy RNG."
        ),
        "scope": "F2-only (8 pure-numeric datasets; Heart strictly excluded)",
        "base_seed": int(fmi.BASE_SEED),
        "seed_recipe": "(2026 + int(SHA256('<ds>_<tag>_fold_<g>').hexdigest()[:8], 16)) % 2**32",
        "seed_tags": ["mi", "perm_mi", "perm_mi_traj", "rand_w"],
        "default_n_neighbors": int(fmi.DEFAULT_N_NEIGHBORS),
        "sensitivity_n_neighbors": int(fmi.SENSITIVITY_N_NEIGHBORS),
        "m_random_draws": int(fmi.M_RANDOM_DRAWS),
        "rare_class_locality_warn_pct": float(fmi.RARE_CLASS_LOCALITY_WARN_PCT),
        "k_values": list(args.k_values),
        "repeats_limit": args.repeats_limit,
        "models": list(ALL_7_MODELS),
        "output_files": output_files,
        "datasets": meta_datasets,
        "total_elapsed_sec": round(total_elapsed, 3),
    }
    (args.out_dir / "run_meta.json").write_text(
        json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Concise terminal previews
    print("\n" + "=" * 98)
    print(f"Step 2.2B-1A (v0.3 Final) Complete in {total_elapsed:.2f}s | 10/10 files saved -> {args.out_dir}")
    print("=" * 98)

    print("\n[Summary 1] Feature-Level MI Stability & Concentration (k_mi=3)")
    print(
        f"{'Dataset':14s} | {'d':>2s} | {'Spear':>6s} | {'Kend':>6s} | {'Top50J':>6s} | "
        f"{'ENF/d':>5s} | {'MaxW':>5s} | {'ZeroW%':>6s} | {'k3v5':>5s} | {'Warn':>4s} | {'PermU':>5s}"
    )
    for r in all_stability:
        if r["k_mi"] != fmi.DEFAULT_N_NEIGHBORS:
            continue
        warn_s = "YES" if r["rare_class_locality_warning"] else "no"
        print(
            f"{r['dataset']:14s} | {r['d_eff']:2d} | {r['spearman_mean']:6.3f} | "
            f"{r['kendall_mean']:6.3f} | {r['top50_jaccard_mean']:6.3f} | "
            f"{r['enf_ratio_mean']:5.2f} | {r['max_weight_share_mean']:5.3f} | "
            f"{r['zero_weight_feat_pct_mean']:6.1f} | {r['spearman_k3_k5_mean']:5.3f} | "
            f"{warn_s:>4s} | {r['perm_mi_unique_vectors_mean']:5.1f}"
        )

    print("\n[Summary 2] Accuracy Primary & Control Holm Families (SNI-Multi-MI vs Multi / PermMI / RandW)")
    print(
        f"{'Dataset':14s} | {'K':>2s} | {'MI(%)':>6s} | {'dMulti':>7s}({'pH':>6s}) | "
        f"{'dPerm':>7s}({'pH':>6s},{'Attr':>4s}) | {'dRandW':>7s}({'pH':>6s})"
    )
    pmap = {
        (r["dataset"], r["K"], r["ref_algo"]): r
        for r in all_paired
        if r["metric"] == "accuracy"
    }
    for ds_key in args.datasets:
        for k_val in args.k_values:
            rm = pmap[(ds_key, k_val, "SNI-Multi")]
            rp = pmap[(ds_key, k_val, "SNI-Multi-PermMI")]
            rr = pmap[(ds_key, k_val, "SNI-Multi-RandW")]
            attr_short = "CONS" if rp["perm_attribution_status"] == "consistent" else "INCN"
            print(
                f"{ds_key:14s} | {k_val:2d} | {rm['mi_oof_mean']:6.2f} | "
                f"{rm['delta_fold_mean']:+7.2f}({rm['p_holm_family']:6.4f}) | "
                f"{rp['delta_fold_mean']:+7.2f}({rp['p_holm_family']:6.4f},{attr_short:>4s}) | "
                f"{rr['delta_fold_mean']:+7.2f}({rr['p_holm_family']:6.4f})"
            )

    if args.log:
        from sni.experiment_logger import log_experiment_run

        t1_rows = []
        for ds_key in args.datasets:
            for k_val in args.k_values:
                rm = pmap[(ds_key, k_val, "SNI-Multi")]
                rp = pmap[(ds_key, k_val, "SNI-Multi-PermMI")]
                rr = pmap[(ds_key, k_val, "SNI-Multi-RandW")]
                t1_rows.append(
                    [
                        ds_key,
                        str(k_val),
                        f"{rm['mi_oof_mean']:.2f}",
                        f"{rm['delta_fold_mean']:+.2f} (pH={rm['p_holm_family']:.4f})",
                        f"{rp['delta_fold_mean']:+.2f} (pH={rp['p_holm_family']:.4f}, {rp['perm_attribution_status']})",
                        f"{rr['delta_fold_mean']:+.2f} (pH={rr['p_holm_family']:.4f})",
                    ]
                )
        p_log = log_experiment_run(
            repo_root=ROOT,
            title="Step 2.2B-1A (v0.3 Final): Marginal MI Feature Weighting Independent Ablation (F2 8 datasets)",
            script_name="experiments/phase2/run_step2_2b1a_mi.py",
            config={
                "datasets": len(args.datasets),
                "K": list(args.k_values),
                "repeats": args.repeats_limit or 10,
                "k_mi_primary": int(fmi.DEFAULT_N_NEIGHBORS),
                "k_mi_sensitivity": int(fmi.SENSITIVITY_N_NEIGHBORS),
                "M_draws": int(fmi.M_RANDOM_DRAWS),
                "numpy_version": np.__version__,
                "sklearn_version": sklearn.__version__,
            },
            tables=[
                {
                    "subtitle": "Accuracy 主确认指标：SNI-Multi-MI vs SNI-Multi / PermMI / RandW (独立族 Holm 校正)",
                    "headers": ["Dataset", "K", "MI(%)", "vs Multi", "vs PermMI", "vs RandW"],
                    "rows": t1_rows,
                }
            ],
            note=args.note,
        )
        print(f"\n[自动记录完成] 已追加实验日志至: {p_log}")


if __name__ == "__main__":
    main()
