"""Step 2.3 (v0.4 Final): Sample-Space Local Geometric Proximity Shielding
(Gabriel Graph / Relative Neighborhood Graph) Independent Ablation Runner.

Strictly adheres to docs/step_2_3_protocol_v0.4.md:
- Scope: F2 (8 pure-numeric datasets) as primary confirmatory benchmark;
  F3 (Heart Statlog, 4 K levels) as strictly separated mixed-attribute supplement.
- 12-model comparison matrix per (dataset, K in {5, 10, 20, 30}):
  {kNN, DW-kNN, SNI-Multi, SNI-Set,
   GG-SNI-Multi, GG-SNI-Set, RNG-SNI-Multi, RNG-SNI-Set,
   GG-kNN, RNG-kNN, SizeMatched-kNN(GG), SizeMatched-kNN(RNG)}.
- Unified squared Euclidean distance tolerance eps_geo = 1e-12 (fixed, never tuned).
- 6 pre-specified independent Holm-Bonferroni test families (per metric):
  F2-Primary-GG (m=64), F2-Primary-RNG (m=64) [+ merged p_holm_primary128],
  F2-Mechanism-ShellOnGeom (m=128), F2-Confound-GeomVsSizeMatched (m=64),
  F2-Aux-vs-External (m=256), F3-Heart-Separate (m=16).
- Outputs all 8 mandated files under results/phase2/step2_3_geom_shield/ + --log.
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
import sklearn

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from msni import baselines, datasets, geom_shield as gs, metrics, preprocessing, splits, stats


METRIC_SPECS: Tuple[Tuple[str, bool], ...] = (
    ("accuracy", True),
    ("macro_f1", True),
    ("brier", False),
    ("log_loss", False),
)
METRIC_KEYS: Tuple[str, ...] = tuple(m for m, _ in METRIC_SPECS)

HEART_LIMITATION_NOTE = (
    "F3 mixed-attribute supplement only (continuous/binary/nominal/ordinal integer-encoded "
    "Euclidean distance); strictly excluded from F2 summaries and F2 Holm families."
)

# (family_name, model_a, model_b) -> delta = a - b
F2_PAIRED_SPECS: Tuple[Tuple[str, str, str], ...] = (
    # Family 1: F2-Primary-GG (m=64 = 2 x 8 x 4)
    ("F2-Primary-GG", "GG-SNI-Multi", "SNI-Multi"),
    ("F2-Primary-GG", "GG-SNI-Set", "SNI-Set"),
    # Family 2: F2-Primary-RNG (m=64 = 2 x 8 x 4)
    ("F2-Primary-RNG", "RNG-SNI-Multi", "SNI-Multi"),
    ("F2-Primary-RNG", "RNG-SNI-Set", "SNI-Set"),
    # Family 3: F2-Mechanism-ShellOnGeom (m=128 = 4 x 8 x 4)
    ("F2-Mechanism-ShellOnGeom", "GG-SNI-Multi", "GG-kNN"),
    ("F2-Mechanism-ShellOnGeom", "GG-SNI-Set", "GG-kNN"),
    ("F2-Mechanism-ShellOnGeom", "RNG-SNI-Multi", "RNG-kNN"),
    ("F2-Mechanism-ShellOnGeom", "RNG-SNI-Set", "RNG-kNN"),
    # Family 4: F2-Confound-GeomVsSizeMatched (m=64 = 2 x 8 x 4)
    ("F2-Confound-GeomVsSizeMatched", "GG-kNN", "SizeMatched-kNN(GG)"),
    ("F2-Confound-GeomVsSizeMatched", "RNG-kNN", "SizeMatched-kNN(RNG)"),
    # Family 5: F2-Aux-vs-External (m=256 = 8 x 8 x 4)
    ("F2-Aux-vs-External", "GG-SNI-Multi", "kNN"),
    ("F2-Aux-vs-External", "GG-SNI-Multi", "DW-kNN"),
    ("F2-Aux-vs-External", "GG-SNI-Set", "kNN"),
    ("F2-Aux-vs-External", "GG-SNI-Set", "DW-kNN"),
    ("F2-Aux-vs-External", "RNG-SNI-Multi", "kNN"),
    ("F2-Aux-vs-External", "RNG-SNI-Multi", "DW-kNN"),
    ("F2-Aux-vs-External", "RNG-SNI-Set", "kNN"),
    ("F2-Aux-vs-External", "RNG-SNI-Set", "DW-kNN"),
)

# Family 6: F3-Heart-Separate (m=16 = 4 x 4 K)
F3_HEART_PAIRED_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("F3-Heart-Separate", "GG-SNI-Multi", "SNI-Multi"),
    ("F3-Heart-Separate", "GG-SNI-Set", "SNI-Set"),
    ("F3-Heart-Separate", "RNG-SNI-Multi", "SNI-Multi"),
    ("F3-Heart-Separate", "RNG-SNI-Set", "SNI-Set"),
)


def _compute_metrics_dict(
    y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray
) -> Dict[str, float]:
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


def _direction(delta_mean: float, higher_is_better: bool, tol: float = 1e-12) -> str:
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


def run_dataset(
    ds_key: str,
    data_dir: Path,
    k_values: Sequence[int],
    repeats_limit: Optional[int] = None,
    eps_geo: float = gs.DEFAULT_GEO_EPS,
) -> Dict[str, Any]:
    """Execute full Step 2.3 protocol on one frozen dataset (F2 or F3)."""
    t0 = time.perf_counter()
    ds = datasets.load_verified_dataset(ds_key, data_dir)
    fold_assignment, split_meta = splits.load_verified_splits(ds_key, data_dir)

    n_samples = int(ds.X.shape[0])
    n_classes = int(len(ds.class_names))
    n_repeats_total = int(fold_assignment.shape[0])
    n_splits = int(np.max(fold_assignment)) + 1
    n_repeats = n_repeats_total if repeats_limit is None else min(int(repeats_limit), n_repeats_total)
    n_folds = n_repeats * n_splits
    k_list = [int(k) for k in k_values]
    k_max = max(k_list)

    fold_scores: Dict[Tuple[int, str, str], np.ndarray] = {
        (k, algo, mk): np.full(n_folds, np.nan, dtype=np.float64)
        for k in k_list
        for algo in gs.ALL_12_MODELS
        for mk in METRIC_KEYS
    }
    oof_pred: Dict[Tuple[int, str], np.ndarray] = {
        (k, algo): np.empty((n_repeats, n_samples), dtype=np.int64)
        for k in k_list
        for algo in gs.ALL_12_MODELS
    }
    oof_proba: Dict[Tuple[int, str], np.ndarray] = {
        (k, algo): np.empty((n_repeats, n_samples, n_classes), dtype=np.float64)
        for k in k_list
        for algo in gs.ALL_12_MODELS
    }

    diag_keys = (
        "n_gg", "n_rng", "rho_gg", "rho_rng",
        "no_pruning_gg", "no_pruning_rng", "collapse_1nn_gg", "collapse_1nn_rng", "gg_eq_rng",
        "base_s_uniq", "base_s_slots", "base_miss_side_pct", "base_empty_shell",
        "base_ess_multi", "base_ess_set", "base_max_share_multi", "base_max_share_set",
        "base_agree_1nn_multi", "base_agree_1nn_set",
        "gg_s_uniq", "gg_s_slots", "gg_miss_side_pct", "gg_empty_shell",
        "gg_ess_multi", "gg_ess_set", "gg_max_share_multi", "gg_max_share_set",
        "gg_agree_1nn_knn", "gg_agree_1nn_multi", "gg_agree_1nn_set",
        "rng_s_uniq", "rng_s_slots", "rng_miss_side_pct", "rng_empty_shell",
        "rng_ess_multi", "rng_ess_set", "rng_max_share_multi", "rng_max_share_set",
        "rng_agree_1nn_knn", "rng_agree_1nn_multi", "rng_agree_1nn_set",
        "gg_flip_multi", "gg_fix_multi", "gg_break_multi",
        "gg_flip_set", "gg_fix_set", "gg_break_set",
        "rng_flip_multi", "rng_fix_multi", "rng_break_multi",
        "rng_flip_set", "rng_fix_set", "rng_break_set",
    )
    diag_acc: Dict[int, Dict[str, List[np.ndarray]]] = {
        k: {dk: [] for dk in diag_keys} for k in k_list
    }
    geom_elapsed_by_k: Dict[int, float] = {k: 0.0 for k in k_list}

    # Squared-distance scale audit accumulators (evaluated at K=k_max across all folds)
    scale_tot_triples = 0.0
    scale_min_dq2 = float("inf")
    scale_max_dq2 = 0.0
    scale_min_dmj2 = float("inf")
    scale_max_dmj2 = 0.0
    scale_gg_nb = 0.0
    scale_rng_nb = 0.0
    scale_gg_eps = 0.0
    scale_rng_eps = 0.0

    fold_detail_rows: List[Dict[str, Any]] = []
    d_eff_seen: Optional[int] = None

    for gid, rep_idx, fold_idx, tr_idx, te_idx in splits.iter_folds(
        fold_assignment, repeats_limit=n_repeats
    ):
        prep = preprocessing.FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
        X_tr = prep.fit_transform(ds.X[tr_idx])
        X_te = prep.transform(ds.X[te_idx])
        y_tr = ds.y[tr_idx]
        y_te = ds.y[te_idx]
        d_eff_seen = int(X_tr.shape[1])

        cand_idx_max, cand_dists_max = baselines.find_exact_k_neighbors(
            X_tr, X_te, k=k_max, metric="euclidean"
        )

        for k_val in k_list:
            gres = gs.evaluate_geom_shield_on_fold(
                X_train=X_tr,
                y_train=y_tr,
                X_test=X_te,
                n_classes=n_classes,
                k=k_val,
                distance_metric="euclidean",
                eps_geo=eps_geo,
                precomputed_neighbors=(cand_idx_max, cand_dists_max),
            )
            geom_elapsed_by_k[k_val] += gres.geom_elapsed_sec

            if k_val == k_max:
                sa = gres.scale_audit
                scale_tot_triples += sa["n_triples"]
                if np.isfinite(sa["min_pos_dq2"]):
                    scale_min_dq2 = min(scale_min_dq2, sa["min_pos_dq2"])
                if np.isfinite(sa["max_dq2"]):
                    scale_max_dq2 = max(scale_max_dq2, sa["max_dq2"])
                if np.isfinite(sa["min_pos_dmj2"]):
                    scale_min_dmj2 = min(scale_min_dmj2, sa["min_pos_dmj2"])
                if np.isfinite(sa["max_dmj2"]):
                    scale_max_dmj2 = max(scale_max_dmj2, sa["max_dmj2"])
                scale_gg_nb += sa["gg_near_boundary_count"]
                scale_rng_nb += sa["rng_near_boundary_count"]
                scale_gg_eps += sa["gg_eps_band_count"]
                scale_rng_eps += sa["rng_eps_band_count"]

            for algo in gs.ALL_12_MODELS:
                yp, pb = gres.predictions[algo]
                oof_pred[(k_val, algo)][rep_idx, te_idx] = yp
                oof_proba[(k_val, algo)][rep_idx, te_idx] = pb
                md = _compute_metrics_dict(y_te, yp, pb)
                for mk in METRIC_KEYS:
                    fold_scores[(k_val, algo, mk)][gid] = md[mk]
                fold_detail_rows.append(
                    {
                        "dataset": ds_key,
                        "K": int(k_val),
                        "algo": algo,
                        "global_fold": int(gid),
                        "repeat": int(rep_idx),
                        "fold": int(fold_idx),
                        "accuracy": md["accuracy"],
                        "macro_f1": md["macro_f1"],
                        "brier": md["brier"],
                        "log_loss": md["log_loss"],
                    }
                )

            # Accumulate sample-level diagnostics & Flip/Fix/Break
            acc = diag_acc[k_val]
            sd = gres.sample_diag
            for dk in diag_keys:
                if dk in sd:
                    acc[dk].append(sd[dk])

            yp_bm = gres.predictions["SNI-Multi"][0]
            yp_bs = gres.predictions["SNI-Set"][0]
            for geo_tag in ("GG", "RNG"):
                gl = geo_tag.lower()
                yp_gm = gres.predictions[f"{geo_tag}-SNI-Multi"][0]
                yp_gs = gres.predictions[f"{geo_tag}-SNI-Set"][0]
                acc[f"{gl}_flip_multi"].append((yp_gm != yp_bm).astype(np.float64))
                acc[f"{gl}_fix_multi"].append(((yp_bm != y_te) & (yp_gm == y_te)).astype(np.float64))
                acc[f"{gl}_break_multi"].append(((yp_bm == y_te) & (yp_gm != y_te)).astype(np.float64))
                acc[f"{gl}_flip_set"].append((yp_gs != yp_bs).astype(np.float64))
                acc[f"{gl}_fix_set"].append(((yp_bs != y_te) & (yp_gs == y_te)).astype(np.float64))
                acc[f"{gl}_break_set"].append(((yp_bs == y_te) & (yp_gs != y_te)).astype(np.float64))

    # OOF 10-repeat metrics & summaries
    y_true = ds.y
    oof_repeat_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    oof_summary_map: Dict[Tuple[int, str, str], Tuple[float, float]] = {}

    for k_val in k_list:
        for algo in gs.ALL_12_MODELS:
            rep_ms = [
                _compute_metrics_dict(y_true, oof_pred[(k_val, algo)][r], oof_proba[(k_val, algo)][r])
                for r in range(n_repeats)
            ]
            for r in range(n_repeats):
                oof_repeat_rows.append(
                    {
                        "dataset": ds_key,
                        "K": int(k_val),
                        "algo": algo,
                        "repeat": int(r),
                        **rep_ms[r],
                    }
                )
            srow: Dict[str, Any] = {
                "dataset": ds_key,
                "display_name": ds.display_name,
                "d_eff": int(d_eff_seen or 0),
                "K": int(k_val),
                "algo": algo,
                "n_repeats": int(n_repeats),
            }
            for mk in METRIC_KEYS:
                mv, sv = _mean_std([rm[mk] for rm in rep_ms])
                srow[f"{mk}_mean"] = mv
                srow[f"{mk}_std"] = sv
                oof_summary_map[(k_val, algo, mk)] = (mv, sv)
            summary_rows.append(srow)

    # Geometric & shell diagnostics table (per K x geo in {GG, RNG})
    is_heart = ds_key == gs.F3_HEART_DATASET
    diag_rows: List[Dict[str, Any]] = []
    for k_val in k_list:
        acc = diag_acc[k_val]
        cat = {dk: np.concatenate(acc[dk]) for dk in diag_keys}
        n_oof = int(cat["n_gg"].size)
        for geo_tag in ("GG", "RNG"):
            gl = geo_tag.lower()
            sz = cat[f"n_{gl}"]
            row: Dict[str, Any] = {
                "dataset": ds_key,
                "display_name": ds.display_name,
                "d_eff": int(d_eff_seen or 0),
                "K": int(k_val),
                "geo": geo_tag,
                "n_oof_total": n_oof,
                "size_mean": float(np.mean(sz)),
                "size_std": float(np.std(sz, ddof=1 if n_oof > 1 else 0)),
                "size_min": float(np.min(sz)),
                "size_q1": float(np.percentile(sz, 25.0)),
                "size_median": float(np.percentile(sz, 50.0)),
                "size_q3": float(np.percentile(sz, 75.0)),
                "size_max": float(np.max(sz)),
                "rho_mean": float(np.mean(cat[f"rho_{gl}"])),
                "rho_std": float(np.std(cat[f"rho_{gl}"], ddof=1 if n_oof > 1 else 0)),
                "no_pruning_pct": 100.0 * float(np.mean(cat[f"no_pruning_{gl}"])),
                "collapse_1nn_pct": 100.0 * float(np.mean(cat[f"collapse_1nn_{gl}"])),
                "gg_eq_rng_pct": 100.0 * float(np.mean(cat["gg_eq_rng"])),
                "base_s_uniq_mean": float(np.mean(cat["base_s_uniq"])),
                "geo_s_uniq_mean": float(np.mean(cat[f"{gl}_s_uniq"])),
                "base_s_slots_mean": float(np.mean(cat["base_s_slots"])),
                "geo_s_slots_mean": float(np.mean(cat[f"{gl}_s_slots"])),
                "base_miss_side_pct_mean": float(np.mean(cat["base_miss_side_pct"])),
                "geo_miss_side_pct_mean": float(np.mean(cat[f"{gl}_miss_side_pct"])),
                "delta_miss_side_pct_mean": float(
                    np.mean(cat[f"{gl}_miss_side_pct"] - cat["base_miss_side_pct"])
                ),
                "base_empty_shell_pct": 100.0 * float(np.mean(cat["base_empty_shell"])),
                "geo_empty_shell_pct": 100.0 * float(np.mean(cat[f"{gl}_empty_shell"])),
                "base_ess_multi_mean": _nanmean_safe(cat["base_ess_multi"]),
                "geo_ess_multi_mean": _nanmean_safe(cat[f"{gl}_ess_multi"]),
                "base_ess_set_mean": _nanmean_safe(cat["base_ess_set"]),
                "geo_ess_set_mean": _nanmean_safe(cat[f"{gl}_ess_set"]),
                "base_max_share_multi_mean": _nanmean_safe(cat["base_max_share_multi"]),
                "geo_max_share_multi_mean": _nanmean_safe(cat[f"{gl}_max_share_multi"]),
                "base_max_share_set_mean": _nanmean_safe(cat["base_max_share_set"]),
                "geo_max_share_set_mean": _nanmean_safe(cat[f"{gl}_max_share_set"]),
                "base_agree_1nn_multi_pct": 100.0 * float(np.mean(cat["base_agree_1nn_multi"])),
                "base_agree_1nn_set_pct": 100.0 * float(np.mean(cat["base_agree_1nn_set"])),
                "geo_agree_1nn_knn_pct": 100.0 * float(np.mean(cat[f"{gl}_agree_1nn_knn"])),
                "geo_agree_1nn_multi_pct": 100.0 * float(np.mean(cat[f"{gl}_agree_1nn_multi"])),
                "geo_agree_1nn_set_pct": 100.0 * float(np.mean(cat[f"{gl}_agree_1nn_set"])),
                "flip_multi_pct": 100.0 * float(np.mean(cat[f"{gl}_flip_multi"])),
                "fix_multi_pct": 100.0 * float(np.mean(cat[f"{gl}_fix_multi"])),
                "break_multi_pct": 100.0 * float(np.mean(cat[f"{gl}_break_multi"])),
                "flip_set_pct": 100.0 * float(np.mean(cat[f"{gl}_flip_set"])),
                "fix_set_pct": 100.0 * float(np.mean(cat[f"{gl}_fix_set"])),
                "break_set_pct": 100.0 * float(np.mean(cat[f"{gl}_break_set"])),
                "geom_elapsed_sec_total": round(geom_elapsed_by_k[k_val], 4),
            }
            if is_heart:
                row["limitation_note"] = HEART_LIMITATION_NOTE
            diag_rows.append(row)

    elapsed = time.perf_counter() - t0
    scale_summary = {
        "k_audit": int(k_max),
        "n_triples_total": int(scale_tot_triples),
        "min_pos_dq2": float(scale_min_dq2) if np.isfinite(scale_min_dq2) else float("nan"),
        "max_dq2": float(scale_max_dq2),
        "min_pos_dmj2": float(scale_min_dmj2) if np.isfinite(scale_min_dmj2) else float("nan"),
        "max_dmj2": float(scale_max_dmj2),
        "gg_near_boundary_1e9_count": int(scale_gg_nb),
        "gg_near_boundary_1e9_pct": round(
            100.0 * scale_gg_nb / scale_tot_triples, 6
        ) if scale_tot_triples > 0 else 0.0,
        "rng_near_boundary_1e9_count": int(scale_rng_nb),
        "rng_near_boundary_1e9_pct": round(
            100.0 * scale_rng_nb / scale_tot_triples, 6
        ) if scale_tot_triples > 0 else 0.0,
        "gg_eps_1e12_band_count": int(scale_gg_eps),
        "rng_eps_1e12_band_count": int(scale_rng_eps),
    }

    return {
        "dataset": ds_key,
        "display_name": ds.display_name,
        "d_eff": int(d_eff_seen or 0),
        "n_samples": n_samples,
        "n_classes": n_classes,
        "n_repeats": n_repeats,
        "n_splits": n_splits,
        "n_folds": n_folds,
        "data_sha256": ds.metadata.get("file_sha256", ""),
        "split_sha256": split_meta.get("split_sha256", split_meta.get("file_sha256", "")),
        "elapsed_sec": float(elapsed),
        "scale_audit_summary": scale_summary,
        "fold_detail_rows": fold_detail_rows,
        "oof_repeat_rows": oof_repeat_rows,
        "summary_rows": summary_rows,
        "diag_rows": diag_rows,
        "fold_scores": fold_scores,
        "oof_summary_map": oof_summary_map,
    }


def build_f2_paired_tests(
    f2_results: List[Dict[str, Any]], k_values: Sequence[int]
) -> List[Dict[str, Any]]:
    """Build f2_paired_tests.csv with 5 independent per-metric Holm families +
    merged conservative reference p_holm_primary128."""
    k_list = [int(k) for k in k_values]
    all_rows: List[Dict[str, Any]] = []

    for mk, hib in METRIC_SPECS:
        metric_rows: List[Dict[str, Any]] = []
        for dres in f2_results:
            ds_key = dres["dataset"]
            n_splits = int(dres["n_splits"])
            for k_val in k_list:
                for fam_name, algo_a, algo_b in F2_PAIRED_SPECS:
                    a = dres["fold_scores"][(k_val, algo_a, mk)]
                    b = dres["fold_scores"][(k_val, algo_b, mk)]
                    am, asd = dres["oof_summary_map"][(k_val, algo_a, mk)]
                    bm, bsd = dres["oof_summary_map"][(k_val, algo_b, mk)]
                    tres = stats.nadeau_bengio_corrected_t_test(a, b, n_splits=n_splits)
                    ci_lo, ci_hi = stats.nadeau_bengio_corrected_ci(
                        a, b, n_splits=n_splits, confidence=0.95
                    )
                    metric_rows.append(
                        {
                            "metric": mk,
                            "higher_is_better": bool(hib),
                            "family": fam_name,
                            "family_size": 0,
                            "dataset": ds_key,
                            "K": int(k_val),
                            "algo": algo_a,
                            "ref_algo": algo_b,
                            "algo_oof_mean": float(am),
                            "algo_oof_std": float(asd),
                            "ref_oof_mean": float(bm),
                            "ref_oof_std": float(bsd),
                            "delta_fold_mean": float(tres["mean_diff"]),
                            "delta_fold_std": float(tres["std_diff"]),
                            "ci95_low": float(ci_lo),
                            "ci95_high": float(ci_hi),
                            "t_stat": float(tres["t_stat"]),
                            "p_raw": float(tres["p_value"]),
                            "p_holm_family": float("nan"),
                            "p_holm_primary128": float("nan"),
                            "significant_holm_family": False,
                            "significant_holm_primary128": False,
                            "direction": _direction(float(tres["mean_diff"]), hib),
                        }
                    )

        # Per-family Holm adjustment (within this metric)
        fam_idx: Dict[str, List[int]] = {}
        for i, r in enumerate(metric_rows):
            fam_idx.setdefault(r["family"], []).append(i)
        for fam_name, idxs in fam_idx.items():
            adj = stats.holm_bonferroni_adjust([metric_rows[i]["p_raw"] for i in idxs])
            for pos, i in enumerate(idxs):
                metric_rows[i]["family_size"] = int(len(idxs))
                metric_rows[i]["p_holm_family"] = float(adj[pos])
                metric_rows[i]["significant_holm_family"] = bool(
                    np.isfinite(adj[pos]) and (adj[pos] < 0.05)
                )

        # Merged primary128 Holm adjustment (F2-Primary-GG + F2-Primary-RNG, within this metric)
        p128_idxs = [
            i for i, r in enumerate(metric_rows)
            if r["family"] in ("F2-Primary-GG", "F2-Primary-RNG")
        ]
        if p128_idxs:
            adj128 = stats.holm_bonferroni_adjust([metric_rows[i]["p_raw"] for i in p128_idxs])
            for pos, i in enumerate(p128_idxs):
                metric_rows[i]["p_holm_primary128"] = float(adj128[pos])
                metric_rows[i]["significant_holm_primary128"] = bool(
                    np.isfinite(adj128[pos]) and (adj128[pos] < 0.05)
                )

        all_rows.extend(metric_rows)
    return all_rows


def build_f3_heart_table(
    heart_res: Dict[str, Any], k_values: Sequence[int]
) -> List[Dict[str, Any]]:
    """Build f3_heart_summary_and_tests.csv containing Heart 12-model OOF summaries
    and strictly separate F3-Heart-Separate (m=16 per metric) Holm paired tests."""
    k_list = [int(k) for k in k_values]
    n_splits = int(heart_res["n_splits"])
    rows: List[Dict[str, Any]] = []

    # 1) Summary rows (12 models x 4 K x 4 metrics)
    for mk, hib in METRIC_SPECS:
        for k_val in k_list:
            for algo in gs.ALL_12_MODELS:
                am, asd = heart_res["oof_summary_map"][(k_val, algo, mk)]
                rows.append(
                    {
                        "row_type": "f3_summary",
                        "metric": mk,
                        "higher_is_better": bool(hib),
                        "family": "",
                        "family_size": "",
                        "dataset": gs.F3_HEART_DATASET,
                        "K": int(k_val),
                        "algo": algo,
                        "ref_algo": "",
                        "algo_oof_mean": float(am),
                        "algo_oof_std": float(asd),
                        "ref_oof_mean": float("nan"),
                        "ref_oof_std": float("nan"),
                        "delta_fold_mean": float("nan"),
                        "delta_fold_std": float("nan"),
                        "ci95_low": float("nan"),
                        "ci95_high": float("nan"),
                        "t_stat": float("nan"),
                        "p_raw": float("nan"),
                        "p_holm_family": float("nan"),
                        "significant_holm_family": False,
                        "direction": "",
                        "limitation_note": HEART_LIMITATION_NOTE,
                    }
                )

    # 2) Paired test rows: F3-Heart-Separate (m=16 per metric)
    for mk, hib in METRIC_SPECS:
        m_rows: List[Dict[str, Any]] = []
        for k_val in k_list:
            for fam_name, algo_a, algo_b in F3_HEART_PAIRED_SPECS:
                a = heart_res["fold_scores"][(k_val, algo_a, mk)]
                b = heart_res["fold_scores"][(k_val, algo_b, mk)]
                am, asd = heart_res["oof_summary_map"][(k_val, algo_a, mk)]
                bm, bsd = heart_res["oof_summary_map"][(k_val, algo_b, mk)]
                tres = stats.nadeau_bengio_corrected_t_test(a, b, n_splits=n_splits)
                ci_lo, ci_hi = stats.nadeau_bengio_corrected_ci(
                    a, b, n_splits=n_splits, confidence=0.95
                )
                m_rows.append(
                    {
                        "row_type": "f3_paired_test",
                        "metric": mk,
                        "higher_is_better": bool(hib),
                        "family": fam_name,
                        "family_size": 0,
                        "dataset": gs.F3_HEART_DATASET,
                        "K": int(k_val),
                        "algo": algo_a,
                        "ref_algo": algo_b,
                        "algo_oof_mean": float(am),
                        "algo_oof_std": float(asd),
                        "ref_oof_mean": float(bm),
                        "ref_oof_std": float(bsd),
                        "delta_fold_mean": float(tres["mean_diff"]),
                        "delta_fold_std": float(tres["std_diff"]),
                        "ci95_low": float(ci_lo),
                        "ci95_high": float(ci_hi),
                        "t_stat": float(tres["t_stat"]),
                        "p_raw": float(tres["p_value"]),
                        "p_holm_family": float("nan"),
                        "significant_holm_family": False,
                        "direction": _direction(float(tres["mean_diff"]), hib),
                        "limitation_note": HEART_LIMITATION_NOTE,
                    }
                )
        adj = stats.holm_bonferroni_adjust([r["p_raw"] for r in m_rows])
        for pos, r in enumerate(m_rows):
            r["family_size"] = int(len(m_rows))
            r["p_holm_family"] = float(adj[pos])
            r["significant_holm_family"] = bool(np.isfinite(adj[pos]) and (adj[pos] < 0.05))
        rows.extend(m_rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Step 2.3 (v0.4 Final): GG/RNG Sample-Space Geometric Proximity Shielding Ablation"
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "phase2")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results" / "phase2" / "step2_3_geom_shield",
    )
    parser.add_argument(
        "--f2-datasets",
        nargs="*",
        default=list(gs.F2_DATASETS),
        help="Pure-numeric F2 datasets.",
    )
    parser.add_argument(
        "--skip-heart",
        action="store_true",
        help="Skip F3 Heart supplement (only for smoke tests; full runs include Heart).",
    )
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=list(gs.BASELINE_KS),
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
        default="Step 2.3 (v0.4 Final): GG/RNG Sample-Space Geometric Proximity Shielding (F2 8 datasets + F3 Heart, 12 models x 4 K x 5x10 folds)",
    )
    args = parser.parse_args()

    for dk in args.f2_datasets:
        if dk not in gs.F2_DATASETS:
            raise ValueError(
                f"F2 must contain only pure-numeric datasets {gs.F2_DATASETS}; got {dk!r}."
            )

    t_all = time.perf_counter()
    f2_results: List[Dict[str, Any]] = []
    f2_folds: List[Dict[str, Any]] = []
    f2_oof_reps: List[Dict[str, Any]] = []
    f2_summary: List[Dict[str, Any]] = []
    f2_diag: List[Dict[str, Any]] = []
    meta_datasets: Dict[str, Any] = {}

    for ds_key in args.f2_datasets:
        print(f"Running F2 dataset: {ds_key} ...", flush=True)
        dres = run_dataset(
            ds_key=ds_key,
            data_dir=args.data_dir,
            k_values=args.k_values,
            repeats_limit=args.repeats_limit,
            eps_geo=gs.DEFAULT_GEO_EPS,
        )
        f2_results.append(dres)
        f2_folds.extend(dres["fold_detail_rows"])
        f2_oof_reps.extend(dres["oof_repeat_rows"])
        f2_summary.extend(dres["summary_rows"])
        f2_diag.extend(dres["diag_rows"])
        meta_datasets[ds_key] = {
            "group": "F2_pure_numeric",
            "display_name": dres["display_name"],
            "d_eff": dres["d_eff"],
            "n_samples": dres["n_samples"],
            "n_classes": dres["n_classes"],
            "n_repeats": dres["n_repeats"],
            "n_folds": dres["n_folds"],
            "data_sha256": dres["data_sha256"],
            "split_sha256": dres["split_sha256"],
            "scale_audit_summary": dres["scale_audit_summary"],
            "elapsed_sec": round(dres["elapsed_sec"], 3),
        }
        print(
            f"  -> {ds_key} done in {dres['elapsed_sec']:.2f}s (d_eff={dres['d_eff']}, folds={dres['n_folds']})",
            flush=True,
        )

    f2_paired = build_f2_paired_tests(f2_results, args.k_values)

    f3_heart_rows: List[Dict[str, Any]] = []
    f3_heart_diag: List[Dict[str, Any]] = []
    if not args.skip_heart:
        print("Running F3 mixed-attribute supplement: heart ...", flush=True)
        hres = run_dataset(
            ds_key=gs.F3_HEART_DATASET,
            data_dir=args.data_dir,
            k_values=args.k_values,
            repeats_limit=args.repeats_limit,
            eps_geo=gs.DEFAULT_GEO_EPS,
        )
        f3_heart_rows = build_f3_heart_table(hres, args.k_values)
        f3_heart_diag = hres["diag_rows"]
        meta_datasets[gs.F3_HEART_DATASET] = {
            "group": "F3_mixed_attribute_supplement",
            "display_name": hres["display_name"],
            "d_eff": hres["d_eff"],
            "n_samples": hres["n_samples"],
            "n_classes": hres["n_classes"],
            "n_repeats": hres["n_repeats"],
            "n_folds": hres["n_folds"],
            "data_sha256": hres["data_sha256"],
            "split_sha256": hres["split_sha256"],
            "scale_audit_summary": hres["scale_audit_summary"],
            "elapsed_sec": round(hres["elapsed_sec"], 3),
            "limitation_note": HEART_LIMITATION_NOTE,
        }
        print(
            f"  -> heart (F3) done in {hres['elapsed_sec']:.2f}s (d_eff={hres['d_eff']}, folds={hres['n_folds']})",
            flush=True,
        )

    # Save all 8 mandated output files
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output_files = [
        "f2_folds_r10_full.csv",
        "f2_oof_repeats_r10_full.csv",
        "f2_summary_r10_full.csv",
        "f2_paired_tests.csv",
        "f2_geom_diagnostics.csv",
        "f3_heart_summary_and_tests.csv",
        "f3_heart_diagnostics.csv",
        "run_meta.json",
    ]
    _write_csv(args.out_dir / "f2_folds_r10_full.csv", f2_folds)
    _write_csv(args.out_dir / "f2_oof_repeats_r10_full.csv", f2_oof_reps)
    _write_csv(args.out_dir / "f2_summary_r10_full.csv", f2_summary)
    _write_csv(args.out_dir / "f2_paired_tests.csv", f2_paired)
    _write_csv(args.out_dir / "f2_geom_diagnostics.csv", f2_diag)
    _write_csv(args.out_dir / "f3_heart_summary_and_tests.csv", f3_heart_rows)
    _write_csv(args.out_dir / "f3_heart_diagnostics.csv", f3_heart_diag)

    total_elapsed = time.perf_counter() - t_all
    run_meta = {
        "spec_version": "Step 2.3 v0.4 Final (Frozen)",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "scikit_learn_version": sklearn.__version__,
        "eps_geo_locked": float(gs.DEFAULT_GEO_EPS),
        "shell_tol_locked": float(gs.DEFAULT_SHELL_TOL),
        "k_values": list(args.k_values),
        "repeats_limit": args.repeats_limit,
        "models": list(gs.ALL_12_MODELS),
        "output_files": output_files,
        "datasets": meta_datasets,
        "total_elapsed_sec": round(total_elapsed, 3),
    }
    (args.out_dir / "run_meta.json").write_text(
        json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Concise terminal preview
    print("\n" + "=" * 102)
    print(f"Step 2.3 (v0.4 Final) Complete in {total_elapsed:.2f}s | 8/8 files saved -> {args.out_dir}")
    print("=" * 102)

    print("\n[Preview 1] F2 Pruning & Shell Dynamics at K=20 (GG vs RNG)")
    print(
        f"{'Dataset':14s} | {'d':>2s} | {'Geo':>3s} | {'|N_geo|':>7s} | {'Rho%':>5s} | "
        f"{'NoPrun%':>7s} | {'Col1NN%':>7s} | {'Miss% (b->g)':>13s} | {'Empty%':>6s}"
    )
    k_prev = 20 if 20 in args.k_values else args.k_values[-1]
    for r in f2_diag:
        if r["K"] != k_prev:
            continue
        ms = f"{r['base_miss_side_pct_mean']:4.1f}->{r['geo_miss_side_pct_mean']:4.1f}"
        print(
            f"{r['dataset']:14s} | {r['d_eff']:2d} | {r['geo']:>3s} | {r['size_mean']:7.2f} | "
            f"{100.0 * r['rho_mean']:5.1f} | {r['no_pruning_pct']:7.1f} | {r['collapse_1nn_pct']:7.1f} | "
            f"{ms:>13s} | {r['geo_empty_shell_pct']:6.2f}"
        )

    print(f"\n[Preview 2] F2 Accuracy Primary Deltas at K={k_prev} (vs Matched SNI Base, pH128)")
    pmap = {
        (r["dataset"], r["K"], r["algo"]): r
        for r in f2_paired
        if r["metric"] == "accuracy" and r["family"] in ("F2-Primary-GG", "F2-Primary-RNG")
    }
    print(
        f"{'Dataset':14s} | {'GG-M vs M (pH128)':>18s} | {'GG-S vs S (pH128)':>18s} | "
        f"{'RNG-M vs M (pH128)':>18s} | {'RNG-S vs S (pH128)':>18s}"
    )
    for dk in args.f2_datasets:
        cells = []
        for al in ("GG-SNI-Multi", "GG-SNI-Set", "RNG-SNI-Multi", "RNG-SNI-Set"):
            rr = pmap[(dk, k_prev, al)]
            cells.append(f"{rr['delta_fold_mean']:+6.2f} ({rr['p_holm_primary128']:6.4f})")
        print(f"{dk:14s} | " + " | ".join(f"{c:>18s}" for c in cells))

    if args.log:
        from sni.experiment_logger import log_experiment_run

        t_rows = []
        for dk in args.f2_datasets:
            for kv in args.k_values:
                row_l = [dk, str(kv)]
                for al in ("GG-SNI-Multi", "GG-SNI-Set", "RNG-SNI-Multi", "RNG-SNI-Set"):
                    rr = pmap[(dk, kv, al)]
                    row_l.append(f"{rr['delta_fold_mean']:+.2f} (p128={rr['p_holm_primary128']:.4f})")
                t_rows.append(row_l)
        p_log = log_experiment_run(
            repo_root=ROOT,
            title="Step 2.3 (v0.4 Final): GG/RNG Sample-Space Geometric Proximity Shielding Ablation",
            script_name="experiments/phase2/run_step2_3_geom_shield.py",
            config={
                "f2_datasets": len(args.f2_datasets),
                "f3_heart_included": not args.skip_heart,
                "K": list(args.k_values),
                "repeats": args.repeats_limit or 10,
                "eps_geo": float(gs.DEFAULT_GEO_EPS),
                "numpy_version": np.__version__,
                "sklearn_version": sklearn.__version__,
            },
            tables=[
                {
                    "subtitle": "F2 Accuracy Primary Comparisons vs Matched SNI Base (merged p_holm_primary128)",
                    "headers": ["Dataset", "K", "GG-Multi", "GG-Set", "RNG-Multi", "RNG-Set"],
                    "rows": t_rows,
                }
            ],
            note=args.note,
        )
        print(f"\n[自动记录完成] 已追加实验日志至: {p_log}")


if __name__ == "__main__":
    main()