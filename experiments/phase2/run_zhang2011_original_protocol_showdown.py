"""Original Zhang (2011) Missing-Rate Protocol Showdown (All 9 Datasets, 4-Core Parallel).

Faithfully reproduces the Zhang (2011, Applied Intelligence 35:123-133) missing-rate
evaluation protocol (missing rates: 5%, 10%, 20%, 40%; random Monte Carlo splits)
across ALL 9 original datasets, and compares our frozen Stage 1/2 `LCC-Shell`
(gamma=0.01, tie_ridge=1e-4, tau=1e-3, max_iter=2000; ZERO hyperparameter tuning)
head-to-head against:
  1. Published Zhang (2011) Table 2 / Fig. 4 reference numbers;
  2. Exact Phase 1 original protocol reproduction (`Orig_kNNI(LOOCV)` & `Orig_SNI(LOOCV)`,
     centered_euclidean + LOOCV optimal s in [1..30]);
  3. Fair Euclidean fixed-K comparison on the EXACT SAME random splits
     (`SNI_Euc(K=20)` vs `LCC_Shell(K=20)`).

Strictly read-only on all frozen `src/sni/`, `src/msni/`, and Stage 1/2/3 artifacts.
Saves CSVs + 3x3 curve plot to `results/phase2/zhang2011_original_protocol/`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from msni import baselines, lcc_shell, preprocessing, prob_calibration as pc
from sni import datasets as sni_ds
from sni.mixed_distance import MixedSNIScaler
from sni.mixed_sni import (
    MixedOriginalKNNI,
    MixedOriginalSNI,
    find_mixed_k_neighbors_batch,
    select_s_mixed_loocv,
)

DEFAULT_DATA_DIR = ROOT / "data"
DEFAULT_OUT_DIR = ROOT / "results" / "phase2" / "zhang2011_original_protocol"
MISSING_RATES: Tuple[float, ...] = (0.05, 0.10, 0.20, 0.40)
CHUNK_SIZE: int = 400

PAPER_TABLE2_CLS: Dict[str, Dict[float, Tuple[float, float]]] = {
    "Iris": {
        0.05: (94.40, 87.54),
        0.10: (94.02, 86.96),
        0.20: (93.79, 87.04),
        0.40: (93.98, 86.91),
    },
    "Wine": {
        0.05: (96.07, 95.79),
        0.10: (95.97, 95.63),
        0.20: (96.13, 95.69),
        0.40: (95.70, 94.84),
    },
    "Letter": {
        0.05: (96.57, 96.17),
        0.10: (96.47, 96.10),
        0.20: (96.20, 95.80),
        0.40: (95.36, 94.91),
    },
}

PAPER_FIG4_REF: Dict[str, str] = {
    "Stock": "SNI~0.63-0.76 vs kNNI~0.72-0.84 (10% diff=0.0864)",
    "Housing": "SNI~3.52-4.21 vs kNNI~3.63-4.29 (5% diff=0.1158)",
    "Auto-mpg": "SNI~2.98-3.27 vs kNNI~3.62-3.76 (5% diff=0.6353)",
    "BodyFat": "SNI~2.83-3.09 vs kNNI~2.88-3.12 (with Density; 13-col ~5.3-5.6)",
    "Abalone": "Rings std ~2.2-2.3 (Paper Fig.4 ~0.017-0.021 was [0,1] body-size col)",
    "Delta": "SNI~1.77e-4 vs kNNI~1.93e-4 (10% diff=1.5e-5)",
}


def _select_s_cls_loocv_fast(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    n_classes: int,
    metric: str = "centered_euclidean",
    s_max: int = 30,
    loocv_cap: int = 1200,
    seed: int = 42,
) -> int:
    n_tr = X_tr.shape[0]
    k_max = min(int(s_max), n_tr - 1)
    if k_max <= 1:
        return 1

    if metric == "centered_euclidean":
        X_use = X_tr - np.mean(X_tr, axis=1, keepdims=True)
    else:
        X_use = X_tr

    if n_tr > loocv_cap:
        rng = np.random.default_rng(seed)
        eval_idx = rng.choice(n_tr, size=loocv_cap, replace=False)
    else:
        eval_idx = np.arange(n_tr)

    X_eval = X_use[eval_idx]
    y_eval = y_tr[eval_idx]
    n_ev = eval_idx.shape[0]

    nbr_y = np.empty((n_ev, k_max), dtype=np.int64)
    x_tr_sq = np.sum(X_use * X_use, axis=1)
    for st in range(0, n_ev, CHUNK_SIZE):
        ed = min(st + CHUNK_SIZE, n_ev)
        Xe = X_eval[st:ed]
        d2 = np.sum(Xe * Xe, axis=1, keepdims=True) + x_tr_sq[None, :] - 2.0 * (Xe @ X_use.T)
        np.maximum(d2, 0.0, out=d2)
        rows = np.arange(ed - st)
        d2[rows, eval_idx[st:ed]] = np.inf
        part = np.argpartition(d2, kth=k_max - 1, axis=1)[:, :k_max]
        part_d2 = np.take_along_axis(d2, part, axis=1)
        order = np.argsort(part_d2, axis=1, kind="mergesort")
        top_idx = np.take_along_axis(part, order, axis=1)
        nbr_y[st:ed] = y_tr[top_idx]

    votes = np.zeros((n_ev, n_classes), dtype=np.int32)
    best_s = 1
    best_err = n_ev + 1
    for s in range(1, k_max + 1):
        np.add.at(votes, (np.arange(n_ev), nbr_y[:, s - 1]), 1)
        pred_s = np.argmax(votes, axis=1)
        err_s = int(np.sum(pred_s != y_eval))
        if err_s < best_err:
            best_err = err_s
            best_s = s
    return best_s


def _eval_cls_chunked_metric(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    n_classes: int,
    k: int,
    metric: str,
    run_lcc: bool = False,
) -> Dict[str, Any]:
    n_te = X_te.shape[0]
    k_eff = min(int(k), X_tr.shape[0])
    gc = np.bincount(y_tr, minlength=n_classes)

    yp_knn = np.empty(n_te, dtype=np.int64)
    yp_sni = np.empty(n_te, dtype=np.int64)
    yp_lcc = np.empty(n_te, dtype=np.int64) if run_lcc else None
    lcc_sizes = np.empty(n_te, dtype=np.float64) if run_lcc else None
    sni_sizes = np.empty(n_te, dtype=np.float64)

    for st in range(0, n_te, CHUNK_SIZE):
        ed = min(st + CHUNK_SIZE, n_te)
        Xq = X_te[st:ed]
        cand_idx, cand_dists = baselines.find_exact_k_neighbors(
            X_tr, Xq, k=k_eff, metric=metric
        )
        base_preds, sdiag = baselines.evaluate_baselines_on_fold(
            X_tr, y_tr, Xq, n_classes=n_classes, k=k_eff,
            distance_metric=metric, include_dw_knn=False,
            precomputed_neighbors=(cand_idx, cand_dists),
        )
        yp_knn[st:ed] = base_preds["kNN"][0]
        yp_sni[st:ed] = base_preds["SNI-Multi"][0]
        if "s_uniq" in sdiag:
            sni_sizes[st:ed] = sdiag["s_uniq"]
        else:
            sc_tmp, _ = baselines.compute_shell_slots_by_index(X_tr, Xq, cand_idx)
            sni_sizes[st:ed] = np.sum(sc_tmp > 0, axis=1)

        if run_lcc:
            lcc_out = lcc_shell.evaluate_lcc_shell_on_fold(
                X_tr, y_tr, Xq, n_classes=n_classes, k=k_eff,
                precomputed_neighbors=(cand_idx, cand_dists),
            )
            pr_raw = lcc_out["predictions"]["LCC-W"][1]
            pr_lap = pc.smooth_probabilities(pr_raw, lcc_out["ess"], method="laplace", alpha=0.25)
            yp_lcc[st:ed] = pc.predict_from_smoothed_proba(
                pr_lap, gc, lcc_out["active_mask"], y_tr[cand_idx], cand_dists
            )
            lcc_sizes[st:ed] = np.sum(lcc_out["active_mask"], axis=1)

    out: Dict[str, Any] = {
        "yp_knn": yp_knn,
        "yp_sni": yp_sni,
        "sni_size": float(np.mean(sni_sizes)),
    }
    if run_lcc:
        out["yp_lcc"] = yp_lcc
        out["lcc_size"] = float(np.mean(lcc_sizes))
    return out


def _cls_trial_batch_worker(
    args: Tuple[np.ndarray, np.ndarray, int, float, List[int], int, int, int],
) -> Dict[str, Any]:
    X, y, n_classes, rate, trial_ids, lcc_k, loocv_cap, base_seed = args
    n_samples = X.shape[0]
    n_miss = max(1, int(round(n_samples * rate)))

    acc_orig_knni, acc_orig_sni = [], []
    acc_euc_knn, acc_euc_sni, acc_euc_lcc = [], [], []
    s_opt_list, sz_sni_list, sz_lcc_list = [], [], []

    for tid in trial_ids:
        rng = np.random.default_rng(base_seed + tid * 1009 + int(round(rate * 1000)))
        perm = rng.permutation(n_samples)
        te_idx = perm[:n_miss]
        tr_idx = perm[n_miss:]

        prep = preprocessing.FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
        X_tr = prep.fit_transform(X[tr_idx])
        X_te = prep.transform(X[te_idx])
        y_tr, y_te = y[tr_idx], y[te_idx]

        s_opt = _select_s_cls_loocv_fast(
            X_tr, y_tr, n_classes=n_classes, metric="centered_euclidean",
            s_max=30, loocv_cap=loocv_cap, seed=base_seed + tid,
        )
        s_opt_list.append(float(s_opt))
        res_orig = _eval_cls_chunked_metric(
            X_tr, y_tr, X_te, n_classes=n_classes, k=s_opt,
            metric="centered_euclidean", run_lcc=False,
        )
        acc_orig_knni.append(100.0 * float(np.mean(res_orig["yp_knn"] == y_te)))
        acc_orig_sni.append(100.0 * float(np.mean(res_orig["yp_sni"] == y_te)))

        res_euc = _eval_cls_chunked_metric(
            X_tr, y_tr, X_te, n_classes=n_classes, k=lcc_k,
            metric="euclidean", run_lcc=True,
        )
        acc_euc_knn.append(100.0 * float(np.mean(res_euc["yp_knn"] == y_te)))
        acc_euc_sni.append(100.0 * float(np.mean(res_euc["yp_sni"] == y_te)))
        acc_euc_lcc.append(100.0 * float(np.mean(res_euc["yp_lcc"] == y_te)))
        sz_sni_list.append(res_euc["sni_size"])
        sz_lcc_list.append(res_euc["lcc_size"])

    return {
        "orig_knni": acc_orig_knni,
        "orig_sni": acc_orig_sni,
        "euc_knn": acc_euc_knn,
        "euc_sni": acc_euc_sni,
        "euc_lcc": acc_euc_lcc,
        "s_opt": s_opt_list,
        "sz_sni": sz_sni_list,
        "sz_lcc": sz_lcc_list,
    }


def _eval_reg_euc_chunked(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    k: int,
) -> Dict[str, Any]:
    n_te = X_te.shape[0]
    k_eff = min(int(k), X_tr.shape[0])
    pred_knn = np.empty(n_te, dtype=np.float64)
    pred_sni = np.empty(n_te, dtype=np.float64)
    pred_lcc = np.empty(n_te, dtype=np.float64)
    sz_sni = np.empty(n_te, dtype=np.float64)
    sz_lcc = np.empty(n_te, dtype=np.float64)

    for st in range(0, n_te, CHUNK_SIZE):
        ed = min(st + CHUNK_SIZE, n_te)
        Xq = X_te[st:ed]
        m_c = ed - st
        cand_idx, cand_dists = baselines.find_exact_k_neighbors(
            X_tr, Xq, k=k_eff, metric="euclidean"
        )
        cand_y = y_tr[cand_idx]

        pred_knn[st:ed] = np.mean(cand_y, axis=1)

        slot_counts, _ = baselines.compute_shell_slots_by_index(X_tr, Xq, cand_idx)
        sz_sni[st:ed] = np.sum(slot_counts > 0, axis=1).astype(np.float64)
        sc_f = slot_counts.astype(np.float64)
        tot_s = np.sum(sc_f, axis=1)
        sum_d = np.sum(sc_f * cand_dists, axis=1)
        for i in range(m_c):
            if tot_s[i] <= 0.0:
                pred_sni[st + i] = float(cand_y[i, 0])
            elif tot_s[i] <= 1.0 or sum_d[i] <= 1e-15:
                pred_sni[st + i] = float(np.sum(sc_f[i] * cand_y[i]) / tot_s[i])
            else:
                w_slot = sc_f[i] * (1.0 - cand_dists[i] / sum_d[i])
                ws = float(np.sum(w_slot))
                pred_sni[st + i] = (
                    float(np.sum(w_slot * cand_y[i]) / ws)
                    if ws > 1e-15
                    else float(np.sum(sc_f[i] * cand_y[i]) / tot_s[i])
                )

        tau = float(getattr(lcc_shell, "DEFAULT_LCC_ACTIVE_TAU", 1e-3))
        W_raw = lcc_shell.solve_lcc_weights_batch(X_tr, Xq, cand_idx, cand_dists)
        act_m = W_raw > tau
        W_norm = np.where(act_m, W_raw, 0.0)
        row_sum = np.sum(W_norm, axis=1, keepdims=True)
        empty = row_sum[:, 0] <= 0.0
        if np.any(empty):
            e_rows = np.where(empty)[0]
            top_j = np.argmax(W_raw[e_rows], axis=1)
            act_m[e_rows] = False
            act_m[e_rows, top_j] = True
            W_norm[e_rows] = 0.0
            W_norm[e_rows, top_j] = 1.0
            row_sum[e_rows] = 1.0
        W_norm = W_norm / row_sum
        sz_lcc[st:ed] = np.sum(act_m, axis=1).astype(np.float64)
        pred_lcc[st:ed] = np.sum(W_norm * cand_y, axis=1)

    return {
        "pred_knn": pred_knn,
        "pred_sni": pred_sni,
        "pred_lcc": pred_lcc,
        "sni_size": float(np.mean(sz_sni)),
        "lcc_size": float(np.mean(sz_lcc)),
    }


def _reg_trial_batch_worker(
    args: Tuple[np.ndarray, np.ndarray, List[int], List[int], List[int], float, List[int], int, int, int],
) -> Dict[str, Any]:
    X, y, cont_cols, bin_cols, cat_cols, rate, trial_ids, lcc_k, loocv_cap, base_seed = args
    n_samples = X.shape[0]
    n_miss = max(1, int(round(n_samples * rate)))
    is_large = n_samples > 1500
    s_candidates = list(range(1, 31))

    rmse_orig_knni, rmse_orig_sni = [], []
    rmse_euc_knn, rmse_euc_sni, rmse_euc_lcc = [], [], []
    s_opt_list, sz_sni_list, sz_lcc_list = [], [], []

    for tid in trial_ids:
        rng = np.random.default_rng(base_seed + tid * 1009 + int(round(rate * 1000)))
        perm = rng.permutation(n_samples)
        te_idx = perm[:n_miss]
        tr_idx = perm[n_miss:]
        y_tr, y_te = y[tr_idx], y[te_idx]

        scaler_m = MixedSNIScaler(cont_cols=cont_cols, mode="minmax_01")
        X_tr_m = scaler_m.fit_transform(X[tr_idx])
        X_te_m = scaler_m.transform(X[te_idx])
        s_opt = select_s_mixed_loocv(
            X_tr_m, y_tr, s_candidates,
            cont_cols=cont_cols, bin_cols=bin_cols, cat_cols=cat_cols,
            cont_metric="centered_euclidean", combine_mode="per_attribute",
            max_eval_samples=loocv_cap if is_large else None,
            seed=base_seed + tid,
        )
        s_opt_list.append(float(s_opt))
        shared_nbrs = find_mixed_k_neighbors_batch(
            X_tr_m, X_te_m, k=s_opt,
            cont_cols=cont_cols, bin_cols=bin_cols, cat_cols=cat_cols,
            cont_metric="centered_euclidean", combine_mode="per_attribute",
        )
        pred_ok = MixedOriginalKNNI(
            k=s_opt, cont_cols=cont_cols, bin_cols=bin_cols, cat_cols=cat_cols,
            cont_metric="centered_euclidean", combine_mode="per_attribute",
        ).fit(X_tr_m, y_tr).predict_batch(X_te_m, precomputed_neighbors=shared_nbrs)
        pred_os = MixedOriginalSNI(
            s=s_opt, cont_cols=cont_cols, bin_cols=bin_cols, cat_cols=cat_cols,
            cont_metric="centered_euclidean", combine_mode="per_attribute",
            discrete_shell_mode="nearest_match", deduplicate=False,
        ).fit(X_tr_m, y_tr).predict_batch(X_te_m, precomputed_neighbors=shared_nbrs)
        rmse_orig_knni.append(float(np.sqrt(np.mean((y_te - pred_ok) ** 2))))
        rmse_orig_sni.append(float(np.sqrt(np.mean((y_te - pred_os) ** 2))))

        prep = preprocessing.FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
        X_tr_e = prep.fit_transform(X[tr_idx])
        X_te_e = prep.transform(X[te_idx])
        res_e = _eval_reg_euc_chunked(X_tr_e, y_tr, X_te_e, k=lcc_k)
        rmse_euc_knn.append(float(np.sqrt(np.mean((y_te - res_e["pred_knn"]) ** 2))))
        rmse_euc_sni.append(float(np.sqrt(np.mean((y_te - res_e["pred_sni"]) ** 2))))
        rmse_euc_lcc.append(float(np.sqrt(np.mean((y_te - res_e["pred_lcc"]) ** 2))))
        sz_sni_list.append(res_e["sni_size"])
        sz_lcc_list.append(res_e["lcc_size"])

    return {
        "orig_knni": rmse_orig_knni,
        "orig_sni": rmse_orig_sni,
        "euc_knn": rmse_euc_knn,
        "euc_sni": rmse_euc_sni,
        "euc_lcc": rmse_euc_lcc,
        "s_opt": s_opt_list,
        "sz_sni": sz_sni_list,
        "sz_lcc": sz_lcc_list,
    }


def _split_trial_batches(n_trials: int, n_workers: int) -> List[List[int]]:
    n_batches = max(1, min(n_trials, n_workers * 4))
    arr = np.array_split(np.arange(n_trials, dtype=int), n_batches)
    return [a.tolist() for a in arr if a.size > 0]


def _plot_all9_showdown(cls_df: pd.DataFrame, reg_df: pd.DataFrame, save_path: Path) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(15.0, 11.2), constrained_layout=True)
    axes_flat = axes.ravel()
    x_pos = np.arange(len(MISSING_RATES))
    x_lbl = ["5%", "10%", "20%", "40%"]

    idx = 0
    for ds_name in ("Iris", "Wine", "Letter"):
        sub = cls_df[cls_df["dataset"] == ds_name].sort_values("missing_rate")
        ax = axes_flat[idx]
        idx += 1
        ax.plot(x_pos, sub["paper_sni"], "k--^", lw=1.4, ms=5, alpha=0.75, label="Paper SNI (2011)")
        ax.plot(x_pos, sub["orig_sni"], "s-", color="#ff7f0e", lw=1.7, ms=5, label="Repro SNI (LOOCV)")
        ax.plot(x_pos, sub["euc_sni"], "o:", color="#8c564b", lw=1.5, ms=5, label="SNI-Euc (K=20)")
        ax.plot(x_pos, sub["euc_lcc"], "D-", color="#1f77b4", lw=2.2, ms=6, label="LCC-Shell (K=20)")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_lbl)
        ax.set_xlabel("Missing Rate")
        ax.set_ylabel("Accuracy (%)  [Higher = Better]")
        ax.set_title(f"[Table 2 Cls] {ds_name} (T={int(sub['n_trials'].iloc[0])})", fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.legend(fontsize=8.0, loc="best")

    for ds_name in ("Stock", "Housing", "Auto-mpg", "BodyFat", "Abalone", "Delta"):
        sub = reg_df[reg_df["dataset"] == ds_name].sort_values("missing_rate")
        ax = axes_flat[idx]
        idx += 1
        ax.plot(x_pos, sub["orig_knni"], "r--o", lw=1.4, ms=5, alpha=0.8, label="Orig kNNI (LOOCV)")
        ax.plot(x_pos, sub["orig_sni"], "s-", color="#ff7f0e", lw=1.7, ms=5, label="Orig SNI (LOOCV)")
        ax.plot(x_pos, sub["euc_sni"], "^:", color="#8c564b", lw=1.5, ms=5, label="SNI-Euc (K=20)")
        ax.plot(x_pos, sub["euc_lcc"], "D-", color="#1f77b4", lw=2.2, ms=6, label="LCC-Shell (K=20)")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_lbl)
        ax.set_xlabel("Missing Rate")
        ax.set_ylabel("RMSE  [Lower = Better]")
        ax.set_title(f"[Fig. 4 Reg] {ds_name} (T={int(sub['n_trials'].iloc[0])})", fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.legend(fontsize=8.0, loc="best")

    fig.suptitle(
        "Zhang (2011) Original Missing-Rate Protocol Showdown: Frozen LCC-Shell (gamma=0.01, K=20) vs. Original SNI & kNNI",
        fontsize=13.5, fontweight="bold",
    )
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Zhang (2011) Original Missing-Rate Protocol Showdown (4-Core Parallel)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--small-trials", type=int, default=1000, help="Trials for Iris & Wine (default: 1000)")
    parser.add_argument("--mid-trials", type=int, default=200, help="Trials for BodyFat/Auto-mpg/Housing/Stock (default: 200; set 1000 for full)")
    parser.add_argument("--large-trials", type=int, default=20, help="Trials for Abalone/Delta/Letter (default: 20)")
    parser.add_argument("--lcc-k", type=int, default=20, help="Candidate pool size K for frozen LCC-Shell & SNI-Euc (default: 20)")
    parser.add_argument("--loocv-cap", type=int, default=800, help="LOOCV sample cap for large datasets (default: 800)")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, int(args.workers))

    print("=" * 124, flush=True)
    print(
        f"[Zhang 2011 Original Missing-Rate Showdown] workers={n_workers} | K={args.lcc_k} (frozen LCC gamma=0.01) | "
        f"trials: small={args.small_trials}, mid={args.mid_trials}, large={args.large_trials}",
        flush=True,
    )
    print("=" * 124, flush=True)

    print("\n" + "=" * 124, flush=True)
    print("[Part A] Table 2 Classification Datasets (Accuracy %, Higher = Better) — Side-by-Side with Published Zhang (2011)", flush=True)
    print("=" * 124, flush=True)

    cls_rows: List[Dict[str, Any]] = []
    cls_plan = [
        ("iris", args.small_trials),
        ("wine", args.small_trials),
        ("letter", args.large_trials),
    ]

    for ds_key, n_trials in cls_plan:
        tds = time.perf_counter()
        disp_name, X, y = sni_ds.load_classification_dataset(ds_key, args.data_dir)
        n_classes = int(len(np.unique(y)))
        print(f"\n--- {disp_name} (N={X.shape[0]}, d={X.shape[1]}, C={n_classes}, trials={n_trials}) ---", flush=True)
        print(
            f"  {'Miss':>4s} | {'Pap_kNNI':>8s} | {'Pap_SNI':>7s} | {'Orig_kNNI':>9s} | {'Orig_SNI':>8s} | "
            f"{'Euc_kNN':>7s} | {'Euc_SNI':>7s} | {'LCC_W':>7s} | {'d(LCC-Orig)':>11s} | {'d(LCC-Pap)':>10s} | {'|S|_SNI/LCC':>11s}",
            flush=True,
        )

        for rate in MISSING_RATES:
            batches = _split_trial_batches(n_trials, n_workers)
            jobs = [
                (X, y, n_classes, rate, b, args.lcc_k, args.loocv_cap, args.seed)
                for b in batches
            ]
            if n_workers == 1:
                outs = [_cls_trial_batch_worker(j) for j in jobs]
            else:
                with ProcessPoolExecutor(max_workers=n_workers) as pool:
                    outs = list(pool.map(_cls_trial_batch_worker, jobs))

            orig_k = float(np.mean([v for o in outs for v in o["orig_knni"]]))
            orig_s = float(np.mean([v for o in outs for v in o["orig_sni"]]))
            euc_k = float(np.mean([v for o in outs for v in o["euc_knn"]]))
            euc_s = float(np.mean([v for o in outs for v in o["euc_sni"]]))
            euc_l = float(np.mean([v for o in outs for v in o["euc_lcc"]]))
            m_sopt = float(np.mean([v for o in outs for v in o["s_opt"]]))
            sz_s = float(np.mean([v for o in outs for v in o["sz_sni"]]))
            sz_l = float(np.mean([v for o in outs for v in o["sz_lcc"]]))
            pap_s, pap_k = PAPER_TABLE2_CLS[disp_name][rate]

            d_orig = euc_l - orig_s
            d_pap = euc_l - pap_s
            print(
                f"  {int(rate*100):3d}% | {pap_k:8.2f} | {pap_s:7.2f} | {orig_k:9.2f} | {orig_s:8.2f} | "
                f"{euc_k:7.2f} | {euc_s:7.2f} | {euc_l:7.2f} | {d_orig:+10.2f}% | {d_pap:+9.2f}% | {sz_s:5.2f}/{sz_l:5.2f}",
                flush=True,
            )
            cls_rows.append({
                "dataset": disp_name, "N": X.shape[0], "d": X.shape[1], "C": n_classes,
                "n_trials": n_trials, "missing_rate": rate,
                "paper_knni": pap_k, "paper_sni": pap_s,
                "orig_knni": orig_k, "orig_sni": orig_s, "mean_loocv_s": m_sopt,
                "euc_knn": euc_k, "euc_sni": euc_s, "euc_lcc": euc_l,
                "delta_lcc_vs_orig_sni": d_orig, "delta_lcc_vs_euc_sni": euc_l - euc_s,
                "delta_lcc_vs_paper_sni": d_pap,
                "shell_size_sni": sz_s, "shell_size_lcc": sz_l,
            })
        print(f"  [Done {disp_name} in {time.perf_counter() - tds:.2f}s]", flush=True)

    print("\n" + "=" * 124, flush=True)
    print("[Part B] Fig. 4 Continuous-Value Imputation / Regression Datasets (RMSE, Lower = Better)", flush=True)
    print("=" * 124, flush=True)

    reg_rows: List[Dict[str, Any]] = []
    reg_plan = [
        ("bodyfat", args.mid_trials),
        ("auto-mpg", args.mid_trials),
        ("housing", args.mid_trials),
        ("stock", args.mid_trials),
        ("abalone", args.large_trials),
        ("delta", args.large_trials),
    ]

    for ds_key, n_trials in reg_plan:
        tds = time.perf_counter()
        rds = sni_ds.load_regression_dataset(ds_key, args.data_dir)
        print(f"\n--- {rds.name} ({rds.schema_note}, trials={n_trials}) ---", flush=True)
        print(f"  Paper Fig.4 Ref: {PAPER_FIG4_REF.get(rds.name, '')}", flush=True)
        print(
            f"  {'Miss':>4s} | {'Orig_kNNI':>10s} | {'Orig_SNI':>10s} | {'Euc_kNN':>10s} | {'Euc_SNI':>10s} | "
            f"{'LCC_Reg':>10s} | {'vs_OrigSNI':>10s} | {'vs_EucSNI':>10s} | {'Mean_s':>6s} | {'|S|_SNI/LCC':>11s}",
            flush=True,
        )

        for rate in MISSING_RATES:
            batches = _split_trial_batches(n_trials, n_workers)
            jobs = [
                (
                    rds.X, rds.y, rds.cont_cols, rds.bin_cols, rds.cat_cols,
                    rate, b, args.lcc_k, args.loocv_cap, args.seed,
                )
                for b in batches
            ]
            if n_workers == 1:
                outs = [_reg_trial_batch_worker(j) for j in jobs]
            else:
                with ProcessPoolExecutor(max_workers=n_workers) as pool:
                    outs = list(pool.map(_reg_trial_batch_worker, jobs))

            orig_k = float(np.mean([v for o in outs for v in o["orig_knni"]]))
            orig_s = float(np.mean([v for o in outs for v in o["orig_sni"]]))
            euc_k = float(np.mean([v for o in outs for v in o["euc_knn"]]))
            euc_s = float(np.mean([v for o in outs for v in o["euc_sni"]]))
            euc_l = float(np.mean([v for o in outs for v in o["euc_lcc"]]))
            m_sopt = float(np.mean([v for o in outs for v in o["s_opt"]]))
            sz_s = float(np.mean([v for o in outs for v in o["sz_sni"]]))
            sz_l = float(np.mean([v for o in outs for v in o["sz_lcc"]]))

            rel_orig = 100.0 * (euc_l - orig_s) / orig_s
            rel_euc = 100.0 * (euc_l - euc_s) / euc_s
            fmt = ".6f" if orig_s < 0.01 else ".4f"
            print(
                f"  {int(rate*100):3d}% | {orig_k:10{fmt}} | {orig_s:10{fmt}} | {euc_k:10{fmt}} | {euc_s:10{fmt}} | "
                f"{euc_l:10{fmt}} | {rel_orig:+9.2f}% | {rel_euc:+9.2f}% | {m_sopt:6.2f} | {sz_s:5.2f}/{sz_l:5.2f}",
                flush=True,
            )
            reg_rows.append({
                "dataset": rds.name, "N": rds.X.shape[0], "d": rds.X.shape[1],
                "n_trials": n_trials, "missing_rate": rate,
                "orig_knni": orig_k, "orig_sni": orig_s, "mean_loocv_s": m_sopt,
                "euc_knn": euc_k, "euc_sni": euc_s, "euc_lcc": euc_l,
                "rel_pct_vs_orig_sni": rel_orig, "rel_pct_vs_euc_sni": rel_euc,
                "shell_size_sni": sz_s, "shell_size_lcc": sz_l,
            })
        print(f"  [Done {rds.name} in {time.perf_counter() - tds:.2f}s]", flush=True)

    df_cls = pd.DataFrame(cls_rows)
    df_reg = pd.DataFrame(reg_rows)
    df_cls.to_csv(args.out_dir / "zhang2011_table2_cls_showdown.csv", index=False)
    df_reg.to_csv(args.out_dir / "zhang2011_fig4_reg_showdown.csv", index=False)
    fig_path = args.out_dir / "zhang2011_all9_showdown_curves.png"
    _plot_all9_showdown(df_cls, df_reg, fig_path)

    print("\n" + "=" * 124, flush=True)
    print(f"[Overall Zhang (2011) Original Protocol Summary] Completed in {time.perf_counter() - t0:.2f}s", flush=True)
    print("=" * 124, flush=True)
    c_vs_o = int((df_cls["euc_lcc"] > df_cls["orig_sni"]).sum())
    c_vs_p = int((df_cls["euc_lcc"] > df_cls["paper_sni"]).sum())
    c_vs_e = int((df_cls["euc_lcc"] > df_cls["euc_sni"]).sum())
    r_vs_o = int((df_reg["euc_lcc"] < df_reg["orig_sni"]).sum())
    r_vs_e = int((df_reg["euc_lcc"] < df_reg["euc_sni"]).sum())
    print(f"  Table 2 Cls (12 cells): LCC beats Orig_SNI {c_vs_o}/12 | beats Paper_SNI {c_vs_p}/12 | beats Euc_SNI {c_vs_e}/12", flush=True)
    print(f"  Fig. 4  Reg (24 cells): LCC beats Orig_SNI {r_vs_o}/24 | beats Euc_SNI  {r_vs_e}/24", flush=True)
    print(f"  CSVs & Plot saved -> {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
