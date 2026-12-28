"""Independent Exploratory Pre-Study: Second-Order Moment Core-Neighbor Weighting on Frozen LCC-Shell.

Strictly adheres to `docs/second_order_weighting_pilot_spec_v1.0_frozen.md`:
  - Read-only reuse of frozen `src/msni/lcc_shell.py` (gamma=0.01, tie_ridge=1e-4, tau=1e-3, max_iter=2000)
    and frozen `src/msni/prob_calibration.py` (`Lap0.25`, uniform m=0.25 Kish-ESS shrinkage).
  - Does NOT modify any frozen module in `src/sni/` or `src/msni/`.
  - All local second-order statistics (mean, diagonal variance, shrinkage covariance) are estimated
    strictly on the training-fold Top-K neighborhood N_K(x_q), while voting/inference uses ONLY
    the frozen core support set S_LCC(x_q).
  - Primary scope: 5 pure-numeric datasets (vehicle, sonar, wine, pima, glass) x K in {20, 30} (10 cells).
  - Isolated small-sample diagnostic scope: K = 10 (5 cells), never mixed into primary averages or Holm tests.
  - No OAS, no kernel temperature grid search, no multiplicative modulation in Round 1.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from msni import baselines, datasets, lcc_shell, metrics, preprocessing, prob_calibration as pc, splits, stats
from sni.experiment_logger import log_experiment_run

DEFAULT_DATA_DIR = ROOT / "data" / "phase2"
DEFAULT_OUT_DIR = ROOT / "results" / "phase2" / "second_order_pilot"

PILOT_DATASETS: Tuple[str, ...] = ("vehicle", "sonar", "wine", "pima", "glass")
PRIMARY_K_VALUES: Tuple[int, ...] = (20, 30)
DIAG_K_VALUES: Tuple[int, ...] = (10,)
ALL_K_VALUES: Tuple[int, ...] = (10, 20, 30)

DEFAULT_TAU_KERN: float = 1.0
DEFAULT_VAR_FLOOR: float = 1e-12
DEFAULT_DIST_FLOOR: float = 1e-12
DEFAULT_BETA_PRIMARY: float = 0.5
DEFAULT_BETA_PROBES: Tuple[float, ...] = (0.2, 0.5, 0.8)

MODEL_ORDER: Tuple[str, ...] = (
    "LCC-W_Lap0.25",
    "LCC-Set_Lap0.25",
    "LCC-SecC_Lap0.25",
    "LCC-SecA_b0.5_Lap0.25",
    "LCC-SecB_b0.5_Lap0.25",
    "LCC-SecB_b0.2_Lap0.25",
    "LCC-SecB_b0.8_Lap0.25",
)

# Pre-specified comparison pairs (family_name, cand_model, ref_model)
PRIMARY_PAIR_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("P1_OffDiag_B_vs_A", "LCC-SecB_b0.5_Lap0.25", "LCC-SecA_b0.5_Lap0.25"),
    ("P2_Cov_B_vs_C", "LCC-SecB_b0.5_Lap0.25", "LCC-SecC_Lap0.25"),
    ("P3_Net_B_vs_W", "LCC-SecB_b0.5_Lap0.25", "LCC-W_Lap0.25"),
    ("P4_Scale_A_vs_C", "LCC-SecA_b0.5_Lap0.25", "LCC-SecC_Lap0.25"),
    ("Aux_B_vs_Set", "LCC-SecB_b0.5_Lap0.25", "LCC-Set_Lap0.25"),
    ("Aux_A_vs_W", "LCC-SecA_b0.5_Lap0.25", "LCC-W_Lap0.25"),
    ("Aux_C_vs_W", "LCC-SecC_Lap0.25", "LCC-W_Lap0.25"),
    ("Aux_B0.2_vs_B0.5", "LCC-SecB_b0.2_Lap0.25", "LCC-SecB_b0.5_Lap0.25"),
    ("Aux_B0.8_vs_B0.5", "LCC-SecB_b0.8_Lap0.25", "LCC-SecB_b0.5_Lap0.25"),
)

EVAL_METRICS: Tuple[Tuple[str, bool], ...] = (
    ("accuracy", True),
    ("macro_f1", True),
    ("brier", False),
    ("log_loss", False),
)


# ==============================================================================
# Core Pure Mathematical Functions (Unit-Tested Against Direct Reference)
# ==============================================================================

def compute_local_second_order_stats(X_nk: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute local centered matrix Z, diagonal variances diag(S_q), and mean variance tr(S_q)/d.

    Parameters
    ----------
    X_nk : np.ndarray, shape (K, d)
        Training-fold Top-K candidate neighbor feature vectors for one query.

    Returns
    -------
    Z : np.ndarray, shape (K, d)
        Locally centered neighbor vectors (x_r - x_bar_q).
    diag_s : np.ndarray, shape (d,)
        Sample marginal variance per feature on N_K (ddof=1).
    mean_var : float
        Isotropic trace average variance tr(S_q) / d = mean(diag_s).
    """
    X_arr = np.asarray(X_nk, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[1] == 0:
        raise ValueError(f"X_nk must be non-empty 2D (K, d), got shape {X_arr.shape}")
    k_eff, d_eff = X_arr.shape
    if k_eff < 2:
        Z = np.zeros_like(X_arr, dtype=np.float64)
        return Z, np.zeros(d_eff, dtype=np.float64), 0.0
    x_bar = np.mean(X_arr, axis=0, keepdims=True)
    Z = X_arr - x_bar
    diag_s = np.sum(Z * Z, axis=0) / float(k_eff - 1)
    mean_var = float(np.mean(diag_s))
    return Z, diag_s, mean_var


def compute_condition_upper_bound(d: int, beta: float) -> float:
    """Analytical upper bound 1 + ((1 - beta) / beta) * d under sufficient conditions (beta > 0, mean_var > 0)."""
    if beta <= 0.0 or beta > 1.0:
        raise ValueError(f"beta must be in (0, 1], got {beta}")
    if d < 1:
        raise ValueError(f"d must be >= 1, got {d}")
    return float(1.0 + ((1.0 - float(beta)) / float(beta)) * float(d))


def mahalanobis_sq_woodbury(
    Z: np.ndarray,
    delta_S: np.ndarray,
    beta: float,
    mean_var: float,
) -> np.ndarray:
    """Compute D_B^2(x_j, x_q) = delta_j^T [Sigma_q^(B)]^{-1} delta_j via K x K Woodbury identity.

    Sigma_q^(B) = (1 - beta) * (1/(K-1)) Z^T Z + (beta * mean_var) * I_d.
    """
    if beta <= 0.0 or beta > 1.0:
        raise ValueError(f"beta must be in (0, 1], got {beta}")
    if mean_var <= 0.0:
        raise ValueError(f"mean_var must be > 0, got {mean_var}")

    Z_arr = np.asarray(Z, dtype=np.float64)
    D_arr = np.asarray(delta_S, dtype=np.float64)
    k_eff = Z_arr.shape[0]
    if k_eff < 2:
        raise ValueError(f"Need K >= 2 for sample covariance, got K={k_eff}")

    a = float(beta) * float(mean_var)
    c = (1.0 - float(beta)) / float(k_eff - 1)
    sq_norm = np.sum(D_arr * D_arr, axis=1)

    if c == 0.0:
        return np.maximum(sq_norm / a, 0.0)

    G_z = Z_arr @ Z_arr.T  # (K, K)
    M = np.eye(k_eff, dtype=np.float64) + (c / a) * G_z  # SPD (K, K)
    U = Z_arr @ D_arr.T  # (K, m)
    V = np.linalg.solve(M, U)  # (K, m)
    quad = sq_norm / a - (c / (a * a)) * np.sum(U * V, axis=0)
    return np.maximum(quad, 0.0)


def mahalanobis_sq_direct(
    Z: np.ndarray,
    delta_S: np.ndarray,
    beta: float,
    mean_var: float,
) -> np.ndarray:
    """Explicit d x d reference implementation of D_B^2 for Woodbury numerical parity testing."""
    if beta <= 0.0 or beta > 1.0:
        raise ValueError(f"beta must be in (0, 1], got {beta}")
    if mean_var <= 0.0:
        raise ValueError(f"mean_var must be > 0, got {mean_var}")

    Z_arr = np.asarray(Z, dtype=np.float64)
    D_arr = np.asarray(delta_S, dtype=np.float64)
    k_eff, d_eff = Z_arr.shape
    if k_eff < 2:
        raise ValueError(f"Need K >= 2 for sample covariance, got K={k_eff}")

    S_q = (Z_arr.T @ Z_arr) / float(k_eff - 1)
    Sigma_q = (1.0 - float(beta)) * S_q + (float(beta) * float(mean_var)) * np.eye(d_eff, dtype=np.float64)
    sol = np.linalg.solve(Sigma_q, D_arr.T)  # (d, m)
    quad = np.sum(D_arr.T * sol, axis=0)
    return np.maximum(quad, 0.0)


def compute_empirical_cond_and_effrank(
    Z: np.ndarray,
    beta: float,
    mean_var: float,
) -> Tuple[float, float]:
    """Compute exact empirical condition number of Sigma_q^(B) and participation-ratio EffRank(S_q).

    Uses K x K dual Gram spectrum when K - 1 < d (exact lambda_min(S_q) == 0),
    and d x d spectrum of S_q when K - 1 >= d.
    """
    Z_arr = np.asarray(Z, dtype=np.float64)
    k_eff, d_eff = Z_arr.shape
    a = float(beta) * float(mean_var)

    if k_eff - 1 < d_eff:
        # Rank of S_q is at most K - 1 < d, so lambda_min(S_q) == 0 exactly.
        B_z = (Z_arr @ Z_arr.T) / float(k_eff - 1)
        eigs = np.maximum(np.linalg.eigvalsh(B_z), 0.0)
        lam_max_s = float(eigs[-1])
        lam_min_s = 0.0
    else:
        S_q = (Z_arr.T @ Z_arr) / float(k_eff - 1)
        eigs = np.maximum(np.linalg.eigvalsh(S_q), 0.0)
        lam_max_s = float(eigs[-1])
        lam_min_s = float(eigs[0])

    tr_s = float(np.sum(eigs))
    tr_s2 = float(np.sum(eigs * eigs))
    eff_rank = float((tr_s * tr_s) / max(tr_s2, 1e-30)) if tr_s > 0.0 else 0.0

    lam_max_sigma = (1.0 - float(beta)) * lam_max_s + a
    lam_min_sigma = (1.0 - float(beta)) * lam_min_s + a
    cond_emp = float(lam_max_sigma / max(lam_min_sigma, 1e-30))
    return cond_emp, eff_rank


def weights_to_raw_proba(
    W: np.ndarray,
    cand_y: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """Convert row-normalized non-negative weights W (n_q, K) to raw class probabilities (n_q, C)."""
    W_arr = np.asarray(W, dtype=np.float64)
    cy = np.asarray(cand_y, dtype=np.int64)
    n_q = W_arr.shape[0]
    proba = np.zeros((n_q, int(n_classes)), dtype=np.float64)
    for c in range(int(n_classes)):
        proba[:, c] = np.sum(np.where(cy == c, W_arr, 0.0), axis=1)
    row_sum = np.sum(proba, axis=1, keepdims=True)
    return proba / np.maximum(row_sum, 1e-15)


def compute_second_order_weights_batch(
    X_train: np.ndarray,
    X_query: np.ndarray,
    cand_idx: np.ndarray,
    cand_dists: np.ndarray,
    active_mask: np.ndarray,
    lcc_w_norm: np.ndarray,
    scheme: str,
    beta: float = DEFAULT_BETA_PRIMARY,
    tau_kern: float = DEFAULT_TAU_KERN,
    var_floor: float = DEFAULT_VAR_FLOOR,
    dist_floor: float = DEFAULT_DIST_FLOOR,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute normalized core-neighbor weights under SecC / SecA / SecB with strict P1->P4 priority.

    Strict boundary priority (Spec v1.0-Frozen Section 3):
      - P1 (Zero-distance): `np.any(cand_dists[i] == 0.0)` -> strictly reuse frozen `lcc_w_norm[i]`
        and frozen `active_mask[i]` from `lcc_shell.evaluate_lcc_shell_on_fold`.
      - P2 (Single-point shell): `sum(active_mask[i]) == 1` -> weight 1.0 on unique support member.
      - P3 (Zero local variance / zero shell distance): fallback to uniform `1 / |S_LCC|` on `active_mask[i]`.
      - P4 (Normal second-order kernel): self-normalized shifted Softmax with fixed `tau_kern`.
    """
    if scheme not in ("SecC", "SecA", "SecB"):
        raise ValueError(f"scheme must be one of ('SecC', 'SecA', 'SecB'), got {scheme!r}")
    if tau_kern <= 0.0 or not np.isfinite(tau_kern):
        raise ValueError(f"tau_kern must be finite and > 0, got {tau_kern}")
    if scheme in ("SecA", "SecB") and (beta <= 0.0 or beta > 1.0 or not np.isfinite(beta)):
        raise ValueError(f"beta must be in (0, 1], got {beta}")

    X_tr = np.asarray(X_train, dtype=np.float64)
    X_q = np.asarray(X_query, dtype=np.float64)
    c_idx = np.asarray(cand_idx, dtype=np.int64)
    c_dst = np.asarray(cand_dists, dtype=np.float64)
    act = np.asarray(active_mask, dtype=bool)
    w_lcc = np.asarray(lcc_w_norm, dtype=np.float64)

    n_q, k_eff = c_idx.shape
    W_out = np.zeros((n_q, k_eff), dtype=np.float64)

    n_p1_zero_dist = 0
    n_p2_single_shell = 0
    n_p3_zero_local_var = 0
    n_p3_zero_shell_dist = 0
    n_p4_normal = 0

    cond_list: List[float] = []
    effrank_list: List[float] = []
    low_var_ratio_list: List[float] = []
    max_dim_contrib_list: List[float] = []

    for i in range(n_q):
        supp_pos = np.where(act[i])[0]
        if supp_pos.size == 0:
            raise ValueError(f"Empty frozen active_mask at query index {i}")

        # P1: Exact zero-distance branch (strictly aligned with frozen lcc_shell.py)
        if np.any(c_dst[i] == 0.0):
            W_out[i] = w_lcc[i]
            n_p1_zero_dist += 1
            continue

        # P2: Single-point shell branch
        if supp_pos.size == 1:
            W_out[i, supp_pos[0]] = 1.0
            n_p2_single_shell += 1
            continue

        X_nk = X_tr[c_idx[i]]  # (K, d), strictly from current training fold
        delta_S = X_nk[supp_pos] - X_q[i]  # (m, d)

        if scheme == "SecC":
            d2_S = c_dst[i, supp_pos] ** 2
            mean_d2_S = float(np.mean(d2_S))
            if mean_d2_S < float(dist_floor):
                W_out[i, supp_pos] = 1.0 / float(supp_pos.size)
                n_p3_zero_shell_dist += 1
                continue
        else:
            Z, diag_s, mean_var = compute_local_second_order_stats(X_nk)
            # P3a: Local zero variance fallback
            if mean_var < float(var_floor):
                W_out[i, supp_pos] = 1.0 / float(supp_pos.size)
                n_p3_zero_local_var += 1
                continue

            if scheme == "SecA":
                denom = (1.0 - float(beta)) * diag_s + float(beta) * mean_var
                contrib = (delta_S * delta_S) / denom[None, :]  # (m, d)
                d2_S = np.sum(contrib, axis=1)
                low_var_ratio = float(np.mean(diag_s < 0.05 * mean_var))
                max_dim_share = float(np.mean(np.max(contrib, axis=1) / np.maximum(d2_S, 1e-15)))
            else:
                d2_S = mahalanobis_sq_woodbury(Z, delta_S, beta=float(beta), mean_var=mean_var)
                cond_emp, eff_rank = compute_empirical_cond_and_effrank(Z, beta=float(beta), mean_var=mean_var)

            # P3b: Zero shell second-order distance fallback
            mean_d2_S = float(np.mean(d2_S))
            if mean_d2_S < float(dist_floor):
                W_out[i, supp_pos] = 1.0 / float(supp_pos.size)
                n_p3_zero_shell_dist += 1
                continue

            if scheme == "SecA":
                low_var_ratio_list.append(low_var_ratio)
                max_dim_contrib_list.append(max_dim_share)
            else:
                cond_list.append(cond_emp)
                effrank_list.append(eff_rank)

        # P4: Normal second-order self-normalized shifted Softmax kernel
        d2_tilde = d2_S / mean_d2_S
        logits = -(d2_tilde - float(np.min(d2_tilde))) / (2.0 * float(tau_kern))
        ex = np.exp(logits)
        W_out[i, supp_pos] = ex / float(np.sum(ex))
        n_p4_normal += 1

    diag: Dict[str, Any] = {
        "n_queries": int(n_q),
        "n_p1_zero_dist": int(n_p1_zero_dist),
        "n_p2_single_shell": int(n_p2_single_shell),
        "n_p3_zero_local_var": int(n_p3_zero_local_var),
        "n_p3_zero_shell_dist": int(n_p3_zero_shell_dist),
        "n_p4_normal": int(n_p4_normal),
        "cond_values": np.asarray(cond_list, dtype=np.float64),
        "effrank_values": np.asarray(effrank_list, dtype=np.float64),
        "low_var_ratio_values": np.asarray(low_var_ratio_list, dtype=np.float64),
        "max_dim_contrib_values": np.asarray(max_dim_contrib_list, dtype=np.float64),
    }
    return W_out, diag


def compute_flip_anatomy(
    y_true: np.ndarray,
    y_pred_base: np.ndarray,
    y_pred_cand: np.ndarray,
) -> Dict[str, float]:
    """Exact FlipFix% / FlipBreak% / FlipRate% / ErrFixRate% relative to baseline LCC-W_Lap0.25."""
    yt = np.asarray(y_true, dtype=np.int64)
    yb = np.asarray(y_pred_base, dtype=np.int64)
    yc = np.asarray(y_pred_cand, dtype=np.int64)
    n_eval = int(yt.size)
    if n_eval == 0:
        raise ValueError("Empty y_true in compute_flip_anatomy")

    base_ok = yb == yt
    cand_ok = yc == yt
    n_fix = int(np.sum((~base_ok) & cand_ok))
    n_break = int(np.sum(base_ok & (~cand_ok)))
    n_w2w = int(np.sum((~base_ok) & (~cand_ok) & (yc != yb)))
    n_flip = n_fix + n_break + n_w2w
    n_base_err = int(np.sum(~base_ok))

    return {
        "n_eval": n_eval,
        "n_fix": n_fix,
        "n_break": n_break,
        "n_w2w": n_w2w,
        "n_flip": n_flip,
        "n_base_err": n_base_err,
        "flip_fix_pct": 100.0 * n_fix / float(n_eval),
        "flip_break_pct": 100.0 * n_break / float(n_eval),
        "flip_rate_pct": 100.0 * n_flip / float(n_eval),
        "err_fix_rate_pct": (100.0 * n_fix / float(n_base_err)) if n_base_err > 0 else float("nan"),
    }


def evaluate_go_no_go(
    df_sum_primary: pd.DataFrame,
    df_pair_primary: pd.DataFrame,
    df_diag_primary: pd.DataFrame,
) -> Dict[str, Any]:
    """Evaluate pre-specified operationalized Go / No-Go criteria (Spec v1.0-Frozen Section 6)."""
    b_diag = df_diag_primary[df_diag_primary["model"] == "LCC-SecB_b0.5_Lap0.25"]
    c1_finite = bool(
        np.all(np.isfinite(df_sum_primary[["accuracy", "macro_f1", "brier", "log_loss"]].to_numpy()))
    )
    c1_cond_ok = bool(
        np.all(
            b_diag["cond_max"].fillna(1.0).to_numpy()
            <= b_diag["cond_upper_bound"].to_numpy() + 1e-6
        )
    )
    crit1_pass = c1_finite and c1_cond_ok

    def _pair_stats(family: str) -> Dict[str, Any]:
        sub_all = df_pair_primary[df_pair_primary["family"] == family]
        holm_deg = int(((sub_all["p_holm"] < 0.05) & (sub_all["direction"] == "degrade")).sum())
        sub_acc = sub_all[sub_all["metric"] == "accuracy"]
        sub_f1 = sub_all[sub_all["metric"] == "macro_f1"]
        n_win_acc = int((sub_acc["mean_diff"] > 0.0).sum())
        mean_dacc = float(sub_acc["mean_diff"].mean())
        mean_df1 = float(sub_f1["mean_diff"].mean())
        ds_means = sub_acc.groupby("dataset")["mean_diff"].mean()
        n_ds_pos = int((ds_means > 0.0).sum())
        veh_pos = bool(float(ds_means.get("vehicle", -1.0)) > 0.0)
        return {
            "holm_degrade_all4": holm_deg,
            "n_win_cells_acc": n_win_acc,
            "n_total_cells": int(len(sub_acc)),
            "n_ds_pos_acc": n_ds_pos,
            "vehicle_pos_acc": veh_pos,
            "mean_dacc": mean_dacc,
            "mean_df1": mean_df1,
            "per_dataset_mean_dacc": {k: float(v) for k, v in ds_means.items()},
        }

    p1 = _pair_stats("P1_OffDiag_B_vs_A")
    p2 = _pair_stats("P2_Cov_B_vs_C")
    p3 = _pair_stats("P3_Net_B_vs_W")
    aux_set = _pair_stats("Aux_B_vs_Set")

    crit2_p1_ok = (
        p1["holm_degrade_all4"] == 0
        and p1["n_win_cells_acc"] >= 6
        and p1["n_ds_pos_acc"] >= 3
        and p1["vehicle_pos_acc"]
        and (p1["mean_dacc"] >= 0.30 or p1["mean_df1"] >= 0.30)
    )
    crit2_p2_ok = (
        p2["holm_degrade_all4"] == 0
        and p2["n_win_cells_acc"] >= 6
        and p2["n_ds_pos_acc"] >= 3
        and p2["vehicle_pos_acc"]
        and (p2["mean_dacc"] >= 0.30 or p2["mean_df1"] >= 0.30)
    )
    crit2_pass = bool(crit2_p1_ok and crit2_p2_ok)

    non_set_advantage_ds = ("vehicle", "sonar", "wine")
    has_non_set_gain = any(
        p3["per_dataset_mean_dacc"].get(d, -1.0) > 0.0 for d in non_set_advantage_ds
    )
    beats_set_overall = (aux_set["mean_dacc"] > 0.0) and (aux_set["n_win_cells_acc"] >= 5)
    crit3_pass = bool(has_non_set_gain or beats_set_overall)

    wine_dacc = float(p3["per_dataset_mean_dacc"].get("wine", 0.0))
    sonar_dacc = float(p3["per_dataset_mean_dacc"].get("sonar", 0.0))
    centroid_ok = (wine_dacc > -0.50) and (sonar_dacc > -0.50)
    crit4_pass = bool(
        p3["holm_degrade_all4"] == 0
        and p3["mean_dacc"] >= 0.30
        and p3["n_win_cells_acc"] >= 6
        and p3["n_ds_pos_acc"] >= 3
        and centroid_ok
    )

    if crit1_pass and crit2_pass and crit3_pass and crit4_pass:
        verdict = "GO"
        reason = "All 4 pre-specified operationalized criteria satisfied on primary scope K in {20, 30}."
    elif crit1_pass and crit2_pass and crit3_pass and (not centroid_ok):
        verdict = "CONDITIONAL"
        reason = (
            f"Off-diagonal covariance outperforms SecA & SecC without ESS-flattening confound, "
            f"but pure kernel replacement degraded centroid benchmarks (wine={wine_dacc:+.2f}%, sonar={sonar_dacc:+.2f}%). "
            f"Only one follow-up multiplicative modulation check is permitted."
        )
    else:
        verdict = "NO-GO"
        failed = []
        if not crit1_pass:
            failed.append("C1_numerical_stability")
        if not crit2_pass:
            failed.append("C2_H1_offdiag_over_A_and_C")
        if not crit3_pass:
            failed.append("C3_H3_anti_ESS_flattening")
        if not crit4_pass:
            failed.append("C4_H2_net_value_over_LCC_W")
        reason = f"Failed pre-specified criteria: {', '.join(failed)}. Archive as negative weighting-ablation result."

    return {
        "verdict": verdict,
        "reason": reason,
        "criteria": {
            "C1_numerical_stability": crit1_pass,
            "C2_H1_offdiag_over_A_and_C": crit2_pass,
            "C2_P1_B_vs_A_ok": crit2_p1_ok,
            "C2_P2_B_vs_C_ok": crit2_p2_ok,
            "C3_H3_anti_ESS_flattening": crit3_pass,
            "C4_H2_net_value_over_LCC_W": crit4_pass,
            "centroid_wine_sonar_ok": centroid_ok,
        },
        "summary_stats": {
            "P1_B_vs_A": p1,
            "P2_B_vs_C": p2,
            "P3_B_vs_W": p3,
            "Aux_B_vs_Set": aux_set,
        },
    }


# ==============================================================================
# Per-Fold Parallel Worker (Read-Only Reuse of Frozen LCC-Shell & Lap0.25)
# ==============================================================================

def _eval_fold_worker(
    args: Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int],
) -> Dict[str, Any]:
    g_fold, rep_idx, te_idx, X_tr, y_tr, X_te, y_te, n_classes = args
    y_tr = np.asarray(y_tr, dtype=np.int64)
    y_te = np.asarray(y_te, dtype=np.int64)
    gc = np.bincount(y_tr, minlength=n_classes)
    d_eff = int(X_tr.shape[1])

    by_k: Dict[int, Dict[str, Any]] = {}

    for k in ALL_K_VALUES:
        k_eff = min(int(k), X_tr.shape[0])
        cand_idx, cand_dists = baselines.find_exact_k_neighbors(
            X_tr, X_te, k=k_eff, metric="euclidean"
        )
        cand_y = y_tr[cand_idx]

        # Run frozen Stage 1 LCC-Shell ONCE per (fold, K) to lock S_LCC & W_norm
        lcc_out = lcc_shell.evaluate_lcc_shell_on_fold(
            X_tr,
            y_tr,
            X_te,
            n_classes=n_classes,
            k=k_eff,
            precomputed_neighbors=(cand_idx, cand_dists),
        )
        active_mask = lcc_out["active_mask"]
        w_lcc_w = lcc_out["W_norm"]
        w_lcc_set = active_mask.astype(np.float64)
        w_lcc_set /= np.maximum(np.sum(w_lcc_set, axis=1, keepdims=True), 1e-15)

        weights_map: Dict[str, np.ndarray] = {
            "LCC-W_Lap0.25": w_lcc_w,
            "LCC-Set_Lap0.25": w_lcc_set,
        }
        num_diag_map: Dict[str, Dict[str, Any]] = {}

        sec_specs = (
            ("LCC-SecC_Lap0.25", "SecC", 1.0),
            ("LCC-SecA_b0.5_Lap0.25", "SecA", 0.5),
            ("LCC-SecB_b0.5_Lap0.25", "SecB", 0.5),
            ("LCC-SecB_b0.2_Lap0.25", "SecB", 0.2),
            ("LCC-SecB_b0.8_Lap0.25", "SecB", 0.8),
        )
        for m_name, scheme, beta in sec_specs:
            W_m, d_m = compute_second_order_weights_batch(
                X_tr,
                X_te,
                cand_idx,
                cand_dists,
                active_mask,
                w_lcc_w,
                scheme=scheme,
                beta=beta,
                tau_kern=DEFAULT_TAU_KERN,
                var_floor=DEFAULT_VAR_FLOOR,
                dist_floor=DEFAULT_DIST_FLOOR,
            )
            weights_map[m_name] = W_m
            num_diag_map[m_name] = d_m

        fold_metrics: Dict[str, Dict[str, float]] = {}
        oof_store: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        w_diag_store: Dict[str, Dict[str, Any]] = {}

        for m_name in MODEL_ORDER:
            W_m = weights_map[m_name]
            pr_raw = weights_to_raw_proba(W_m, cand_y, n_classes)
            ess_v = pc.compute_kish_ess(W_m, active_mask)
            pr_lap = pc.smooth_probabilities(pr_raw, ess_v, method="laplace", alpha=0.25)
            yp_lap = pc.predict_from_smoothed_proba(pr_lap, gc, active_mask, cand_y, cand_dists)

            ev = metrics.evaluate_predictions(y_te, yp_lap, pr_lap)
            fold_metrics[m_name] = {
                "accuracy": float(ev["accuracy"]),
                "macro_f1": float(ev["macro_f1"]),
                "brier": float(ev["brier"]),
                "log_loss": float(ev["log_loss"]),
                "zero_ptrue_pct": float(pc.compute_zero_ptrue_rate(y_te, pr_lap)),
            }
            oof_store[m_name] = (yp_lap, pr_lap)

            max_w = np.max(W_m, axis=1)
            agree_1nn = (yp_lap == cand_y[:, 0]).astype(np.float64)
            l1_vs_w = np.sum(np.abs(W_m - w_lcc_w), axis=1)
            l1_vs_set = np.sum(np.abs(W_m - w_lcc_set), axis=1)

            wd: Dict[str, Any] = {
                "ess_values": ess_v,
                "max_w_mean": float(np.mean(max_w)),
                "agree_1nn_pct": float(100.0 * np.mean(agree_1nn)),
                "w_l1_vs_w_mean": float(np.mean(l1_vs_w)),
                "w_l1_vs_set_mean": float(np.mean(l1_vs_set)),
                "shell_size_mean": float(np.mean(np.sum(active_mask, axis=1))),
            }
            if m_name in num_diag_map:
                wd.update(num_diag_map[m_name])
            w_diag_store[m_name] = wd

        by_k[k] = {
            "d_eff": d_eff,
            "metrics": fold_metrics,
            "oof": oof_store,
            "w_diag": w_diag_store,
        }

    return {
        "global_fold_id": g_fold,
        "repeat_idx": rep_idx,
        "te_idx": te_idx,
        "by_k": by_k,
    }


def _aggregate_scope(
    fouts_by_ds: Dict[str, Tuple[Any, List[Dict[str, Any]], int]],
    k_values: Sequence[int],
    scope_name: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []
    diag_rows: List[Dict[str, Any]] = []

    for ds_key in PILOT_DATASETS:
        ds, fouts, n_repeats = fouts_by_ds[ds_key]
        n_classes = int(len(ds.class_names))
        n_total = int(ds.X.shape[0])

        for k in k_values:
            d_eff = int(fouts[0]["by_k"][k]["d_eff"])

            oof_y_true_all = np.concatenate([ds.y[fo["te_idx"]] for fo in fouts])
            oof_yp_all: Dict[str, np.ndarray] = {}
            ece_by_model: Dict[str, Tuple[float, float]] = {}

            for m_name in MODEL_ORDER:
                oof_yp_all[m_name] = np.concatenate([fo["by_k"][k]["oof"][m_name][0] for fo in fouts])
                rep_eces = np.zeros(n_repeats, dtype=np.float64)
                for r in range(n_repeats):
                    yp_oof = np.empty(n_total, dtype=np.int64)
                    pr_oof = np.empty((n_total, n_classes), dtype=np.float64)
                    for fo in fouts:
                        if fo["repeat_idx"] == r:
                            te = fo["te_idx"]
                            yp_f, pr_f = fo["by_k"][k]["oof"][m_name]
                            yp_oof[te] = yp_f
                            pr_oof[te] = pr_f
                    rep_eces[r] = pc.compute_ece(ds.y, yp_oof, pr_oof, n_bins=10)
                ece_by_model[m_name] = (
                    float(np.mean(rep_eces)),
                    float(np.std(rep_eces, ddof=1)) if n_repeats > 1 else 0.0,
                )

            base_yp_all = oof_yp_all["LCC-W_Lap0.25"]

            for m_name in MODEL_ORDER:
                f_acc = np.array([fo["by_k"][k]["metrics"][m_name]["accuracy"] for fo in fouts])
                f_f1 = np.array([fo["by_k"][k]["metrics"][m_name]["macro_f1"] for fo in fouts])
                f_br = np.array([fo["by_k"][k]["metrics"][m_name]["brier"] for fo in fouts])
                f_ll = np.array([fo["by_k"][k]["metrics"][m_name]["log_loss"] for fo in fouts])
                f_z0 = np.array([fo["by_k"][k]["metrics"][m_name]["zero_ptrue_pct"] for fo in fouts])

                ece_m, ece_s = ece_by_model[m_name]
                summary_rows.append({
                    "scope": scope_name,
                    "dataset": ds_key,
                    "d_eff": d_eff,
                    "k": int(k),
                    "n_folds": len(fouts),
                    "model": m_name,
                    "accuracy": float(np.mean(f_acc)),
                    "accuracy_std": float(np.std(f_acc, ddof=1)),
                    "macro_f1": float(np.mean(f_f1)),
                    "macro_f1_std": float(np.std(f_f1, ddof=1)),
                    "brier": float(np.mean(f_br)),
                    "brier_std": float(np.std(f_br, ddof=1)),
                    "log_loss": float(np.mean(f_ll)),
                    "log_loss_std": float(np.std(f_ll, ddof=1)),
                    "ece_10bin": ece_m,
                    "ece_10bin_std": ece_s,
                    "zero_ptrue_pct": float(np.mean(f_z0)),
                })

                ess_all = np.concatenate([fo["by_k"][k]["w_diag"][m_name]["ess_values"] for fo in fouts])
                max_w_m = float(np.mean([fo["by_k"][k]["w_diag"][m_name]["max_w_mean"] for fo in fouts]))
                ag1_m = float(np.mean([fo["by_k"][k]["w_diag"][m_name]["agree_1nn_pct"] for fo in fouts]))
                l1_w_m = float(np.mean([fo["by_k"][k]["w_diag"][m_name]["w_l1_vs_w_mean"] for fo in fouts]))
                l1_s_m = float(np.mean([fo["by_k"][k]["w_diag"][m_name]["w_l1_vs_set_mean"] for fo in fouts]))
                sz_m = float(np.mean([fo["by_k"][k]["w_diag"][m_name]["shell_size_mean"] for fo in fouts]))
                flip = compute_flip_anatomy(oof_y_true_all, base_yp_all, oof_yp_all[m_name])

                row_d: Dict[str, Any] = {
                    "scope": scope_name,
                    "dataset": ds_key,
                    "d_eff": d_eff,
                    "k": int(k),
                    "model": m_name,
                    "shell_size_mean": sz_m,
                    "ess_mean": float(np.mean(ess_all)),
                    "ess_median": float(np.median(ess_all)),
                    "max_w_mean": max_w_m,
                    "agree_1nn_pct": ag1_m,
                    "w_l1_vs_w": l1_w_m,
                    "w_l1_vs_set": l1_s_m,
                    "flip_fix_pct": flip["flip_fix_pct"],
                    "flip_break_pct": flip["flip_break_pct"],
                    "flip_rate_pct": flip["flip_rate_pct"],
                    "err_fix_rate_pct": flip["err_fix_rate_pct"],
                    "n_fix": flip["n_fix"],
                    "n_break": flip["n_break"],
                    "n_w2w": flip["n_w2w"],
                    "zero_dist_pct": np.nan,
                    "single_shell_pct": np.nan,
                    "zero_local_var_fb_pct": np.nan,
                    "zero_shell_dist_fb_pct": np.nan,
                    "low_var_dim_ratio_pct": np.nan,
                    "max_dim_contrib_pct": np.nan,
                    "cond_median": np.nan,
                    "cond_p95": np.nan,
                    "cond_max": np.nan,
                    "cond_upper_bound": np.nan,
                    "effrank_mean": np.nan,
                    "effrank_median": np.nan,
                }

                if "n_queries" in fouts[0]["by_k"][k]["w_diag"][m_name]:
                    nq_tot = sum(fo["by_k"][k]["w_diag"][m_name]["n_queries"] for fo in fouts)
                    n_p1 = sum(fo["by_k"][k]["w_diag"][m_name]["n_p1_zero_dist"] for fo in fouts)
                    n_p2 = sum(fo["by_k"][k]["w_diag"][m_name]["n_p2_single_shell"] for fo in fouts)
                    n_p3v = sum(fo["by_k"][k]["w_diag"][m_name]["n_p3_zero_local_var"] for fo in fouts)
                    n_p3d = sum(fo["by_k"][k]["w_diag"][m_name]["n_p3_zero_shell_dist"] for fo in fouts)
                    row_d["zero_dist_pct"] = 100.0 * n_p1 / float(max(nq_tot, 1))
                    row_d["single_shell_pct"] = 100.0 * n_p2 / float(max(nq_tot, 1))
                    row_d["zero_local_var_fb_pct"] = 100.0 * n_p3v / float(max(nq_tot, 1))
                    row_d["zero_shell_dist_fb_pct"] = 100.0 * n_p3d / float(max(nq_tot, 1))

                    if "SecA" in m_name:
                        lv = np.concatenate([fo["by_k"][k]["w_diag"][m_name]["low_var_ratio_values"] for fo in fouts])
                        mc = np.concatenate([fo["by_k"][k]["w_diag"][m_name]["max_dim_contrib_values"] for fo in fouts])
                        if lv.size > 0:
                            row_d["low_var_dim_ratio_pct"] = float(100.0 * np.mean(lv))
                            row_d["max_dim_contrib_pct"] = float(100.0 * np.mean(mc))
                    elif "SecB" in m_name:
                        beta_val = float(m_name.split("_b")[1].split("_")[0])
                        row_d["cond_upper_bound"] = compute_condition_upper_bound(d_eff, beta_val)
                        cv = np.concatenate([fo["by_k"][k]["w_diag"][m_name]["cond_values"] for fo in fouts])
                        er = np.concatenate([fo["by_k"][k]["w_diag"][m_name]["effrank_values"] for fo in fouts])
                        if cv.size > 0:
                            row_d["cond_median"] = float(np.median(cv))
                            row_d["cond_p95"] = float(np.percentile(cv, 95))
                            row_d["cond_max"] = float(np.max(cv))
                            row_d["effrank_mean"] = float(np.mean(er))
                            row_d["effrank_median"] = float(np.median(er))

                diag_rows.append(row_d)

            for fam, cand_m, ref_m in PRIMARY_PAIR_SPECS:
                for met, higher in EVAL_METRICS:
                    v_c = np.array([fo["by_k"][k]["metrics"][cand_m][met] for fo in fouts])
                    v_r = np.array([fo["by_k"][k]["metrics"][ref_m][met] for fo in fouts])
                    nb = stats.nadeau_bengio_corrected_t_test(v_c, v_r, n_splits=5)
                    md = float(nb["mean_diff"])
                    direction = (
                        "tie"
                        if abs(md) < 1e-12
                        else ("improve" if (md > 0.0 if higher else md < 0.0) else "degrade")
                    )
                    paired_rows.append({
                        "scope": scope_name,
                        "family": fam,
                        "dataset": ds_key,
                        "k": int(k),
                        "cand_model": cand_m,
                        "ref_model": ref_m,
                        "metric": met,
                        "mean_diff": md,
                        "std_diff": float(nb["std_diff"]),
                        "t_stat": float(nb["t_stat"]),
                        "p_raw": float(nb["p_value"]),
                        "direction": direction,
                    })

    df_sum = pd.DataFrame(summary_rows)
    df_pair = pd.DataFrame(paired_rows)
    df_diag = pd.DataFrame(diag_rows)

    df_pair["family_size_m"] = 0
    df_pair["p_holm"] = np.nan
    for (fam, met), grp in df_pair.groupby(["family", "metric"]):
        df_pair.loc[grp.index, "family_size_m"] = int(len(grp))
        df_pair.loc[grp.index, "p_holm"] = stats.holm_bonferroni_adjust(grp["p_raw"].to_numpy())

    return df_sum, df_pair, df_diag


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Second-Order Moment Core-Neighbor Weighting Exploratory Pilot (Spec v1.0-Frozen)"
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--repeats", type=int, default=None, help="Optional limit on repeats (default: all 10 = 50 folds)")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--log", action="store_true", help="Append summary to docs/auto_run_log.md & results/run_history.jsonl")
    parser.add_argument("--note", type=str, default="", help="Optional run note for auto-logger")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, int(args.workers))

    print("=" * 126)
    print(f"[Second-Order Pilot v1.0-Frozen] 5 Numeric Datasets x 50 Folds x K in {{10(diag), 20, 30}} | workers={n_workers}")
    print("  Frozen core shell: src/msni/lcc_shell.py (gamma=0.01, eta=1e-4, tau=1e-3) | Frozen prob: Lap0.25 (m=0.25)")
    print("=" * 126)

    fouts_by_ds: Dict[str, Tuple[Any, List[Dict[str, Any]], int]] = {}
    for ds_key in PILOT_DATASETS:
        tds = time.perf_counter()
        ds = datasets.load_verified_dataset(ds_key, args.data_dir)
        fa, _ = splits.load_verified_splits(ds_key, args.data_dir)
        n_classes = int(len(ds.class_names))
        n_repeats = fa.shape[0] if args.repeats is None else min(int(args.repeats), fa.shape[0])

        jobs = []
        for g_fold, rep_idx, _, tr_idx, te_idx in splits.iter_folds(fa, repeats_limit=args.repeats):
            prep = preprocessing.FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
            X_tr_f = prep.fit_transform(ds.X[tr_idx])
            X_te_f = prep.transform(ds.X[te_idx])
            jobs.append((int(g_fold), int(rep_idx), te_idx, X_tr_f, ds.y[tr_idx], X_te_f, ds.y[te_idx], n_classes))

        if n_workers == 1:
            fouts = [_eval_fold_worker(j) for j in jobs]
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                fouts = list(pool.map(_eval_fold_worker, jobs))
        fouts.sort(key=lambda d: d["global_fold_id"])
        fouts_by_ds[ds_key] = (ds, fouts, n_repeats)
        print(f"  -> {ds_key:<10s} (N={ds.X.shape[0]:3d}, d_eff={fouts[0]['by_k'][20]['d_eff']:2d}, C={n_classes}, folds={len(fouts)}) done in {time.perf_counter() - tds:5.2f}s")

    df_sum_p, df_pair_p, df_diag_p = _aggregate_scope(fouts_by_ds, PRIMARY_K_VALUES, "Primary_K20_K30")
    df_sum_d, df_pair_d, df_diag_d = _aggregate_scope(fouts_by_ds, DIAG_K_VALUES, "Diag_K10")
    verdict = evaluate_go_no_go(df_sum_p, df_pair_p, df_diag_p)

    df_sum_p.to_csv(args.out_dir / "pilot_primary_summary_k20_k30.csv", index=False)
    df_pair_p.to_csv(args.out_dir / "pilot_primary_paired_tests_holm.csv", index=False)
    df_diag_p.to_csv(args.out_dir / "pilot_primary_weight_and_num_audit.csv", index=False)
    df_sum_d.to_csv(args.out_dir / "pilot_diag_k10_summary.csv", index=False)
    df_pair_d.to_csv(args.out_dir / "pilot_diag_k10_paired_tests.csv", index=False)
    df_diag_d.to_csv(args.out_dir / "pilot_diag_k10_weight_and_num_audit.csv", index=False)
    (args.out_dir / "pilot_go_no_go_verdict.json").write_text(
        json.dumps(verdict, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n" + "=" * 126)
    print("[Block 1 — Classification Task] Primary Scope (K in {20, 30}, 10 cells): Mean ± Std Across 50 Folds")
    print("=" * 126)
    print(f"{'Model':<24s} | {'Acc_Mean%':>10s} | {'MacF1_Mean%':>11s} || {'vehicle':>11s} | {'sonar':>11s} | {'wine':>11s} | {'pima':>11s} | {'glass':>11s}")
    log_cls_rows = []
    for m in MODEL_ORDER:
        g = df_sum_p[df_sum_p["model"] == m]
        by_ds = {d: g[g["dataset"] == d] for d in PILOT_DATASETS}
        ds_strs = [f"{by_ds[d]['accuracy'].mean():5.2f}±{by_ds[d]['accuracy_std'].mean():4.2f}" for d in PILOT_DATASETS]
        row_l = [m, f"{g['accuracy'].mean():.2f}", f"{g['macro_f1'].mean():.2f}"] + ds_strs
        log_cls_rows.append(row_l)
        print(f"{m:<24s} | {g['accuracy'].mean():10.2f} | {g['macro_f1'].mean():11.2f} || " + " | ".join(f"{s:>11s}" for s in ds_strs))

    print("\n" + "=" * 126)
    print("[Block 2 — Probability Inference Task] Primary Scope (K in {20, 30}, 10 cells): Brier / LogLoss (Mean±Std) & Descriptive ECE/P0")
    print("=" * 126)
    print(f"{'Model':<24s} | {'Brier (Mean±Std)':>18s} | {'LogLoss (Mean±Std)':>18s} | {'ECE_10 (desc)':>14s} | {'P0_All%':>8s}")
    log_prob_rows = []
    for m in MODEL_ORDER:
        g = df_sum_p[df_sum_p["model"] == m]
        b_s = f"{g['brier'].mean():.4f}±{g['brier_std'].mean():.4f}"
        l_s = f"{g['log_loss'].mean():.4f}±{g['log_loss_std'].mean():.4f}"
        e_s = f"{g['ece_10bin'].mean():.4f}±{g['ece_10bin_std'].mean():.4f}"
        z_s = f"{g['zero_ptrue_pct'].mean():.3f}"
        log_prob_rows.append([m, b_s, l_s, e_s, z_s])
        print(f"{m:<24s} | {b_s:>18s} | {l_s:>18s} | {e_s:>14s} | {z_s:>8s}")

    print("\n" + "=" * 126)
    print("[Block 3 — Exploratory Paired Tests] Primary Scope (K in {20, 30}, m=10/family, NB c=0.27 df=49 + Holm)")
    print("=" * 126)
    log_pair_rows = []
    for fam, cm, rm in PRIMARY_PAIR_SPECS:
        parts = []
        row_p = [fam]
        for met, fmt in (("accuracy", "+5.2f"), ("macro_f1", "+5.2f"), ("brier", "+.4f"), ("log_loss", "+.4f")):
            sub = df_pair_p[(df_pair_p["family"] == fam) & (df_pair_p["metric"] == met)]
            w = int((sub["direction"] == "improve").sum())
            l = int((sub["direction"] == "degrade").sum())
            hi = int(((sub["p_holm"] < 0.05) & (sub["direction"] == "improve")).sum())
            hd = int(((sub["p_holm"] < 0.05) & (sub["direction"] == "degrade")).sum())
            cell = f"{sub['mean_diff'].mean():{fmt}} ({w}W/{l}L, H={hi}/{hd})"
            parts.append(f"{met[:3]}:{cell}")
            row_p.append(cell)
        log_pair_rows.append(row_p)
        print(f"  {fam:<18s} | " + " | ".join(parts))

    print("\n  --- Per-Cell Accuracy Breakdown for Core Families P1 (B vs A), P2 (B vs C), P3 (B vs W) [Primary K=20,30] ---")
    print(f"  {'Dataset':<9s} {'K':>2s} | {'P1: B-A (pR/pH)':>22s} | {'P2: B-C (pR/pH)':>22s} | {'P3: B-W (pR/pH)':>22s} | {'Aux: B-Set (pR/pH)':>22s}")
    for ds_k in PILOT_DATASETS:
        for k in PRIMARY_K_VALUES:
            cells_str = []
            for fam in ("P1_OffDiag_B_vs_A", "P2_Cov_B_vs_C", "P3_Net_B_vs_W", "Aux_B_vs_Set"):
                r = df_pair_p[
                    (df_pair_p["family"] == fam)
                    & (df_pair_p["dataset"] == ds_k)
                    & (df_pair_p["k"] == k)
                    & (df_pair_p["metric"] == "accuracy")
                ].iloc[0]
                cells_str.append(f"{r['mean_diff']:+6.2f} ({r['p_raw']:.3f}/{r['p_holm']:.3f})")
            print(f"  {ds_k:<9s} {k:2d} | " + " | ".join(f"{s:>22s}" for s in cells_str))

    print("\n" + "=" * 126)
    print("[Block 4 — Weight Dynamics (ESS is Diagnostic Only) & Numerical Stability Audit] Primary Scope K in {20, 30}")
    print("=" * 126)
    print(f"{'Model':<24s} | {'|S|':>5s} | {'ESS_m/med':>11s} | {'MaxW':>6s} | {'Ag1NN%':>6s} | {'L1(W/S)':>11s} | {'Fix%/Brk%/Flip%':>17s} | {'ErrFix%':>7s}")
    for m in MODEL_ORDER:
        g = df_diag_p[df_diag_p["model"] == m]
        print(
            f"{m:<24s} | {g['shell_size_mean'].mean():5.2f} | "
            f"{g['ess_mean'].mean():5.2f}/{g['ess_median'].mean():5.2f} | "
            f"{g['max_w_mean'].mean():6.3f} | {g['agree_1nn_pct'].mean():6.2f} | "
            f"{g['w_l1_vs_w'].mean():5.3f}/{g['w_l1_vs_set'].mean():5.3f} | "
            f"{g['flip_fix_pct'].mean():5.2f}/{g['flip_break_pct'].mean():5.2f}/{g['flip_rate_pct'].mean():5.2f} | "
            f"{g['err_fix_rate_pct'].mean():7.2f}"
        )

    print("\n  --- SecA Low-Variance Audit & SecB Empirical Condition Number / EffRank / Fallback Audit (Primary K=20,30) ---")
    print("  [SecA_b0.5]")
    for _, r in df_diag_p[df_diag_p["model"] == "LCC-SecA_b0.5_Lap0.25"].iterrows():
        print(
            f"    {r['dataset']:<9s} K={int(r['k']):2d} | LowVarDim%={r['low_var_dim_ratio_pct']:5.2f}% | "
            f"MaxDimContrib%={r['max_dim_contrib_pct']:5.2f}% | P1_Zero={r['zero_dist_pct']:.2f}% "
            f"P2_1pt={r['single_shell_pct']:.2f}% P3_ZeroVar={r['zero_local_var_fb_pct']:.2f}%"
        )
    print("  [SecB_b0.5 (Primary) & b0.2 / b0.8 Condition Audit]")
    for m in ("LCC-SecB_b0.5_Lap0.25", "LCC-SecB_b0.2_Lap0.25", "LCC-SecB_b0.8_Lap0.25"):
        print(f"    Model={m}:")
        for _, r in df_diag_p[df_diag_p["model"] == m].iterrows():
            print(
                f"      {r['dataset']:<9s} K={int(r['k']):2d} (d={int(r['d_eff']):2d}) | "
                f"cond med/p95/max = {r['cond_median']:6.2f}/{r['cond_p95']:6.2f}/{r['cond_max']:6.2f} (UB={r['cond_upper_bound']:6.2f}) | "
                f"EffRank med={r['effrank_median']:5.2f} | P3_FB={r['zero_local_var_fb_pct']:.2f}%"
            )

    print("\n" + "=" * 126)
    print("[Block 5 — Isolated Small-Sample Diagnostic Scope] K = 10 ONLY (5 cells, NOT mixed into primary conclusions)")
    print("=" * 126)
    for m in MODEL_ORDER:
        g = df_sum_d[df_sum_d["model"] == m]
        gd = df_diag_d[df_diag_d["model"] == m]
        print(
            f"  {m:<24s} | Acc={g['accuracy'].mean():5.2f}% | MacF1={g['macro_f1'].mean():5.2f}% | "
            f"Brier={g['brier'].mean():.4f} | LogL={g['log_loss'].mean():.4f} | ESS={gd['ess_mean'].mean():4.2f}"
        )
    for fam in ("P1_OffDiag_B_vs_A", "P2_Cov_B_vs_C", "P3_Net_B_vs_W"):
        sub = df_pair_d[(df_pair_d["family"] == fam) & (df_pair_d["metric"] == "accuracy")]
        w = int((sub["direction"] == "improve").sum())
        l = int((sub["direction"] == "degrade").sum())
        hi = int(((sub["p_holm"] < 0.05) & (sub["direction"] == "improve")).sum())
        hd = int(((sub["p_holm"] < 0.05) & (sub["direction"] == "degrade")).sum())
        print(f"  K=10 {fam:<18s} | dAcc={sub['mean_diff'].mean():+5.2f}% ({w}W/{l}L, Holm5={hi}/{hd})")

    print("\n" + "=" * 126)
    print(f"[Block 6 — Pre-Specified Operationalized Go / No-Go Verdict]: >>> {verdict['verdict']} <<<")
    print("=" * 126)
    print(f"  Reason: {verdict['reason']}")
    for ck, cv in verdict["criteria"].items():
        print(f"    - {ck:<30s}: {'PASS' if cv else 'FAIL'}")

    elapsed = time.perf_counter() - t0
    if args.log:
        md_path = log_experiment_run(
            repo_root=ROOT,
            title="Second-Order Moment Core-Neighbor Weighting Exploratory Pilot (Spec v1.0-Frozen)",
            script_name="experiments/phase2/run_second_order_pilot.py",
            config={
                "datasets": list(PILOT_DATASETS),
                "primary_K": list(PRIMARY_K_VALUES),
                "diag_K": list(DIAG_K_VALUES),
                "betas": list(DEFAULT_BETA_PROBES),
                "tau_kern": DEFAULT_TAU_KERN,
                "verdict": verdict["verdict"],
                "elapsed_s": f"{elapsed:.2f}",
            },
            tables=[
                {
                    "subtitle": "Primary Scope (K in {20, 30}) Classification Accuracy (Mean±Std)",
                    "headers": ["Model", "Acc_Mean%", "MacF1_Mean%", "vehicle", "sonar", "wine", "pima", "glass"],
                    "rows": log_cls_rows,
                },
                {
                    "subtitle": "Primary Scope (K in {20, 30}) Probability Inference (Mean±Std)",
                    "headers": ["Model", "Brier", "LogLoss", "ECE_10(desc)", "P0_All%"],
                    "rows": log_prob_rows,
                },
                {
                    "subtitle": "Primary Scope (K in {20, 30}, m=10) Exploratory Paired Holm Summary",
                    "headers": ["Family", "Acc", "MacroF1", "Brier", "LogLoss"],
                    "rows": log_pair_rows,
                },
            ],
            note=args.note or f"Exploratory pilot verdict={verdict['verdict']}.",
        )
        print(f"\n[Auto-Logger] Appended pilot log -> {md_path} (+ results/run_history.jsonl)")

    print(f"\n=== Second-Order Pilot Complete in {elapsed:.2f}s | Outputs -> {args.out_dir} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())