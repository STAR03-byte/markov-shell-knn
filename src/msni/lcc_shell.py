"""Formalized Core Module: Local Convex Combination Shell-kNN (LCC-Shell).

Algorithm Definition (Stage 1 Formalization — Frozen Default Hyperparameters)
-----------------------------------------------------------------------------
Given a query point x_q in R^d and its K Euclidean candidate neighbors
N_K(x_q) = {x_1, ..., x_K} with squared distances d_j^2 = ||x_j - x_q||_2^2,
define local displacement matrix Delta_j = x_j - x_q and local Gram matrix
G = Delta Delta^T (with tr(G) = sum_j d_j^2).

LCC-Shell solves the strictly convex simplex quadratic program:

    min_{w in Delta^{K-1}}  (1/2) ||x_q - sum_j w_j x_j||_2^2
                          + gamma * sum_j w_j ||x_j - x_q||_2^2
                          + (eps_tie / 2) * ||w||_2^2

where:
  - Delta^{K-1} = {w in R^K : w_j >= 0, sum_j w_j = 1} is the probability simplex;
  - gamma = 0.01 (frozen default) is the dimensionless locality penalty;
  - eps_tie = eta * max(tr(G) / K, 1e-12), with eta = 1e-4 (frozen default), is the
    scale-invariant numerical stability and symmetric tie-breaking ridge term;
  - Support set (shell): S_LCC(x_q) = {x_j in N_K(x_q) : w_j^* > tau}, tau = 1e-3
    (with argmax fallback if all entries fall below tau).

Theoretical Boundary Statement
------------------------------
LCC-Shell is a sample-level local convex combination support-set selection and
reconstruction-weighted classification mechanism inspired by Markov locality
("direct-neighbor local shielding") and Local Coordinate Coding (LCC). It does
NOT construct a dynamic Markov transition matrix, does NOT claim strict equivalence
to exact Delaunay triangulation, and does NOT claim a proof of sample-level
conditional label independence.

Isolation Guarantee
-------------------
Read-only isolation from Phase 1 (`src/sni/`) and frozen Step 2.1 modules is
strictly maintained.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from . import baselines

# Frozen default hyperparameters (Stage 1 formalization; no post-hoc retuning)
DEFAULT_LCC_GAMMA: float = 0.01
DEFAULT_LCC_TIE_RIDGE: float = 1e-4
DEFAULT_LCC_ACTIVE_TAU: float = 1e-3
DEFAULT_LCC_MAX_ITER: int = 2000
DEFAULT_LCC_TOL: float = 1e-8
DEFAULT_TR_FLOOR: float = 1e-12


@dataclass(frozen=True)
class LCCShellConfig:
    """Immutable configuration for formalized LCC-Shell."""

    gamma: float = DEFAULT_LCC_GAMMA
    tie_ridge: float = DEFAULT_LCC_TIE_RIDGE
    active_tau: float = DEFAULT_LCC_ACTIVE_TAU
    max_iter: int = DEFAULT_LCC_MAX_ITER
    tol: float = DEFAULT_LCC_TOL
    tr_floor: float = DEFAULT_TR_FLOOR

    def validate(self) -> None:
        if self.gamma < 0.0 or not np.isfinite(self.gamma):
            raise ValueError(f"gamma must be finite and >= 0, got {self.gamma}")
        if self.tie_ridge <= 0.0 or not np.isfinite(self.tie_ridge):
            raise ValueError(f"tie_ridge must be finite and > 0 for strict convexity, got {self.tie_ridge}")
        if self.active_tau < 0.0 or self.active_tau >= 1.0:
            raise ValueError(f"active_tau must be in [0, 1), got {self.active_tau}")
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {self.max_iter}")
        if self.tol <= 0.0:
            raise ValueError(f"tol must be > 0, got {self.tol}")


def project_onto_simplex_batch(V: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection of each row of V onto Delta^{K-1} (Duchi et al., 2008).

    Returns W of same shape with W >= 0 and row sums == 1.0.
    """
    V_arr = np.asarray(V, dtype=np.float64)
    if V_arr.ndim != 2 or V_arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D array (N, K), got shape {V_arr.shape}")
    N, K = V_arr.shape
    U = np.sort(V_arr, axis=1)[:, ::-1]
    cssv = np.cumsum(U, axis=1) - 1.0
    ind = np.arange(1, K + 1, dtype=np.float64)[None, :]
    cond = U - cssv / ind > 0.0
    rho = np.sum(cond, axis=1) - 1
    theta = cssv[np.arange(N), rho] / (rho.astype(np.float64) + 1.0)
    return np.maximum(V_arr - theta[:, None], 0.0)


def solve_lcc_weights_batch(
    X_train: np.ndarray,
    X_query: np.ndarray,
    cand_indices: np.ndarray,
    cand_dists: np.ndarray,
    gamma: float = DEFAULT_LCC_GAMMA,
    tie_ridge: float = DEFAULT_LCC_TIE_RIDGE,
    max_iter: int = DEFAULT_LCC_MAX_ITER,
    tol: float = DEFAULT_LCC_TOL,
    tr_floor: float = DEFAULT_TR_FLOOR,
    init_weights: Optional[np.ndarray] = None,
    return_diagnostics: bool = False,
) -> Any:
    """Solve the strictly convex LCC-Shell simplex QP for a batch of queries.

    Uses batched FISTA with exact Lipschitz step size 1 / lambda_max(G_reg)
    and O'Donoghue-Candes adaptive gradient restart.
    """
    X_tr = np.asarray(X_train, dtype=np.float64)
    X_q = np.asarray(X_query, dtype=np.float64)
    c_idx = np.asarray(cand_indices, dtype=np.int64)
    c_dst = np.asarray(cand_dists, dtype=np.float64)
    n_q, k_eff = c_idx.shape

    W = np.zeros((n_q, k_eff), dtype=np.float64)
    if n_q == 0 or k_eff == 0:
        return (W, {"iters": 0, "n_zero_dist": 0, "n_tr_floor": 0}) if return_diagnostics else W
    if k_eff == 1:
        W[:, 0] = 1.0
        return (W, {"iters": 0, "n_zero_dist": int(np.sum(c_dst[:, 0] == 0.0)), "n_tr_floor": 0}) if return_diagnostics else W

    # Branch 1: Exact zero-distance queries (split evenly among coinciding points)
    zero_mask = c_dst == 0.0
    has_zero = np.any(zero_mask, axis=1)
    if np.any(has_zero):
        zm = zero_mask[has_zero].astype(np.float64)
        W[has_zero] = zm / np.sum(zm, axis=1, keepdims=True)

    # Branch 2: Strictly positive-distance queries
    pos_idx = np.where(~has_zero)[0]
    n_iters = 0
    n_tr_floor = 0
    if pos_idx.size > 0:
        Delta = X_tr[c_idx[pos_idx]] - X_q[pos_idx, None, :]  # (N_pos, K, d)
        G = np.einsum("nkd,njd->nkj", Delta, Delta)           # (N_pos, K, K)
        tr_G = np.einsum("nkk->n", G)                         # (N_pos,)
        mean_d2 = tr_G / float(k_eff)
        n_tr_floor = int(np.sum(mean_d2 < float(tr_floor)))
        eps_tie = float(tie_ridge) * np.maximum(mean_d2, float(tr_floor))
        diag = np.arange(k_eff)
        G[:, diag, diag] += eps_tie[:, None]

        lin = float(gamma) * (c_dst[pos_idx] ** 2)            # (N_pos, K)
        L = np.maximum(np.linalg.eigvalsh(G)[:, -1], float(tr_floor))
        step = 1.0 / L

        if init_weights is not None:
            w = project_onto_simplex_batch(np.asarray(init_weights, dtype=np.float64)[pos_idx])
        else:
            w = np.full((pos_idx.size, k_eff), 1.0 / float(k_eff), dtype=np.float64)
        y = w.copy()
        t_k = 1.0

        for it in range(1, int(max_iter) + 1):
            n_iters = it
            grad = np.einsum("nkj,nj->nk", G, y) + lin
            w_next = project_onto_simplex_batch(y - step[:, None] * grad)
            diff = w_next - w
            restart_mask = np.einsum("nk,nk->n", y - w_next, diff) > 0.0

            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_k * t_k))
            beta = (t_k - 1.0) / t_next
            y_next = w_next + beta * diff
            if np.any(restart_mask):
                y_next[restart_mask] = w_next[restart_mask]

            if float(np.max(np.abs(diff))) < float(tol):
                w = w_next
                break
            w = w_next
            y = y_next
            t_k = 1.0 if np.all(restart_mask) else t_next

        W[pos_idx] = w

    if return_diagnostics:
        return W, {
            "iters": n_iters,
            "n_zero_dist": int(np.sum(has_zero)),
            "n_tr_floor": n_tr_floor,
        }
    return W


def extract_lcc_shell_and_weights(
    W_raw: np.ndarray,
    active_tau: float = DEFAULT_LCC_ACTIVE_TAU,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract active support mask S_LCC and re-normalized weights from solved W_raw.

    Any entry strictly greater than `active_tau` enters the support set; if a row has
    no entry above `active_tau`, falls back deterministically to `argmax`.
    """
    W = np.asarray(W_raw, dtype=np.float64)
    active_mask = W > float(active_tau)
    empty_rows = ~np.any(active_mask, axis=1)
    if np.any(empty_rows):
        active_mask[np.where(empty_rows)[0], np.argmax(W[empty_rows], axis=1)] = True
    W_clean = np.where(active_mask, W, 0.0)
    row_sum = np.sum(W_clean, axis=1, keepdims=True)
    W_norm = W_clean / np.maximum(row_sum, 1e-15)
    return active_mask, W_norm


def evaluate_lcc_shell_on_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    n_classes: int,
    k: int,
    config: Optional[LCCShellConfig] = None,
    precomputed_neighbors: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Run formalized LCC-Shell (`LCC-W` and unweighted control `LCC-Set`) on one fold.

    Returns raw unsmoothed predictions/probabilities (Stage 1) plus support mask and
    normalized weights so Stage 2 (probability smoothing) and Stage 3 (cost-sensitive
    inference) can plug directly into the frozen shell without re-solving the QP.
    """
    cfg = config if config is not None else LCCShellConfig()
    cfg.validate()

    y_tr = np.asarray(y_train, dtype=np.int64)
    global_counts = np.bincount(y_tr, minlength=int(n_classes))
    k_eff = min(int(k), X_train.shape[0])

    if precomputed_neighbors is None:
        cand_idx, cand_dists = baselines.find_exact_k_neighbors(
            X_train, X_test, k=k_eff, metric="euclidean"
        )
    else:
        cand_idx, cand_dists = precomputed_neighbors
    cand_y = y_tr[cand_idx]

    W_raw, solve_diag = solve_lcc_weights_batch(
        X_train,
        X_test,
        cand_idx,
        cand_dists,
        gamma=cfg.gamma,
        tie_ridge=cfg.tie_ridge,
        max_iter=cfg.max_iter,
        tol=cfg.tol,
        tr_floor=cfg.tr_floor,
        return_diagnostics=True,
    )
    active_mask, W_norm = extract_lcc_shell_and_weights(W_raw, active_tau=cfg.active_tau)

    # LCC-W: support set + reconstruction weights
    y_pred_w, proba_w = baselines._predict_from_weights(
        W_norm, active_mask, cand_y, cand_dists, int(n_classes), global_counts
    )
    # LCC-Set: same support set, uniform voting (pure selection control)
    y_pred_s, proba_s = baselines._predict_from_weights(
        active_mask.astype(np.float64), active_mask, cand_y, cand_dists, int(n_classes), global_counts
    )

    ess = 1.0 / np.maximum(np.sum(W_norm * W_norm, axis=1), 1e-15)
    return {
        "predictions": {
            "LCC-W": (y_pred_w, proba_w),
            "LCC-Set": (y_pred_s, proba_s),
        },
        "W_raw": W_raw,
        "W_norm": W_norm,
        "active_mask": active_mask,
        "cand_idx": cand_idx,
        "cand_dists": cand_dists,
        "cand_y": cand_y,
        "support_sizes": np.sum(active_mask, axis=1),
        "ess": ess,
        "solve_diag": solve_diag,
    }