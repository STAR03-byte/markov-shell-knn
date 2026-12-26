"""Small-Scale Shell-Selection Verification Pilot (4 Representative Frozen Datasets).

Directly tests candidate SAMPLE-LEVEL shell-neighbor SELECTION mechanisms on frozen Track B
(`minmax_01 + euclidean`, 5x10 stratified splits, K in {5, 10, 20, 30}):

1. Candidate B — Normalized Joint Local Distance Shell Selection (`JointSNI`, J_a(x_j)):
   Replaces pure 1D coordinate selection on each axis a with scale-normalized joint local cost:
       J_a(x_j) = (1 - lam) * (|x_{ja} - y_a| / s_a) + lam * (d(x_j, y) / s_dist)
   Strictly guarantees POINT-BY-POINT BIT-FOR-BIT slot-count parity with frozen Step 2.1 `SNI-Multi`
   when `lam == 0.0` (and `tie_split == False`).
   Also includes a clean separate `TieSplit` variant (`tie_split=True`) that splits each axis-side's
   1.0 slot vote equally across all candidates tied at the minimum selection cost on that axis.

2. Candidate D1 — Delaunay-Lifted Local Convex Reconstruction Shell (`LCC-Shell`):
   Direct multi-dimensional enclosing-shell shielding via dimensionless simplex QP:
       min_{w in Delta^{K-1}}  0.5 * ||x_q - sum_j w_j x_j||_2^2
                             + gamma * sum_j w_j ||x_j - x_q||_2^2
                             + 0.5 * eps_tie * ||w||_2^2
   By the paraboloid lifting theorem (Local Coordinate Coding / Delaunay simplex property),
   outer samples occluded behind an inner enclosing layer strictly receive w_j == 0, while
   tiny scale-matched tie ridge `eps_tie = 1e-4 * (tr(G) / K)` splits identical/equidistant ties
   equally. Evaluates:
     - `LCC-W`: weighted by normalized active weights w_j on S_lcc = {j : w_j > tau}
     - `LCC-Set`: unweighted voting on active shell S_lcc (isolates pure neighbor SELECTION)
     - `SM-kNN(LCC)`: size-matched top-|S_lcc| Euclidean kNN (strict anti-confounding control)

Read-only boundary: does NOT modify `src/sni/` or any frozen Step 2.1 module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from msni import baselines

PILOT_DATASETS: Tuple[str, ...] = ("iris", "sonar", "vehicle", "heart")
PILOT_KS: Tuple[int, ...] = (5, 10, 20, 30)
JOINT_LAMBDAS: Tuple[float, ...] = (0.0, 0.2, 0.35, 0.5)
LCC_GAMMAS: Tuple[float, ...] = (0.01, 0.05, 0.15)
LCC_ACTIVE_TAU: float = 1e-3
TIE_TOL: float = 1e-12


@dataclass
class ShellSelectionResult:
    """Output of a shell-selection mechanism on one fold's test queries."""

    weights: np.ndarray              # (n_query, k_eff) float64 non-negative voting weights
    active_mask: np.ndarray          # (n_query, k_eff) bool active shell membership S(x_q)
    y_pred: np.ndarray               # (n_query,) int64
    proba: np.ndarray                # (n_query, n_classes) float64
    s_uniq: np.ndarray               # (n_query,) int64 |S(x_q)|
    ess: np.ndarray                  # (n_query,) float64 Kish effective sample size
    mean_shell_dist: np.ndarray      # (n_query,) float64 unweighted mean distance of S(x_q)
    weighted_shell_dist: np.ndarray  # (n_query,) float64 weight-averaged distance of S(x_q)
    miss_sides: Optional[np.ndarray] = None


# ---------------------------------------------------------------------------
# Candidate B: Normalized Joint Local Distance Shell Selection (J_a) & TieSplit
# ---------------------------------------------------------------------------

def compute_joint_shell_slots(
    X_train: np.ndarray,
    X_query: np.ndarray,
    cand_idx: np.ndarray,
    cand_dists: np.ndarray,
    lam: float = 0.0,
    tie_split: bool = False,
    tie_tol: float = TIE_TOL,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select axis-wise left/right shell neighbors using normalized joint local cost J_a.

    Exact parity guarantee:
      When `lam == 0.0` and `tie_split == False`, reduces bit-for-bit to frozen Step 2.1
      `baselines.compute_shell_slots_by_index`.
    """
    if not (0.0 <= float(lam) <= 1.0):
        raise ValueError(f"lam must be in [0, 1], got {lam!r}")

    X_tr = np.asarray(X_train, dtype=np.float64)
    X_q = np.asarray(X_query, dtype=np.float64)
    c_idx = np.asarray(cand_idx, dtype=np.int64)
    c_dst = np.asarray(cand_dists, dtype=np.float64)
    n_query, d_eff = X_q.shape
    k_eff = c_idx.shape[1]

    cand_X = X_tr[c_idx]
    diffs = cand_X - X_q[:, None, :]
    abs_diffs = np.abs(diffs)

    if float(lam) == 0.0:
        cost = abs_diffs
    else:
        s_a = np.max(abs_diffs, axis=1, keepdims=True)
        tilde_delta = np.zeros_like(abs_diffs)
        np.divide(abs_diffs, s_a, out=tilde_delta, where=(s_a > 0.0))

        s_d = np.max(c_dst, axis=1, keepdims=True)
        tilde_d = np.zeros_like(c_dst)
        np.divide(c_dst, s_d, out=tilde_d, where=(s_d > 0.0))

        cost = (1.0 - float(lam)) * tilde_delta + float(lam) * tilde_d[:, :, None]

    left_mask = diffs <= 0.0
    right_mask = diffs >= 0.0
    has_left = np.any(left_mask, axis=1)
    has_right = np.any(right_mask, axis=1)
    miss_sides = (2 * d_eff - np.sum(has_left, axis=1) - np.sum(has_right, axis=1)).astype(np.int64)

    slot_weights = np.zeros((n_query, k_eff), dtype=np.float64)
    row_ids = np.arange(n_query, dtype=np.int64)

    if not tie_split:
        left_pos = np.argmin(np.where(left_mask, cost, np.inf), axis=1)
        right_pos = np.argmin(np.where(right_mask, cost, np.inf), axis=1)
        for a in range(d_eff):
            ml = has_left[:, a]
            if np.any(ml):
                slot_weights[row_ids[ml], left_pos[ml, a]] += 1.0
            mr = has_right[:, a]
            if np.any(mr):
                slot_weights[row_ids[mr], right_pos[mr, a]] += 1.0
    else:
        for side_mask in (left_mask, right_mask):
            side_cost = np.where(side_mask, cost, np.inf)
            min_cost = np.min(side_cost, axis=1, keepdims=True)
            tied = side_mask & (side_cost <= (min_cost + float(tie_tol)))
            tie_cnt = np.sum(tied, axis=1, keepdims=True).astype(np.float64)
            contrib = np.zeros_like(side_cost)
            np.divide(tied.astype(np.float64), tie_cnt, out=contrib, where=(tie_cnt > 0.0))
            slot_weights += np.sum(contrib, axis=2)

    return slot_weights, miss_sides


# ---------------------------------------------------------------------------
# Candidate D1: Delaunay-Lifted Local Convex Reconstruction Shell (LCC-Shell)
# ---------------------------------------------------------------------------

def project_onto_simplex_batch(V: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection of each row of V (N, K) onto unit simplex Delta^{K-1}."""
    N, K = V.shape
    U = np.sort(V, axis=1)[:, ::-1]
    cssv = np.cumsum(U, axis=1) - 1.0
    ind = np.arange(1, K + 1, dtype=np.float64)[None, :]
    cond = U - cssv / ind > 0.0
    rho = np.sum(cond, axis=1) - 1
    theta = cssv[np.arange(N), rho] / (rho.astype(np.float64) + 1.0)
    return np.maximum(V - theta[:, None], 0.0)


def solve_lcc_simplex_shell_batch(
    X_train: np.ndarray,
    X_query: np.ndarray,
    cand_idx: np.ndarray,
    cand_dists: np.ndarray,
    gamma: float = 0.05,
    tie_ridge: float = 1e-4,
    max_iter: int = 350,
    tol: float = 1e-8,
) -> np.ndarray:
    """Solve scale-invariant Delaunay-lifted simplex reconstruction for all queries in batch.

    Objective for each query x_q with candidates X_c = X_train[cand_idx[q]] (K x d):
        min_{w in Delta^{K-1}}  0.5 * w^T (G + eps_tie * I) w + gamma * sum_j w_j * d_j^2
    where G = (X_c - x_q)(X_c - x_q)^T, d_j^2 = ||x_j - x_q||_2^2, and
    eps_tie = tie_ridge * (tr(G) / K) is purely for symmetric tie-splitting of identical points.
    Note: `gamma` is strictly dimensionless (both terms scale as distance^2).

    Zero-distance guard: if any candidates satisfy d(x_q, x_j) == 0.0, assigns exact uniform
    weight 1 / |Z_0| over zero-distance matches and 0 elsewhere.
    """
    if gamma < 0.0 or tie_ridge < 0.0:
        raise ValueError(f"gamma and tie_ridge must be >= 0, got gamma={gamma!r}, tie_ridge={tie_ridge!r}")

    X_tr = np.asarray(X_train, dtype=np.float64)
    X_q = np.asarray(X_query, dtype=np.float64)
    c_idx = np.asarray(cand_idx, dtype=np.int64)
    c_dst = np.asarray(cand_dists, dtype=np.float64)
    n_query, k_eff = c_idx.shape

    W = np.zeros((n_query, k_eff), dtype=np.float64)
    if k_eff == 1:
        W[:, 0] = 1.0
        return W

    zero_mask = c_dst == 0.0
    has_zero = np.any(zero_mask, axis=1)
    if np.any(has_zero):
        zm = zero_mask[has_zero].astype(np.float64)
        W[has_zero] = zm / np.sum(zm, axis=1, keepdims=True)

    pos_idx = np.where(~has_zero)[0]
    if pos_idx.size == 0:
        return W

    Delta = X_tr[c_idx[pos_idx]] - X_q[pos_idx, None, :]     # (N_pos, K, d)
    G = np.einsum("nkd,njd->nkj", Delta, Delta)              # (N_pos, K, K)
    tr_G = np.einsum("nkk->n", G)                            # (N_pos,)
    eps_tie = float(tie_ridge) * np.maximum(tr_G / float(k_eff), 1e-12)
    diag = np.arange(k_eff)
    G[:, diag, diag] += eps_tie[:, None]

    # Exact linear locality term: gamma * d_j^2 (Delaunay paraboloid lifting)
    lin = float(gamma) * (c_dst[pos_idx] ** 2)               # (N_pos, K)

    L = np.maximum(np.linalg.eigvalsh(G)[:, -1], 1e-12)
    step = 1.0 / L

    w = np.full((pos_idx.size, k_eff), 1.0 / float(k_eff), dtype=np.float64)
    y = w.copy()
    t_k = 1.0

    for _ in range(int(max_iter)):
        grad = np.einsum("nkj,nj->nk", G, y) + lin
        w_next = project_onto_simplex_batch(y - step[:, None] * grad)

        diff = w_next - w
        restart_mask = np.einsum("nk,nk->n", y - w_next, diff) > 0.0

        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_k * t_k))
        beta = (t_k - 1.0) / t_next
        y_next = w_next + beta * diff
        if np.any(restart_mask):
            y_next[restart_mask] = w_next[restart_mask]

        max_delta = float(np.max(np.abs(diff)))
        w = w_next
        y = y_next
        t_k = 1.0 if np.all(restart_mask) else t_next
        if max_delta < float(tol):
            break

    W[pos_idx] = w
    return W


# ---------------------------------------------------------------------------
# Unified Fold Evaluator & Shell Structural Diagnostics
# ---------------------------------------------------------------------------

def _finalize_selection_result(
    weights: np.ndarray,
    active_mask: np.ndarray,
    cand_y: np.ndarray,
    cand_dists: np.ndarray,
    n_classes: int,
    global_counts: np.ndarray,
    miss_sides: Optional[np.ndarray] = None,
) -> ShellSelectionResult:
    y_pred, proba = baselines._predict_from_weights(
        weights, active_mask, cand_y, cand_dists, n_classes, global_counts
    )
    n_query = weights.shape[0]
    s_uniq = np.sum(active_mask, axis=1).astype(np.int64)
    ess = np.full(n_query, np.nan, dtype=np.float64)
    mean_d = np.full(n_query, np.nan, dtype=np.float64)
    w_d = np.full(n_query, np.nan, dtype=np.float64)

    for i in range(n_query):
        act = active_mask[i]
        if not np.any(act):
            continue
        w_a = weights[i, act]
        d_a = cand_dists[i, act]
        tw = float(np.sum(w_a))
        mean_d[i] = float(np.mean(d_a))
        if tw > 0.0:
            p = w_a / tw
            ess[i] = float(1.0 / np.sum(p * p))
            w_d[i] = float(np.sum(p * d_a))

    return ShellSelectionResult(
        weights=weights,
        active_mask=active_mask,
        y_pred=y_pred,
        proba=proba,
        s_uniq=s_uniq,
        ess=ess,
        mean_shell_dist=mean_d,
        weighted_shell_dist=w_d,
        miss_sides=miss_sides,
    )


def compute_shell_jaccard_vs_orig(active_new: np.ndarray, active_orig: np.ndarray) -> np.ndarray:
    """Per-query Jaccard similarity between new active shell and frozen Original SNI shell."""
    inter = np.sum(active_new & active_orig, axis=1).astype(np.float64)
    union = np.sum(active_new | active_orig, axis=1).astype(np.float64)
    out = np.ones(active_new.shape[0], dtype=np.float64)
    nz = union > 0.0
    out[nz] = inter[nz] / union[nz]
    return out


def evaluate_shell_selection_pilot_on_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    n_classes: int,
    k: int,
    joint_lambdas: Tuple[float, ...] = JOINT_LAMBDAS,
    lcc_gammas: Tuple[float, ...] = LCC_GAMMAS,
    lcc_active_tau: float = LCC_ACTIVE_TAU,
) -> Dict[str, Any]:
    """Evaluate frozen baselines + Candidate B (Joint-SNI / TieSplit) + Candidate D1 (LCC-Shell) on one fold."""
    y_tr = np.asarray(y_train, dtype=np.int64)
    k_eff = min(int(k), X_train.shape[0])
    global_counts = np.bincount(y_tr, minlength=int(n_classes))

    cand_idx, cand_dists = baselines.find_exact_k_neighbors(X_train, X_test, k=k_eff, metric="euclidean")
    cand_y = y_tr[cand_idx]
    n_test = X_test.shape[0]
    all_active = np.ones((n_test, k_eff), dtype=bool)

    orig_slots, _ = baselines.compute_shell_slots_by_index(X_train, X_test, cand_idx)
    orig_active = orig_slots > 0

    models: Dict[str, ShellSelectionResult] = {}

    # 1) Frozen Step 2.1 baselines
    models["kNN"] = _finalize_selection_result(
        np.ones((n_test, k_eff), dtype=np.float64), all_active, cand_y, cand_dists, n_classes, global_counts
    )
    zm = cand_dists == 0.0
    hz = np.any(zm, axis=1)
    w_dw = np.zeros((n_test, k_eff), dtype=np.float64)
    a_dw = all_active.copy()
    if np.any(hz):
        w_dw[hz] = zm[hz].astype(np.float64)
        a_dw[hz] = zm[hz]
    if np.any(~hz):
        w_dw[~hz] = 1.0 / cand_dists[~hz]
    models["DW-kNN"] = _finalize_selection_result(w_dw, a_dw, cand_y, cand_dists, n_classes, global_counts)

    models["SNI-Multi"] = _finalize_selection_result(
        orig_slots.astype(np.float64), orig_active, cand_y, cand_dists, n_classes, global_counts
    )
    models["SNI-Set"] = _finalize_selection_result(
        orig_active.astype(np.float64), orig_active, cand_y, cand_dists, n_classes, global_counts
    )

    # 2) Candidate B: Joint-Distance Shell Selection (J_a) across lambdas
    for lam in joint_lambdas:
        sw, ms = compute_joint_shell_slots(X_train, X_test, cand_idx, cand_dists, lam=lam, tie_split=False)
        if lam == 0.0:
            if not np.array_equal(sw.astype(np.int64), orig_slots):
                raise AssertionError("JointSNI(lam=0.0) slot counts diverged from frozen Original SNI!")
        act = sw > 0.0
        tag = f"lam{lam:.2f}"
        models[f"JointSNI-Multi_{tag}"] = _finalize_selection_result(
            sw, act, cand_y, cand_dists, n_classes, global_counts, miss_sides=ms
        )
        models[f"JointSNI-Set_{tag}"] = _finalize_selection_result(
            act.astype(np.float64), act, cand_y, cand_dists, n_classes, global_counts, miss_sides=ms
        )

    # 2b) Candidate B-TieSplit (discrete tie-splitting at lam=0.0 and lam=0.35)
    for lam in (0.0, 0.35):
        sw_ts, ms_ts = compute_joint_shell_slots(X_train, X_test, cand_idx, cand_dists, lam=lam, tie_split=True)
        act_ts = sw_ts > 0.0
        tag = f"lam{lam:.2f}"
        models[f"TieSplitSNI-Multi_{tag}"] = _finalize_selection_result(
            sw_ts, act_ts, cand_y, cand_dists, n_classes, global_counts, miss_sides=ms_ts
        )
        models[f"TieSplitSNI-Set_{tag}"] = _finalize_selection_result(
            act_ts.astype(np.float64), act_ts, cand_y, cand_dists, n_classes, global_counts, miss_sides=ms_ts
        )

    # 3) Candidate D1: Delaunay-Lifted Local Convex Reconstruction Shell (LCC-Shell)
    for gam in lcc_gammas:
        W_lcc = solve_lcc_simplex_shell_batch(X_train, X_test, cand_idx, cand_dists, gamma=gam)
        act_lcc = W_lcc > float(lcc_active_tau)
        empty_rows = ~np.any(act_lcc, axis=1)
        if np.any(empty_rows):
            best_c = np.argmax(W_lcc[empty_rows], axis=1)
            act_lcc[np.where(empty_rows)[0], best_c] = True
        W_clean = np.where(act_lcc, W_lcc, 0.0)
        gtag = f"g{gam:.2f}"
        models[f"LCC-W_{gtag}"] = _finalize_selection_result(
            W_clean, act_lcc, cand_y, cand_dists, n_classes, global_counts
        )
        models[f"LCC-Set_{gtag}"] = _finalize_selection_result(
            act_lcc.astype(np.float64), act_lcc, cand_y, cand_dists, n_classes, global_counts
        )
        # Strict anti-confounding control: SizeMatched-kNN(LCC)
        m_vec = np.sum(act_lcc, axis=1)
        sm_act = np.arange(k_eff)[None, :] < m_vec[:, None]
        models[f"SM-kNN-LCC_{gtag}"] = _finalize_selection_result(
            sm_act.astype(np.float64), sm_act, cand_y, cand_dists, n_classes, global_counts
        )

    return {
        "models": models,
        "orig_active": orig_active,
        "y_1nn": cand_y[:, 0],
        "cand_dists": cand_dists,
    }