"""Stage 2 Module: Probability Output Smoothing & ECE Calibration for Formalized LCC-Shell.

Implements zero-leakage probability smoothing and Expected Calibration Error (ECE)
metrics built strictly on top of frozen `src/msni/lcc_shell.py` and Step 2.1 baselines.

Smoothing Rules (unified via Kish Effective Sample Size n_eff = 1 / sum_j w_j^2)
--------------------------------------------------------------------------------
Given raw normalized class probabilities P_raw(c | x_q) and Kish effective sample
size n_eff(x_q) >= 1:
  1. Laplace (Uniform) smoothing with total pseudo-count m > 0:
         P_Lap(c | x_q) = (n_eff * P_raw(c | x_q) + m / C) / (n_eff + m)
     Special case m = C gives classic "1 pseudo-count per class" Laplace smoothing:
         P_Lap1pc(c | x_q) = (n_eff * P_raw(c | x_q) + 1) / (n_eff + C)
     Note: Uniform additive smoothing is strictly order-preserving (argmax unchanged).

  2. Training-fold Prior (m-estimate / Dirichlet) smoothing with total pseudo-count m > 0:
         P_Prior(c | x_q) = (n_eff * P_raw(c | x_q) + m * pi_c) / (n_eff + m)
     where pi_c = n_c^{train} / n^{train} is estimated strictly inside the training fold.

Isolation Guarantee
-------------------
Read-only isolation from `src/sni/` and all frozen Step 2.1 / Stage 1 modules.
"""

from __future__ import annotations

import numpy as np


def compute_kish_ess(weights: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    """Compute per-query Kish effective sample size ESS = (sum w)^2 / sum(w^2) >= 1.0."""
    w = np.where(np.asarray(active_mask, dtype=bool), np.asarray(weights, dtype=np.float64), 0.0)
    s1 = np.sum(w, axis=1)
    s2 = np.sum(w * w, axis=1)
    ess = np.ones(w.shape[0], dtype=np.float64)
    valid = (s1 > 0.0) & (s2 > 0.0)
    ess[valid] = (s1[valid] * s1[valid]) / s2[valid]
    return np.maximum(ess, 1.0)


def compute_training_prior(y_train: np.ndarray, n_classes: int) -> np.ndarray:
    """Compute strictly fold-local class prior pi_c = n_c / n_train."""
    y_tr = np.asarray(y_train, dtype=np.int64)
    counts = np.bincount(y_tr, minlength=int(n_classes)).astype(np.float64)
    tot = float(np.sum(counts))
    if tot <= 0.0:
        return np.full(int(n_classes), 1.0 / float(n_classes), dtype=np.float64)
    return counts / tot


def smooth_probabilities(
    proba_raw: np.ndarray,
    n_eff: np.ndarray,
    method: str,
    alpha: float,
    class_prior: np.ndarray | None = None,
) -> np.ndarray:
    """Apply Laplace (uniform) or training-fold prior (m-estimate) smoothing.

    Parameters
    ----------
    proba_raw : (N, C) float array of raw probabilities (rows sum to 1)
    n_eff : (N,) float array of effective sample sizes (>= 1)
    method : {'none', 'laplace', 'laplace_1pc', 'prior'}
    alpha : float >= 0 (ignored if method in {'none', 'laplace_1pc'})
    class_prior : (C,) float array, required when method == 'prior'
    """
    P = np.asarray(proba_raw, dtype=np.float64)
    ne = np.asarray(n_eff, dtype=np.float64).reshape(-1, 1)
    if P.ndim != 2 or P.shape[0] != ne.shape[0]:
        raise ValueError(f"Shape mismatch: proba_raw={P.shape}, n_eff={n_eff.shape}")
    if np.any(ne <= 0.0):
        raise ValueError("All n_eff entries must be strictly positive.")

    n_classes = P.shape[1]
    if method == "none":
        return P.copy()
    if method == "laplace":
        if alpha < 0.0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        if alpha == 0.0:
            return P.copy()
        pseudo = np.full((1, n_classes), float(alpha) / float(n_classes), dtype=np.float64)
        denom = ne + float(alpha)
        out = (ne * P + pseudo) / denom
    elif method == "laplace_1pc":
        pseudo = np.ones((1, n_classes), dtype=np.float64)
        denom = ne + float(n_classes)
        out = (ne * P + pseudo) / denom
    elif method == "prior":
        if alpha < 0.0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        if class_prior is None:
            raise ValueError("class_prior must be provided for method='prior'")
        pi = np.asarray(class_prior, dtype=np.float64).reshape(1, -1)
        if pi.shape[1] != n_classes or not np.isclose(np.sum(pi), 1.0, atol=1e-9):
            raise ValueError(f"Invalid class_prior of shape {pi.shape} and sum {np.sum(pi)}")
        if alpha == 0.0:
            return P.copy()
        denom = ne + float(alpha)
        out = (ne * P + float(alpha) * pi) / denom
    else:
        raise ValueError(f"Unknown smoothing method: {method!r}")

    out = out / np.sum(out, axis=1, keepdims=True)
    return out


def predict_from_smoothed_proba(
    proba_smooth: np.ndarray,
    global_class_counts: np.ndarray,
    active_mask: np.ndarray,
    cand_y: np.ndarray,
    cand_dists: np.ndarray,
    tie_tol: float = 1e-12,
) -> np.ndarray:
    """Deterministic argmax prediction from smoothed probabilities."""
    P = np.asarray(proba_smooth, dtype=np.float64)
    gc = np.asarray(global_class_counts, dtype=np.int64)
    act = np.asarray(active_mask, dtype=bool)
    cy = np.asarray(cand_y, dtype=np.int64)
    cd = np.asarray(cand_dists, dtype=np.float64)

    n_q = P.shape[0]
    y_pred = np.empty(n_q, dtype=np.int64)
    for i in range(n_q):
        row_p = P[i]
        max_p = float(np.max(row_p))
        tied = np.where((max_p - row_p) <= tie_tol)[0]
        if tied.size == 1:
            y_pred[i] = int(tied[0])
            continue
        gc_tied = gc[tied]
        max_gc = int(np.max(gc_tied))
        tied = tied[gc_tied == max_gc]
        if tied.size == 1:
            y_pred[i] = int(tied[0])
            continue
        best_c = int(tied[0])
        best_d = np.inf
        act_i = act[i]
        for c in tied:
            m_c = act_i & (cy[i] == int(c))
            d_c = float(np.min(cd[i, m_c])) if np.any(m_c) else np.inf
            if d_c < best_d - 1e-15:
                best_d = d_c
                best_c = int(c)
        y_pred[i] = best_c
    return y_pred


def compute_ece(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute standard top-label Expected Calibration Error (ECE) with `n_bins` uniform bins."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    P = np.asarray(proba, dtype=np.float64)
    n = y_t.shape[0]
    if n == 0:
        return 0.0
    conf = np.max(P, axis=1)
    correct = (y_t == y_p).astype(np.float64)

    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    for b in range(int(n_bins)):
        lo, hi = edges[b], edges[b + 1]
        if b == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc_b = float(np.mean(correct[mask]))
            conf_b = float(np.mean(conf[mask]))
            ece += (cnt / float(n)) * abs(acc_b - conf_b)
    return float(ece)


def compute_zero_ptrue_rate(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Return percentage (0..100) of queries where P(y_true | x_q) <= 1e-15."""
    y_t = np.asarray(y_true, dtype=np.int64)
    P = np.asarray(proba, dtype=np.float64)
    p_true = P[np.arange(y_t.shape[0]), y_t]
    return 100.0 * float(np.mean(p_true <= 1e-15))