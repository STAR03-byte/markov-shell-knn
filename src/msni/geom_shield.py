"""Step 2.3 (v0.4 Final): Sample-Space Local Geometric Proximity Shielding
(Gabriel Graph / Relative Neighborhood Graph) Independent Ablation Module.

Research Positioning (v0.4 Frozen Protocol):
- Inspired by Markov locality intuition, this module evaluates sample-space
  geometric occlusion shielding (Gabriel Graph and Relative Neighborhood Graph)
  inside the frozen Top-K Euclidean candidate set S_0 = N_K(x_q).
- Strictly distinguishes Euclidean geometric proximity/occlusion shielding from
  probabilistic Markov Blankets (conditional independence in PGMs).
- Single-variable independent ablation: does NOT stack DimCap, distance decay,
  MI/CMI/IAMB feature weights, or missing-side completion rules.
- Read-only isolation: NEVER imports or modifies src/sni/ or any frozen Step 2.1
  module (datasets.py / splits.py / preprocessing.py / metrics.py / baselines.py).
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, Optional, Tuple

import numpy as np

from msni.baselines import (
    _predict_from_weights,
    compute_shell_slots_by_index,
    evaluate_baselines_on_fold,
    find_exact_k_neighbors,
)

# Fixed squared-distance numerical stability tolerance (NOT a tunable hyperparameter)
DEFAULT_GEO_EPS: float = 1e-12
# Aligned with frozen Step 2.1 baselines.py::compute_shell_slots_by_index (<= 0.0 / >= 0.0)
DEFAULT_SHELL_TOL: float = 0.0

F2_DATASETS: Tuple[str, ...] = (
    "iris",
    "wine",
    "breast_cancer",
    "ionosphere",
    "sonar",
    "glass",
    "vehicle",
    "pima",
)
F3_HEART_DATASET: str = "heart"
BASELINE_KS: Tuple[int, ...] = (5, 10, 20, 30)

ALL_12_MODELS: Tuple[str, ...] = (
    "kNN",
    "DW-kNN",
    "SNI-Multi",
    "SNI-Set",
    "GG-SNI-Multi",
    "GG-SNI-Set",
    "RNG-SNI-Multi",
    "RNG-SNI-Set",
    "GG-kNN",
    "RNG-kNN",
    "SizeMatched-kNN(GG)",
    "SizeMatched-kNN(RNG)",
)


@dataclass(frozen=True)
class GeomShieldFoldResult:
    """Structured fold-level output for all 12 models and per-sample diagnostics."""

    predictions: Dict[str, Tuple[np.ndarray, np.ndarray]]
    gg_mask: np.ndarray            # (n_test, k_eff) bool
    rng_mask: np.ndarray           # (n_test, k_eff) bool
    k_eff: int
    d_eff: int
    sample_diag: Dict[str, np.ndarray]
    scale_audit: Dict[str, float]
    geom_elapsed_sec: float


def _validate_geo_inputs(
    X_train: np.ndarray,
    X_query: np.ndarray,
    cand_indices: np.ndarray,
    eps_geo: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not np.isfinite(eps_geo) or eps_geo < 0.0:
        raise ValueError(f"eps_geo must be finite and >= 0.0, got {eps_geo}.")
    X_tr = np.asarray(X_train, dtype=np.float64)
    X_q = np.asarray(X_query, dtype=np.float64)
    c_idx = np.asarray(cand_indices, dtype=np.int64)
    if X_tr.ndim != 2 or X_q.ndim != 2:
        raise ValueError("X_train and X_query must be 2D arrays.")
    if X_tr.shape[1] != X_q.shape[1]:
        raise ValueError("X_train and X_query must have the same feature dimension.")
    if c_idx.ndim != 2 or c_idx.shape[0] != X_q.shape[0]:
        raise ValueError("cand_indices must have shape (n_query, k_eff).")
    if not np.all(np.isfinite(X_tr)) or not np.all(np.isfinite(X_q)):
        raise ValueError("Non-finite values encountered in X_train or X_query.")
    return X_tr, X_q, c_idx


def extract_gabriel_and_rng_masks(
    X_train: np.ndarray,
    X_query: np.ndarray,
    cand_indices: np.ndarray,
    eps_geo: float = DEFAULT_GEO_EPS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized extraction of local Gabriel Graph (GG) and Relative Neighborhood
    Graph (RNG) incident-edge survival masks on S_0 = cand_indices.

    Unified squared Euclidean distance criteria (v0.4 Section 3.2):
    - GG  blocked(q, j, m) <=> d^2(q, m) + d^2(m, j) < d^2(q, j) - eps_geo
    - RNG blocked(q, j, m) <=> max(d^2(q, m), d^2(m, j)) < d^2(q, j) - eps_geo
    for m in S_0 \\ {j}.
    """
    X_tr, X_q, c_idx = _validate_geo_inputs(X_train, X_query, cand_indices, eps_geo)
    n_query, k_eff = c_idx.shape
    if n_query == 0 or k_eff == 0:
        empty = np.zeros((n_query, k_eff), dtype=bool)
        return empty, empty.copy()

    cand_X = X_tr[c_idx]  # (n_query, k_eff, d_eff)
    dq_diff = cand_X - X_q[:, None, :]
    dq2 = np.sum(dq_diff * dq_diff, axis=-1)

    pair_diff = cand_X[:, :, None, :] - cand_X[:, None, :, :]
    dmj2 = np.sum(pair_diff * pair_diff, axis=-1)

    dq2_m = dq2[:, :, None]
    dq2_j = dq2[:, None, :]
    thresh = dq2_j - float(eps_geo)
    not_self = ~np.eye(k_eff, dtype=bool)[None, :, :]

    blocked_gg = ((dq2_m + dmj2) < thresh) & not_self
    blocked_rng = (np.maximum(dq2_m, dmj2) < thresh) & not_self

    gg_mask = ~np.any(blocked_gg, axis=1)
    rng_mask = ~np.any(blocked_rng, axis=1)

    if not np.all(gg_mask | (~rng_mask)):
        raise AssertionError("Nesting invariant violated: found RNG survivor not in GG.")
    if not np.all(np.any(rng_mask, axis=1)):
        raise AssertionError("Non-empty invariant violated: empty RNG neighbor set.")

    return gg_mask, rng_mask


def extract_gabriel_and_rng_masks_scalar(
    X_train: np.ndarray,
    X_query: np.ndarray,
    cand_indices: np.ndarray,
    eps_geo: float = DEFAULT_GEO_EPS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Explicit triple-loop scalar reference implementation of GG & RNG masks."""
    X_tr, X_q, c_idx = _validate_geo_inputs(X_train, X_query, cand_indices, eps_geo)
    n_query, k_eff = c_idx.shape
    gg_mask = np.ones((n_query, k_eff), dtype=bool)
    rng_mask = np.ones((n_query, k_eff), dtype=bool)
    eps = float(eps_geo)

    for i in range(n_query):
        q = X_q[i]
        pts = X_tr[c_idx[i]]
        dq2 = [float(np.sum((pts[pos] - q) ** 2)) for pos in range(k_eff)]
        for j in range(k_eff):
            thr = dq2[j] - eps
            for m in range(k_eff):
                if m == j:
                    continue
                dmj2 = float(np.sum((pts[m] - pts[j]) ** 2))
                if dq2[m] + dmj2 < thr:
                    gg_mask[i, j] = False
                    rng_mask[i, j] = False
                    break
                if max(dq2[m], dmj2) < thr:
                    rng_mask[i, j] = False
    return gg_mask, rng_mask


def extract_gabriel_and_rng_masks_full_train(
    X_train: np.ndarray,
    X_query: np.ndarray,
    cand_indices: np.ndarray,
    eps_geo: float = DEFAULT_GEO_EPS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Full-training-set witness scan for incident edges (x_q, x_j), x_j in S_0."""
    X_tr, X_q, c_idx = _validate_geo_inputs(X_train, X_query, cand_indices, eps_geo)
    n_train = X_tr.shape[0]
    n_query, k_eff = c_idx.shape
    gg_mask = np.ones((n_query, k_eff), dtype=bool)
    rng_mask = np.ones((n_query, k_eff), dtype=bool)
    eps = float(eps_geo)

    for i in range(n_query):
        q = X_q[i]
        diff_all = X_tr - q[None, :]
        dq2_all = np.sum(diff_all * diff_all, axis=1)
        for pos in range(k_eff):
            j_idx = int(c_idx[i, pos])
            xj = X_tr[j_idx]
            diff_mj = X_tr - xj[None, :]
            dmj2_all = np.sum(diff_mj * diff_mj, axis=1)
            thr = float(dq2_all[j_idx]) - eps

            not_j = np.ones(n_train, dtype=bool)
            not_j[j_idx] = False

            if np.any(((dq2_all + dmj2_all) < thr) & not_j):
                gg_mask[i, pos] = False
            if np.any((np.maximum(dq2_all, dmj2_all) < thr) & not_j):
                rng_mask[i, pos] = False
    return gg_mask, rng_mask


def audit_squared_distance_scale(
    X_train: np.ndarray,
    X_query: np.ndarray,
    cand_indices: np.ndarray,
    eps_geo: float = DEFAULT_GEO_EPS,
    boundary_band: float = 1e-9,
) -> Dict[str, float]:
    """Audit squared Euclidean distance scales and near-boundary triple counts."""
    X_tr, X_q, c_idx = _validate_geo_inputs(X_train, X_query, cand_indices, eps_geo)
    n_query, k_eff = c_idx.shape
    if n_query == 0 or k_eff < 2:
        return {
            "n_triples": 0.0,
            "min_pos_dq2": float("nan"),
            "max_dq2": float("nan"),
            "min_pos_dmj2": float("nan"),
            "max_dmj2": float("nan"),
            "gg_near_boundary_count": 0.0,
            "gg_near_boundary_pct": 0.0,
            "rng_near_boundary_count": 0.0,
            "rng_near_boundary_pct": 0.0,
            "gg_eps_band_count": 0.0,
            "rng_eps_band_count": 0.0,
        }

    cand_X = X_tr[c_idx]
    dq_diff = cand_X - X_q[:, None, :]
    dq2 = np.sum(dq_diff * dq_diff, axis=-1)

    pair_diff = cand_X[:, :, None, :] - cand_X[:, None, :, :]
    dmj2 = np.sum(pair_diff * pair_diff, axis=-1)

    not_self = ~np.eye(k_eff, dtype=bool)[None, :, :]
    not_self_b = np.broadcast_to(not_self, dmj2.shape)
    n_triples = int(np.sum(not_self_b))

    pos_dq2 = dq2[dq2 > 0.0]
    dmj2_off = dmj2[not_self_b]
    pos_dmj2 = dmj2_off[dmj2_off > 0.0]

    dq2_m = dq2[:, :, None]
    dq2_j = dq2[:, None, :]
    gg_margin = np.abs((dq2_m + dmj2) - dq2_j)
    rng_margin = np.abs(np.maximum(dq2_m, dmj2) - dq2_j)

    gg_nb = int(np.sum((gg_margin <= float(boundary_band)) & not_self))
    rng_nb = int(np.sum((rng_margin <= float(boundary_band)) & not_self))
    gg_eps_c = int(
        np.sum(((dq2_m + dmj2) < dq2_j) & ((dq2_m + dmj2) >= (dq2_j - float(eps_geo))) & not_self)
    )
    rng_eps_c = int(
        np.sum(
            (np.maximum(dq2_m, dmj2) < dq2_j)
            & (np.maximum(dq2_m, dmj2) >= (dq2_j - float(eps_geo)))
            & not_self
        )
    )

    return {
        "n_triples": float(n_triples),
        "min_pos_dq2": float(np.min(pos_dq2)) if pos_dq2.size > 0 else float("nan"),
        "max_dq2": float(np.max(dq2)) if dq2.size > 0 else float("nan"),
        "min_pos_dmj2": float(np.min(pos_dmj2)) if pos_dmj2.size > 0 else float("nan"),
        "max_dmj2": float(np.max(dmj2_off)) if dmj2_off.size > 0 else float("nan"),
        "gg_near_boundary_count": float(gg_nb),
        "gg_near_boundary_pct": (100.0 * gg_nb / n_triples) if n_triples > 0 else 0.0,
        "rng_near_boundary_count": float(rng_nb),
        "rng_near_boundary_pct": (100.0 * rng_nb / n_triples) if n_triples > 0 else 0.0,
        "gg_eps_band_count": float(gg_eps_c),
        "rng_eps_band_count": float(rng_eps_c),
    }


def compute_masked_shell_slots_by_index(
    X_train: np.ndarray,
    X_query: np.ndarray,
    cand_indices: np.ndarray,
    active_cand_mask: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Compute SNI per-dimension left/right shell slot counts restricted to
    active_cand_mask, mirroring frozen baselines.py::compute_shell_slots_by_index."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    X_q = np.asarray(X_query, dtype=np.float64)
    c_idx = np.asarray(cand_indices, dtype=np.int64)
    mask = np.asarray(active_cand_mask, dtype=bool)

    n_query, d_eff = X_q.shape
    k_eff = c_idx.shape[1]
    if mask.shape != (n_query, k_eff):
        raise ValueError("active_cand_mask must match cand_indices shape.")

    slot_counts = np.zeros((n_query, k_eff), dtype=np.int64)
    if n_query > 0 and k_eff > 0 and d_eff > 0:
        cand_X = X_tr[c_idx]
        diffs = cand_X - X_q[:, None, :]
        mask_3d = mask[:, :, None]

        left_ok = (diffs <= 0.0) & mask_3d
        right_ok = (diffs >= 0.0) & mask_3d

        has_left = np.any(left_ok, axis=1)
        has_right = np.any(right_ok, axis=1)

        left_pos = np.argmin(np.where(left_ok, -diffs, np.inf), axis=1)
        right_pos = np.argmin(np.where(right_ok, diffs, np.inf), axis=1)

        row_ids = np.arange(n_query, dtype=np.int64)
        for a in range(d_eff):
            ml = has_left[:, a]
            if np.any(ml):
                slot_counts[row_ids[ml], left_pos[ml, a]] += 1
            mr = has_right[:, a]
            if np.any(mr):
                slot_counts[row_ids[mr], right_pos[mr, a]] += 1

    s_slots = np.sum(slot_counts, axis=1).astype(np.int64)
    miss_sides = (2 * d_eff - s_slots).astype(np.int64)
    s_uniq = np.sum(slot_counts > 0, axis=1).astype(np.int64)
    empty_shell = s_slots == 0
    d_eff_arr = np.full(n_query, d_eff, dtype=np.int64)

    if not np.array_equal(s_slots + miss_sides, 2 * d_eff_arr):
        raise AssertionError("Slot conservation identity failed: |S_slots| + MissSides != 2*d_eff.")
    if np.any(slot_counts[~mask] != 0):
        raise AssertionError("Masked-out candidate received non-zero shell slot count.")

    diag = {
        "s_uniq": s_uniq,
        "s_slots": s_slots,
        "miss_sides": miss_sides,
        "miss_side_pct": (100.0 * miss_sides.astype(np.float64) / float(2 * d_eff))
        if d_eff > 0
        else np.zeros(n_query, dtype=np.float64),
        "empty_shell": empty_shell,
        "d_eff": d_eff_arr,
    }
    return slot_counts, diag


def _compute_ess_and_max_share(
    weights: np.ndarray,
    empty_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-sample Kish ESS and MaxVoteShare; strictly NaN on empty shells."""
    w = np.asarray(weights, dtype=np.float64)
    n_q = w.shape[0]
    ess = np.full(n_q, np.nan, dtype=np.float64)
    max_share = np.full(n_q, np.nan, dtype=np.float64)

    totals = np.sum(w, axis=1)
    valid = (~np.asarray(empty_mask, dtype=bool)) & (totals > 0.0)
    if np.any(valid):
        p = w[valid] / totals[valid, None]
        ess[valid] = 1.0 / np.sum(p * p, axis=1)
        max_share[valid] = np.max(p, axis=1)
    return ess, max_share


def predict_and_diagnose_from_slot_counts(
    slot_counts: np.ndarray,
    cand_y: np.ndarray,
    cand_dists: np.ndarray,
    n_classes: int,
    global_class_counts: np.ndarray,
    d_eff: int,
    mode: str = "multi",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Predict & diagnose from slot_counts via frozen baselines._predict_from_weights
    (preserving defensive empty-shell 1-NN fallback)."""
    if mode not in ("multi", "set"):
        raise ValueError(f"mode must be 'multi' or 'set', got {mode!r}.")
    sc = np.asarray(slot_counts, dtype=np.int64)
    n_q = sc.shape[0]
    in_shell = sc > 0
    s_slots = np.sum(sc, axis=1).astype(np.int64)
    s_uniq = np.sum(in_shell, axis=1).astype(np.int64)
    miss_sides = (2 * int(d_eff) - s_slots).astype(np.int64)
    empty_shell = s_slots == 0

    weights = sc.astype(np.float64) if mode == "multi" else in_shell.astype(np.float64)
    y_pred, proba = _predict_from_weights(
        weights=weights,
        active_mask=in_shell,
        cand_y=cand_y,
        cand_dists=cand_dists,
        n_classes=int(n_classes),
        global_class_counts=global_class_counts,
    )
    ess, max_share = _compute_ess_and_max_share(weights, empty_shell)
    diag = {
        "s_uniq": s_uniq,
        "s_slots": s_slots,
        "miss_sides": miss_sides,
        "miss_side_pct": (100.0 * miss_sides.astype(np.float64) / float(2 * d_eff))
        if d_eff > 0
        else np.zeros(n_q, dtype=np.float64),
        "empty_shell": empty_shell,
        "ess": ess,
        "max_vote_share": max_share,
    }
    return y_pred, proba, diag


def _predict_size_matched_knn(
    sizes: np.ndarray,
    cand_y: np.ndarray,
    cand_dists: np.ndarray,
    n_classes: int,
    global_class_counts: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict equal-weight kNN over Top_{m(x_q)}(S_0) where m(x_q) = |N_geo(x_q)|."""
    _, k_eff = cand_y.shape
    pos = np.arange(k_eff, dtype=np.int64)[None, :]
    active = pos < sizes[:, None]
    return _predict_from_weights(
        weights=active.astype(np.float64),
        active_mask=active,
        cand_y=cand_y,
        cand_dists=cand_dists,
        n_classes=int(n_classes),
        global_class_counts=global_class_counts,
    )


def evaluate_geom_shield_on_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    n_classes: int,
    k: int,
    distance_metric: str = "euclidean",
    eps_geo: float = DEFAULT_GEO_EPS,
    precomputed_neighbors: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    baseline_preds: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
    baseline_shell_diag: Optional[Dict[str, np.ndarray]] = None,
) -> GeomShieldFoldResult:
    """Evaluate all 12 Step 2.3 models on a single preprocessed fold (zero leakage)."""
    if distance_metric != "euclidean":
        raise ValueError(
            f"Step 2.3 strictly operates on Track B Euclidean metric, got {distance_metric!r}."
        )
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.int64)
    X_te = np.asarray(X_test, dtype=np.float64)
    n_train, d_eff = X_tr.shape
    n_test = X_te.shape[0]
    k_eff = min(int(k), n_train)
    global_cc = np.bincount(y_tr, minlength=int(n_classes)).astype(np.int64)

    if precomputed_neighbors is None:
        cand_idx, cand_dists = find_exact_k_neighbors(
            X_tr, X_te, k=k_eff, metric="euclidean"
        )
    else:
        cand_idx = np.asarray(precomputed_neighbors[0][:, :k_eff], dtype=np.int64)
        cand_dists = np.asarray(precomputed_neighbors[1][:, :k_eff], dtype=np.float64)

    cand_y = y_tr[cand_idx]
    y_1nn = cand_y[:, 0] if k_eff > 0 else np.zeros(n_test, dtype=np.int64)

    if baseline_preds is None or baseline_shell_diag is None:
        b_preds, b_diag = evaluate_baselines_on_fold(
            X_tr,
            y_tr,
            X_te,
            n_classes=int(n_classes),
            k=int(k),
            distance_metric="euclidean",
            include_dw_knn=True,
            precomputed_neighbors=(cand_idx, cand_dists),
        )
    else:
        b_preds = dict(baseline_preds)
        b_diag = dict(baseline_shell_diag)

    base_slots, _ = compute_shell_slots_by_index(X_tr, X_te, cand_idx)
    base_empty = np.sum(base_slots, axis=1) == 0
    base_ess_multi, base_msh_multi = _compute_ess_and_max_share(
        base_slots.astype(np.float64), base_empty
    )
    base_ess_set, base_msh_set = _compute_ess_and_max_share(
        (base_slots > 0).astype(np.float64), base_empty
    )

    t0 = time.perf_counter()
    gg_mask, rng_mask = extract_gabriel_and_rng_masks(
        X_tr, X_te, cand_idx, eps_geo=eps_geo
    )
    geom_elapsed = time.perf_counter() - t0
    scale_audit = audit_squared_distance_scale(X_tr, X_te, cand_idx, eps_geo=eps_geo)

    n_gg = np.sum(gg_mask, axis=1).astype(np.int64)
    n_rng = np.sum(rng_mask, axis=1).astype(np.int64)
    rho_gg = n_gg.astype(np.float64) / float(k_eff) if k_eff > 0 else np.full(n_test, np.nan)
    rho_rng = n_rng.astype(np.float64) / float(k_eff) if k_eff > 0 else np.full(n_test, np.nan)
    no_pruning_gg = (n_gg == k_eff).astype(np.float64)
    no_pruning_rng = (n_rng == k_eff).astype(np.float64)
    collapse_1nn_gg = (n_gg == 1).astype(np.float64)
    collapse_1nn_rng = (n_rng == 1).astype(np.float64)
    gg_eq_rng = np.all(gg_mask == rng_mask, axis=1).astype(np.float64)

    predictions: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        "kNN": b_preds["kNN"],
        "DW-kNN": b_preds["DW-kNN"],
        "SNI-Multi": b_preds["SNI-Multi"],
        "SNI-Set": b_preds["SNI-Set"],
    }

    sample_diag: Dict[str, np.ndarray] = {
        "n_gg": n_gg.astype(np.float64),
        "n_rng": n_rng.astype(np.float64),
        "rho_gg": rho_gg,
        "rho_rng": rho_rng,
        "no_pruning_gg": no_pruning_gg,
        "no_pruning_rng": no_pruning_rng,
        "collapse_1nn_gg": collapse_1nn_gg,
        "collapse_1nn_rng": collapse_1nn_rng,
        "gg_eq_rng": gg_eq_rng,
        "base_s_uniq": b_diag["s_uniq"].astype(np.float64),
        "base_s_slots": b_diag["s_slots"].astype(np.float64),
        "base_miss_side_pct": (100.0 * b_diag["miss_sides"].astype(np.float64) / float(2 * d_eff))
        if d_eff > 0
        else np.zeros(n_test, dtype=np.float64),
        "base_empty_shell": b_diag["empty_shell"].astype(np.float64),
        "base_ess_multi": base_ess_multi,
        "base_ess_set": base_ess_set,
        "base_max_share_multi": base_msh_multi,
        "base_max_share_set": base_msh_set,
        "base_agree_1nn_multi": (b_preds["SNI-Multi"][0] == y_1nn).astype(np.float64),
        "base_agree_1nn_set": (b_preds["SNI-Set"][0] == y_1nn).astype(np.float64),
    }

    for geo_tag, mask, sizes in (
        ("GG", gg_mask, n_gg),
        ("RNG", rng_mask, n_rng),
    ):
        gl = geo_tag.lower()

        yp_gknn, pb_gknn = _predict_from_weights(
            weights=mask.astype(np.float64),
            active_mask=mask,
            cand_y=cand_y,
            cand_dists=cand_dists,
            n_classes=int(n_classes),
            global_class_counts=global_cc,
        )
        predictions[f"{geo_tag}-kNN"] = (yp_gknn, pb_gknn)

        yp_sm, pb_sm = _predict_size_matched_knn(
            sizes=sizes,
            cand_y=cand_y,
            cand_dists=cand_dists,
            n_classes=int(n_classes),
            global_class_counts=global_cc,
        )
        predictions[f"SizeMatched-kNN({geo_tag})"] = (yp_sm, pb_sm)

        g_slots, _ = compute_masked_shell_slots_by_index(X_tr, X_te, cand_idx, mask)
        yp_gm, pb_gm, diag_gm = predict_and_diagnose_from_slot_counts(
            slot_counts=g_slots,
            cand_y=cand_y,
            cand_dists=cand_dists,
            n_classes=int(n_classes),
            global_class_counts=global_cc,
            d_eff=d_eff,
            mode="multi",
        )
        yp_gs, pb_gs, diag_gs = predict_and_diagnose_from_slot_counts(
            slot_counts=g_slots,
            cand_y=cand_y,
            cand_dists=cand_dists,
            n_classes=int(n_classes),
            global_class_counts=global_cc,
            d_eff=d_eff,
            mode="set",
        )
        predictions[f"{geo_tag}-SNI-Multi"] = (yp_gm, pb_gm)
        predictions[f"{geo_tag}-SNI-Set"] = (yp_gs, pb_gs)

        sample_diag[f"{gl}_s_uniq"] = diag_gm["s_uniq"].astype(np.float64)
        sample_diag[f"{gl}_s_slots"] = diag_gm["s_slots"].astype(np.float64)
        sample_diag[f"{gl}_miss_sides"] = diag_gm["miss_sides"].astype(np.float64)
        sample_diag[f"{gl}_miss_side_pct"] = diag_gm["miss_side_pct"]
        sample_diag[f"{gl}_empty_shell"] = diag_gm["empty_shell"].astype(np.float64)
        sample_diag[f"{gl}_ess_multi"] = diag_gm["ess"]
        sample_diag[f"{gl}_ess_set"] = diag_gs["ess"]
        sample_diag[f"{gl}_max_share_multi"] = diag_gm["max_vote_share"]
        sample_diag[f"{gl}_max_share_set"] = diag_gs["max_vote_share"]
        sample_diag[f"{gl}_agree_1nn_knn"] = (yp_gknn == y_1nn).astype(np.float64)
        sample_diag[f"{gl}_agree_1nn_multi"] = (yp_gm == y_1nn).astype(np.float64)
        sample_diag[f"{gl}_agree_1nn_set"] = (yp_gs == y_1nn).astype(np.float64)

    return GeomShieldFoldResult(
        predictions=predictions,
        gg_mask=gg_mask,
        rng_mask=rng_mask,
        k_eff=k_eff,
        d_eff=d_eff,
        sample_diag=sample_diag,
        scale_audit=scale_audit,
        geom_elapsed_sec=float(geom_elapsed),
    )