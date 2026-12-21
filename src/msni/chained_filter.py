"""Step 2.2C-Proto: Chained Sequential Attribute Filtering (v0.4 Final).

Implements the strictly isolated exploratory prototype for chained sequential
attribute filtering on top of the frozen Step 2.1 K-NN candidate set S_0,
along with:
- deterministic SHA-256 dataset sub-seed derivation and deduplicated 7-order
  unsupervised feature permutation generation;
- vectorized (and exact scalar-equivalent) chained filtering for all 6 valid
  (selector, tie_policy, schedule) configurations under tol = 0.0;
- SizeMatched-kNN per-sample matched-cardinality control (Top_m(S_0));
- strictly paired order-sensitivity (Jaccard / Flip), final-size five-number
  summary, step shrinkage rate R_t, retention ratio rho, and paired repeat
  delta statistics.

Read-only boundary: does NOT modify src/sni/ or any frozen Step 2.1 module.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from msni import baselines

# ---------------------------------------------------------------------------
# Frozen Step 2.2C-Proto v0.4 Constants
# ---------------------------------------------------------------------------

DEFAULT_CHAIN_TOL: float = 0.0
BASE_SEED: int = 2026

CORE_F2_DATASETS: Tuple[str, ...] = (
    "iris",
    "wine",
    "breast_cancer",
    "ionosphere",
    "sonar",
    "glass",
    "vehicle",
    "pima",
)
HEART_BOUNDARY_DATASET: str = "heart"
ALL_PROTO_DATASETS: Tuple[str, ...] = CORE_F2_DATASETS + (HEART_BOUNDARY_DATASET,)

VALID_SELECTORS: Tuple[str, ...] = ("nearest_1d", "bilateral_balanced")
VALID_TIE_POLICIES: Tuple[str, ...] = ("tie_cut", "tie_keep")
VALID_SCHEDULES: Tuple[str, ...] = ("fixed_half", "dim_adaptive")

# 6 valid (selector, tie_policy, schedule) configurations
VALID_CONFIGS: Tuple[Tuple[str, str, str], ...] = (
    ("nearest_1d", "tie_cut", "fixed_half"),
    ("nearest_1d", "tie_cut", "dim_adaptive"),
    ("nearest_1d", "tie_keep", "fixed_half"),
    ("nearest_1d", "tie_keep", "dim_adaptive"),
    ("bilateral_balanced", "tie_cut", "fixed_half"),
    ("bilateral_balanced", "tie_cut", "dim_adaptive"),
)

# 7 valid (K, k_min) pairs (excluding degenerate (5, 5))
K_KMIN_GRID: Tuple[Tuple[int, int], ...] = (
    (5, 3),
    (10, 3),
    (10, 5),
    (20, 3),
    (20, 5),
    (30, 3),
    (30, 5),
)

ORDER_NAMES: Tuple[str, ...] = (
    "orig",
    "rev",
    "perm_0",
    "perm_1",
    "perm_2",
    "perm_3",
    "perm_4",
)

# Single representative configuration locked for Heart low-cost boundary observation
HEART_BOUNDARY_CONFIG: Dict[str, Any] = {
    "dataset": HEART_BOUNDARY_DATASET,
    "k": 20,
    "k_min": 5,
    "selector": "nearest_1d",
    "tie_policy": "tie_cut",
    "schedule": "fixed_half",
    "order_name": "orig",
}

HEART_LIMITATION_NOTE: str = (
    "exploratory_boundary_observation: Heart (Statlog) contains binary, nominal, "
    "and ordinal attributes whose integer encodings do not carry true continuous "
    "metric semantics under minmax_01 + euclidean; results reflect mechanical "
    "boundary behavior only and must not be pooled with F2 pure-numeric datasets "
    "or generalized as semantic attribute similarity."
)


# ---------------------------------------------------------------------------
# Configuration Validation & Deterministic Seed / Permutation Generation
# ---------------------------------------------------------------------------

def validate_chained_config(
    selector: str,
    tie_policy: str,
    schedule: str,
    k: int,
    k_min: int,
) -> None:
    """Validate configuration parameters and forbid invalid combinations."""
    if selector not in VALID_SELECTORS:
        raise ValueError(f"Unsupported selector={selector!r}; expected one of {VALID_SELECTORS}")
    if tie_policy not in VALID_TIE_POLICIES:
        raise ValueError(f"Unsupported tie_policy={tie_policy!r}; expected one of {VALID_TIE_POLICIES}")
    if schedule not in VALID_SCHEDULES:
        raise ValueError(f"Unsupported schedule={schedule!r}; expected one of {VALID_SCHEDULES}")
    if selector == "bilateral_balanced" and tie_policy == "tie_keep":
        raise ValueError(
            "Forbidden configuration: ('bilateral_balanced', 'tie_keep') is explicitly "
            "disallowed by Step 2.2C-Proto v0.4; bilateral_balanced only supports 'tie_cut'."
        )
    if not isinstance(k, (int, np.integer)) or int(k) < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    if not isinstance(k_min, (int, np.integer)) or int(k_min) < 1:
        raise ValueError(f"k_min must be a positive integer, got {k_min!r}")


def validate_feature_order(feature_order: Sequence[int], d_eff: int) -> np.ndarray:
    """Validate that feature_order is an exact permutation of 0..d_eff-1."""
    arr = np.asarray(feature_order, dtype=np.int64)
    if arr.ndim != 1 or arr.size != d_eff:
        raise ValueError(
            f"feature_order must be a 1D array of length d_eff={d_eff}, got shape={arr.shape}"
        )
    if d_eff > 0 and not np.array_equal(np.sort(arr), np.arange(d_eff, dtype=np.int64)):
        raise ValueError(
            f"feature_order must be a duplicate-free permutation of 0..{d_eff - 1}, got {arr.tolist()}"
        )
    return arr


def derive_dataset_seed(dataset_name: str, base_seed: int = BASE_SEED) -> int:
    """Derive a stable 32-bit unsigned sub-seed via SHA-256 (independent of Python hash()).

    Formula (v0.4):
        seed_ds = (base_seed + int(SHA256(normalized_name.encode('utf-8')).hexdigest()[:8], 16)) % 2**32
    """
    if not isinstance(dataset_name, str):
        raise ValueError(f"dataset_name must be a string, got {type(dataset_name).__name__}")
    normalized = dataset_name.strip().lower()
    if not normalized:
        raise ValueError("dataset_name must be a non-empty string")
    digest_prefix = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:8]
    return (int(base_seed) + int(digest_prefix, 16)) % (2**32)


def verify_unique_dataset_seeds(
    dataset_names: Sequence[str],
    base_seed: int = BASE_SEED,
) -> Dict[str, int]:
    """Compute derived sub-seeds and assert no hash collisions among the provided datasets."""
    seeds: Dict[str, int] = {}
    seen_values: Dict[int, str] = {}
    for name in dataset_names:
        s = derive_dataset_seed(name, base_seed=base_seed)
        if s in seen_values:
            raise ValueError(
                f"Derived sub-seed collision ({s}) between {seen_values[s]!r} and {name!r}"
            )
        seen_values[s] = name
        seeds[name] = s
    return seeds


def generate_unique_feature_orders(
    dataset_name: str,
    d_eff: int,
    base_seed: int = BASE_SEED,
    n_random: int = 5,
) -> Dict[str, np.ndarray]:
    """Generate 2 + n_random (default 7) strictly unique unsupervised feature orders.

    1. Fix 'orig' = (0, ..., d_eff - 1) and 'rev' = (d_eff - 1, ..., 0).
    2. Initialize np.random.default_rng(derive_dataset_seed(dataset_name, base_seed)).
    3. Repeatedly draw rng.permutation(d_eff), discarding duplicates against orig, rev,
       and previously accepted random orders until n_random unique orders are collected.
    4. Assert total unique order count equals 2 + n_random.

    Note: Exact permutation reproducibility is defined under a fixed environment
    and identical NumPy version (logged in run_meta.json).
    """
    if not isinstance(d_eff, (int, np.integer)) or int(d_eff) < 1:
        raise ValueError(f"d_eff must be a positive integer, got {d_eff!r}")
    if not isinstance(n_random, (int, np.integer)) or int(n_random) < 0:
        raise ValueError(f"n_random must be a non-negative integer, got {n_random!r}")
    d_eff = int(d_eff)
    n_random = int(n_random)
    target_total = 2 + n_random

    if d_eff < 2:
        raise ValueError(f"d_eff={d_eff} cannot produce distinct 'orig' and 'rev' orders")
    if d_eff <= 12 and math.factorial(d_eff) < target_total:
        raise ValueError(
            f"d_eff={d_eff} only has {math.factorial(d_eff)} total permutations, "
            f"cannot generate {target_total} unique orders"
        )

    orig = tuple(range(d_eff))
    rev = tuple(range(d_eff - 1, -1, -1))
    seen = {orig, rev}
    orders: Dict[str, np.ndarray] = {
        "orig": np.array(orig, dtype=np.int64),
        "rev": np.array(rev, dtype=np.int64),
    }

    seed_ds = derive_dataset_seed(dataset_name, base_seed=base_seed)
    rng = np.random.default_rng(seed_ds)

    collected = 0
    while collected < n_random:
        cand = tuple(int(x) for x in rng.permutation(d_eff))
        if cand in seen:
            continue
        seen.add(cand)
        orders[f"perm_{collected}"] = np.array(cand, dtype=np.int64)
        collected += 1

    assert len(orders) == target_total and len(seen) == target_total, (
        f"Expected {target_total} unique feature orders, got {len(seen)}"
    )
    return orders


# ---------------------------------------------------------------------------
# Capacity Schedule
# ---------------------------------------------------------------------------

def compute_dim_adaptive_curve(k_eff: int, k_min: int, d_eff: int) -> np.ndarray:
    """Compute absolute target capacity curve c_t for t = 1..d_eff (v0.4 Section 3.4).

    c_t = max(k_min, ceil(k_eff * (k_min / k_eff) ** (t / d_eff)))  for 1 <= t < d_eff
    c_{d_eff} = k_min                                               (explicit anchor)
    """
    if k_eff < 1 or k_min < 1 or d_eff < 1:
        raise ValueError(f"Invalid schedule args: k_eff={k_eff}, k_min={k_min}, d_eff={d_eff}")
    curve = np.empty(d_eff, dtype=np.int64)
    if k_eff <= k_min:
        curve.fill(k_eff)
        return curve
    ratio = float(k_min) / float(k_eff)
    for t in range(1, d_eff):
        val = int(math.ceil(float(k_eff) * (ratio ** (float(t) / float(d_eff)))))
        curve[t - 1] = max(int(k_min), min(int(k_eff), val))
    curve[d_eff - 1] = int(k_min)
    return curve


# ---------------------------------------------------------------------------
# Result Container & Core Vectorized Chained Filter
# ---------------------------------------------------------------------------

@dataclass
class ChainedFilterResult:
    """Structured output of chained sequential attribute filtering on one fold."""

    selector: str
    tie_policy: str
    schedule: str
    k_eff: int
    k_min: int
    d_eff: int
    # Predictions (Chained Filter)
    y_pred: np.ndarray                 # (n_query,) int64
    proba: np.ndarray                  # (n_query, n_classes) float64
    # Final candidate mask in original cand_idx coordinates & diagnostics
    active_mask: np.ndarray            # (n_query, k_eff) bool
    final_sizes: np.ndarray            # (n_query,) int64
    retention_ratios: np.ndarray       # (n_query,) float64 = final_sizes / k_eff
    stop_depths: np.ndarray            # (n_query,) int64 in [0, d_eff]
    stop_depth_ratios: np.ndarray      # (n_query,) float64 = stop_depths / d_eff
    early_stop: np.ndarray             # (n_query,) bool
    # Per-step shrinkage rates R_t: shape (n_query, max_steps_executed), NaN beyond stop_depth
    step_shrink_rates: np.ndarray      # (n_query, max_t) float64
    # Per-sample step-level event counts (sum over executed steps 1..T(x_q))
    side_absent_steps: np.ndarray      # (n_query,) int64
    ceiling_plateau_steps: np.ndarray  # (n_query,) int64
    tie_expand_steps: Optional[np.ndarray]   # (n_query,) int64 for nearest_1d+tie_keep else None
    tie_skip_steps: Optional[np.ndarray]     # (n_query,) int64 for nearest_1d+tie_keep else None
    uni_miss_steps: Optional[np.ndarray]     # (n_query,) int64 for bilateral_balanced else None
    # Matched-cardinality control (SizeMatched-kNN)
    size_matched_y_pred: np.ndarray    # (n_query,) int64
    size_matched_proba: np.ndarray     # (n_query, n_classes) float64
    # Candidate train indices (for exact order-sensitivity Jaccard computation)
    cand_idx: np.ndarray               # (n_query, k_eff) int64
    # Optional per-step trace (only populated when return_trace=True for unit tests)
    trace_masks: Optional[List[np.ndarray]] = None


def _canonicalize_neighbor_order(
    cand_idx: np.ndarray,
    cand_dists: np.ndarray,
) -> Tuple[Optional[np.ndarray], np.ndarray, np.ndarray]:
    """Ensure each row is sorted by (cand_dists asc, cand_idx asc).

    Returns (canon_perm, idx_canon, dists_canon). If already canonical, returns
    (None, cand_idx, cand_dists) with zero copy.
    """
    n_q, k_eff = cand_idx.shape
    if k_eff <= 1:
        return None, cand_idx, cand_dists
    d_diff = np.diff(cand_dists, axis=1)
    i_diff = np.diff(cand_idx, axis=1)
    is_sorted = bool(np.all((d_diff > 0.0) | ((d_diff == 0.0) & (i_diff > 0))))
    if is_sorted:
        return None, cand_idx, cand_dists

    canon_perm = np.empty((n_q, k_eff), dtype=np.int64)
    for i in range(n_q):
        canon_perm[i] = np.lexsort((cand_idx[i], cand_dists[i]))
    row_arange = np.arange(n_q)[:, None]
    return canon_perm, cand_idx[row_arange, canon_perm], cand_dists[row_arange, canon_perm]


def predict_size_matched_knn(
    y_train: np.ndarray,
    cand_idx: np.ndarray,
    cand_dists: np.ndarray,
    matched_sizes: np.ndarray,
    n_classes: int,
    global_class_counts: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict with SizeMatched-kNN: Top_m(S_0) where m = |S_final(x_q)| per sample.

    Strictly uses only training labels y_train and S_0 ordered by global Euclidean
    distance ascending (tie-broken by train_idx ascending). Reuses frozen
    baselines._predict_from_weights for identical equal-weight voting and tie breaking.
    """
    y_train = np.asarray(y_train, dtype=np.int64)
    cand_idx = np.asarray(cand_idx, dtype=np.int64)
    cand_dists = np.asarray(cand_dists, dtype=np.float64)
    matched_sizes = np.asarray(matched_sizes, dtype=np.int64)

    n_q, k_eff = cand_idx.shape
    if matched_sizes.shape != (n_q,):
        raise ValueError(f"matched_sizes must have shape ({n_q},), got {matched_sizes.shape}")
    if np.any(matched_sizes < 1) or np.any(matched_sizes > k_eff):
        raise ValueError(
            f"matched_sizes must lie in [1, {k_eff}], got range "
            f"[{int(matched_sizes.min())}, {int(matched_sizes.max())}]"
        )

    if global_class_counts is None:
        global_class_counts = np.bincount(y_train, minlength=n_classes)

    _, idx_c, dists_c = _canonicalize_neighbor_order(cand_idx, cand_dists)
    cand_y_c = y_train[idx_c]

    col_idx = np.arange(k_eff, dtype=np.int64)[None, :]
    active_matched = col_idx < matched_sizes[:, None]
    weights_matched = active_matched.astype(np.float64)

    return baselines._predict_from_weights(
        weights_matched,
        active_matched,
        cand_y_c,
        dists_c,
        n_classes,
        global_class_counts,
    )


def run_chained_filter_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_query: np.ndarray,
    n_classes: int,
    k: int,
    k_min: int,
    feature_order: Sequence[int],
    selector: str = "nearest_1d",
    tie_policy: str = "tie_cut",
    schedule: str = "fixed_half",
    precomputed_neighbors: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    precomputed_cand_diffs: Optional[np.ndarray] = None,
    return_trace: bool = False,
) -> ChainedFilterResult:
    """Execute Chained Sequential Attribute Filtering + SizeMatched-kNN on one fold.

    Parameters
    ----------
    X_train, y_train, X_query : preprocessed fold arrays (Track B: minmax_01).
    n_classes : number of target classes.
    k, k_min : initial candidate pool size K and minimum stopping size k_min.
    feature_order : duplicate-free permutation of 0..d_eff-1.
    selector : 'nearest_1d' or 'bilateral_balanced'.
    tie_policy : 'tie_cut' or 'tie_keep' ('tie_keep' forbidden for 'bilateral_balanced').
    schedule : 'fixed_half' or 'dim_adaptive'.
    precomputed_neighbors : optional (cand_idx, cand_dists) with at least k_eff columns
        from frozen baselines.find_exact_k_neighbors(..., metric='euclidean').
    precomputed_cand_diffs : optional array of shape (n_query, >=k_eff, d_eff) equal to
        X_train[cand_idx] - X_query[:, None, :] in the same column order as precomputed_neighbors.
    return_trace : if True, stores list of per-step boolean masks [S_0, S_1, ..., S_max]
        in original cand_idx coordinates for unit test nesting verification.
    """
    validate_chained_config(selector, tie_policy, schedule, k, k_min)

    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.int64)
    X_query = np.asarray(X_query, dtype=np.float64)

    n_train, d_eff = X_train.shape
    n_query, d_q = X_query.shape
    if d_q != d_eff:
        raise ValueError(f"Feature dimension mismatch: X_train has {d_eff}, X_query has {d_q}")
    feat_order = validate_feature_order(feature_order, d_eff)

    k_eff = min(int(k), n_train)
    k_min_int = int(k_min)
    global_counts = np.bincount(y_train, minlength=n_classes)

    if precomputed_neighbors is None:
        cand_idx, cand_dists = baselines.find_exact_k_neighbors(
            X_train, X_query, k=k_eff, metric="euclidean"
        )
    else:
        cand_idx = np.asarray(precomputed_neighbors[0][:, :k_eff], dtype=np.int64)
        cand_dists = np.asarray(precomputed_neighbors[1][:, :k_eff], dtype=np.float64)

    if precomputed_cand_diffs is None:
        cand_diffs = X_train[cand_idx] - X_query[:, None, :]
    else:
        cand_diffs = np.asarray(precomputed_cand_diffs[:, :k_eff, :], dtype=np.float64)

    canon_perm, idx_c, dists_c = _canonicalize_neighbor_order(cand_idx, cand_dists)
    row_arange = np.arange(n_query)[:, None]
    if canon_perm is None:
        diffs_c = cand_diffs
    else:
        diffs_c = cand_diffs[row_arange, canon_perm]
    abs_c = np.abs(diffs_c)

    active_c = np.ones((n_query, k_eff), dtype=bool)
    sizes = np.full(n_query, k_eff, dtype=np.int64)
    stop_depths = np.zeros(n_query, dtype=np.int64)

    side_absent_steps = np.zeros(n_query, dtype=np.int64)
    ceiling_plateau_steps = np.zeros(n_query, dtype=np.int64)
    use_tie_diag = (selector == "nearest_1d" and tie_policy == "tie_keep")
    use_uni_diag = (selector == "bilateral_balanced")
    tie_expand_steps = np.zeros(n_query, dtype=np.int64) if use_tie_diag else None
    tie_skip_steps = np.zeros(n_query, dtype=np.int64) if use_tie_diag else None
    uni_miss_steps = np.zeros(n_query, dtype=np.int64) if use_uni_diag else None

    step_r_cols: List[np.ndarray] = []
    trace_masks: Optional[List[np.ndarray]] = [] if return_trace else None

    def _to_orig_mask(mask_c: np.ndarray) -> np.ndarray:
        if canon_perm is None:
            return mask_c.copy()
        out = np.zeros_like(mask_c)
        out[row_arange, canon_perm] = mask_c
        return out

    if trace_masks is not None:
        trace_masks.append(_to_orig_mask(active_c))

    if k_eff > k_min_int and d_eff > 0:
        c_curve = (
            compute_dim_adaptive_curve(k_eff, k_min_int, d_eff)
            if schedule == "dim_adaptive"
            else None
        )
        col_ranks = np.arange(k_eff, dtype=np.int64)[None, :]

        for t in range(1, d_eff + 1):
            running = sizes > k_min_int
            if not np.any(running):
                break
            run_idx = np.where(running)[0]
            n_run = run_idx.size
            r_arange = np.arange(n_run)

            act_r = active_c[run_idx]
            prev_sizes = sizes[run_idx]
            a_t = int(feat_order[t - 1])
            d_sub = diffs_c[run_idx, :, a_t]
            a_sub = abs_c[run_idx, :, a_t]

            if schedule == "fixed_half":
                m_t = np.maximum(k_min_int, (prev_sizes + 1) // 2)
            else:
                assert c_curve is not None
                m_t = np.minimum(prev_sizes, int(c_curve[t - 1]))

            # Exact zero tolerance tol = 0.0 partition of S_{t-1}
            is_E = act_r & (d_sub == DEFAULT_CHAIN_TOL)
            is_L = act_r & (d_sub < -DEFAULT_CHAIN_TOL)
            is_R = act_r & (d_sub > DEFAULT_CHAIN_TOL)
            cnt_E = is_E.sum(axis=1)
            cnt_L = is_L.sum(axis=1)
            cnt_R = is_R.sum(axis=1)

            side_absent_steps[run_idx] += ((cnt_L == 0) | (cnt_R == 0)).astype(np.int64)
            ceiling_plateau_steps[run_idx] += (m_t == prev_sizes).astype(np.int64)

            if selector == "nearest_1d":
                a_masked = np.where(act_r, a_sub, np.inf)
                if tie_policy == "tie_cut":
                    order = np.argsort(a_masked, axis=1, kind="stable")
                    new_act = np.zeros_like(act_r)
                    m_val = int(m_t[0])
                    if np.all(m_t == m_val):
                        new_act[r_arange[:, None], order[:, :m_val]] = True
                    else:
                        inv = np.empty_like(order)
                        inv[r_arange[:, None], order] = col_ranks
                        new_act = inv < m_t[:, None]
                else:
                    sorted_a = np.sort(a_masked, axis=1)
                    delta_star = sorted_a[r_arange, m_t - 1]
                    new_act = act_r & (a_sub <= delta_star[:, None])
                    new_sz = new_act.sum(axis=1)
                    assert tie_expand_steps is not None and tie_skip_steps is not None
                    tie_expand_steps[run_idx] += (new_sz > m_t).astype(np.int64)
                    tie_skip_steps[run_idx] += (
                        (m_t < prev_sizes) & (new_sz == prev_sizes)
                    ).astype(np.int64)
            else:
                # bilateral_balanced (fixed capacity, tie_cut only)
                # Unified non-negative residual quota: q_t = m_t - min(|E_t|, m_t) = max(0, m_t - |E_t|)
                q_t = m_t - np.minimum(cnt_E, m_t)
                assert uni_miss_steps is not None
                uni_miss_steps[run_idx] += (
                    (q_t > 0) & (np.minimum(cnt_L, cnt_R) < (q_t + 1) // 2)
                ).astype(np.int64)

                a_masked = np.where(act_r, a_sub, np.inf)
                key_order = np.argsort(a_masked, axis=1, kind="stable")
                act_sorted = act_r[r_arange[:, None], key_order]
                E_sorted = is_E[r_arange[:, None], key_order]
                L_sorted = is_L[r_arange[:, None], key_order]
                R_sorted = is_R[r_arange[:, None], key_order]

                rank_E = np.cumsum(E_sorted, axis=1) - 1
                rank_L = np.cumsum(L_sorted, axis=1) - 1
                rank_R = np.cumsum(R_sorted, axis=1) - 1

                tier = np.where(E_sorted, 0, np.where(act_sorted, 1, 2))
                side_rank = np.where(
                    E_sorted, rank_E, np.where(L_sorted, rank_L, np.where(R_sorted, rank_R, 0))
                )
                score = tier * (k_eff * k_eff) + side_rank * k_eff + col_ranks
                pick_in_key = np.argsort(score, axis=1)

                new_act = np.zeros_like(act_r)
                m_val = int(m_t[0])
                if np.all(m_t == m_val):
                    chosen_cols = key_order[r_arange[:, None], pick_in_key[:, :m_val]]
                    new_act[r_arange[:, None], chosen_cols] = True
                else:
                    for idx_r in range(n_run):
                        chosen_cols = key_order[idx_r, pick_in_key[idx_r, : int(m_t[idx_r])]]
                        new_act[idx_r, chosen_cols] = True

            new_sizes = new_act.sum(axis=1)
            r_col = np.full(n_query, np.nan, dtype=np.float64)
            r_col[run_idx] = (prev_sizes - new_sizes).astype(np.float64) / prev_sizes.astype(np.float64)
            step_r_cols.append(r_col)

            active_c[run_idx] = new_act
            sizes[run_idx] = new_sizes
            stop_depths[run_idx] = t

            if trace_masks is not None:
                trace_masks.append(_to_orig_mask(active_c))

    active_orig = _to_orig_mask(active_c)
    step_shrink_rates = (
        np.column_stack(step_r_cols)
        if step_r_cols
        else np.empty((n_query, 0), dtype=np.float64)
    )

    # Final prediction for chained filter (equal weight = 1.0 on S_final)
    cand_y_c = y_train[idx_c]
    w_chained = active_c.astype(np.float64)
    y_pred, proba = baselines._predict_from_weights(
        w_chained, active_c, cand_y_c, dists_c, n_classes, global_counts
    )

    # Matched-cardinality control: SizeMatched-kNN (Top_m(S_0) with m = |S_final(x_q)|)
    sm_y_pred, sm_proba = predict_size_matched_knn(
        y_train=y_train,
        cand_idx=idx_c,
        cand_dists=dists_c,
        matched_sizes=sizes,
        n_classes=n_classes,
        global_class_counts=global_counts,
    )

    retention_ratios = sizes.astype(np.float64) / float(k_eff)
    stop_depth_ratios = (
        stop_depths.astype(np.float64) / float(d_eff)
        if d_eff > 0
        else np.zeros(n_query, dtype=np.float64)
    )
    early_stop = (stop_depths < d_eff) & (sizes <= k_min_int)

    return ChainedFilterResult(
        selector=selector,
        tie_policy=tie_policy,
        schedule=schedule,
        k_eff=k_eff,
        k_min=k_min_int,
        d_eff=d_eff,
        y_pred=y_pred,
        proba=proba,
        active_mask=active_orig,
        final_sizes=sizes,
        retention_ratios=retention_ratios,
        stop_depths=stop_depths,
        stop_depth_ratios=stop_depth_ratios,
        early_stop=early_stop,
        step_shrink_rates=step_shrink_rates,
        side_absent_steps=side_absent_steps,
        ceiling_plateau_steps=ceiling_plateau_steps,
        tie_expand_steps=tie_expand_steps,
        tie_skip_steps=tie_skip_steps,
        uni_miss_steps=uni_miss_steps,
        size_matched_y_pred=sm_y_pred,
        size_matched_proba=sm_proba,
        cand_idx=cand_idx.copy(),
        trace_masks=trace_masks,
    )


# ---------------------------------------------------------------------------
# Diagnostic & Paired Statistical Aggregation Helpers
# ---------------------------------------------------------------------------

def compute_final_size_summary(final_sizes: Sequence[int] | np.ndarray) -> Dict[str, float]:
    """Compute Min, Q1, Median, Q3, Max, and Mean of |S_final|."""
    arr = np.asarray(final_sizes, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("final_sizes must be non-empty")
    q1, med, q3 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "min": float(np.min(arr)),
        "q1": float(q1),
        "median": float(med),
        "q3": float(q3),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
    }


def compute_paired_repeat_delta(
    chained_repeat_values: Sequence[float] | np.ndarray,
    matched_repeat_values: Sequence[float] | np.ndarray,
) -> Dict[str, float]:
    """Compute repeat-paired delta statistics: Delta_r = Metric_Chained,r - Metric_SizeMatched,r.

    Reports Mean and sample Std (ddof=1) across paired repeats rather than
    subtracting two uncoupled summary means.
    """
    a = np.asarray(chained_repeat_values, dtype=np.float64)
    b = np.asarray(matched_repeat_values, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.size != b.size or a.size == 0:
        raise ValueError(
            f"Paired repeat arrays must be 1D, non-empty, and equal length; got {a.shape} vs {b.shape}"
        )
    deltas = a - b
    ddof = 1 if deltas.size > 1 else 0
    return {
        "delta_mean": float(np.mean(deltas)),
        "delta_std": float(np.std(deltas, ddof=ddof)),
        "n_repeats": int(deltas.size),
    }


def compute_fold_order_pair_arrays(
    active_masks_by_order: Sequence[np.ndarray],
    y_preds_by_order: Sequence[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute strictly paired per-sample Jaccard and Flip arrays for one fold across all order pairs.

    Because all orders run on the exact same fold and exact same S_0 (cand_idx),
    boolean active_masks_by_order[u] of shape (n_query, k_eff) directly align
    column-by-column per sample x_q.

    Returns
    -------
    jaccard_pairs : shape (n_pairs, n_query) float64
    flip_pairs    : shape (n_pairs, n_query) float64 in {0.0, 1.0}
    """
    n_orders = len(active_masks_by_order)
    if n_orders < 2 or len(y_preds_by_order) != n_orders:
        raise ValueError("Need at least 2 aligned orders with matching prediction arrays")
    n_query = active_masks_by_order[0].shape[0]
    n_pairs = n_orders * (n_orders - 1) // 2

    jacc = np.empty((n_pairs, n_query), dtype=np.float64)
    flips = np.empty((n_pairs, n_query), dtype=np.float64)

    p = 0
    for u in range(n_orders):
        mu = np.asarray(active_masks_by_order[u], dtype=bool)
        yu = np.asarray(y_preds_by_order[u], dtype=np.int64)
        for v in range(u + 1, n_orders):
            mv = np.asarray(active_masks_by_order[v], dtype=bool)
            yv = np.asarray(y_preds_by_order[v], dtype=np.int64)
            inter = np.sum(mu & mv, axis=1, dtype=np.float64)
            union = np.sum(mu | mv, axis=1, dtype=np.float64)
            jacc[p] = inter / union
            flips[p] = (yu != yv).astype(np.float64)
            p += 1
    return jacc, flips


def summarize_order_sensitivity(
    all_jaccard_pairs: np.ndarray,
    all_flip_pairs: np.ndarray,
    order_mean_accuracies: Sequence[float] | np.ndarray,
) -> Dict[str, float]:
    """Aggregate sample-pair-level and pair-level order sensitivity metrics (v0.4 Section 5.3)."""
    j = np.asarray(all_jaccard_pairs, dtype=np.float64)
    f = np.asarray(all_flip_pairs, dtype=np.float64)
    acc = np.asarray(order_mean_accuracies, dtype=np.float64)
    if j.ndim != 2 or f.ndim != 2 or j.shape != f.shape:
        raise ValueError(f"Expected matching 2D pair arrays, got {j.shape} and {f.shape}")

    pair_j_means = np.mean(j, axis=1)
    pair_flip_means = np.mean(f, axis=1)

    n_all = j.size
    n_pairs = j.shape[0]
    ddof_all = 1 if n_all > 1 else 0
    ddof_pair = 1 if n_pairs > 1 else 0
    ddof_acc = 1 if acc.size > 1 else 0

    return {
        # Sample-pair level across all OOF samples x 21 pairs
        "jaccard_mean": float(np.mean(j)),
        "jaccard_min": float(np.min(j)),
        "jaccard_std": float(np.std(j, ddof=ddof_all)),
        # Pair level across 21 pairs (each pair averaged over OOF samples first)
        "pair_jaccard_mean": float(np.mean(pair_j_means)),
        "pair_jaccard_min": float(np.min(pair_j_means)),
        "pair_jaccard_std": float(np.std(pair_j_means, ddof=ddof_pair)),
        # Flip rate across 21 pairs
        "flip_mean": float(np.mean(pair_flip_means)),
        "flip_max": float(np.max(pair_flip_means)),
        # Accuracy fluctuation across the 7 orders
        "acc_order_range": float(np.max(acc) - np.min(acc)),
        "acc_order_std": float(np.std(acc, ddof=ddof_acc)),
    }