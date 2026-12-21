"""Step 2.2B-1A: Marginal Mutual Information (MI) Analysis & Native Slot-Weighted SNI (v0.3 Final).

Strictly isolated implementation of Step 2.2B-1A v0.3 Final:
- Zero-leakage per-fold continuous-discrete MI estimation via Ross (2014) kNN estimator
  (sklearn.feature_selection.mutual_info_classif with discrete_features=False) plus full
  per-class k_effective truncation auditing;
- Single zero-hyperparameter linear normalization and concentration metrics (Kish ENF,
  normalized Shannon entropy, Gini coefficient, MaxWeightShare, ZeroWeightFeat%);
- Cross-fold rank stability (Spearman, Kendall, Top-k Jaccard) and k_MI=3 vs 5 sensitivity;
- Frozen Track B geometry per-dim slot extraction and native slot-weighted voting with
  three-branch fallback (A: normal, B: zero-weight active shell -> unweighted SNI-Multi,
  C: empty shell -> 1-NN) plus ESS / ESS_1_nonfallback / MaxVoteShare diagnostics;
- Deterministic SHA-256 sub-seeds, exact 4-state PermMI generator (with multiset unique
  enumeration avoiding d! blowup), sampling-with-replacement trajectory builder (never
  imputing exact mean into trajectories), RandW controls, empirical distribution position
  metrics, and non-degenerate fold sensitivity consistency evaluation.

Read-only boundary: does NOT modify src/sni/ or any frozen Step 2.1 module.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as scipy_stats
from sklearn.feature_selection import mutual_info_classif

from msni import baselines

# ---------------------------------------------------------------------------
# Frozen Step 2.2B-1A v0.3 Final Constants
# ---------------------------------------------------------------------------

DEFAULT_SHELL_TOL: float = 0.0
BASE_SEED: int = 2026
DEFAULT_N_NEIGHBORS: int = 3
SENSITIVITY_N_NEIGHBORS: int = 5
M_RANDOM_DRAWS: int = 20
MAX_ENUM_MULTISETS: int = 120
MAX_PERM_ATTEMPTS: int = 2000
RARE_CLASS_LOCALITY_WARN_PCT: float = 20.0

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
BASELINE_KS: Tuple[int, ...] = (5, 10, 20, 30)

# Exact 4 mutually exclusive PermMI states (v0.3 Final)
PERM_STATUS_ALL_EQUAL: str = "all_equal_degenerate"
PERM_STATUS_EXHAUSTIVE: str = "exhaustive_finite_enum"
PERM_STATUS_SAMPLED_20: str = "sampled_20_unique"
PERM_STATUS_CAPPED: str = "sampling_capped_unique"

ALL_PERM_STATUSES: Tuple[str, ...] = (
    PERM_STATUS_ALL_EQUAL,
    PERM_STATUS_EXHAUSTIVE,
    PERM_STATUS_SAMPLED_20,
    PERM_STATUS_CAPPED,
)

# Locked synthetic DGP constants (Gate 4, also reusable for B-1B CMI / B-2 mRMR)
SYNTHETIC_DGP_SEED: int = 202605
SYNTHETIC_DGP_N: int = 400
SYNTHETIC_DGP_RHO: float = 0.85
SYNTHETIC_DGP_FLIP_RATE: float = 0.10


# ---------------------------------------------------------------------------
# Deterministic SHA-256 Sub-Seed Derivation
# ---------------------------------------------------------------------------

def derive_fold_seed(
    dataset_name: str,
    global_fold_id: int,
    tag: str = "mi",
    base_seed: int = BASE_SEED,
) -> int:
    """Derive a stable 32-bit unsigned seed via SHA-256 (independent of Python hash()).

    Formula (v0.3 Final):
        seed = (base_seed + int(SHA256(f"{ds_norm}_{tag_norm}_fold_{g}".encode("utf-8")).hexdigest()[:8], 16)) % 2**32
    """
    if not isinstance(dataset_name, str) or not dataset_name.strip():
        raise ValueError(f"dataset_name must be a non-empty string, got {dataset_name!r}")
    if not isinstance(tag, str) or not tag.strip():
        raise ValueError(f"tag must be a non-empty string, got {tag!r}")
    if not isinstance(global_fold_id, (int, np.integer)) or int(global_fold_id) < 0:
        raise ValueError(f"global_fold_id must be a non-negative integer, got {global_fold_id!r}")

    ds_norm = dataset_name.strip().lower()
    tag_norm = tag.strip().lower()
    payload = f"{ds_norm}_{tag_norm}_fold_{int(global_fold_id)}"
    digest_prefix = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]
    return (int(base_seed) + int(digest_prefix, 16)) % (2**32)


def verify_unique_fold_seeds(
    dataset_names: Sequence[str],
    n_folds: int,
    tags: Sequence[str] = ("mi", "perm_mi", "perm_mi_traj", "rand_w"),
    base_seed: int = BASE_SEED,
) -> Dict[Tuple[str, int, str], int]:
    """Assert zero 32-bit seed collisions across all (dataset, fold, tag) combinations."""
    seeds: Dict[Tuple[str, int, str], int] = {}
    seen: Dict[int, Tuple[str, int, str]] = {}
    for ds in dataset_names:
        for g in range(int(n_folds)):
            for tag in tags:
                key = (ds, g, tag)
                val = derive_fold_seed(ds, g, tag=tag, base_seed=base_seed)
                if val in seen:
                    raise ValueError(
                        f"Derived seed collision ({val}) between {seen[val]} and {key}"
                    )
                seen[val] = key
                seeds[key] = val
    return seeds


# ---------------------------------------------------------------------------
# Weight Normalization & Concentration Diagnostics
# ---------------------------------------------------------------------------

def normalize_mi_weights(mi_raw: Sequence[float] | np.ndarray) -> Tuple[np.ndarray, bool]:
    """Zero-hyperparameter linear normalization of non-negative MI vector.

    Returns (weights, all_zero_fallback). If sum(mi_raw) <= 0, falls back to uniform 1/d_eff.
    """
    arr = np.asarray(mi_raw, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"mi_raw must be a non-empty 1D array, got shape={arr.shape}")
    if np.any(~np.isfinite(arr)):
        raise ValueError("mi_raw contains NaN or Inf values")
    arr = np.maximum(arr, 0.0)
    total = float(np.sum(arr))
    if total <= 0.0:
        return np.full(arr.shape, 1.0 / float(arr.size), dtype=np.float64), True
    return arr / total, False


def compute_weight_concentration(weights: Sequence[float] | np.ndarray) -> Dict[str, float]:
    """Compute Kish ENF, ENF_Ratio, MaxWeightShare, ZeroWeightFeat%, H_norm, and Gini."""
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or w.size == 0:
        raise ValueError(f"weights must be a non-empty 1D array, got shape={w.shape}")
    if np.any(w < 0.0) or np.any(~np.isfinite(w)):
        raise ValueError("weights must be finite and non-negative")
    total = float(np.sum(w))
    if total <= 0.0:
        raise ValueError("weights must have positive sum")
    w_norm = w / total
    d_eff = int(w_norm.size)

    enf = float(1.0 / np.sum(w_norm * w_norm))
    enf_ratio = float(enf / float(d_eff))
    max_share = float(np.max(w_norm))
    zero_pct = 100.0 * float(np.mean(w_norm == 0.0))

    if d_eff > 1:
        pos = w_norm[w_norm > 0.0]
        h_raw = float(-np.sum(pos * np.log(pos)))
        norm_entropy = float(max(0.0, min(1.0, h_raw / math.log(float(d_eff)))))
    else:
        norm_entropy = 0.0

    # Sorted O(d log d) exact formula matching sum_{a,b} |w_a - w_b| / (2 * d * sum(w))
    w_sorted = np.sort(w_norm)
    idx = np.arange(1, d_eff + 1, dtype=np.float64)
    gini_val = (2.0 * float(np.sum(idx * w_sorted)) / float(d_eff)) - (float(d_eff) + 1.0) / float(d_eff)
    gini = float(max(0.0, gini_val))

    return {
        "enf": enf,
        "enf_ratio": enf_ratio,
        "max_weight_share": max_share,
        "zero_weight_feat_pct": zero_pct,
        "norm_entropy": norm_entropy,
        "gini": gini,
    }


# ---------------------------------------------------------------------------
# Per-Fold Zero-Leakage MI Estimation with Per-Class k_effective Auditing
# ---------------------------------------------------------------------------

@dataclass
class FoldMIResult:
    """Output of per-fold marginal MI estimation and class-count locality audit."""

    mi_raw: np.ndarray                         # (d_eff,) float64 >= 0 (nats)
    weights: np.ndarray                        # (d_eff,) float64, sum == 1.0
    ranks: np.ndarray                          # (d_eff,) float64 (1 = highest MI, avg ties)
    all_zero_fallback: bool
    n_neighbors: int
    per_class_train_counts: Dict[int, int]
    per_class_k_effective: Dict[int, int]
    min_train_class_count: int
    k_effective_min: int
    k_clamped_any: bool
    k_over_min_class_pct: float
    rare_class_locality_warning: bool
    concentration: Dict[str, float]


def compute_per_class_k_effective(
    y_train: np.ndarray,
    n_neighbors: int,
) -> Dict[str, Any]:
    """Mirror sklearn._compute_mi_cd per-class k clamping for complete auditability."""
    y_arr = np.asarray(y_train, dtype=np.int64)
    if y_arr.ndim != 1 or y_arr.size == 0:
        raise ValueError("y_train must be a non-empty 1D array")
    k_req = int(n_neighbors)
    if k_req < 1:
        raise ValueError(f"n_neighbors must be >= 1, got {n_neighbors!r}")

    classes, counts = np.unique(y_arr, return_counts=True)
    per_class_counts: Dict[int, int] = {}
    per_class_k_eff: Dict[int, int] = {}
    for c, cnt in zip(classes.tolist(), counts.tolist()):
        c_i, cnt_i = int(c), int(cnt)
        per_class_counts[c_i] = cnt_i
        per_class_k_eff[c_i] = int(min(k_req, cnt_i - 1)) if cnt_i > 1 else 0

    min_cnt = int(min(per_class_counts.values()))
    k_eff_min = int(min(per_class_k_eff.values()))
    k_clamped_any = bool(any(v < k_req for v in per_class_k_eff.values()))
    k_over_min_pct = 100.0 * float(k_req) / float(min_cnt)
    rare_warn = bool(k_over_min_pct > RARE_CLASS_LOCALITY_WARN_PCT)

    return {
        "per_class_train_counts": per_class_counts,
        "per_class_k_effective": per_class_k_eff,
        "min_train_class_count": min_cnt,
        "k_effective_min": k_eff_min,
        "k_clamped_any": k_clamped_any,
        "k_over_min_class_pct": k_over_min_pct,
        "rare_class_locality_warning": rare_warn,
    }


def estimate_fold_mi(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_neighbors: int = DEFAULT_N_NEIGHBORS,
    random_state: Optional[int] = None,
) -> FoldMIResult:
    """Estimate marginal MI I(X_a; Y) strictly inside one training fold.

    Note: By design, accepts ONLY (X_train, y_train) — zero access to test arrays.
    Explicitly passes discrete_features=False to enforce Ross (2014) continuous-discrete mode.
    """
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.int64)
    if X_tr.ndim != 2 or y_tr.ndim != 1 or X_tr.shape[0] != y_tr.shape[0]:
        raise ValueError(
            f"Incompatible shapes for MI estimation: X_train={X_tr.shape}, y_train={y_tr.shape}"
        )
    if X_tr.shape[1] == 0:
        raise ValueError("X_train must have at least 1 feature column")
    k_req = int(n_neighbors)
    if k_req < 1:
        raise ValueError(f"n_neighbors must be >= 1, got {n_neighbors!r}")

    k_audit = compute_per_class_k_effective(y_tr, n_neighbors=k_req)
    mi_raw = mutual_info_classif(
        X_tr,
        y_tr,
        discrete_features=False,
        n_neighbors=k_req,
        random_state=random_state,
    )
    mi_raw = np.maximum(np.asarray(mi_raw, dtype=np.float64), 0.0)
    weights, all_zero_fb = normalize_mi_weights(mi_raw)
    ranks = scipy_stats.rankdata(-mi_raw, method="average").astype(np.float64)
    conc = compute_weight_concentration(weights)

    return FoldMIResult(
        mi_raw=mi_raw,
        weights=weights,
        ranks=ranks,
        all_zero_fallback=all_zero_fb,
        n_neighbors=k_req,
        per_class_train_counts=k_audit["per_class_train_counts"],
        per_class_k_effective=k_audit["per_class_k_effective"],
        min_train_class_count=k_audit["min_train_class_count"],
        k_effective_min=k_audit["k_effective_min"],
        k_clamped_any=k_audit["k_clamped_any"],
        k_over_min_class_pct=k_audit["k_over_min_class_pct"],
        rare_class_locality_warning=k_audit["rare_class_locality_warning"],
        concentration=conc,
    )


# ---------------------------------------------------------------------------
# Cross-Fold Stability & k_MI Sensitivity Helpers
# ---------------------------------------------------------------------------

def _topk_indices_deterministic(scores: np.ndarray, k: int) -> np.ndarray:
    """Return top-k feature indices ordered by (-score, feature_idx)."""
    d = scores.size
    idxs = np.arange(d, dtype=np.int64)
    order = np.lexsort((idxs, -scores))
    return order[:k]


def compute_cross_fold_stability(
    mi_matrix: np.ndarray,
    include_top25: Optional[bool] = None,
) -> Dict[str, float]:
    """Compute pairwise cross-fold Spearman, Kendall, Top-50% (and optional Top-25%) Jaccard."""
    mat = np.asarray(mi_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] < 2:
        raise ValueError(f"mi_matrix must be 2D with shape (>=2, >=2), got {mat.shape}")
    n_folds, d_eff = mat.shape
    if include_top25 is None:
        include_top25 = bool(d_eff >= 30)

    k50 = max(1, int(math.ceil(0.5 * float(d_eff))))
    k25 = max(1, int(math.ceil(0.25 * float(d_eff))))

    top50_sets = [set(_topk_indices_deterministic(mat[g], k50).tolist()) for g in range(n_folds)]
    top25_sets = (
        [set(_topk_indices_deterministic(mat[g], k25).tolist()) for g in range(n_folds)]
        if include_top25
        else []
    )

    spearman_vals: List[float] = []
    kendall_vals: List[float] = []
    jacc50_vals: List[float] = []
    jacc25_vals: List[float] = []
    n_pairs = 0
    for i in range(n_folds):
        for j in range(i + 1, n_folds):
            n_pairs += 1
            rho = float(scipy_stats.spearmanr(mat[i], mat[j]).statistic)
            tau = float(scipy_stats.kendalltau(mat[i], mat[j]).statistic)
            if not np.isnan(rho):
                spearman_vals.append(rho)
            if not np.isnan(tau):
                kendall_vals.append(tau)
            s_i, s_j = top50_sets[i], top50_sets[j]
            jacc50_vals.append(float(len(s_i & s_j)) / float(len(s_i | s_j)))
            if include_top25:
                t_i, t_j = top25_sets[i], top25_sets[j]
                jacc25_vals.append(float(len(t_i & t_j)) / float(len(t_i | t_j)))

    def _stats_summary(vals: List[float], prefix: str) -> Dict[str, float]:
        if not vals:
            return {f"{prefix}_mean": np.nan, f"{prefix}_std": np.nan, f"{prefix}_min": np.nan}
        arr = np.asarray(vals, dtype=np.float64)
        ddof = 1 if arr.size > 1 else 0
        return {
            f"{prefix}_mean": float(np.mean(arr)),
            f"{prefix}_std": float(np.std(arr, ddof=ddof)),
            f"{prefix}_min": float(np.min(arr)),
        }

    out: Dict[str, float] = {
        "n_fold_pairs": float(n_pairs),
        "n_valid_spearman_pairs": float(len(spearman_vals)),
        "top50_k": float(k50),
    }
    out.update(_stats_summary(spearman_vals, "spearman"))
    out.update(_stats_summary(kendall_vals, "kendall"))
    out["top50_jaccard_mean"] = float(np.mean(jacc50_vals))
    out["top50_jaccard_min"] = float(np.min(jacc50_vals))
    if include_top25:
        out["top25_k"] = float(k25)
        out["top25_jaccard_mean"] = float(np.mean(jacc25_vals))
        out["top25_jaccard_min"] = float(np.min(jacc25_vals))
    else:
        out["top25_k"] = np.nan
        out["top25_jaccard_mean"] = np.nan
        out["top25_jaccard_min"] = np.nan
    return out


def compute_k_mi_sensitivity_summary(
    mi_k3_matrix: np.ndarray,
    mi_k5_matrix: np.ndarray,
    w_k3_matrix: np.ndarray,
    w_k5_matrix: np.ndarray,
) -> Dict[str, float]:
    """Compare fold-paired MI rankings and normalized weights between n_neighbors=3 and 5."""
    m3 = np.asarray(mi_k3_matrix, dtype=np.float64)
    m5 = np.asarray(mi_k5_matrix, dtype=np.float64)
    w3 = np.asarray(w_k3_matrix, dtype=np.float64)
    w5 = np.asarray(w_k5_matrix, dtype=np.float64)
    if m3.shape != m5.shape or w3.shape != w5.shape or m3.shape != w3.shape:
        raise ValueError("Shape mismatch in k_MI sensitivity matrices")
    n_folds = m3.shape[0]
    rhos: List[float] = []
    for g in range(n_folds):
        rho = float(scipy_stats.spearmanr(m3[g], m5[g]).statistic)
        if not np.isnan(rho):
            rhos.append(rho)
    abs_diff = np.abs(w3 - w5)
    return {
        "spearman_k3_k5_mean": float(np.mean(rhos)) if rhos else np.nan,
        "spearman_k3_k5_min": float(np.min(rhos)) if rhos else np.nan,
        "max_abs_weight_diff": float(np.max(abs_diff)),
        "mean_abs_weight_diff": float(np.mean(abs_diff)),
    }


# ---------------------------------------------------------------------------
# Frozen Track B Per-Dim Shell Slot Extraction & Native Slot-Weighted Voting
# ---------------------------------------------------------------------------

@dataclass
class PerDimShellSlots:
    """Compact exact representation of per-dimension left/right shell slots (tol=0.0)."""

    cand_idx: np.ndarray          # (n_query, k_eff) int64
    cand_dists: np.ndarray        # (n_query, k_eff) float64
    has_left: np.ndarray          # (n_query, d_eff) bool
    left_pos: np.ndarray          # (n_query, d_eff) int64 (valid where has_left)
    has_right: np.ndarray         # (n_query, d_eff) bool
    right_pos: np.ndarray         # (n_query, d_eff) int64 (valid where has_right)
    base_slot_counts: np.ndarray  # (n_query, k_eff) int64 == baselines.compute_shell_slots_by_index[0]
    s_slots: np.ndarray           # (n_query,) int64
    s_uniq: np.ndarray            # (n_query,) int64
    empty_shell: np.ndarray       # (n_query,) bool
    d_eff: int


def extract_per_dim_slot_counts(
    X_train: np.ndarray,
    X_query: np.ndarray,
    cand_idx: np.ndarray,
    cand_dists: np.ndarray,
) -> PerDimShellSlots:
    """Extract per-dimension left/right shell slots matching frozen Step 2.1 Track B (tol=0.0).

    Exact parity with baselines.compute_shell_slots_by_index:
        left:  diffs <= 0.0, tie-broken by argmin over cand_idx order (dist asc, train_idx asc)
        right: diffs >= 0.0, tie-broken by argmin over cand_idx order (dist asc, train_idx asc)
    """
    X_tr = np.asarray(X_train, dtype=np.float64)
    X_q = np.asarray(X_query, dtype=np.float64)
    c_idx = np.asarray(cand_idx, dtype=np.int64)
    c_dst = np.asarray(cand_dists, dtype=np.float64)
    n_query, d_eff = X_q.shape
    k_eff = c_idx.shape[1]

    cand_X = X_tr[c_idx]
    diffs = cand_X - X_q[:, None, :]

    has_left = np.any(diffs <= DEFAULT_SHELL_TOL, axis=1)
    left_pos = np.argmin(np.where(diffs <= DEFAULT_SHELL_TOL, -diffs, np.inf), axis=1).astype(np.int64)

    has_right = np.any(diffs >= DEFAULT_SHELL_TOL, axis=1)
    right_pos = np.argmin(np.where(diffs >= DEFAULT_SHELL_TOL, diffs, np.inf), axis=1).astype(np.int64)

    base_counts = np.zeros((n_query, k_eff), dtype=np.int64)
    row_ids = np.arange(n_query, dtype=np.int64)
    for a in range(d_eff):
        ml = has_left[:, a]
        if np.any(ml):
            base_counts[row_ids[ml], left_pos[ml, a]] += 1
        mr = has_right[:, a]
        if np.any(mr):
            base_counts[row_ids[mr], right_pos[mr, a]] += 1

    s_slots = np.sum(base_counts, axis=1)
    miss_sides = (2 * d_eff) - s_slots
    if not np.all(s_slots + miss_sides == 2 * d_eff):
        raise AssertionError("Per-sample shell identity violated in extract_per_dim_slot_counts")
    s_uniq = np.sum(base_counts > 0, axis=1)
    empty_shell = s_slots == 0

    return PerDimShellSlots(
        cand_idx=c_idx,
        cand_dists=c_dst,
        has_left=has_left,
        left_pos=left_pos,
        has_right=has_right,
        right_pos=right_pos,
        base_slot_counts=base_counts,
        s_slots=s_slots,
        s_uniq=s_uniq,
        empty_shell=empty_shell,
        d_eff=d_eff,
    )


def compute_slot_weighted_matrix(
    slots: PerDimShellSlots,
    feature_weights: np.ndarray,
) -> np.ndarray:
    """Compute w_r(x_q) = sum_{a=1}^{d_eff} feature_weights[a] * c_{r,a}(x_q)."""
    fw = np.asarray(feature_weights, dtype=np.float64)
    if fw.ndim != 1 or fw.size != slots.d_eff:
        raise ValueError(f"feature_weights must have shape ({slots.d_eff},), got {fw.shape}")
    if np.any(fw < 0.0) or np.any(~np.isfinite(fw)):
        raise ValueError("feature_weights must be finite and non-negative")

    n_query, k_eff = slots.base_slot_counts.shape
    w_mat = np.zeros((n_query, k_eff), dtype=np.float64)
    row_ids = np.arange(n_query, dtype=np.int64)
    has_l = slots.has_left
    pos_l = slots.left_pos
    has_r = slots.has_right
    pos_r = slots.right_pos
    for a in range(slots.d_eff):
        wa = float(fw[a])
        if wa == 0.0:
            continue
        ml = has_l[:, a]
        if np.any(ml):
            w_mat[row_ids[ml], pos_l[ml, a]] += wa
        mr = has_r[:, a]
        if np.any(mr):
            w_mat[row_ids[mr], pos_r[mr, a]] += wa
    return w_mat


def _compute_ess_and_max_share_from_weights(
    weights: np.ndarray,
    active_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute ESS = 1 / sum(p_r^2) and MaxVoteShare = max(p_r); NaN when total weight <= 0."""
    n_q = weights.shape[0]
    ess = np.full(n_q, np.nan, dtype=np.float64)
    max_share = np.full(n_q, np.nan, dtype=np.float64)
    w_act = np.where(active_mask, weights, 0.0)
    totals = np.sum(w_act, axis=1)
    valid = totals > 0.0
    if np.any(valid):
        p = w_act[valid] / totals[valid, None]
        ess[valid] = 1.0 / np.sum(p * p, axis=1)
        max_share[valid] = np.max(p, axis=1)
    return ess, max_share


@dataclass
class SlotWeightedPrediction:
    """Predictions and sample-level voting diagnostics for native slot-weighted SNI."""

    y_pred: np.ndarray
    proba: np.ndarray
    zero_weight_fallback: np.ndarray  # (n_query,) bool (Branch B)
    empty_shell: np.ndarray           # (n_query,) bool (Branch C)
    ess_0: np.ndarray                 # (n_query,) float64 (NaN on Branch C)
    ess_1: np.ndarray                 # (n_query,) float64 (NaN on Branch C; equals ess_0 on Branch B)
    ess_1_nonfallback: np.ndarray     # (n_query,) float64 (Branch A only; NaN on Branch B & C)
    max_share_0: np.ndarray           # (n_query,) float64 (NaN on Branch C)
    max_share_1: np.ndarray           # (n_query,) float64 (NaN on Branch C)


def predict_slot_weighted_sni(
    slots: PerDimShellSlots,
    y_train: np.ndarray,
    n_classes: int,
    feature_weights: np.ndarray,
    global_class_counts: Optional[np.ndarray] = None,
    compute_diagnostics: bool = True,
) -> SlotWeightedPrediction:
    """Predict via SNI native slot-weighted voting with frozen three-branch fallback rules.

    Branch A: S_uniq != empty and sum(w_MI) > 0  -> vote with w_MI, active = (w_MI > 0)
    Branch B: S_uniq != empty and sum(w_MI) == 0 -> fallback to unweighted SNI-Multi (c_multi)
    Branch C: S_uniq == empty                    -> fallback to 1-NN (inside _predict_from_weights)
    """
    y_tr = np.asarray(y_train, dtype=np.int64)
    if global_class_counts is None:
        global_class_counts = np.bincount(y_tr, minlength=n_classes)

    cand_y = y_tr[slots.cand_idx]
    w_raw = compute_slot_weighted_matrix(slots, feature_weights)
    base_f = slots.base_slot_counts.astype(np.float64)
    in_shell = slots.base_slot_counts > 0
    empty_shell = slots.empty_shell

    raw_totals = np.sum(w_raw, axis=1)
    zero_wt_fb = (~empty_shell) & (raw_totals <= 0.0)

    w_used = w_raw.copy()
    act_used = w_raw > 0.0
    if np.any(zero_wt_fb):
        w_used[zero_wt_fb] = base_f[zero_wt_fb]
        act_used[zero_wt_fb] = in_shell[zero_wt_fb]

    y_pred, proba = baselines._predict_from_weights(
        w_used,
        act_used,
        cand_y,
        slots.cand_dists,
        n_classes,
        global_class_counts,
    )

    if compute_diagnostics:
        ess_0, ms_0 = _compute_ess_and_max_share_from_weights(base_f, in_shell)
        ess_1, ms_1 = _compute_ess_and_max_share_from_weights(w_used, act_used)
        ess_1_nonfb = ess_1.copy()
        ess_1_nonfb[zero_wt_fb] = np.nan
    else:
        n_q = y_pred.size
        nan_arr = np.full(n_q, np.nan, dtype=np.float64)
        ess_0 = nan_arr
        ess_1 = nan_arr
        ess_1_nonfb = nan_arr
        ms_0 = nan_arr
        ms_1 = nan_arr

    return SlotWeightedPrediction(
        y_pred=y_pred,
        proba=proba,
        zero_weight_fallback=zero_wt_fb,
        empty_shell=empty_shell.copy(),
        ess_0=ess_0,
        ess_1=ess_1,
        ess_1_nonfallback=ess_1_nonfb,
        max_share_0=ms_0,
        max_share_1=ms_1,
    )


# ---------------------------------------------------------------------------
# Exact 4-State PermMI Generator, Trajectory Sampler & RandW Generator
# ---------------------------------------------------------------------------

def count_unique_multiset_permutations(values: Sequence[float] | np.ndarray) -> int:
    """Exact count of distinct permutations of a 1D float multiset (arbitrary-precision int)."""
    arr = np.asarray(values, dtype=np.float64)
    _, counts = np.unique(arr, return_counts=True)
    denom = 1
    for c in counts.tolist():
        denom *= math.factorial(int(c))
    return math.factorial(int(arr.size)) // denom


def _iter_unique_multiset_permutations(arr: np.ndarray) -> Iterator[Tuple[float, ...]]:
    """Generate every distinct permutation of a multiset in lexicographical order with zero duplicates."""
    vals, counts = np.unique(arr, return_counts=True)
    val_list = [float(v) for v in vals.tolist()]
    cnt_list = [int(c) for c in counts.tolist()]
    n = int(arr.size)
    k = len(val_list)
    buf = [0.0] * n

    def _backtrack(depth: int) -> Iterator[Tuple[float, ...]]:
        if depth == n:
            yield tuple(buf)
            return
        for i in range(k):
            if cnt_list[i] > 0:
                cnt_list[i] -= 1
                buf[depth] = val_list[i]
                yield from _backtrack(depth + 1)
                cnt_list[i] += 1

    yield from _backtrack(0)


@dataclass
class PermMIControls:
    """Generated PermMI weight vectors and exact 4-state metadata for one fold."""

    perm_status: str                # One of ALL_PERM_STATUSES
    u_max_theoretical: int          # N_uniq - 1
    n_unique: int                   # U_g: unique non-identity vectors actually generated
    weights_list: List[np.ndarray]  # Length == n_unique (empty when all_equal_degenerate)


def generate_perm_mi_controls(
    weights: Sequence[float] | np.ndarray,
    seed: int,
    m_draws: int = M_RANDOM_DRAWS,
    max_enum_multisets: int = MAX_ENUM_MULTISETS,
    max_attempts: int = MAX_PERM_ATTEMPTS,
) -> PermMIControls:
    """Generate PermMI control weights under the v0.3 Final exact 4-state classification."""
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or w.size == 0:
        raise ValueError(f"weights must be a non-empty 1D array, got shape={w.shape}")
    if m_draws < 1 or max_attempts < 1:
        raise ValueError("m_draws and max_attempts must be >= 1")

    n_uniq = count_unique_multiset_permutations(w)
    u_max = n_uniq - 1
    orig_tuple = tuple(float(x) for x in w.tolist())

    # State 1: Truly degenerate (all weights equal, U_max == 0)
    if u_max == 0:
        return PermMIControls(
            perm_status=PERM_STATUS_ALL_EQUAL,
            u_max_theoretical=0,
            n_unique=0,
            weights_list=[],
        )

    # State 2: Effective exact finite control (1 <= U_max < m_draws)
    if u_max < m_draws:
        all_non_id = [
            np.array(t, dtype=np.float64)
            for t in _iter_unique_multiset_permutations(w)
            if t != orig_tuple
        ]
        assert len(all_non_id) == u_max
        return PermMIControls(
            perm_status=PERM_STATUS_EXHAUSTIVE,
            u_max_theoretical=u_max,
            n_unique=u_max,
            weights_list=all_non_id,
        )

    rng = np.random.default_rng(int(seed))

    # State 3a: U_max >= m_draws and small multiset universe (<= 120): exact enum + sample w/o replacement
    if n_uniq <= max_enum_multisets:
        all_non_id = [
            t for t in _iter_unique_multiset_permutations(w) if t != orig_tuple
        ]
        assert len(all_non_id) == u_max
        chosen_idx = rng.choice(u_max, size=m_draws, replace=False)
        return PermMIControls(
            perm_status=PERM_STATUS_SAMPLED_20,
            u_max_theoretical=u_max,
            n_unique=m_draws,
            weights_list=[np.array(all_non_id[int(i)], dtype=np.float64) for i in chosen_idx],
        )

    # State 3b / State 4: Large universe -> deduplicated rejection sampling by actual weight tuple
    seen = {orig_tuple}
    collected: List[np.ndarray] = []
    for _ in range(int(max_attempts)):
        cand = rng.permutation(w)
        tup = tuple(float(x) for x in cand.tolist())
        if tup in seen:
            continue
        seen.add(tup)
        collected.append(cand.copy())
        if len(collected) == m_draws:
            return PermMIControls(
                perm_status=PERM_STATUS_SAMPLED_20,
                u_max_theoretical=u_max,
                n_unique=m_draws,
                weights_list=collected,
            )

    return PermMIControls(
        perm_status=PERM_STATUS_CAPPED,
        u_max_theoretical=u_max,
        n_unique=len(collected),
        weights_list=collected,
    )


def sample_perm_mi_trajectory_indices(
    u_g: int,
    traj_seed: int,
    m_draws: int = M_RANDOM_DRAWS,
) -> Optional[np.ndarray]:
    """Construct trajectory index assignment for one fold (v0.3 Final Section 5.3.2).

    - u_g >= m_draws: exact 1-to-1 [0, 1, ..., m_draws - 1].
    - 1 <= u_g < m_draws: deterministic sampling WITH replacement from [0..u_g-1].
    - u_g == 0: returns None (all_equal_degenerate; NO trajectory constructed).
    """
    if u_g < 0:
        raise ValueError(f"u_g must be >= 0, got {u_g!r}")
    if u_g == 0:
        return None
    if u_g >= m_draws:
        return np.arange(m_draws, dtype=np.int64)
    rng = np.random.default_rng(int(traj_seed))
    return rng.integers(0, int(u_g), size=int(m_draws), dtype=np.int64)


def generate_rand_weights(
    d_eff: int,
    seed: int,
    m_draws: int = M_RANDOM_DRAWS,
) -> np.ndarray:
    """Generate m_draws normalized Uniform(0, 1) random feature weight vectors."""
    if d_eff < 1 or m_draws < 1:
        raise ValueError(f"Invalid args: d_eff={d_eff}, m_draws={m_draws}")
    rng = np.random.default_rng(int(seed))
    raw = rng.uniform(0.0, 1.0, size=(int(m_draws), int(d_eff)))
    totals = np.sum(raw, axis=1, keepdims=True)
    zero_rows = (totals[:, 0] <= 0.0)
    out = np.empty_like(raw)
    if np.any(~zero_rows):
        out[~zero_rows] = raw[~zero_rows] / totals[~zero_rows]
    if np.any(zero_rows):
        out[zero_rows] = 1.0 / float(d_eff)
    return out


# ---------------------------------------------------------------------------
# Empirical Distribution Position & Attribution Consistency Helpers
# ---------------------------------------------------------------------------

def compute_empirical_distribution_position(
    mi_score: float,
    draw_scores: Sequence[float] | np.ndarray,
    higher_is_better: bool = True,
) -> Dict[str, float]:
    """Compute MI score position relative to empirical random-control draw distribution."""
    arr = np.asarray(draw_scores, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or np.any(np.isnan(arr)):
        return {
            "ctrl_draw_mean": np.nan,
            "ctrl_draw_std": np.nan,
            "mi_beat_draw_rate_pct": np.nan,
            "mi_vs_ctrl_percentile": np.nan,
            "mi_vs_ctrl_zscore": np.nan,
        }
    m = float(arr.size)
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    if higher_is_better:
        n_worse = float(np.sum(arr < mi_score))
        n_tie = float(np.sum(arr == mi_score))
    else:
        n_worse = float(np.sum(arr > mi_score))
        n_tie = float(np.sum(arr == mi_score))

    beat_pct = 100.0 * (n_worse / m)
    pct_rank = 100.0 * ((n_worse + 0.5 * n_tie) / m)
    z_score = float((mi_score - mean_v) / std_v) if std_v > 0.0 else np.nan
    return {
        "ctrl_draw_mean": mean_v,
        "ctrl_draw_std": std_v,
        "mi_beat_draw_rate_pct": beat_pct,
        "mi_vs_ctrl_percentile": pct_rank,
        "mi_vs_ctrl_zscore": z_score,
    }


def evaluate_perm_attribution_consistency(
    full_delta: float,
    full_p_holm: float,
    valid_delta: float,
    valid_p_holm: float,
    n_valid_folds: int,
    alpha: float = 0.05,
    tol: float = 1e-12,
) -> str:
    """Compare full 50-fold PermMI test vs non-degenerate-fold sensitivity test (v0.3 Final)."""
    if int(n_valid_folds) < 2 or np.isnan(valid_p_holm) or np.isnan(full_p_holm):
        return "inconclusive"

    sig_full = bool(full_p_holm < alpha)
    sig_valid = bool(valid_p_holm < alpha)
    if sig_full != sig_valid:
        return "inconclusive"

    def _sgn(val: float) -> int:
        if abs(val) <= tol:
            return 0
        return 1 if val > 0.0 else -1

    if _sgn(float(full_delta)) != _sgn(float(valid_delta)):
        return "inconclusive"
    return "consistent"


# ---------------------------------------------------------------------------
# Locked Synthetic DGP (Gate 4, also reusable for B-1B CMI / B-2 mRMR)
# ---------------------------------------------------------------------------

def generate_synthetic_dgp(
    n_samples: int = SYNTHETIC_DGP_N,
    rho: float = SYNTHETIC_DGP_RHO,
    flip_rate: float = SYNTHETIC_DGP_FLIP_RATE,
    seed: int = SYNTHETIC_DGP_SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate locked 4D synthetic dataset: X1 (informative), X2 (redundant), X3/X4 (noise)."""
    rng = np.random.default_rng(int(seed))
    x1 = rng.normal(0.0, 1.0, size=n_samples)
    x2 = rho * x1 + math.sqrt(1.0 - rho * rho) * rng.normal(0.0, 1.0, size=n_samples)
    x3 = rng.normal(0.0, 1.0, size=n_samples)
    x4 = rng.normal(0.0, 1.0, size=n_samples)
    y_star = (x1 > 0.0).astype(np.int64)
    flip = rng.random(n_samples) < flip_rate
    y = np.where(flip, 1 - y_star, y_star).astype(np.int64)
    X = np.column_stack([x1, x2, x3, x4]).astype(np.float64)
    return X, y