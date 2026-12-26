"""Step 2.4 (v0.6 Frozen + Implementation Notes): Read-Only One-Sided Shell Missingness Diagnostics.

Pure read-only mechanism diagnostic engine for ORIGINAL frozen SNI (Track B: minmax_01 + euclidean,
tol = 0.0). Strictly does NOT implement any shell-filling / imputation algorithm, does NOT use
Gabriel Graph (GG) or Relative Neighborhood Graph (RNG), and does NOT modify `src/sni/` or any
frozen Step 2.1 module.

Key frozen guarantees (v0.6 + Implementation Notes):
- Exact 4-state per-dimension partition matching frozen `baselines.compute_shell_slots_by_index`
  (left `diffs <= 0.0`, right `diffs >= 0.0`): BothOccupied / LeftOnlyMiss / RightOnlyMiss /
  TwoSidedMiss (asserted identically 0 when S_0 != empty), plus read-only reference
  `StrictTwoSidedEqualDim` and exact identity `|S_slots| + MissSides == 2 * d_eff`;
- Orthogonal separation of one-sided missingness, two-sided missingness, and small shell / ESS;
- Training-fold-only feature marginal morphology (skewness, exact 0/1 boundary mass, unique ratio);
- Zero-leakage geometric stratification (`NoMiss` vs `HasMiss`; `M1=0 / LowMiss / HighMiss`)
  across Accuracy, Macro-F1 (10-repeat stratified OOF with missing-class NaN guard), Brier, Log-Loss;
- Observational relative-difference & confounding-control analysis (explicitly non-causal):
  * Fixed sign convention (Implementation Note 1): `delta_metric = Metric(SNI) - Metric(Ref)`,
    so `did_acc = delta_acc(High) - delta_acc(Low) < 0` and `did_brier/logloss > 0` indicate
    extra SNI relative disadvantage in the higher-missing stratum; unified `sni_disadvantage_shift`
    (> 0 = extra SNI disadvantage) is also emitted to prevent sign misreading;
  * Pre-registered Nadeau & Bengio corrected paired t-test families & Holm-Bonferroni scopes
    (Implementation Note 2): per `(scene, metric, contrast, sni_model, ref_model)` across all
    F2 datasets x 4 K (m=32 nominal, adjusted on finite valid entries) + conservative merged-ref
    Holm (m=64 for F2, m=8 for F3 Heart), with F3 Heart strictly isolated from F2;
  * Rank-based partial Spearman controlling `dbar_K` and `(dbar_K, |S_uniq|)` + `dbar_K` tertiles;
- Read-only counterfactual probe over `D_tr \\ S_0` (zero prediction modification):
  * Separates `GlobalExtremeMiss` vs `LocalOnlyMiss`;
  * Transparent majority-vote purity (no hidden tie-breaking): when `O_tau == empty`, ALL four
    metrics (`AllCandMatch%`, `MajorityMatch%`, `ValidMajorityRate%`, `MajorityTie%`) are strictly
    `NaN`, accompanied by explicit `EmptyOtauCount`, `NonEmptyOtauCount`, and `BoundedOutsideAvail%`;
    `ValidMajorityRate% + MajorityTie% == 100%` holds strictly on non-empty `O_tau` sets; when
    non-empty sets are all ties, `MajorityMatch%` is strictly `NaN`;
  * Strict zero-denominator protection for distance ratios `r_dK`, `r_dIn`, `r_1D` (exact `NaN`,
    never adding epsilon, with explicit `ZeroDenom_*%` reporting);
  * Primary query-clustered inference (equal weight per LocalOnlyMiss query, `QueryEmptyOtauCount`)
    strictly separated from descriptive event-level summaries (`EventEmptyOtauCount`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as scipy_stats
from scipy.spatial.distance import cdist

from msni import baselines, metrics, stats

# ---------------------------------------------------------------------------
# Frozen Step 2.4 v0.6 Constants & Pre-Registered Holm Scopes
# ---------------------------------------------------------------------------

DEFAULT_SHELL_TOL: float = 0.0
SMALL_UNIQUE_SHELL_THRESHOLD: int = 3
DEFAULT_TAU_GRID: Tuple[float, ...] = (1.5, 2.0)
BASELINE_KS: Tuple[int, ...] = (5, 10, 20, 30)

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
F3_DATASETS: Tuple[str, ...] = ("heart",)

SNI_MODELS: Tuple[str, ...] = ("SNI-Multi", "SNI-Set")
REF_MODELS: Tuple[str, ...] = ("kNN", "DW-kNN")
ALL_DIAG_MODELS: Tuple[str, ...] = ("SNI-Multi", "SNI-Set", "kNN", "DW-kNN")
STRATUM_CONTRASTS: Tuple[str, ...] = ("HasMiss_vs_NoMiss", "HighMiss_vs_LowMiss")
PERF_METRICS_FOLD: Tuple[str, ...] = ("accuracy", "brier", "log_loss")

# Sign convention (Implementation Note 1): higher_is_better for raw metric
METRIC_HIGHER_IS_BETTER: Dict[str, bool] = {
    "accuracy": True,
    "macro_f1": True,
    "brier": False,
    "log_loss": False,
}

# Pre-registered Holm nominal family sizes (Implementation Note 2)
F2_PRIMARY_HOLM_M: int = len(F2_DATASETS) * len(BASELINE_KS)          # 32
F2_MERGED_REF_HOLM_M: int = F2_PRIMARY_HOLM_M * len(REF_MODELS)       # 64
F3_PRIMARY_HOLM_M: int = len(F3_DATASETS) * len(BASELINE_KS)          # 4
F3_MERGED_REF_HOLM_M: int = F3_PRIMARY_HOLM_M * len(REF_MODELS)       # 8


# ---------------------------------------------------------------------------
# Module 1: Exact 4-State Partition, Slot Conservation & Feature Morphology
# ---------------------------------------------------------------------------

@dataclass
class MissingSideStructure:
    """Exact read-only per-query & per-dimension shell missingness structure (tol = 0.0)."""

    n_query: int
    d_eff: int
    k_eff: int
    cand_idx: np.ndarray                 # (n_query, k_eff) int64
    cand_dists: np.ndarray               # (n_query, k_eff) float64
    has_left: np.ndarray                 # (n_query, d_eff) bool
    has_right: np.ndarray                # (n_query, d_eff) bool
    left_pos: np.ndarray                 # (n_query, d_eff) int64 (valid where has_left)
    right_pos: np.ndarray                # (n_query, d_eff) int64 (valid where has_right)
    both_occupied: np.ndarray            # (n_query, d_eff) bool
    left_only_miss: np.ndarray           # (n_query, d_eff) bool (all cand diffs > 0)
    right_only_miss: np.ndarray          # (n_query, d_eff) bool (all cand diffs < 0)
    two_sided_miss: np.ndarray           # (n_query, d_eff) bool (must be all False when k_eff > 0)
    strict_two_sided_equal: np.ndarray   # (n_query, d_eff) bool (all cand diffs == 0.0, read-only ref)
    slot_counts: np.ndarray              # (n_query, k_eff) int64 == baselines.compute_shell_slots_by_index[0]
    m1_one_sided_dims: np.ndarray        # (n_query,) int64
    m2_two_sided_dims: np.ndarray        # (n_query,) int64
    miss_sides: np.ndarray               # (n_query,) int64 == m1 + 2*m2 == 2*d_eff - s_slots
    miss_side_pct: np.ndarray            # (n_query,) float64 in [0, 100]
    any_miss_sample: np.ndarray          # (n_query,) bool (m1 > 0 or m2 > 0)
    s_slots: np.ndarray                  # (n_query,) int64
    s_uniq: np.ndarray                   # (n_query,) int64
    shell_coverage_ratio: np.ndarray     # (n_query,) float64 == s_uniq / k_eff
    small_unique_shell: np.ndarray       # (n_query,) bool (s_uniq <= 3)
    empty_shell: np.ndarray              # (n_query,) bool (s_slots == 0)
    ess_multi: np.ndarray                # (n_query,) float64 (NaN if empty_shell)
    ess_set: np.ndarray                  # (n_query,) float64 (== s_uniq; NaN if empty_shell)
    dbar_k: np.ndarray                   # (n_query,) float64 mean distance to S_0
    dk_radius: np.ndarray                # (n_query,) float64 d_{(K)}(x_q) == cand_dists[:, -1]


def extract_missing_side_structure(
    X_train: np.ndarray,
    X_query: np.ndarray,
    cand_idx: np.ndarray,
    cand_dists: np.ndarray,
) -> MissingSideStructure:
    """Compute exact 4-state shell missingness & orthogonal shell-size diagnostics (read-only).

    Follows frozen Step 2.1 `baselines.compute_shell_slots_by_index` exactly (`diffs <= 0.0` for
    left, `diffs >= 0.0` for right, tie-breaking by `cand_idx` order).
    """
    X_tr = np.asarray(X_train, dtype=np.float64)
    X_q = np.asarray(X_query, dtype=np.float64)
    c_idx = np.asarray(cand_idx, dtype=np.int64)
    c_dst = np.asarray(cand_dists, dtype=np.float64)

    if X_tr.ndim != 2 or X_q.ndim != 2 or X_tr.shape[1] != X_q.shape[1]:
        raise ValueError(f"Incompatible shapes: X_train={X_tr.shape}, X_query={X_q.shape}")
    n_query, d_eff = X_q.shape
    if c_idx.ndim != 2 or c_idx.shape[0] != n_query or c_dst.shape != c_idx.shape:
        raise ValueError(f"Incompatible cand shapes: cand_idx={c_idx.shape}, cand_dists={c_dst.shape}")
    k_eff = int(c_idx.shape[1])
    if k_eff < 1:
        raise ValueError("Candidate neighborhood S_0 must be non-empty (k_eff >= 1)")

    cand_X = X_tr[c_idx]                       # (n_query, k_eff, d_eff)
    diffs = cand_X - X_q[:, None, :]           # (n_query, k_eff, d_eff)

    has_left = np.any(diffs <= DEFAULT_SHELL_TOL, axis=1)
    left_pos = np.argmin(np.where(diffs <= DEFAULT_SHELL_TOL, -diffs, np.inf), axis=1).astype(np.int64)

    has_right = np.any(diffs >= DEFAULT_SHELL_TOL, axis=1)
    right_pos = np.argmin(np.where(diffs >= DEFAULT_SHELL_TOL, diffs, np.inf), axis=1).astype(np.int64)

    both_occupied = has_left & has_right
    left_only_miss = (~has_left) & has_right
    right_only_miss = has_left & (~has_right)
    two_sided_miss = (~has_left) & (~has_right)
    strict_two_sided_equal = np.all(diffs == 0.0, axis=1)

    state_sum = (
        both_occupied.astype(np.int64)
        + left_only_miss.astype(np.int64)
        + right_only_miss.astype(np.int64)
        + two_sided_miss.astype(np.int64)
    )
    if not np.all(state_sum == 1):
        raise AssertionError("Four-state partition is not mutually exclusive and exhaustive")
    if np.any(two_sided_miss):
        raise AssertionError("TwoSidedMiss must be identically 0 under non-strict <=/>= with S_0 != empty")

    slot_counts = np.zeros((n_query, k_eff), dtype=np.int64)
    row_ids = np.arange(n_query, dtype=np.int64)
    for a in range(d_eff):
        ml = has_left[:, a]
        if np.any(ml):
            slot_counts[row_ids[ml], left_pos[ml, a]] += 1
        mr = has_right[:, a]
        if np.any(mr):
            slot_counts[row_ids[mr], right_pos[mr, a]] += 1

    m1 = np.sum(left_only_miss | right_only_miss, axis=1).astype(np.int64)
    m2 = np.sum(two_sided_miss, axis=1).astype(np.int64)
    miss_sides = (m1 + 2 * m2).astype(np.int64)
    s_slots = np.sum(slot_counts, axis=1).astype(np.int64)

    if not np.all(s_slots + miss_sides == 2 * d_eff):
        raise AssertionError("Slot conservation identity |S_slots| + MissSides == 2 * d_eff violated")

    miss_side_pct = 100.0 * miss_sides.astype(np.float64) / float(2 * d_eff)
    any_miss = miss_sides > 0
    s_uniq = np.sum(slot_counts > 0, axis=1).astype(np.int64)
    shell_cov = s_uniq.astype(np.float64) / float(k_eff)
    small_shell = s_uniq <= SMALL_UNIQUE_SHELL_THRESHOLD
    empty_shell = s_slots == 0

    ess_multi = np.full(n_query, np.nan, dtype=np.float64)
    ess_set = np.full(n_query, np.nan, dtype=np.float64)
    non_empty = ~empty_shell
    if np.any(non_empty):
        c_f = slot_counts[non_empty].astype(np.float64)
        tot = np.sum(c_f, axis=1, keepdims=True)
        p = c_f / tot
        ess_multi[non_empty] = 1.0 / np.sum(p * p, axis=1)
        ess_set[non_empty] = s_uniq[non_empty].astype(np.float64)

    dbar_k = np.mean(c_dst, axis=1).astype(np.float64)
    dk_radius = c_dst[:, -1].astype(np.float64)

    return MissingSideStructure(
        n_query=n_query,
        d_eff=d_eff,
        k_eff=k_eff,
        cand_idx=c_idx,
        cand_dists=c_dst,
        has_left=has_left,
        has_right=has_right,
        left_pos=left_pos,
        right_pos=right_pos,
        both_occupied=both_occupied,
        left_only_miss=left_only_miss,
        right_only_miss=right_only_miss,
        two_sided_miss=two_sided_miss,
        strict_two_sided_equal=strict_two_sided_equal,
        slot_counts=slot_counts,
        m1_one_sided_dims=m1,
        m2_two_sided_dims=m2,
        miss_sides=miss_sides,
        miss_side_pct=miss_side_pct,
        any_miss_sample=any_miss,
        s_slots=s_slots,
        s_uniq=s_uniq,
        shell_coverage_ratio=shell_cov,
        small_unique_shell=small_shell,
        empty_shell=empty_shell,
        ess_multi=ess_multi,
        ess_set=ess_set,
        dbar_k=dbar_k,
        dk_radius=dk_radius,
    )


def compute_gini_nonnegative(values: Sequence[float] | np.ndarray) -> float:
    """Compute Gini concentration coefficient in [0, 1] for non-negative feature missingness rates."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        return np.nan
    arr = np.maximum(arr, 0.0)
    total = float(np.sum(arr))
    if total <= 0.0:
        return 0.0
    d = int(arr.size)
    s = np.sort(arr) / total
    idx = np.arange(1, d + 1, dtype=np.float64)
    g = (2.0 * float(np.sum(idx * s)) / float(d)) - (float(d) + 1.0) / float(d)
    return float(max(0.0, min(1.0, g)))


def compute_train_feature_morphology(X_train: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute strictly training-fold-only marginal morphology for each feature column.

    Returns dict of (d_eff,) arrays:
    - `feat_skew`: sample skewness (0.0 if degenerate near-constant column)
    - `feat_boundary_mass_pct`: % of training samples exactly at 0.0 or 1.0 (after minmax_01)
    - `feat_unique_ratio`: n_unique / n_train in (0, 1]
    """
    X_tr = np.asarray(X_train, dtype=np.float64)
    if X_tr.ndim != 2 or X_tr.shape[0] < 1 or X_tr.shape[1] < 1:
        raise ValueError(f"Expected non-empty 2D X_train, got shape={X_tr.shape}")
    n_tr, d_eff = X_tr.shape
    skews = np.zeros(d_eff, dtype=np.float64)
    bnd_pct = np.empty(d_eff, dtype=np.float64)
    uniq_ratio = np.empty(d_eff, dtype=np.float64)

    for a in range(d_eff):
        col = X_tr[:, a]
        if n_tr >= 3 and float(np.ptp(col)) > 0.0:
            sk = float(scipy_stats.skew(col, bias=False))
            skews[a] = sk if np.isfinite(sk) else 0.0
        else:
            skews[a] = 0.0
        bnd_pct[a] = 100.0 * float(np.mean((col == 0.0) | (col == 1.0)))
        uniq_ratio[a] = float(np.unique(col).size) / float(n_tr)

    return {
        "feat_skew": skews,
        "feat_boundary_mass_pct": bnd_pct,
        "feat_unique_ratio": uniq_ratio,
    }


def summarize_missing_distribution(struct: MissingSideStructure) -> Dict[str, float]:
    """Summarize sample-level missingness and orthogonal shell-size metrics."""
    ms_pct = struct.miss_side_pct
    ddof = 1 if ms_pct.size > 1 else 0
    feat_one_sided_rates = 100.0 * np.mean(struct.left_only_miss | struct.right_only_miss, axis=0)
    top3_share = (
        100.0 * float(np.sum(np.sort(feat_one_sided_rates)[::-1][: min(3, struct.d_eff)])) / float(np.sum(feat_one_sided_rates))
        if float(np.sum(feat_one_sided_rates)) > 0.0
        else np.nan
    )
    return {
        "n_query": float(struct.n_query),
        "d_eff": float(struct.d_eff),
        "k_eff": float(struct.k_eff),
        "miss_side_pct_mean": float(np.mean(ms_pct)),
        "miss_side_pct_std": float(np.std(ms_pct, ddof=ddof)),
        "miss_side_pct_median": float(np.median(ms_pct)),
        "miss_side_pct_p90": float(np.percentile(ms_pct, 90)),
        "miss_side_pct_max": float(np.max(ms_pct)),
        "any_miss_sample_pct": 100.0 * float(np.mean(struct.any_miss_sample)),
        "m1_mean": float(np.mean(struct.m1_one_sided_dims)),
        "two_sided_miss_dim_pct": 100.0 * float(np.mean(struct.two_sided_miss)),
        "strict_two_sided_equal_dim_pct": 100.0 * float(np.mean(struct.strict_two_sided_equal)),
        "s_slots_mean": float(np.mean(struct.s_slots)),
        "s_uniq_mean": float(np.mean(struct.s_uniq)),
        "shell_coverage_ratio_mean": float(np.mean(struct.shell_coverage_ratio)),
        "small_unique_shell_pct": 100.0 * float(np.mean(struct.small_unique_shell)),
        "empty_shell_pct": 100.0 * float(np.mean(struct.empty_shell)),
        "ess_multi_mean": float(np.nanmean(struct.ess_multi)) if np.any(np.isfinite(struct.ess_multi)) else np.nan,
        "ess_set_mean": float(np.nanmean(struct.ess_set)) if np.any(np.isfinite(struct.ess_set)) else np.nan,
        "feature_miss_gini": compute_gini_nonnegative(feat_one_sided_rates),
        "feature_miss_top3_share_pct": top3_share,
    }


# ---------------------------------------------------------------------------
# Module 2 & 3: Per-Sample Metrics, Geometric Stratification, Relative Diffs & Partial Spearman
# ---------------------------------------------------------------------------

def compute_per_sample_losses(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray,
    log_loss_eps: float = 1e-6,
) -> Dict[str, np.ndarray]:
    """Compute exact per-sample Accuracy (0/100), 0-1 Error, Multiclass Brier [0, 2], & Clipped Log-Loss.

    Guaranteed to match `msni.metrics.evaluate_predictions` when averaged across samples.
    """
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    P = np.asarray(proba, dtype=np.float64)
    n, n_classes = P.shape
    if y_t.shape != (n,) or y_p.shape != (n,):
        raise ValueError(f"Shape mismatch: y_true={y_t.shape}, y_pred={y_p.shape}, proba={P.shape}")

    acc_100 = 100.0 * (y_t == y_p).astype(np.float64)
    err_01 = (y_t != y_p).astype(np.float64)

    onehot = np.zeros((n, n_classes), dtype=np.float64)
    onehot[np.arange(n), y_t] = 1.0
    brier = np.sum((P - onehot) ** 2, axis=1)

    P_clip = np.clip(P, float(log_loss_eps), 1.0 - float(log_loss_eps))
    P_clip = P_clip / np.sum(P_clip, axis=1, keepdims=True)
    p_true = P_clip[np.arange(n), y_t]
    log_loss = -np.log(p_true)

    return {
        "accuracy": acc_100,
        "error_01": err_01,
        "brier": brier,
        "log_loss": log_loss,
    }


def assign_missing_strata(m1_one_sided_dims: np.ndarray) -> Dict[str, np.ndarray]:
    """Build zero-leakage geometric missingness stratum masks.

    - Binary: `NoMiss` (M1 == 0) vs `HasMiss` (M1 >= 1)
    - Ternary: `M1_eq_0` (M1 == 0), `LowMiss` (0 < M1 <= median_{>0}), `HighMiss` (M1 > median_{>0})
    """
    m1 = np.asarray(m1_one_sided_dims, dtype=np.int64)
    no_miss = (m1 == 0)
    has_miss = (m1 >= 1)
    if np.any(has_miss):
        med_pos = float(np.median(m1[has_miss]))
        low_miss = has_miss & (m1 <= med_pos)
        high_miss = has_miss & (m1 > med_pos)
    else:
        med_pos = np.nan
        low_miss = np.zeros_like(no_miss, dtype=bool)
        high_miss = np.zeros_like(no_miss, dtype=bool)

    return {
        "NoMiss": no_miss,
        "HasMiss": has_miss,
        "M1_eq_0": no_miss,
        "LowMiss": low_miss,
        "HighMiss": high_miss,
        "median_pos_m1": np.array([med_pos], dtype=np.float64),
    }


def assign_dbar_tertiles(dbar_k: np.ndarray) -> Dict[str, np.ndarray]:
    """Partition queries into Near / Mid / Far tertiles by local mean distance `dbar_k`."""
    d = np.asarray(dbar_k, dtype=np.float64)
    q33, q67 = np.quantile(d, [1.0 / 3.0, 2.0 / 3.0])
    near = d <= q33
    mid = (d > q33) & (d <= q67)
    far = d > q67
    return {"Near": near, "Mid": mid, "Far": far}


def safe_stratified_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
) -> float:
    """Compute Macro-F1 (0..100) for a stratum; returns NaN if stratum is empty or misses any global class."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    if y_t.size == 0:
        return np.nan
    present = np.unique(y_t)
    if present.size < int(n_classes):
        return np.nan
    return float(metrics.compute_macro_f1(y_t, y_p))


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    """NaN-safe Spearman correlation returning NaN when < 3 finite pairs or either vector is constant."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    fin = np.isfinite(xa) & np.isfinite(ya)
    if int(np.sum(fin)) < 3:
        return np.nan
    xf, yf = xa[fin], ya[fin]
    if float(np.ptp(xf)) <= 0.0 or float(np.ptp(yf)) <= 0.0:
        return np.nan
    val = float(scipy_stats.spearmanr(xf, yf).statistic)
    return val if np.isfinite(val) else np.nan


def compute_partial_spearman(
    x: np.ndarray,
    y: np.ndarray,
    controls: Sequence[np.ndarray] | np.ndarray,
) -> float:
    """Compute rank-based partial Spearman correlation between `x` and `y` given `controls`.

    Transforms x, y, and each control column to average ranks, residualizes both rank(x) and rank(y)
    against [1, rank(controls)] via least squares, and computes Pearson correlation of residuals.
    Safely returns NaN if sample count is insufficient or residual variance collapses to zero.
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if isinstance(controls, np.ndarray):
        C = controls[:, None] if controls.ndim == 1 else controls
    else:
        ctrl_list = [np.asarray(c, dtype=np.float64).reshape(-1, 1) for c in controls]
        if not ctrl_list:
            return safe_spearman(xa, ya)
        C = np.hstack(ctrl_list)

    if xa.ndim != 1 or ya.ndim != 1 or xa.size != ya.size or C.shape[0] != xa.size:
        raise ValueError(f"Incompatible shapes for partial Spearman: x={xa.shape}, y={ya.shape}, C={C.shape}")

    fin = np.isfinite(xa) & np.isfinite(ya) & np.all(np.isfinite(C), axis=1)
    n_fin = int(np.sum(fin))
    p_ctrl = int(C.shape[1])
    if n_fin < p_ctrl + 3:
        return np.nan

    xf = xa[fin]
    yf = ya[fin]
    Cf = C[fin]
    if float(np.ptp(xf)) <= 0.0 or float(np.ptp(yf)) <= 0.0:
        return np.nan

    rx = scipy_stats.rankdata(xf, method="average")
    ry = scipy_stats.rankdata(yf, method="average")
    rc_cols = [np.ones(n_fin, dtype=np.float64)]
    for j in range(p_ctrl):
        if float(np.ptp(Cf[:, j])) > 0.0:
            rc_cols.append(scipy_stats.rankdata(Cf[:, j], method="average"))
    Z = np.column_stack(rc_cols)

    bx, *_ = np.linalg.lstsq(Z, rx, rcond=None)
    by, *_ = np.linalg.lstsq(Z, ry, rcond=None)
    res_x = rx - Z @ bx
    res_y = ry - Z @ by

    nx = float(np.linalg.norm(res_x))
    ny = float(np.linalg.norm(res_y))
    if nx <= 1e-12 or ny <= 1e-12:
        return np.nan
    r = float(np.dot(res_x, res_y) / (nx * ny))
    return float(max(-1.0, min(1.0, r)))


def nadeau_bengio_corrected_t_test_valid_folds(
    diffs: Sequence[float] | np.ndarray,
    n_splits: int = 5,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Nadeau & Bengio corrected paired t-test on non-NaN valid folds.

    Matches `msni.stats.nadeau_bengio_corrected_t_test` identically when all 50 folds are valid
    (variance factor = 1/n_eff + 1/(n_splits - 1), df = n_eff - 1). Safely returns NaN when
    fewer than 2 valid folds exist.
    """
    arr = np.asarray(diffs, dtype=np.float64)
    valid = arr[np.isfinite(arr)]
    n_total = int(arr.size)
    n_valid = int(valid.size)
    if n_valid < 2:
        return {
            "n_total_folds": n_total,
            "n_valid_folds": n_valid,
            "mean_diff": float(valid[0]) if n_valid == 1 else np.nan,
            "std_diff": np.nan,
            "corrected_se": np.nan,
            "t_stat": np.nan,
            "p_raw": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
        }

    mean_d = float(np.mean(valid))
    var_d = float(np.var(valid, ddof=1))
    std_d = math.sqrt(var_d)
    rho_ratio = 1.0 / float(n_splits - 1)  # n_test / n_train = 1/4 for 5-fold CV
    corr_var = (1.0 / float(n_valid) + rho_ratio) * var_d
    corr_se = math.sqrt(max(0.0, corr_var))
    df = n_valid - 1

    if corr_se <= 1e-15:
        if abs(mean_d) <= 1e-15:
            t_stat, p_val = 0.0, 1.0
        else:
            t_stat = float(np.sign(mean_d) * np.inf)
            p_val = 0.0
        ci_low, ci_high = mean_d, mean_d
    else:
        t_stat = mean_d / corr_se
        p_val = float(2.0 * scipy_stats.t.sf(abs(t_stat), df=df))
        t_crit = float(scipy_stats.t.ppf(1.0 - alpha / 2.0, df=df))
        ci_low = mean_d - t_crit * corr_se
        ci_high = mean_d + t_crit * corr_se

    return {
        "n_total_folds": n_total,
        "n_valid_folds": n_valid,
        "mean_diff": mean_d,
        "std_diff": std_d,
        "corrected_se": corr_se,
        "t_stat": float(t_stat),
        "p_raw": float(p_val),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
    }


def compute_sni_disadvantage_shift(metric_name: str, did_value: float) -> float:
    """Convert raw `did = (SNI-Ref)_HighMiss - (SNI-Ref)_LowMiss` to unified disadvantage sign.

    Implementation Note 1:
    - For Accuracy (higher is better): raw `did < 0` means extra SNI disadvantage in high-missingness
      stratum -> `sni_disadvantage_shift = -did` (> 0 = extra SNI disadvantage).
    - For Brier / Log-Loss (lower is better): raw `did > 0` means extra SNI disadvantage in
      high-missingness stratum -> `sni_disadvantage_shift = +did` (> 0 = extra SNI disadvantage).
    """
    if not np.isfinite(did_value):
        return np.nan
    if METRIC_HIGHER_IS_BETTER[metric_name]:
        return float(-did_value)
    return float(did_value)


def apply_step24_holm_families(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Apply pre-registered Holm-Bonferroni adjustments (Implementation Note 2).

    - `p_holm_primary`: within `(scene, metric, contrast, sni_model, ref_model)` across datasets x K
      (nominal m=32 for F2, m=4 for F3 Heart; NaN-transparent on finite entries).
    - `p_holm_merged_refs`: within `(scene, metric, contrast, sni_model)` merging `kNN + DW-kNN`
      (nominal m=64 for F2, m=8 for F3 Heart).
    F2 and F3 Heart are strictly separated by `scene`.
    """
    out = [dict(r) for r in rows]

    prim_groups: Dict[Tuple[str, str, str, str, str], List[int]] = {}
    for idx, r in enumerate(out):
        key = (r["scene"], r["metric"], r["contrast"], r["sni_model"], r["ref_model"])
        prim_groups.setdefault(key, []).append(idx)
    for key, idxs in prim_groups.items():
        p_raws = [out[i]["p_raw"] for i in idxs]
        adj = stats.holm_bonferroni_adjust(p_raws)
        n_valid = int(np.sum(np.isfinite(np.asarray(p_raws, dtype=np.float64))))
        for i, ph in zip(idxs, adj.tolist()):
            out[i]["family_size_primary_nominal"] = len(idxs)
            out[i]["family_size_primary_valid"] = n_valid
            out[i]["p_holm_primary"] = float(ph) if np.isfinite(ph) else np.nan

    mrg_groups: Dict[Tuple[str, str, str, str], List[int]] = {}
    for idx, r in enumerate(out):
        key = (r["scene"], r["metric"], r["contrast"], r["sni_model"])
        mrg_groups.setdefault(key, []).append(idx)
    for key, idxs in mrg_groups.items():
        p_raws = [out[i]["p_raw"] for i in idxs]
        adj = stats.holm_bonferroni_adjust(p_raws)
        n_valid = int(np.sum(np.isfinite(np.asarray(p_raws, dtype=np.float64))))
        for i, ph in zip(idxs, adj.tolist()):
            out[i]["family_size_merged_nominal"] = len(idxs)
            out[i]["family_size_merged_valid"] = n_valid
            out[i]["p_holm_merged_refs"] = float(ph) if np.isfinite(ph) else np.nan

    return out


# ---------------------------------------------------------------------------
# Module 4: Read-Only Counterfactual Probe over D_tr \ S_0 (v0.6 O_tau == empty Lock)
# ---------------------------------------------------------------------------

def evaluate_candidate_set_purity(
    cand_labels: np.ndarray,
    y_q: int,
) -> Dict[str, Any]:
    """Evaluate transparent candidate-set purity with NO hidden tie-breaking (v0.6 lock).

    When `cand_labels` is EMPTY (e.g., `O_tau == empty`):
      - `is_nonempty = False`, and ALL four metrics (`all_cand_match`, `valid_majority`,
        `majority_tie`, `majority_match`) are strictly `NaN`.
    When `cand_labels` is NON-EMPTY:
      - `is_nonempty = True`, `all_cand_match = mean(cand_labels == y_q)` in [0, 1];
      - Unique modal class -> `valid_majority = 1.0`, `majority_tie = 0.0`,
        `majority_match = float(winner == y_q)`;
      - Tie (>= 2 classes at max count) -> `valid_majority = 0.0`, `majority_tie = 1.0`,
        `majority_match = NaN`.
      Always satisfies `valid_majority + majority_tie == 1.0` on non-empty sets.
    """
    lbl = np.asarray(cand_labels, dtype=np.int64)
    if lbl.size == 0:
        return {
            "is_nonempty": False,
            "cand_size": 0,
            "all_cand_match": np.nan,
            "valid_majority": np.nan,
            "majority_tie": np.nan,
            "majority_match": np.nan,
        }
    all_match = float(np.mean(lbl == int(y_q)))
    classes, counts = np.unique(lbl, return_counts=True)
    max_cnt = int(np.max(counts))
    winners = classes[counts == max_cnt]
    if winners.size == 1:
        return {
            "is_nonempty": True,
            "cand_size": int(lbl.size),
            "all_cand_match": all_match,
            "valid_majority": 1.0,
            "majority_tie": 0.0,
            "majority_match": 1.0 if int(winners[0]) == int(y_q) else 0.0,
        }
    return {
        "is_nonempty": True,
        "cand_size": int(lbl.size),
        "all_cand_match": all_match,
        "valid_majority": 0.0,
        "majority_tie": 1.0,
        "majority_match": np.nan,
    }


def _safe_ratio_zero_guard(num: float, denom: float) -> Tuple[float, bool]:
    """Compute num / denom with strict zero-denominator protection (NO epsilon added!)."""
    if float(denom) == 0.0:
        return np.nan, True
    return float(num) / float(denom), False


def run_counterfactual_probe_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_query: np.ndarray,
    y_query: np.ndarray,
    struct: MissingSideStructure,
    y_pred_sni_multi: np.ndarray,
    tau_grid: Tuple[float, ...] = DEFAULT_TAU_GRID,
) -> Dict[str, Any]:
    """Run read-only counterfactual probe strictly on training fold `D_tr \\ S_0`.

    Does NOT alter any SNI prediction or add any point to the shell.
    Returns both:
    - `event_records`: list of per-(query, dim) missingness event dicts (descriptive only)
    - `query_records`: list of per-query clustered dicts (primary inference unit, equal weight per query)
    """
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.int64)
    X_q = np.asarray(X_query, dtype=np.float64)
    y_q = np.asarray(y_query, dtype=np.int64)
    y_hat = np.asarray(y_pred_sni_multi, dtype=np.int64)

    n_train = X_tr.shape[0]
    n_query = struct.n_query
    taus = tuple(float(t) for t in tau_grid)

    miss_q_indices = np.where(struct.m1_one_sided_dims > 0)[0]
    D_full_map: Dict[int, np.ndarray] = {}
    if miss_q_indices.size > 0:
        D_sub = cdist(X_q[miss_q_indices], X_tr, metric="euclidean")
        for loc_i, q_i in enumerate(miss_q_indices.tolist()):
            D_full_map[q_i] = D_sub[loc_i]

    all_train_idx = np.arange(n_train, dtype=np.int64)
    event_records: List[Dict[str, Any]] = []
    query_records: List[Dict[str, Any]] = []

    for q_i in miss_q_indices.tolist():
        s0_idx = struct.cand_idx[q_i]
        s0_dists = struct.cand_dists[q_i]
        s0_labels = y_tr[s0_idx]
        d_k = float(struct.dk_radius[q_i])
        yq_i = int(y_q[q_i])
        s0_correct = 1.0 if int(y_hat[q_i]) == yq_i else 0.0
        is_sni_error = (int(y_hat[q_i]) != yq_i)

        in_s0_mask = np.zeros(n_train, dtype=bool)
        in_s0_mask[s0_idx] = True
        outside_mask = ~in_s0_mask
        outside_idx_all = all_train_idx[outside_mask]
        d_all = D_full_map[q_i]
        d_out_all = d_all[outside_idx_all]

        miss_dims_left = np.where(struct.left_only_miss[q_i])[0].tolist()
        miss_dims_right = np.where(struct.right_only_miss[q_i])[0].tolist()
        dim_side_pairs = [(a, "left") for a in miss_dims_left] + [(a, "right") for a in miss_dims_right]

        q_events_all: List[Dict[str, Any]] = []
        q_events_local: List[Dict[str, Any]] = []

        for a, miss_side in dim_side_pairs:
            x_qa = float(X_q[q_i, a])
            s0_diffs_a = X_tr[s0_idx, a] - x_qa
            if miss_side == "left":
                present_mask_s0 = s0_diffs_a >= DEFAULT_SHELL_TOL
                in_pos = int(struct.right_pos[q_i, a])
                out_side_rel = X_tr[outside_idx_all, a] <= x_qa
            else:
                present_mask_s0 = s0_diffs_a <= DEFAULT_SHELL_TOL
                in_pos = int(struct.left_pos[q_i, a])
                out_side_rel = X_tr[outside_idx_all, a] >= x_qa

            present_labels = s0_labels[present_mask_s0]
            pres_pur = evaluate_candidate_set_purity(present_labels, yq_i)
            x_in_idx = int(s0_idx[in_pos])
            d_in = float(s0_dists[in_pos])
            diff1d_in = abs(float(X_tr[x_in_idx, a]) - x_qa)
            pres_shell_match = 1.0 if int(y_tr[x_in_idx]) == yq_i else 0.0

            out_side_idx = outside_idx_all[out_side_rel]
            is_global_extreme = (out_side_idx.size == 0)

            ev: Dict[str, Any] = {
                "query_idx": q_i,
                "dim": a,
                "miss_side": miss_side,
                "is_global_extreme": bool(is_global_extreme),
                "is_local_only": bool(not is_global_extreme),
                "s0_shell_majority_match": s0_correct,
                "is_sni_error": bool(is_sni_error),
                "present_all_cand_match": pres_pur["all_cand_match"],
                "present_valid_majority": pres_pur["valid_majority"],
                "present_majority_tie": pres_pur["majority_tie"],
                "present_majority_match": pres_pur["majority_match"],
                "present_shell_neighbor_match": pres_shell_match,
            }

            if is_global_extreme:
                ev.update({
                    "outside_nearest_match": np.nan,
                    "r_dK": np.nan,
                    "zero_denom_dK": False,
                    "r_dIn": np.nan,
                    "zero_denom_dIn": False,
                    "r_1D": np.nan,
                    "zero_denom_1D": False,
                })
                for tau in taus:
                    tk = f"tau_{tau:.1f}"
                    ev[f"{tk}_nonempty"] = False
                    ev[f"{tk}_cand_size"] = 0
                    ev[f"{tk}_all_cand_match"] = np.nan
                    ev[f"{tk}_valid_majority"] = np.nan
                    ev[f"{tk}_majority_tie"] = np.nan
                    ev[f"{tk}_majority_match"] = np.nan
            else:
                out_1d = np.abs(X_tr[out_side_idx, a] - x_qa)
                out_d = d_out_all[out_side_rel]
                order = np.lexsort((out_side_idx, out_d, out_1d))
                best_loc = int(order[0])
                x_out_idx = int(out_side_idx[best_loc])
                d_out = float(out_d[best_loc])
                diff1d_out = float(out_1d[best_loc])

                r_dk, zd_dk = _safe_ratio_zero_guard(d_out, d_k)
                r_din, zd_din = _safe_ratio_zero_guard(d_out, d_in)
                r_1d, zd_1d = _safe_ratio_zero_guard(diff1d_out, diff1d_in)

                ev.update({
                    "outside_nearest_match": 1.0 if int(y_tr[x_out_idx]) == yq_i else 0.0,
                    "r_dK": r_dk,
                    "zero_denom_dK": zd_dk,
                    "r_dIn": r_din,
                    "zero_denom_dIn": zd_din,
                    "r_1D": r_1d,
                    "zero_denom_1D": zd_1d,
                })

                for tau in taus:
                    tk = f"tau_{tau:.1f}"
                    bnd_mask = out_d <= (tau * d_k)
                    bnd_labels = y_tr[out_side_idx[bnd_mask]]
                    bnd_pur = evaluate_candidate_set_purity(bnd_labels, yq_i)
                    ev[f"{tk}_nonempty"] = bool(bnd_pur["is_nonempty"])
                    ev[f"{tk}_cand_size"] = int(bnd_pur["cand_size"])
                    ev[f"{tk}_all_cand_match"] = bnd_pur["all_cand_match"]
                    ev[f"{tk}_valid_majority"] = bnd_pur["valid_majority"]
                    ev[f"{tk}_majority_tie"] = bnd_pur["majority_tie"]
                    ev[f"{tk}_majority_match"] = bnd_pur["majority_match"]

                q_events_local.append(ev)

            q_events_all.append(ev)
            event_records.append(ev)

        def _nanmean_list(vals: List[float]) -> float:
            arr = np.asarray(vals, dtype=np.float64)
            fin = arr[np.isfinite(arr)]
            return float(np.mean(fin)) if fin.size > 0 else np.nan

        q_rec: Dict[str, Any] = {
            "query_idx": q_i,
            "n_miss_events": len(q_events_all),
            "n_global_extreme_events": sum(1 for e in q_events_all if e["is_global_extreme"]),
            "n_local_only_events": len(q_events_local),
            "has_local_only": bool(len(q_events_local) > 0),
            "global_extreme_rate": float(np.mean([1.0 if e["is_global_extreme"] else 0.0 for e in q_events_all])),
            "local_only_rate": float(np.mean([1.0 if e["is_local_only"] else 0.0 for e in q_events_all])),
            "s0_shell_majority_match": s0_correct,
            "is_sni_error": bool(is_sni_error),
            "present_all_cand_match": _nanmean_list([e["present_all_cand_match"] for e in q_events_all]),
            "present_valid_majority": _nanmean_list([e["present_valid_majority"] for e in q_events_all]),
            "present_majority_tie": _nanmean_list([e["present_majority_tie"] for e in q_events_all]),
            "present_majority_match": _nanmean_list([e["present_majority_match"] for e in q_events_all]),
            "present_shell_neighbor_match": _nanmean_list([e["present_shell_neighbor_match"] for e in q_events_all]),
            "local_present_all_cand_match": _nanmean_list([e["present_all_cand_match"] for e in q_events_local]),
            "local_present_valid_majority": _nanmean_list([e["present_valid_majority"] for e in q_events_local]),
            "local_present_majority_tie": _nanmean_list([e["present_majority_tie"] for e in q_events_local]),
            "local_present_majority_match": _nanmean_list([e["present_majority_match"] for e in q_events_local]),
            "local_present_shell_neighbor_match": _nanmean_list([e["present_shell_neighbor_match"] for e in q_events_local]),
            "outside_nearest_match": _nanmean_list([e["outside_nearest_match"] for e in q_events_local]),
            "r_dK": _nanmean_list([e["r_dK"] for e in q_events_local]),
            "zero_denom_dK_rate": (
                float(np.mean([1.0 if e["zero_denom_dK"] else 0.0 for e in q_events_local]))
                if q_events_local else np.nan
            ),
            "r_dIn": _nanmean_list([e["r_dIn"] for e in q_events_local]),
            "zero_denom_dIn_rate": (
                float(np.mean([1.0 if e["zero_denom_dIn"] else 0.0 for e in q_events_local]))
                if q_events_local else np.nan
            ),
            "r_1D": _nanmean_list([e["r_1D"] for e in q_events_local]),
            "zero_denom_1D_rate": (
                float(np.mean([1.0 if e["zero_denom_1D"] else 0.0 for e in q_events_local]))
                if q_events_local else np.nan
            ),
        }

        for tau in taus:
            tk = f"tau_{tau:.1f}"
            nonempty_evs = [e for e in q_events_local if e[f"{tk}_nonempty"]]
            if q_events_local:
                q_rec[f"{tk}_avail_rate"] = float(len(nonempty_evs)) / float(len(q_events_local))
            else:
                q_rec[f"{tk}_avail_rate"] = np.nan

            if nonempty_evs:
                q_rec[f"{tk}_has_nonempty"] = True
                q_rec[f"{tk}_cand_size_mean"] = float(np.mean([e[f"{tk}_cand_size"] for e in nonempty_evs]))
                q_rec[f"{tk}_all_cand_match"] = _nanmean_list([e[f"{tk}_all_cand_match"] for e in nonempty_evs])
                q_rec[f"{tk}_valid_majority"] = _nanmean_list([e[f"{tk}_valid_majority"] for e in nonempty_evs])
                q_rec[f"{tk}_majority_tie"] = _nanmean_list([e[f"{tk}_majority_tie"] for e in nonempty_evs])
                q_rec[f"{tk}_majority_match"] = _nanmean_list([e[f"{tk}_majority_match"] for e in nonempty_evs])
            else:
                q_rec[f"{tk}_has_nonempty"] = False
                q_rec[f"{tk}_cand_size_mean"] = np.nan
                q_rec[f"{tk}_all_cand_match"] = np.nan
                q_rec[f"{tk}_valid_majority"] = np.nan
                q_rec[f"{tk}_majority_tie"] = np.nan
                q_rec[f"{tk}_majority_match"] = np.nan

        query_records.append(q_rec)

    return {
        "n_query_total": n_query,
        "n_query_with_miss": len(query_records),
        "event_records": event_records,
        "query_records": query_records,
    }


def _pct_nanmean(vals: Sequence[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    return 100.0 * float(np.mean(fin)) if fin.size > 0 else np.nan


def _raw_nanmean(vals: Sequence[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    return float(np.mean(fin)) if fin.size > 0 else np.nan


def _raw_nanmedian(vals: Sequence[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    return float(np.median(fin)) if fin.size > 0 else np.nan


def aggregate_counterfactual_query_clustered(
    query_records: Sequence[Dict[str, Any]],
    tau_grid: Tuple[float, ...] = DEFAULT_TAU_GRID,
) -> Dict[str, Any]:
    """Primary inference aggregation: equal weight per query sample (v0.6 O_tau == empty lock)."""
    q_all = list(query_records)
    q_local = [q for q in q_all if q["has_local_only"]]
    q_local_err = [q for q in q_local if q["is_sni_error"]]

    out: Dict[str, Any] = {
        "aggregation_unit": "query_clustered_primary",
        "n_miss_queries": len(q_all),
        "n_local_only_queries": len(q_local),
        "n_local_only_error_queries": len(q_local_err),
        "global_extreme_miss_pct": _pct_nanmean([q["global_extreme_rate"] for q in q_all]),
        "local_only_miss_pct": _pct_nanmean([q["local_only_rate"] for q in q_all]),
        "s0_shell_majority_match_pct": _pct_nanmean([q["s0_shell_majority_match"] for q in q_local]),
        "present_side_all_cand_match_pct": _pct_nanmean([q["local_present_all_cand_match"] for q in q_local]),
        "present_side_valid_majority_rate_pct": _pct_nanmean([q["local_present_valid_majority"] for q in q_local]),
        "present_side_majority_tie_pct": _pct_nanmean([q["local_present_majority_tie"] for q in q_local]),
        "present_side_majority_match_pct": _pct_nanmean([q["local_present_majority_match"] for q in q_local]),
        "present_side_shell_neighbor_match_pct": _pct_nanmean([q["local_present_shell_neighbor_match"] for q in q_local]),
        "outside_nearest_label_match_pct": _pct_nanmean([q["outside_nearest_match"] for q in q_local]),
        "error_rescue_outside_nearest_match_pct": _pct_nanmean([q["outside_nearest_match"] for q in q_local_err]),
        "r_dK_median": _raw_nanmedian([q["r_dK"] for q in q_local]),
        "r_dK_mean": _raw_nanmean([q["r_dK"] for q in q_local]),
        "zero_denom_dK_pct": _pct_nanmean([q["zero_denom_dK_rate"] for q in q_local]),
        "r_dIn_median": _raw_nanmedian([q["r_dIn"] for q in q_local]),
        "r_dIn_mean": _raw_nanmean([q["r_dIn"] for q in q_local]),
        "zero_denom_dIn_pct": _pct_nanmean([q["zero_denom_dIn_rate"] for q in q_local]),
        "r_1D_median": _raw_nanmedian([q["r_1D"] for q in q_local]),
        "r_1D_mean": _raw_nanmean([q["r_1D"] for q in q_local]),
        "zero_denom_1D_pct": _pct_nanmean([q["zero_denom_1D_rate"] for q in q_local]),
    }

    for tau in tau_grid:
        tk = f"tau_{float(tau):.1f}"
        nonempty_q = [q for q in q_local if q[f"{tk}_has_nonempty"]]
        empty_q_cnt = len(q_local) - len(nonempty_q)
        nonempty_err_q = [q for q in q_local_err if q[f"{tk}_has_nonempty"]]

        out[f"{tk}_query_nonempty_otau_count"] = len(nonempty_q)
        out[f"{tk}_query_empty_otau_count"] = empty_q_cnt
        out[f"{tk}_bounded_outside_avail_pct"] = _pct_nanmean([q[f"{tk}_avail_rate"] for q in q_local])
        out[f"{tk}_bounded_outside_query_nonempty_pct"] = (
            100.0 * float(len(nonempty_q)) / float(len(q_local)) if q_local else np.nan
        )
        out[f"{tk}_cand_size_mean"] = _raw_nanmean([q[f"{tk}_cand_size_mean"] for q in nonempty_q])

        if len(nonempty_q) == 0:
            out[f"{tk}_bounded_outside_all_cand_match_pct"] = np.nan
            out[f"{tk}_bounded_outside_valid_majority_rate_pct"] = np.nan
            out[f"{tk}_bounded_outside_majority_tie_pct"] = np.nan
            out[f"{tk}_bounded_outside_majority_match_pct"] = np.nan
        else:
            all_m = _pct_nanmean([q[f"{tk}_all_cand_match"] for q in nonempty_q])
            val_r = _pct_nanmean([q[f"{tk}_valid_majority"] for q in nonempty_q])
            tie_r = _pct_nanmean([q[f"{tk}_majority_tie"] for q in nonempty_q])
            if not np.isclose(val_r + tie_r, 100.0, rtol=0.0, atol=1e-9):
                raise AssertionError(f"Query-level ValidMajorityRate% + MajorityTie% != 100%: {val_r} + {tie_r}")
            maj_m = _pct_nanmean([q[f"{tk}_majority_match"] for q in nonempty_q])
            out[f"{tk}_bounded_outside_all_cand_match_pct"] = all_m
            out[f"{tk}_bounded_outside_valid_majority_rate_pct"] = val_r
            out[f"{tk}_bounded_outside_majority_tie_pct"] = tie_r
            out[f"{tk}_bounded_outside_majority_match_pct"] = maj_m

        out[f"{tk}_error_rescue_bounded_majority_match_pct"] = _pct_nanmean(
            [q[f"{tk}_majority_match"] for q in nonempty_err_q]
        )

    return out


def aggregate_counterfactual_event_descriptive(
    event_records: Sequence[Dict[str, Any]],
    tau_grid: Tuple[float, ...] = DEFAULT_TAU_GRID,
) -> Dict[str, Any]:
    """Descriptive event-level aggregation ONLY (unclustered; NOT for independent inference)."""
    e_all = list(event_records)
    e_local = [e for e in e_all if e["is_local_only"]]
    e_local_err = [e for e in e_local if e["is_sni_error"]]

    out: Dict[str, Any] = {
        "aggregation_unit": "event_descriptive_only_unclustered",
        "n_miss_events": len(e_all),
        "n_global_extreme_events": sum(1 for e in e_all if e["is_global_extreme"]),
        "n_local_only_events": len(e_local),
        "n_local_only_error_events": len(e_local_err),
        "global_extreme_miss_pct": (
            100.0 * float(sum(1 for e in e_all if e["is_global_extreme"])) / float(len(e_all)) if e_all else np.nan
        ),
        "local_only_miss_pct": (
            100.0 * float(len(e_local)) / float(len(e_all)) if e_all else np.nan
        ),
        "s0_shell_majority_match_pct": _pct_nanmean([e["s0_shell_majority_match"] for e in e_local]),
        "present_side_all_cand_match_pct": _pct_nanmean([e["present_all_cand_match"] for e in e_local]),
        "present_side_valid_majority_rate_pct": _pct_nanmean([e["present_valid_majority"] for e in e_local]),
        "present_side_majority_tie_pct": _pct_nanmean([e["present_majority_tie"] for e in e_local]),
        "present_side_majority_match_pct": _pct_nanmean([e["present_majority_match"] for e in e_local]),
        "present_side_shell_neighbor_match_pct": _pct_nanmean([e["present_shell_neighbor_match"] for e in e_local]),
        "outside_nearest_label_match_pct": _pct_nanmean([e["outside_nearest_match"] for e in e_local]),
        "error_rescue_outside_nearest_match_pct": _pct_nanmean([e["outside_nearest_match"] for e in e_local_err]),
        "r_dK_median": _raw_nanmedian([e["r_dK"] for e in e_local]),
        "r_dK_mean": _raw_nanmean([e["r_dK"] for e in e_local]),
        "zero_denom_dK_pct": (
            100.0 * float(sum(1 for e in e_local if e["zero_denom_dK"])) / float(len(e_local)) if e_local else np.nan
        ),
        "r_dIn_median": _raw_nanmedian([e["r_dIn"] for e in e_local]),
        "r_dIn_mean": _raw_nanmean([e["r_dIn"] for e in e_local]),
        "zero_denom_dIn_pct": (
            100.0 * float(sum(1 for e in e_local if e["zero_denom_dIn"])) / float(len(e_local)) if e_local else np.nan
        ),
        "r_1D_median": _raw_nanmedian([e["r_1D"] for e in e_local]),
        "r_1D_mean": _raw_nanmean([e["r_1D"] for e in e_local]),
        "zero_denom_1D_pct": (
            100.0 * float(sum(1 for e in e_local if e["zero_denom_1D"])) / float(len(e_local)) if e_local else np.nan
        ),
    }

    for tau in tau_grid:
        tk = f"tau_{float(tau):.1f}"
        nonempty_e = [e for e in e_local if e[f"{tk}_nonempty"]]
        empty_e_cnt = len(e_local) - len(nonempty_e)
        nonempty_err_e = [e for e in e_local_err if e[f"{tk}_nonempty"]]

        out[f"{tk}_event_nonempty_otau_count"] = len(nonempty_e)
        out[f"{tk}_event_empty_otau_count"] = empty_e_cnt
        out[f"{tk}_bounded_outside_avail_pct"] = (
            100.0 * float(len(nonempty_e)) / float(len(e_local)) if e_local else np.nan
        )
        out[f"{tk}_cand_size_mean"] = (
            float(np.mean([e[f"{tk}_cand_size"] for e in nonempty_e])) if nonempty_e else np.nan
        )

        if len(nonempty_e) == 0:
            out[f"{tk}_bounded_outside_all_cand_match_pct"] = np.nan
            out[f"{tk}_bounded_outside_valid_majority_rate_pct"] = np.nan
            out[f"{tk}_bounded_outside_majority_tie_pct"] = np.nan
            out[f"{tk}_bounded_outside_majority_match_pct"] = np.nan
        else:
            all_m = _pct_nanmean([e[f"{tk}_all_cand_match"] for e in nonempty_e])
            val_r = _pct_nanmean([e[f"{tk}_valid_majority"] for e in nonempty_e])
            tie_r = _pct_nanmean([e[f"{tk}_majority_tie"] for e in nonempty_e])
            if not np.isclose(val_r + tie_r, 100.0, rtol=0.0, atol=1e-9):
                raise AssertionError(f"Event-level ValidMajorityRate% + MajorityTie% != 100%: {val_r} + {tie_r}")
            maj_m = _pct_nanmean([e[f"{tk}_majority_match"] for e in nonempty_e])
            out[f"{tk}_bounded_outside_all_cand_match_pct"] = all_m
            out[f"{tk}_bounded_outside_valid_majority_rate_pct"] = val_r
            out[f"{tk}_bounded_outside_majority_tie_pct"] = tie_r
            out[f"{tk}_bounded_outside_majority_match_pct"] = maj_m

        out[f"{tk}_error_rescue_bounded_majority_match_pct"] = _pct_nanmean(
            [e[f"{tk}_majority_match"] for e in nonempty_err_e]
        )

    return out


# ---------------------------------------------------------------------------
# End-to-End Single-Fold Read-Only Diagnostic Orchestrator
# ---------------------------------------------------------------------------

def evaluate_fold_missing_side_diag(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_classes: int,
    k: int,
    tau_grid: Tuple[float, ...] = DEFAULT_TAU_GRID,
) -> Dict[str, Any]:
    """Run complete read-only Step 2.4 diagnostics for one fold and one K on frozen Track B."""
    cand_idx, cand_dists = baselines.find_exact_k_neighbors(
        X_train, X_test, k=int(k), metric="euclidean"
    )
    struct = extract_missing_side_structure(X_train, X_test, cand_idx, cand_dists)

    # Exact frozen Step 2.1 baseline predictions (returns (predictions_dict, shell_diag))
    # where predictions_dict[algo_name] == (y_pred, proba)
    base_preds, _ = baselines.evaluate_baselines_on_fold(
        X_train,
        y_train,
        X_test,
        n_classes=int(n_classes),
        k=int(k),
        distance_metric="euclidean",
        include_dw_knn=True,
        precomputed_neighbors=(cand_idx, cand_dists),
    )

    ref_slots, _ = baselines.compute_shell_slots_by_index(X_train, X_test, cand_idx)
    if not np.array_equal(struct.slot_counts, ref_slots):
        raise AssertionError("Slot counts diverged from frozen Step 2.1 baselines.compute_shell_slots_by_index")

    per_sample_losses: Dict[str, Dict[str, np.ndarray]] = {}
    y_preds: Dict[str, np.ndarray] = {}
    for m_name in ALL_DIAG_MODELS:
        yp, pr = base_preds[m_name]
        y_preds[m_name] = yp
        per_sample_losses[m_name] = compute_per_sample_losses(y_test, yp, pr)

    probe = run_counterfactual_probe_fold(
        X_train=X_train,
        y_train=y_train,
        X_query=X_test,
        y_query=y_test,
        struct=struct,
        y_pred_sni_multi=y_preds["SNI-Multi"],
        tau_grid=tau_grid,
    )

    return {
        "structure": struct,
        "missing_summary": summarize_missing_distribution(struct),
        "feature_morphology": compute_train_feature_morphology(X_train),
        "feature_one_sided_miss_rate": 100.0 * np.mean(struct.left_only_miss | struct.right_only_miss, axis=0),
        "y_preds": y_preds,
        "per_sample_losses": per_sample_losses,
        "probe": probe,
    }