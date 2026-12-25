"""Step 2.2B-1B (v0.7 Frozen + Implementation Notes): CMI Estimator Reliability Pilot.

Pure conditional mutual information (CMI) estimation and statistical reliability diagnostics.
Strictly isolated from SNI classification / voting formulas and from Phase 1 (`src/sni/`).

Key frozen guarantees (v0.7 + Implementation Notes):
- Zero-leakage training-fold-only API: estimation functions accept ONLY `(X_train, y_train)`
  and never access test features or labels;
- Estimator E1: Class-conditional shared-radius (L_inf) kNN-CMI for continuous `(X_j, Z)` and
  discrete `Y`, operating strictly on valid non-singleton sample set V = {i | n_{y_i} >= 2},
  with strict open-ball counts `< rho_i` over V \\ {i} plus 1 (self), closed zero-ball defense
  when `rho_i == 0`, exact algebraic degeneration to Ross (2014) when `Z` is empty, and
  mandatory `singleton_ignored_sample_pct` / `effective_sample_coverage_pct` reporting;
- Estimator E2: Training-fold quantile-binned conditional approximate CMI (restricted to |Z|=1)
  using independent Ross-MI (k_MI=3) inside valid bins, explicitly distinguishing valid-bin
  renormalized weighting (denom n_valid) from original-fold denominator weighting (denom n),
  with per-bin raw/valid counts, skip reasons, and effective sample coverage audit;
- Conditioning set hierarchy: `Z0-MI`, `Z1-MinPair` (with argmin partner tracking),
  `Z1-TopCorr`, `Z2-TopCorr`, `Z3-TopCorr`, `ZFull` (plus `Oracle` strictly for S2-XOR);
- Sentinel pure-noise empirical zero-calibration with strict one-way isolation and the
  Upper-Half Rank Indicator (`UpperHalfHit`, r_avg <= P / 2 with P = d_eff + 1), mandatory
  `pool_size`, `actual_selected_count`, `actual_selected_ratio`, and `boundary_tie_count`;
- One-sided exact paired sign test formally testing H0: P(D > 0 | D != 0) <= 0.5 vs
  H1: P(D > 0 | D != 0) > 0.5 (median_d / iqr_d reported strictly as descriptive statistics),
  with exact `n_eff == 0 -> p_raw == 1.0` handling and within-family Holm-Bonferroni adjustment;
- Synthetic ground-truth generators S1 and S2 (Linear / XOR) with deterministic SHA-256 seeds,
  stratified subsampling (50% / 75% / 100%), cross-fold stability, and MI-vs-CMI rank shifts.

Read-only boundary: does NOT import `src/sni/` and does NOT implement any SNI classifier.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import special as scipy_special
from scipy import stats as scipy_stats

# ---------------------------------------------------------------------------
# Frozen Step 2.2B-1B v0.7 Constants
# ---------------------------------------------------------------------------

BASE_SEED: int = 2026
JITTER_STD: float = 1e-10
N_SENTINELS: int = 2

CMI_PILOT_DATASETS: Tuple[str, ...] = (
    "iris",
    "breast_cancer",
    "vehicle",
    "sonar",
)

K_CMI_GRID: Tuple[int, ...] = (3, 5, 7)
DEFAULT_K_CMI: int = 5
E2_BIN_GRID: Tuple[int, ...] = (3, 4)
E2_ROSS_K_MI: int = 3
SUBSAMPLE_FRACTIONS: Tuple[float, ...] = (0.50, 0.75, 1.00)

CONDITION_SCHEMES: Tuple[str, ...] = (
    "Z0-MI",
    "Z1-MinPair",
    "Z1-TopCorr",
    "Z2-TopCorr",
    "Z3-TopCorr",
    "ZFull",
)

# Synthetic benchmark locked parameters (30 independent data-generation reps, 5-fold CV inside)
SYNTH_N_REPS: int = 30
SYNTH_N_FOLDS: int = 5
S1_D_GRID: Tuple[int, ...] = (4, 18, 30, 60)
S1_N_GRID: Tuple[int, ...] = (160, 400)
S1_RHO: float = 0.85
S1_FLIP_RATE: float = 0.10

S2_N: int = 400
S2_RHO: float = 0.90
S2_FLIP_RATE: float = 0.10
S2_LINEAR_COEF_X3: float = 0.80

# Pre-registered Holm-Bonferroni testing families (v0.7 Implementation Notes)
# Family 1: S2-XOR Oracle synergy detection (m = 5)
S2_XOR_ORACLE_HOLM_FAMILY: Tuple[Tuple[str, int], ...] = (
    ("E1", 3),
    ("E1", 5),
    ("E1", 7),
    ("E2", 3),
    ("E2", 4),
)

# Family 2: S2-Linear complementary X3 vs redundant X2 separation (m = 9)
# Format: (estimator, param, scheme)
S2_LINEAR_HOLM_FAMILY: Tuple[Tuple[str, int, str], ...] = (
    ("E1", 3, "Z1-TopCorr"),
    ("E1", 5, "Z1-TopCorr"),
    ("E1", 7, "Z1-TopCorr"),
    ("E2", 3, "Z1-TopCorr"),
    ("E2", 4, "Z1-TopCorr"),
    ("E1", 5, "Z1-MinPair"),
    ("E1", 5, "Z2-TopCorr"),
    ("E1", 5, "Z3-TopCorr"),
    ("E1", 5, "ZFull"),
)

# Family 3: S1 redundancy collapse of X2 (MI - CMI > 0) at each (d, n) under primary k_cmi=5 / B=3,4
# Evaluated per (d, n) across the 5 low-to-full conditioning schemes for E1(k=5) + E2(B=3,4) on Z1-TopCorr (m = 7 per (d, n))
S1_REDUNDANCY_SCHEMES_PER_SETTING: Tuple[Tuple[str, int, str], ...] = (
    ("E1", 5, "Z1-TopCorr"),
    ("E1", 5, "Z1-MinPair"),
    ("E1", 5, "Z2-TopCorr"),
    ("E1", 5, "Z3-TopCorr"),
    ("E1", 5, "ZFull"),
    ("E2", 3, "Z1-TopCorr"),
    ("E2", 4, "Z1-TopCorr"),
)

# Empirical zero-calibration gate threshold (NOT statistical FPR; v0.7)
SENTINEL_EMPIRICAL_GATE_MAX_UPPER_HALF_PCT: float = 10.0
SENTINEL_EMPIRICAL_GATE_MAX_ABS_RAW: float = 0.03


# ---------------------------------------------------------------------------
# Deterministic SHA-256 Sub-Seed Derivation
# ---------------------------------------------------------------------------

def derive_sha256_seed(
    *parts: Any,
    base_seed: int = BASE_SEED,
) -> int:
    """Derive a deterministic 32-bit unsigned seed via SHA-256 (never Python built-in hash())."""
    if not parts:
        raise ValueError("At least one seed component must be provided")
    norm_parts: List[str] = []
    for p in parts:
        s = str(p).strip().lower()
        if not s:
            raise ValueError(f"Seed component cannot be empty: {p!r}")
        norm_parts.append(s)
    payload = "::".join(norm_parts)
    digest_prefix = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]
    return (int(base_seed) + int(digest_prefix, 16)) % (2**32)


def derive_fold_cmi_seed(
    dataset_name: str,
    global_fold_id: int,
    tag: str = "cmi_jitter",
    base_seed: int = BASE_SEED,
) -> int:
    """Derive deterministic per-fold 32-bit seed for jitter, sentinels, or subsampling."""
    if not isinstance(global_fold_id, (int, np.integer)) or int(global_fold_id) < 0:
        raise ValueError(f"global_fold_id must be a non-negative integer, got {global_fold_id!r}")
    return derive_sha256_seed(dataset_name, tag, f"fold_{int(global_fold_id)}", base_seed=base_seed)


def derive_synth_rep_seed(
    benchmark_tag: str,
    rep_idx: int,
    *extra_parts: Any,
    base_seed: int = BASE_SEED,
) -> int:
    """Derive deterministic 32-bit seed for synthetic benchmark repetition `rep_idx`."""
    if not isinstance(rep_idx, (int, np.integer)) or int(rep_idx) < 0:
        raise ValueError(f"rep_idx must be a non-negative integer, got {rep_idx!r}")
    return derive_sha256_seed(benchmark_tag, *extra_parts, f"rep_{int(rep_idx)}", base_seed=base_seed)


def verify_unique_pilot_seeds(
    dataset_names: Sequence[str] = CMI_PILOT_DATASETS,
    n_folds: int = 50,
    tags: Sequence[str] = ("cmi_jitter", "cmi_sentinel", "subsample_0.50", "subsample_0.75"),
    base_seed: int = BASE_SEED,
) -> Dict[Tuple[str, int, str], int]:
    """Assert zero 32-bit seed collisions across all pilot `(dataset, fold, tag)` combinations."""
    seeds: Dict[Tuple[str, int, str], int] = {}
    seen: Dict[int, Tuple[str, int, str]] = {}
    for ds in dataset_names:
        for g in range(int(n_folds)):
            for tag in tags:
                key = (str(ds), g, str(tag))
                val = derive_fold_cmi_seed(ds, g, tag=tag, base_seed=base_seed)
                if val in seen:
                    raise ValueError(f"SHA-256 seed collision ({val}) between {seen[val]} and {key}")
                seen[val] = key
                seeds[key] = val
    return seeds


# ---------------------------------------------------------------------------
# Deterministic Continuous Perturbation & In-Fold Min-Max Scaling Helpers
# ---------------------------------------------------------------------------

def apply_deterministic_jitter(
    X: np.ndarray,
    seed: int,
    jitter_std: float = JITTER_STD,
) -> np.ndarray:
    """Add deterministic Gaussian jitter N(0, jitter_std^2) to continuous coordinates."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    if jitter_std < 0.0 or not np.isfinite(jitter_std):
        raise ValueError(f"jitter_std must be finite and >= 0, got {jitter_std!r}")
    if jitter_std == 0.0:
        return arr.copy()
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(loc=0.0, scale=float(jitter_std), size=arr.shape)
    return arr + noise


def minmax_scale_train_only(X_train: np.ndarray) -> np.ndarray:
    """Min-Max scale a training-fold matrix to [0, 1] strictly inside the fold."""
    arr = np.asarray(X_train, dtype=np.float64)
    if arr.ndim == 1:
        lo = float(np.min(arr))
        hi = float(np.max(arr))
        span = hi - lo
        if span <= 0.0:
            return np.zeros_like(arr, dtype=np.float64)
        return (arr - lo) / span
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array, got shape={arr.shape}")
    lo = np.min(arr, axis=0)
    hi = np.max(arr, axis=0)
    span = hi - lo
    out = np.zeros_like(arr, dtype=np.float64)
    nonzero = span > 0.0
    if np.any(nonzero):
        out[:, nonzero] = (arr[:, nonzero] - lo[nonzero]) / span[nonzero]
    return out


def generate_sentinel_columns(
    n_samples: int,
    seed: int,
    n_sentinels: int = N_SENTINELS,
    scale_minmax: bool = True,
) -> np.ndarray:
    """Generate `n_sentinels` i.i.d. N(0, 1) sentinel noise columns inside a training fold."""
    if n_samples < 1 or n_sentinels < 1:
        raise ValueError(f"Invalid sentinel dimensions: n_samples={n_samples}, n_sentinels={n_sentinels}")
    rng = np.random.default_rng(int(seed))
    U = rng.normal(loc=0.0, scale=1.0, size=(int(n_samples), int(n_sentinels))).astype(np.float64)
    if scale_minmax:
        U = minmax_scale_train_only(U)
    return U


# ---------------------------------------------------------------------------
# Class Count & Effective Sample Set V Auditing
# ---------------------------------------------------------------------------

def audit_valid_sample_set(
    y_train: np.ndarray,
    k_cmi: int,
) -> Dict[str, Any]:
    """Identify valid non-singleton sample set V = {i | n_{y_i} >= 2} and per-class k_eff."""
    y_arr = np.asarray(y_train, dtype=np.int64)
    if y_arr.ndim != 1 or y_arr.size == 0:
        raise ValueError("y_train must be a non-empty 1D integer array")
    k_req = int(k_cmi)
    if k_req < 1:
        raise ValueError(f"k_cmi must be >= 1, got {k_cmi!r}")

    classes, counts = np.unique(y_arr, return_counts=True)
    per_class_counts: Dict[int, int] = {}
    per_class_k_eff: Dict[int, int] = {}
    valid_classes: List[int] = []
    for c, cnt in zip(classes.tolist(), counts.tolist()):
        c_i, cnt_i = int(c), int(cnt)
        per_class_counts[c_i] = cnt_i
        if cnt_i >= 2:
            per_class_k_eff[c_i] = int(min(k_req, cnt_i - 1))
            valid_classes.append(c_i)
        else:
            per_class_k_eff[c_i] = 0

    valid_mask = np.isin(y_arr, valid_classes) if valid_classes else np.zeros(y_arr.size, dtype=bool)
    n_total = int(y_arr.size)
    n_valid = int(np.sum(valid_mask))
    n_singleton_ignored = n_total - n_valid
    singleton_pct = 100.0 * float(n_singleton_ignored) / float(n_total)
    coverage_pct = 100.0 * float(n_valid) / float(n_total)
    k_clamped_any = bool(any(per_class_k_eff[c] < k_req for c in valid_classes)) if valid_classes else True

    return {
        "valid_mask": valid_mask,
        "valid_classes": valid_classes,
        "n_total": n_total,
        "n_valid": n_valid,
        "n_singleton_ignored": n_singleton_ignored,
        "singleton_ignored_sample_pct": singleton_pct,
        "effective_sample_coverage_pct": coverage_pct,
        "singleton_class_warning": bool(n_singleton_ignored > 0),
        "per_class_counts": per_class_counts,
        "per_class_k_effective": per_class_k_eff,
        "k_clamped_any": k_clamped_any,
    }


# ---------------------------------------------------------------------------
# Estimator E1: Class-Conditional Shared-Radius L_inf kNN-CMI & Exact Ross Reference
# ---------------------------------------------------------------------------

@dataclass
class E1CMIEstimate:
    """Output of Estimator E1 on a single `(x, y | Z)` evaluation."""

    cmi_raw: float
    cmi_pos: float
    k_cmi: int
    cond_dim: int
    n_total: int
    n_valid: int
    n_singleton_ignored: int
    singleton_ignored_sample_pct: float
    effective_sample_coverage_pct: float
    singleton_class_warning: bool
    k_clamped_any: bool
    zero_radius_count: int
    per_class_counts: Dict[int, int]
    per_class_k_effective: Dict[int, int]


def _normalize_Z_input(Z: Optional[np.ndarray], n_samples: int) -> Optional[np.ndarray]:
    if Z is None:
        return None
    Z_arr = np.asarray(Z, dtype=np.float64)
    if Z_arr.ndim == 1:
        Z_arr = Z_arr[:, None]
    if Z_arr.ndim != 2 or Z_arr.shape[0] != n_samples:
        raise ValueError(f"Z must have shape ({n_samples}, m), got {Z_arr.shape}")
    if Z_arr.shape[1] == 0:
        return None
    return Z_arr


def _chebyshev_dist_matrix(A: np.ndarray) -> np.ndarray:
    """Exact pairwise L_inf distance matrix for 2D array A of shape (n, m)."""
    n, m = A.shape
    if m == 1:
        col = A[:, 0]
        return np.abs(col[:, None] - col[None, :])
    # Compute in column-wise max to keep peak memory O(n^2) regardless of m (e.g. sonar m=59)
    D = np.abs(A[:, 0:1] - A[None, :, 0])
    for col_idx in range(1, m):
        col = A[:, col_idx]
        np.maximum(D, np.abs(col[:, None] - col[None, :]), out=D)
    return D


def estimate_ross_mi_reference(
    x_train: np.ndarray,
    y_train: np.ndarray,
    k_mi: int = 3,
    jitter_seed: Optional[int] = None,
    jitter_std: float = JITTER_STD,
    apply_jitter: bool = False,
) -> E1CMIEstimate:
    """Independent hand-written Ross (2014) continuous-discrete MI estimator (exact Z=empty reference).

    Operates strictly on valid sample set V = {i | n_{y_i} >= 2} with:
        I_raw = psi(n_V) + (1 / n_V) * sum_{i in V} [psi(k_i) - psi(n_{y_i}) - psi(m_x(i))]
    where for rho_i > 0: m_x(i) = |{j in V \\ {i} : |x_j - x_i| < rho_i}| + 1,
    and for rho_i == 0:  m_x(i) = |{j in V \\ {i} : |x_j - x_i| <= 0}| + 1.
    """
    x_arr = np.asarray(x_train, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.int64)
    if x_arr.ndim != 1 or y_arr.ndim != 1 or x_arr.size != y_arr.size:
        raise ValueError(f"Incompatible shapes: x_train={x_arr.shape}, y_train={y_arr.shape}")
    if apply_jitter:
        if jitter_seed is None:
            raise ValueError("jitter_seed must be provided when apply_jitter=True")
        x_use = apply_deterministic_jitter(x_arr, seed=jitter_seed, jitter_std=jitter_std)
    else:
        x_use = x_arr

    audit = audit_valid_sample_set(y_arr, k_cmi=k_mi)
    n_valid = audit["n_valid"]
    if n_valid == 0 or len(audit["valid_classes"]) < 2:
        return E1CMIEstimate(
            cmi_raw=0.0,
            cmi_pos=0.0,
            k_cmi=int(k_mi),
            cond_dim=0,
            n_total=audit["n_total"],
            n_valid=n_valid,
            n_singleton_ignored=audit["n_singleton_ignored"],
            singleton_ignored_sample_pct=audit["singleton_ignored_sample_pct"],
            effective_sample_coverage_pct=audit["effective_sample_coverage_pct"],
            singleton_class_warning=audit["singleton_class_warning"],
            k_clamped_any=audit["k_clamped_any"],
            zero_radius_count=0,
            per_class_counts=audit["per_class_counts"],
            per_class_k_effective=audit["per_class_k_effective"],
        )

    valid_mask = audit["valid_mask"]
    xv = x_use[valid_mask]
    yv = y_arr[valid_mask]
    per_class_counts = audit["per_class_counts"]
    per_class_k_eff = audit["per_class_k_effective"]

    D_x = np.abs(xv[:, None] - xv[None, :])
    psi_n_v = float(scipy_special.digamma(float(n_valid)))
    terms = np.empty(n_valid, dtype=np.float64)
    zero_radius_count = 0

    for i in range(n_valid):
        ci = int(yv[i])
        k_i = per_class_k_eff[ci]
        n_ci = per_class_counts[ci]
        same_cls_others = (yv == ci)
        same_cls_others[i] = False
        dists_same = D_x[i, same_cls_others]
        # k_i-th smallest distance (1-based) -> index k_i - 1
        rho_i = float(np.partition(dists_same, k_i - 1)[k_i - 1])

        other_mask = np.ones(n_valid, dtype=bool)
        other_mask[i] = False
        if rho_i > 0.0:
            n_x_lt = int(np.sum(D_x[i, other_mask] < rho_i))
            m_x = n_x_lt + 1
        else:
            zero_radius_count += 1
            n_x_le0 = int(np.sum(D_x[i, other_mask] <= 0.0))
            m_x = n_x_le0 + 1

        terms[i] = (
            float(scipy_special.digamma(float(k_i)))
            + psi_n_v
            - float(scipy_special.digamma(float(n_ci)))
            - float(scipy_special.digamma(float(m_x)))
        )

    raw_val = float(np.mean(terms))
    pos_val = float(max(0.0, raw_val))
    return E1CMIEstimate(
        cmi_raw=raw_val,
        cmi_pos=pos_val,
        k_cmi=int(k_mi),
        cond_dim=0,
        n_total=audit["n_total"],
        n_valid=n_valid,
        n_singleton_ignored=audit["n_singleton_ignored"],
        singleton_ignored_sample_pct=audit["singleton_ignored_sample_pct"],
        effective_sample_coverage_pct=audit["effective_sample_coverage_pct"],
        singleton_class_warning=audit["singleton_class_warning"],
        k_clamped_any=audit["k_clamped_any"],
        zero_radius_count=zero_radius_count,
        per_class_counts=per_class_counts,
        per_class_k_effective=per_class_k_eff,
    )


def _estimate_e1_from_distance_matrices(
    D_x: np.ndarray,
    D_z: Optional[np.ndarray],
    yv: np.ndarray,
    audit: Dict[str, Any],
    k_cmi: int,
    cond_dim: int,
) -> E1CMIEstimate:
    """Fast vectorized E1 core using precomputed L_inf distance matrices on valid set V.

    Counting sets (v0.7 Implementation Notes):
    All three counts operate strictly over V \\ {i}, then +1 for self:
      For rho_i > 0 (strict open ball):
        n_xz^<(i) = |{j in V \\ {i} : ||(x_j, z_j) - (x_i, z_i)||_inf < rho_i}|,  m_xz(i) = n_xz^<(i) + 1
        n_z^<(i)  = |{j in V \\ {i} : ||z_j - z_i||_inf < rho_i}|,                m_z(i)  = n_z^<(i)  + 1
        n_zy^<(i) = |{j in V \\ {i} : y_j == y_i and ||z_j - z_i||_inf < rho_i}|, m_zy(i) = n_zy^<(i) + 1
      For rho_i == 0 (closed zero-ball defense):
        replace `< rho_i` with `<= 0.0` over V \\ {i}, then +1 for self.
      When Z is empty (D_z is None):
        ||z_j - z_i||_inf == 0 identically, so for both rho_i > 0 and rho_i == 0:
          m_z(i) = (n_V - 1) + 1 = n_V,
          m_zy(i) = (n_{y_i} - 1) + 1 = n_{y_i},
          D_xz = D_x,
        yielding exact algebraic identity with Ross (2014).
    """
    n_valid = audit["n_valid"]
    if n_valid == 0 or len(audit["valid_classes"]) < 2:
        return E1CMIEstimate(
            cmi_raw=0.0,
            cmi_pos=0.0,
            k_cmi=int(k_cmi),
            cond_dim=int(cond_dim),
            n_total=audit["n_total"],
            n_valid=n_valid,
            n_singleton_ignored=audit["n_singleton_ignored"],
            singleton_ignored_sample_pct=audit["singleton_ignored_sample_pct"],
            effective_sample_coverage_pct=audit["effective_sample_coverage_pct"],
            singleton_class_warning=audit["singleton_class_warning"],
            k_clamped_any=audit["k_clamped_any"],
            zero_radius_count=0,
            per_class_counts=audit["per_class_counts"],
            per_class_k_effective=audit["per_class_k_effective"],
        )

    D_xz = D_x if D_z is None else np.maximum(D_x, D_z)
    per_class_counts = audit["per_class_counts"]
    per_class_k_eff = audit["per_class_k_effective"]

    rho = np.empty(n_valid, dtype=np.float64)
    k_vec = np.empty(n_valid, dtype=np.int64)
    n_cls_vec = np.empty(n_valid, dtype=np.int64)

    for c in audit["valid_classes"]:
        idx = np.where(yv == c)[0]
        k_c = per_class_k_eff[c]
        k_vec[idx] = k_c
        n_cls_vec[idx] = per_class_counts[c]
        sub = D_xz[np.ix_(idx, idx)]
        # Diagonal is 0.0 (self); so excluding self, the k_c-th smallest non-self distance
        # is at index k_c in the full row (since self=0.0 occupies position 0 <= all distances).
        rho[idx] = np.partition(sub, k_c, axis=1)[:, k_c]

    pos_r = rho > 0.0
    zero_r = ~pos_r
    zero_radius_count = int(np.sum(zero_r))

    # Count m_xz(i): because D_xz[i, i] == 0.0:
    # - When rho[i] > 0: `D_xz[i, j] < rho[i]` is True for j == i (self) and all j != i with dist < rho[i]
    # - When rho[i] == 0: `D_xz[i, j] <= 0.0` is True for j == i (self) and all j != i with dist <= 0.0
    m_xz = np.empty(n_valid, dtype=np.int64)
    if np.any(pos_r):
        m_xz[pos_r] = np.sum(D_xz[pos_r] < rho[pos_r, None], axis=1)
    if np.any(zero_r):
        m_xz[zero_r] = np.sum(D_xz[zero_r] <= 0.0, axis=1)

    if D_z is None:
        m_z = np.full(n_valid, n_valid, dtype=np.int64)
        m_zy = n_cls_vec
    else:
        m_z = np.empty(n_valid, dtype=np.int64)
        if np.any(pos_r):
            m_z[pos_r] = np.sum(D_z[pos_r] < rho[pos_r, None], axis=1)
        if np.any(zero_r):
            m_z[zero_r] = np.sum(D_z[zero_r] <= 0.0, axis=1)

        m_zy = np.empty(n_valid, dtype=np.int64)
        for c in audit["valid_classes"]:
            idx = np.where(yv == c)[0]
            sub_z = D_z[np.ix_(idx, idx)]
            rho_c = rho[idx]
            pos_c = rho_c > 0.0
            zero_c = ~pos_c
            out_c = np.empty(idx.size, dtype=np.int64)
            if np.any(pos_c):
                out_c[pos_c] = np.sum(sub_z[pos_c] < rho_c[pos_c, None], axis=1)
            if np.any(zero_c):
                out_c[zero_c] = np.sum(sub_z[zero_c] <= 0.0, axis=1)
            m_zy[idx] = out_c

    # Guard assertions: every count >= 1
    if np.any(m_xz < 1) or np.any(m_z < 1) or np.any(m_zy < 1):
        raise AssertionError("E1 neighbor count fell below 1; invariant violated")

    terms = (
        scipy_special.digamma(k_vec.astype(np.float64))
        + scipy_special.digamma(m_z.astype(np.float64))
        - scipy_special.digamma(m_xz.astype(np.float64))
        - scipy_special.digamma(m_zy.astype(np.float64))
    )
    raw_val = float(np.mean(terms))
    pos_val = float(max(0.0, raw_val))

    return E1CMIEstimate(
        cmi_raw=raw_val,
        cmi_pos=pos_val,
        k_cmi=int(k_cmi),
        cond_dim=int(cond_dim),
        n_total=audit["n_total"],
        n_valid=n_valid,
        n_singleton_ignored=audit["n_singleton_ignored"],
        singleton_ignored_sample_pct=audit["singleton_ignored_sample_pct"],
        effective_sample_coverage_pct=audit["effective_sample_coverage_pct"],
        singleton_class_warning=audit["singleton_class_warning"],
        k_clamped_any=audit["k_clamped_any"],
        zero_radius_count=zero_radius_count,
        per_class_counts=per_class_counts,
        per_class_k_effective=per_class_k_eff,
    )


def estimate_cmi_e1(
    x_train: np.ndarray,
    y_train: np.ndarray,
    Z_train: Optional[np.ndarray] = None,
    k_cmi: int = DEFAULT_K_CMI,
    jitter_seed: Optional[int] = None,
    jitter_std: float = JITTER_STD,
    apply_jitter: bool = False,
) -> E1CMIEstimate:
    """Estimate CMI I(X_j; Y | Z) via Estimator E1 strictly inside one training fold.

    Note: Accepts ONLY training-fold arrays (`x_train`, `y_train`, `Z_train`) — zero access to test data.
    When `apply_jitter=False`, assumes caller already applied fold-level deterministic jitter
    (or intentionally disabled jitter for exact zero-radius unit testing).
    """
    x_arr = np.asarray(x_train, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.int64)
    if x_arr.ndim != 1 or y_arr.ndim != 1 or x_arr.size != y_arr.size:
        raise ValueError(f"Incompatible shapes: x_train={x_arr.shape}, y_train={y_arr.shape}")
    Z_arr = _normalize_Z_input(Z_train, x_arr.size)

    if apply_jitter:
        if jitter_seed is None:
            raise ValueError("jitter_seed must be provided when apply_jitter=True")
        if Z_arr is None:
            x_use = apply_deterministic_jitter(x_arr, seed=jitter_seed, jitter_std=jitter_std)
            Z_use = None
        else:
            combined = np.column_stack([x_arr, Z_arr])
            combined_j = apply_deterministic_jitter(combined, seed=jitter_seed, jitter_std=jitter_std)
            x_use = combined_j[:, 0]
            Z_use = combined_j[:, 1:]
    else:
        x_use = x_arr
        Z_use = Z_arr

    audit = audit_valid_sample_set(y_arr, k_cmi=k_cmi)
    valid_mask = audit["valid_mask"]
    n_valid = audit["n_valid"]
    cond_dim = 0 if Z_use is None else int(Z_use.shape[1])

    if n_valid == 0 or len(audit["valid_classes"]) < 2:
        return _estimate_e1_from_distance_matrices(
            D_x=np.empty((0, 0), dtype=np.float64),
            D_z=None,
            yv=np.empty(0, dtype=np.int64),
            audit=audit,
            k_cmi=k_cmi,
            cond_dim=cond_dim,
        )

    xv = x_use[valid_mask]
    yv = y_arr[valid_mask]
    D_x = np.abs(xv[:, None] - xv[None, :])
    D_z = None if Z_use is None else _chebyshev_dist_matrix(Z_use[valid_mask])
    return _estimate_e1_from_distance_matrices(
        D_x=D_x,
        D_z=D_z,
        yv=yv,
        audit=audit,
        k_cmi=k_cmi,
        cond_dim=cond_dim,
    )


# ---------------------------------------------------------------------------
# Estimator E2: Quantile-Binned Conditional Approximate CMI (|Z| == 1 ONLY)
# ---------------------------------------------------------------------------

@dataclass
class E2BinAudit:
    """Per-bin audit record for Estimator E2."""

    bin_idx: int
    raw_count: int
    valid_sample_count: int
    is_valid: bool
    skip_reason: Optional[str]
    mi_raw: float
    mi_pos: float


@dataclass
class E2BinnedCMIEstimate:
    """Output of Estimator E2 (|Z| == 1) with explicit dual-denominator weighting audit.

    Weighting definitions (v0.7 Implementation Notes):
    - `cmi_raw_renorm` / `cmi_pos_renorm`: weighted by `n_b / n_valid_bins_samples` across valid bins
      (estimates I(X; Y | Z_tilde_B, Z_tilde_B in B_valid)); NaN if no valid bins exist.
    - `cmi_raw_orig_denom` / `cmi_pos_orig_denom`: weighted by `n_b / n_total` across valid bins
      (skipped bins contribute 0; equals `*_renorm` iff `effective_sample_coverage_pct == 100%`).
    """

    cmi_raw_renorm: float
    cmi_pos_renorm: float
    cmi_raw_orig_denom: float
    cmi_pos_orig_denom: float
    n_bins_requested: int
    n_bins_created: int
    n_bins_valid: int
    n_bins_skipped: int
    bin_skip_rate_pct: float
    n_total: int
    n_valid_bin_samples: int
    effective_sample_coverage_pct: float
    k_mi: int
    bin_audits: List[E2BinAudit] = field(default_factory=list)


def estimate_cmi_e2_binned(
    x_train: np.ndarray,
    y_train: np.ndarray,
    z_train: np.ndarray,
    n_bins: int = 3,
    k_mi: int = E2_ROSS_K_MI,
    jitter_seed: Optional[int] = None,
    jitter_std: float = JITTER_STD,
    apply_jitter: bool = False,
) -> E2BinnedCMIEstimate:
    """Estimate quantile-binned approximate CMI I(X; Y | Z_tilde_B) strictly for |Z| == 1.

    Raises ValueError if `z_train` does not represent exactly 1 conditioning feature.
    """
    x_arr = np.asarray(x_train, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.int64)
    z_arr = np.asarray(z_train, dtype=np.float64)
    if x_arr.ndim != 1 or y_arr.ndim != 1 or x_arr.size != y_arr.size:
        raise ValueError(f"Incompatible shapes: x_train={x_arr.shape}, y_train={y_arr.shape}")
    if z_arr.ndim == 2:
        if z_arr.shape[1] != 1:
            raise ValueError(f"Estimator E2 is strictly restricted to |Z| == 1, got |Z|={z_arr.shape[1]}")
        z_1d = z_arr[:, 0]
    elif z_arr.ndim == 1:
        z_1d = z_arr
    else:
        raise ValueError(f"z_train must be 1D or (n, 1), got shape={z_arr.shape}")
    if z_1d.size != x_arr.size:
        raise ValueError(f"Length mismatch: x_train={x_arr.size}, z_train={z_1d.size}")
    B = int(n_bins)
    if B < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins!r}")

    if apply_jitter:
        if jitter_seed is None:
            raise ValueError("jitter_seed must be provided when apply_jitter=True")
        x_use = apply_deterministic_jitter(x_arr, seed=jitter_seed, jitter_std=jitter_std)
    else:
        x_use = x_arr

    n_total = int(x_arr.size)
    # Deduplicated quantile cutpoints computed strictly inside training fold
    # Interior quantiles at 1/B, 2/B, ..., (B-1)/B
    quantiles = np.linspace(0.0, 1.0, B + 1)[1:-1]
    raw_cuts = np.quantile(z_1d, quantiles)
    z_max = float(np.max(z_1d))
    unique_cuts = np.unique(raw_cuts)
    # With np.digitize(..., right=True), any cut < z_max creates a non-empty left bin (z <= cut) and right bin (z > cut)
    interior_cuts = unique_cuts[unique_cuts < z_max]

    # Assign bins in {0, ..., n_bins_created - 1} using right=True so values <= cut go to left bin
    bin_ids = np.digitize(z_1d, interior_cuts, right=True)
    n_bins_created = int(interior_cuts.size + 1)

    bin_audits: List[E2BinAudit] = []
    n_bins_valid = 0
    n_valid_bin_samples = 0
    weighted_raw_sum = 0.0
    weighted_pos_sum = 0.0

    for b in range(n_bins_created):
        mask_b = (bin_ids == b)
        raw_cnt = int(np.sum(mask_b))
        if raw_cnt == 0:
            bin_audits.append(
                E2BinAudit(
                    bin_idx=b,
                    raw_count=0,
                    valid_sample_count=0,
                    is_valid=False,
                    skip_reason="empty_bin",
                    mi_raw=np.nan,
                    mi_pos=np.nan,
                )
            )
            continue

        yb = y_arr[mask_b]
        cls_b, cnt_b = np.unique(yb, return_counts=True)
        if cls_b.size < 2:
            bin_audits.append(
                E2BinAudit(
                    bin_idx=b,
                    raw_count=raw_cnt,
                    valid_sample_count=0,
                    is_valid=False,
                    skip_reason="single_class_bin",
                    mi_raw=np.nan,
                    mi_pos=np.nan,
                )
            )
            continue

        n_classes_ge2 = int(np.sum(cnt_b >= 2))
        if n_classes_ge2 < 2:
            bin_audits.append(
                E2BinAudit(
                    bin_idx=b,
                    raw_count=raw_cnt,
                    valid_sample_count=int(np.sum(cnt_b[cnt_b >= 2])),
                    is_valid=False,
                    skip_reason="insufficient_class_samples",
                    mi_raw=np.nan,
                    mi_pos=np.nan,
                )
            )
            continue

        # Valid bin: run independent Ross-MI (k_mi=3) inside bin
        xb = x_use[mask_b]
        est_b = estimate_ross_mi_reference(xb, yb, k_mi=k_mi, apply_jitter=False)
        n_bins_valid += 1
        n_valid_bin_samples += raw_cnt
        weighted_raw_sum += float(raw_cnt) * est_b.cmi_raw
        weighted_pos_sum += float(raw_cnt) * est_b.cmi_pos
        bin_audits.append(
            E2BinAudit(
                bin_idx=b,
                raw_count=raw_cnt,
                valid_sample_count=est_b.n_valid,
                is_valid=True,
                skip_reason=None,
                mi_raw=est_b.cmi_raw,
                mi_pos=est_b.cmi_pos,
            )
        )

    n_bins_skipped = n_bins_created - n_bins_valid
    bin_skip_rate_pct = 100.0 * float(n_bins_skipped) / float(n_bins_created) if n_bins_created > 0 else np.nan
    coverage_pct = 100.0 * float(n_valid_bin_samples) / float(n_total) if n_total > 0 else np.nan

    if n_valid_bin_samples > 0:
        cmi_raw_renorm = float(weighted_raw_sum / float(n_valid_bin_samples))
        cmi_pos_renorm = float(weighted_pos_sum / float(n_valid_bin_samples))
        cmi_raw_orig = float(weighted_raw_sum / float(n_total))
        cmi_pos_orig = float(weighted_pos_sum / float(n_total))
    else:
        cmi_raw_renorm = np.nan
        cmi_pos_renorm = np.nan
        cmi_raw_orig = np.nan
        cmi_pos_orig = np.nan

    return E2BinnedCMIEstimate(
        cmi_raw_renorm=cmi_raw_renorm,
        cmi_pos_renorm=cmi_pos_renorm,
        cmi_raw_orig_denom=cmi_raw_orig,
        cmi_pos_orig_denom=cmi_pos_orig,
        n_bins_requested=B,
        n_bins_created=n_bins_created,
        n_bins_valid=n_bins_valid,
        n_bins_skipped=n_bins_skipped,
        bin_skip_rate_pct=bin_skip_rate_pct,
        n_total=n_total,
        n_valid_bin_samples=n_valid_bin_samples,
        effective_sample_coverage_pct=coverage_pct,
        k_mi=int(k_mi),
        bin_audits=bin_audits,
    )


# ---------------------------------------------------------------------------
# Conditioning Set Selection (Strictly Inside Training Fold)
# ---------------------------------------------------------------------------

def _abs_spearman_matrix(X_ref: np.ndarray, X_query: Optional[np.ndarray] = None) -> np.ndarray:
    """Compute exact |Spearman| correlation matrix without SciPy ConstantInputWarning."""
    A = np.asarray(X_ref, dtype=np.float64)
    n, d_ref = A.shape
    R_ref = np.empty_like(A)
    std_ref = np.empty(d_ref, dtype=np.float64)
    for j in range(d_ref):
        r = scipy_stats.rankdata(A[:, j], method="average")
        r -= np.mean(r)
        s = float(np.linalg.norm(r))
        R_ref[:, j] = r / s if s > 0.0 else 0.0
        std_ref[j] = s

    if X_query is None:
        corr = np.abs(R_ref.T @ R_ref)
        zero_cols = std_ref == 0.0
        if np.any(zero_cols):
            corr[zero_cols, :] = -1.0
            corr[:, zero_cols] = -1.0
        return corr

    B = np.asarray(X_query, dtype=np.float64)
    if B.ndim == 1:
        B = B[:, None]
    d_q = B.shape[1]
    R_q = np.empty_like(B)
    std_q = np.empty(d_q, dtype=np.float64)
    for j in range(d_q):
        r = scipy_stats.rankdata(B[:, j], method="average")
        r -= np.mean(r)
        s = float(np.linalg.norm(r))
        R_q[:, j] = r / s if s > 0.0 else 0.0
        std_q[j] = s

    corr = np.abs(R_q.T @ R_ref)  # (d_q, d_ref)
    if np.any(std_q == 0.0):
        corr[std_q == 0.0, :] = -1.0
    if np.any(std_ref == 0.0):
        corr[:, std_ref == 0.0] = -1.0
    return corr


def select_top_corr_indices(
    abs_corr_row: np.ndarray,
    m: int,
    exclude_idx: Optional[int] = None,
) -> Tuple[int, ...]:
    """Select top-m conditioning feature indices by (-|Spearman|, col_idx ascending)."""
    d = int(abs_corr_row.size)
    candidates = [k for k in range(d) if k != exclude_idx]
    if not candidates or m <= 0:
        return ()
    # Deterministic tie-breaking by ascending original column index
    ordered = sorted(
        candidates,
        key=lambda k: (-float(abs_corr_row[k]) if np.isfinite(abs_corr_row[k]) else 1.0, k),
    )
    return tuple(ordered[: min(int(m), len(ordered))])


# ---------------------------------------------------------------------------
# Upper-Half Rank Indicator for Sentinel Pure-Noise Audit (v0.6 / v0.7)
# ---------------------------------------------------------------------------

@dataclass
class SentinelUpperHalfEval:
    """Single sentinel evaluation against the P = d_eff + 1 ranking pool."""

    sentinel_idx: int
    cmi_raw: float
    cmi_pos: float
    rank_avg: float
    rank_pos: float                  # r_avg(U) / P
    upper_half_hit: bool             # r_avg(U) <= P / 2 (does NOT guarantee 50% coverage)
    pool_size: int                   # P = d_eff + 1
    actual_selected_count: int       # N_sel = #{u in pool : r_avg(u) <= P / 2}
    actual_selected_ratio: float     # N_sel / P
    boundary_tie_count: int          # Size of tie group straddling P / 2 (0 if none, >= 2 if present)
    argmin_partner: Optional[int] = None


def evaluate_sentinel_upper_half(
    real_scores_pos: Sequence[float] | np.ndarray,
    sentinel_score_raw: float,
    sentinel_score_pos: float,
    sentinel_idx: int = 0,
    argmin_partner: Optional[int] = None,
) -> SentinelUpperHalfEval:
    """Evaluate the Upper-Half Rank Indicator (`UpperHalfHit`) for one sentinel U_l.

    Explicit boundary (v0.6 / v0.7):
    - Pool contains all d_eff real features + this single sentinel (size P = d_eff + 1).
    - Descending average ranks r_avg in [1, P].
    - `UpperHalfHit` = I[r_avg(U_l) <= P / 2] (exact rational/float64 comparison since
      both r_avg and P/2 are exact multiples of 0.5).
    - Does NOT claim 50% actual selection coverage (e.g., P=5 with no ties selects ranks
      1 & 2 -> actual_selected_count=2, actual_selected_ratio=0.40).
    - Does NOT introduce arbitrary tie-breaking; reports `boundary_tie_count` for any
      tie group whose 1-based rank span [r_min, r_max] satisfies r_min <= P / 2 < r_max.
    """
    real_arr = np.asarray(real_scores_pos, dtype=np.float64)
    if real_arr.ndim != 1 or real_arr.size == 0:
        raise ValueError("real_scores_pos must be a non-empty 1D array")
    s_pos = float(sentinel_score_pos)
    finite_real = real_arr[np.isfinite(real_arr)]
    if not np.isfinite(s_pos) or finite_real.size == 0:
        return SentinelUpperHalfEval(
            sentinel_idx=int(sentinel_idx),
            cmi_raw=float(sentinel_score_raw),
            cmi_pos=s_pos,
            rank_avg=np.nan,
            rank_pos=np.nan,
            upper_half_hit=False,
            pool_size=int(finite_real.size + (1 if np.isfinite(s_pos) else 0)),
            actual_selected_count=0,
            actual_selected_ratio=np.nan,
            boundary_tie_count=0,
            argmin_partner=argmin_partner,
        )
    pool = np.append(finite_real, s_pos)
    P = int(pool.size)
    half_P = 0.5 * float(P)

    # Descending average ranks (1 = highest score)
    ranks_avg = scipy_stats.rankdata(-pool, method="average").astype(np.float64)
    # Exact half-integer comparison via 2 * r_avg <= P
    ranks_2x = np.rint(2.0 * ranks_avg).astype(np.int64)
    selected_mask = ranks_2x <= P

    sent_rank_avg = float(ranks_avg[-1])
    sent_rank_pos = float(sent_rank_avg / float(P))
    upper_half_hit = bool(selected_mask[-1])
    actual_selected_count = int(np.sum(selected_mask))
    actual_selected_ratio = float(actual_selected_count) / float(P)

    # Compute boundary_tie_count: tie group in descending order with r_min <= P/2 < r_max
    sorted_desc = np.sort(pool)[::-1]
    boundary_tie_count = 0
    pos = 0
    while pos < P:
        end = pos + 1
        while end < P and sorted_desc[end] == sorted_desc[pos]:
            end += 1
        r_min = pos + 1      # 1-based inclusive start
        r_max = end          # 1-based inclusive end
        if r_min <= half_P < r_max:
            boundary_tie_count = r_max - r_min + 1
            break
        pos = end

    return SentinelUpperHalfEval(
        sentinel_idx=int(sentinel_idx),
        cmi_raw=float(sentinel_score_raw),
        cmi_pos=s_pos,
        rank_avg=sent_rank_avg,
        rank_pos=sent_rank_pos,
        upper_half_hit=upper_half_hit,
        pool_size=P,
        actual_selected_count=actual_selected_count,
        actual_selected_ratio=actual_selected_ratio,
        boundary_tie_count=int(boundary_tie_count),
        argmin_partner=argmin_partner,
    )


def summarize_sentinel_events(
    fold_sentinel_evals: Sequence[Sequence[SentinelUpperHalfEval]],
) -> Dict[str, float]:
    """Summarize sentinel empirical zero-calibration across all folds (e.g. 50 folds x 2 = 100 events).

    Note (v0.7 Implementation Notes):
    Refers strictly to sentinel evaluation *events* (not independent trials across overlapping CV folds),
    and treats `sentinel_event_upper_half_pct < 10%` as an empirical zero-calibration gate threshold
    rather than a statistical false-positive rate (FPR).
    """
    n_folds = len(fold_sentinel_evals)
    if n_folds == 0:
        raise ValueError("fold_sentinel_evals cannot be empty")
    all_events: List[SentinelUpperHalfEval] = []
    any_hit_folds = 0
    for f_evals in fold_sentinel_evals:
        if any(ev.upper_half_hit for ev in f_evals):
            any_hit_folds += 1
        all_events.extend(f_evals)

    n_events = len(all_events)
    if n_events == 0:
        raise ValueError("No sentinel events found")

    valid_events = [ev for ev in all_events if np.isfinite(ev.rank_avg)]
    if not valid_events:
        return {
            "n_folds": float(n_folds), "n_sentinel_events": 0.0,
            "sentinel_event_upper_half_pct": np.nan, "any_sentinel_fold_upper_half_pct": np.nan,
            "boundary_tie_event_pct": np.nan,
            "pool_size_mean": np.nan, "pool_size_min": np.nan, "pool_size_max": np.nan,
            "actual_selected_count_mean": np.nan, "actual_selected_count_min": np.nan, "actual_selected_count_max": np.nan,
            "actual_selected_ratio_mean": np.nan, "actual_selected_ratio_min": np.nan, "actual_selected_ratio_max": np.nan,
            "boundary_tie_count_mean": np.nan, "boundary_tie_count_min": np.nan, "boundary_tie_count_max": np.nan,
            "sentinel_raw_mean": np.nan, "sentinel_raw_std": np.nan, "sentinel_pos_mean": np.nan, "sentinel_pos_p95": np.nan,
        }
    hits = np.array([1.0 if ev.upper_half_hit else 0.0 for ev in valid_events], dtype=np.float64)
    raws = np.array([ev.cmi_raw for ev in valid_events], dtype=np.float64)
    poss = np.array([ev.cmi_pos for ev in valid_events], dtype=np.float64)
    pools = np.array([ev.pool_size for ev in valid_events], dtype=np.float64)
    sel_cnts = np.array([ev.actual_selected_count for ev in valid_events], dtype=np.float64)
    sel_ratios = np.array([ev.actual_selected_ratio for ev in valid_events], dtype=np.float64)
    bnd_ties = np.array([ev.boundary_tie_count for ev in valid_events], dtype=np.float64)

    ddof_r = 1 if raws.size > 1 else 0
    return {
        "n_folds": float(n_folds),
        "n_sentinel_events": float(len(valid_events)),
        "sentinel_event_upper_half_pct": 100.0 * float(np.mean(hits)),
        "any_sentinel_fold_upper_half_pct": 100.0 * float(any_hit_folds) / float(n_folds),
        "boundary_tie_event_pct": 100.0 * float(np.mean(bnd_ties > 0.0)),
        "pool_size_mean": float(np.mean(pools)),
        "pool_size_min": float(np.min(pools)),
        "pool_size_max": float(np.max(pools)),
        "actual_selected_count_mean": float(np.mean(sel_cnts)),
        "actual_selected_count_min": float(np.min(sel_cnts)),
        "actual_selected_count_max": float(np.max(sel_cnts)),
        "actual_selected_ratio_mean": float(np.mean(sel_ratios)),
        "actual_selected_ratio_min": float(np.min(sel_ratios)),
        "actual_selected_ratio_max": float(np.max(sel_ratios)),
        "boundary_tie_count_mean": float(np.mean(bnd_ties)),
        "boundary_tie_count_min": float(np.min(bnd_ties)),
        "boundary_tie_count_max": float(np.max(bnd_ties)),
        "sentinel_raw_mean": float(np.mean(raws)),
        "sentinel_raw_std": float(np.std(raws, ddof=ddof_r)),
        "sentinel_pos_mean": float(np.mean(poss)),
        "sentinel_pos_p95": float(np.percentile(poss, 95)),
    }


# ---------------------------------------------------------------------------
# Fold-Level CMI Evaluation (Zero-Leakage, One-Way Sentinel Isolation)
# ---------------------------------------------------------------------------

def compute_concentration_preview(cmi_pos: Sequence[float] | np.ndarray) -> Dict[str, float]:
    """Compute distribution concentration preview (ENF/d, MaxW, Gini) on non-negative CMI scores.

    Diagnostic preview ONLY — NOT used to weight any SNI classifier in Step 2.2B-1B.
    """
    arr = np.maximum(np.asarray(cmi_pos, dtype=np.float64), 0.0)
    d = int(arr.size)
    if d == 0:
        raise ValueError("cmi_pos cannot be empty")
    total = float(np.sum(arr))
    if total <= 0.0:
        w = np.full(d, 1.0 / float(d), dtype=np.float64)
        all_zero = True
    else:
        w = arr / total
        all_zero = False

    enf = float(1.0 / np.sum(w * w))
    enf_ratio = float(enf / float(d))
    max_w = float(np.max(w))
    w_sorted = np.sort(w)
    idx = np.arange(1, d + 1, dtype=np.float64)
    gini = float(max(0.0, (2.0 * float(np.sum(idx * w_sorted)) / float(d)) - (float(d) + 1.0) / float(d)))
    return {
        "all_zero_fallback": float(1.0 if all_zero else 0.0),
        "enf": enf,
        "enf_ratio": enf_ratio,
        "max_weight_share": max_w,
        "gini": gini,
    }


@dataclass
class FoldCMIResult:
    """Complete zero-leakage CMI estimation and reliability diagnostics for one training fold."""

    scheme: str
    estimator: str
    param: int                                   # k_cmi for E1, n_bins for E2
    cmi_raw: np.ndarray                          # (d_eff,) float64 (for E2: renormalized valid-bin raw)
    cmi_pos: np.ndarray                          # (d_eff,) float64 (for E2: renormalized valid-bin pos)
    ranks: np.ndarray                            # (d_eff,) float64 (1 = highest cmi_pos, avg ties)
    cond_indices: List[Tuple[int, ...]]          # conditioning real-feature indices per real feature
    argmin_partners: Optional[np.ndarray]        # (d_eff,) int64 for Z1-MinPair, else None
    neg_raw_pct: float
    zero_cmi_pct: float
    zero_radius_count_total: int
    singleton_ignored_sample_pct: float
    effective_sample_coverage_pct: float
    k_clamped_any: bool
    concentration_preview: Dict[str, float]
    # E2-specific dual-denominator & bin-skip audit (None / NaN for E1)
    e2_cmi_raw_orig_denom: Optional[np.ndarray] = None
    e2_cmi_pos_orig_denom: Optional[np.ndarray] = None
    e2_bin_skip_rate_pct_mean: float = np.nan
    e2_effective_sample_coverage_pct_mean: float = np.nan
    # Sentinel evaluation events (strict one-way isolation)
    sentinel_evals: List[SentinelUpperHalfEval] = field(default_factory=list)


def estimate_fold_cmi_scheme(
    X_train: np.ndarray,
    y_train: np.ndarray,
    scheme: str,
    estimator: str = "E1",
    k_cmi: int = DEFAULT_K_CMI,
    n_bins: int = 3,
    e2_k_mi: int = E2_ROSS_K_MI,
    jitter_seed: Optional[int] = None,
    jitter_std: float = JITTER_STD,
    apply_jitter: bool = True,
    sentinel_X: Optional[np.ndarray] = None,
    oracle_cond_map: Optional[Mapping[int, Sequence[int]]] = None,
) -> FoldCMIResult:
    """Evaluate a CMI scheme strictly inside one training fold with optional one-way sentinels.

    Zero-leakage design: accepts ONLY training arrays (`X_train`, `y_train`, optional `sentinel_X`).
    Strict one-way sentinel isolation:
      1. Real features' jitter, Spearman conditioning sets, and CMI scores are computed using ONLY
         `X_train` and `y_train` — completely independent of whether `sentinel_X` is provided.
      2. Sentinels (if provided) receive their own independent deterministic jitter stream and
         condition ONLY on real features in `X_train`, never on each other.
    """
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.int64)
    if X_tr.ndim != 2 or y_tr.ndim != 1 or X_tr.shape[0] != y_tr.shape[0]:
        raise ValueError(f"Incompatible training shapes: X_train={X_tr.shape}, y_train={y_tr.shape}")
    n_samples, d_eff = X_tr.shape
    if d_eff < 1:
        raise ValueError("X_train must have at least 1 feature column")

    est_u = estimator.strip().upper()
    if est_u not in ("E1", "E2"):
        raise ValueError(f"Unsupported estimator {estimator!r}; expected 'E1' or 'E2'")

    valid_schemes = set(CONDITION_SCHEMES) | {"Oracle"}
    if scheme not in valid_schemes:
        raise ValueError(f"Unsupported scheme {scheme!r}; expected one of {sorted(valid_schemes)}")
    if scheme == "Oracle" and oracle_cond_map is None:
        raise ValueError("oracle_cond_map must be provided when scheme == 'Oracle'")

    # Enforce E2 |Z| == 1 restriction
    if est_u == "E2":
        if scheme in ("Z0-MI", "Z2-TopCorr", "Z3-TopCorr", "ZFull"):
            raise ValueError(f"Estimator E2 is strictly restricted to |Z| == 1; cannot run scheme {scheme!r}")
        if scheme == "Oracle":
            for j, cond_seq in oracle_cond_map.items():
                if len(cond_seq) != 1:
                    raise ValueError(f"Estimator E2 requires |Z|==1 in oracle_cond_map, got len={len(cond_seq)} for j={j}")

    # Step 1: Deterministic jitter on REAL features ONLY (strict one-way sentinel isolation)
    if apply_jitter:
        if jitter_seed is None:
            raise ValueError("jitter_seed must be provided when apply_jitter=True")
        X_real_j = apply_deterministic_jitter(X_tr, seed=jitter_seed, jitter_std=jitter_std)
    else:
        X_real_j = X_tr

    # Precompute Spearman correlations on unperturbed training coordinates if needed
    need_corr = scheme in ("Z1-TopCorr", "Z2-TopCorr", "Z3-TopCorr")
    abs_corr_real = _abs_spearman_matrix(X_tr) if need_corr else None

    cmi_raw = np.empty(d_eff, dtype=np.float64)
    cmi_pos = np.empty(d_eff, dtype=np.float64)
    cond_indices: List[Tuple[int, ...]] = []
    argmin_partners = np.full(d_eff, -1, dtype=np.int64) if scheme == "Z1-MinPair" else None

    zero_radius_total = 0
    e2_raw_orig = np.empty(d_eff, dtype=np.float64) if est_u == "E2" else None
    e2_pos_orig = np.empty(d_eff, dtype=np.float64) if est_u == "E2" else None
    e2_skip_rates: List[float] = []
    e2_cov_rates: List[float] = []

    if est_u == "E1":
        audit = audit_valid_sample_set(y_tr, k_cmi=k_cmi)
        valid_mask = audit["valid_mask"]
        yv = y_tr[valid_mask]
        Xv = X_real_j[valid_mask]
        # Precompute 1D distance matrices on valid set V for fast exact L_inf computations
        D1_real = [np.abs(Xv[:, j:j + 1] - Xv[None, :, j]) for j in range(d_eff)]

        def _e1_with_cond_tuple(D_target: np.ndarray, cond_tup: Tuple[int, ...]) -> E1CMIEstimate:
            if len(cond_tup) == 0:
                D_z = None
            elif len(cond_tup) == 1:
                D_z = D1_real[cond_tup[0]]
            else:
                D_z = D1_real[cond_tup[0]].copy()
                for c_idx in cond_tup[1:]:
                    np.maximum(D_z, D1_real[c_idx], out=D_z)
            return _estimate_e1_from_distance_matrices(
                D_x=D_target,
                D_z=D_z,
                yv=yv,
                audit=audit,
                k_cmi=k_cmi,
                cond_dim=len(cond_tup),
            )

        for j in range(d_eff):
            if scheme == "Z0-MI":
                cond_t: Tuple[int, ...] = ()
                est = _e1_with_cond_tuple(D1_real[j], cond_t)
            elif scheme == "Z1-MinPair":
                best_raw = float("inf")
                best_k = -1
                best_est: Optional[E1CMIEstimate] = None
                for k in range(d_eff):
                    if k == j:
                        continue
                    est_k = _e1_with_cond_tuple(D1_real[j], (k,))
                    zero_radius_total += est_k.zero_radius_count
                    if est_k.cmi_raw < best_raw:
                        best_raw = est_k.cmi_raw
                        best_k = k
                        best_est = est_k
                if best_est is None:
                    # d_eff == 1 degenerate fallback
                    cond_t = ()
                    est = _e1_with_cond_tuple(D1_real[j], cond_t)
                    zero_radius_total += est.zero_radius_count
                else:
                    cond_t = (best_k,)
                    est = best_est
                    assert argmin_partners is not None
                    argmin_partners[j] = best_k
            elif scheme in ("Z1-TopCorr", "Z2-TopCorr", "Z3-TopCorr"):
                m = int(scheme[1])
                assert abs_corr_real is not None
                cond_t = select_top_corr_indices(abs_corr_real[j], m=m, exclude_idx=j)
                est = _e1_with_cond_tuple(D1_real[j], cond_t)
                zero_radius_total += est.zero_radius_count
            elif scheme == "ZFull":
                cond_t = tuple(k for k in range(d_eff) if k != j)
                est = _e1_with_cond_tuple(D1_real[j], cond_t)
                zero_radius_total += est.zero_radius_count
            elif scheme == "Oracle":
                assert oracle_cond_map is not None
                cond_t = tuple(int(c) for c in oracle_cond_map[j])
                est = _e1_with_cond_tuple(D1_real[j], cond_t)
                zero_radius_total += est.zero_radius_count
            else:
                raise AssertionError(f"Unhandled scheme {scheme}")

            if scheme == "Z0-MI":
                zero_radius_total += est.zero_radius_count
            cmi_raw[j] = est.cmi_raw
            cmi_pos[j] = est.cmi_pos
            cond_indices.append(cond_t)

        singleton_pct = audit["singleton_ignored_sample_pct"]
        eff_cov_pct = audit["effective_sample_coverage_pct"]
        k_clamped_any = audit["k_clamped_any"]
        param_used = int(k_cmi)
    else:
        # Estimator E2 (|Z| == 1 only: Z1-TopCorr, Z1-MinPair, Oracle)
        audit_ref = audit_valid_sample_set(y_tr, k_cmi=e2_k_mi)
        singleton_pct = audit_ref["singleton_ignored_sample_pct"]
        eff_cov_pct = audit_ref["effective_sample_coverage_pct"]
        k_clamped_any = audit_ref["k_clamped_any"]
        param_used = int(n_bins)

        for j in range(d_eff):
            if scheme == "Z1-MinPair":
                best_raw = float("inf")
                best_k = -1
                best_est2: Optional[E2BinnedCMIEstimate] = None
                for k in range(d_eff):
                    if k == j:
                        continue
                    est2_k = estimate_cmi_e2_binned(
                        X_real_j[:, j], y_tr, X_tr[:, k], n_bins=n_bins, k_mi=e2_k_mi, apply_jitter=False
                    )
                    val_k = est2_k.cmi_raw_renorm
                    if np.isfinite(val_k) and val_k < best_raw:
                        best_raw = val_k
                        best_k = k
                        best_est2 = est2_k
                if best_est2 is None:
                    raise ValueError(f"E2 Z1-MinPair found no valid conditioning feature for j={j}")
                cond_t = (best_k,)
                est2 = best_est2
                assert argmin_partners is not None
                argmin_partners[j] = best_k
            elif scheme == "Z1-TopCorr":
                assert abs_corr_real is not None
                cond_t = select_top_corr_indices(abs_corr_real[j], m=1, exclude_idx=j)
                if len(cond_t) != 1:
                    raise ValueError("E2 Z1-TopCorr requires at least 2 features")
                est2 = estimate_cmi_e2_binned(
                    X_real_j[:, j], y_tr, X_tr[:, cond_t[0]], n_bins=n_bins, k_mi=e2_k_mi, apply_jitter=False
                )
            elif scheme == "Oracle":
                assert oracle_cond_map is not None
                cond_t = tuple(int(c) for c in oracle_cond_map[j])
                est2 = estimate_cmi_e2_binned(
                    X_real_j[:, j], y_tr, X_tr[:, cond_t[0]], n_bins=n_bins, k_mi=e2_k_mi, apply_jitter=False
                )
            else:
                raise AssertionError(f"Unhandled E2 scheme {scheme}")

            cmi_raw[j] = est2.cmi_raw_renorm
            cmi_pos[j] = est2.cmi_pos_renorm
            assert e2_raw_orig is not None and e2_pos_orig is not None
            e2_raw_orig[j] = est2.cmi_raw_orig_denom
            e2_pos_orig[j] = est2.cmi_pos_orig_denom
            e2_skip_rates.append(est2.bin_skip_rate_pct)
            e2_cov_rates.append(est2.effective_sample_coverage_pct)
            cond_indices.append(cond_t)

    # Step 2: Optional sentinel probe evaluation (strict one-way isolation: conditioned ONLY on X_train real)
    sentinel_evals: List[SentinelUpperHalfEval] = []
    if sentinel_X is not None:
        U_tr = np.asarray(sentinel_X, dtype=np.float64)
        if U_tr.ndim == 1:
            U_tr = U_tr[:, None]
        if U_tr.ndim != 2 or U_tr.shape[0] != n_samples:
            raise ValueError(f"sentinel_X must have shape ({n_samples}, L), got {U_tr.shape}")
        n_sent = U_tr.shape[1]
        if apply_jitter:
            assert jitter_seed is not None
            sent_j_seed = derive_sha256_seed("sentinel_jitter", jitter_seed)
            U_j = apply_deterministic_jitter(U_tr, seed=sent_j_seed, jitter_std=jitter_std)
        else:
            U_j = U_tr

        abs_corr_sent = _abs_spearman_matrix(X_tr, U_tr) if need_corr else None

        for s_idx in range(n_sent):
            s_argmin: Optional[int] = None
            if est_u == "E1":
                u_col_v = U_j[valid_mask, s_idx]
                D_u = np.abs(u_col_v[:, None] - u_col_v[None, :])
                if scheme == "Z0-MI":
                    s_est = _e1_with_cond_tuple(D_u, ())
                elif scheme == "Z1-MinPair":
                    best_raw = float("inf")
                    best_k = -1
                    best_s_est: Optional[E1CMIEstimate] = None
                    for k in range(d_eff):
                        est_k = _e1_with_cond_tuple(D_u, (k,))
                        if est_k.cmi_raw < best_raw:
                            best_raw = est_k.cmi_raw
                            best_k = k
                            best_s_est = est_k
                    assert best_s_est is not None
                    s_est = best_s_est
                    s_argmin = best_k
                elif scheme in ("Z1-TopCorr", "Z2-TopCorr", "Z3-TopCorr"):
                    m = int(scheme[1])
                    assert abs_corr_sent is not None
                    s_cond = select_top_corr_indices(abs_corr_sent[s_idx], m=m, exclude_idx=None)
                    s_est = _e1_with_cond_tuple(D_u, s_cond)
                elif scheme == "ZFull":
                    s_cond = tuple(range(d_eff))
                    s_est = _e1_with_cond_tuple(D_u, s_cond)
                else:
                    raise ValueError(f"Sentinels not defined for scheme {scheme!r}")
                s_raw, s_pos = s_est.cmi_raw, s_est.cmi_pos
            else:
                if scheme == "Z1-MinPair":
                    best_raw = float("inf")
                    best_k = -1
                    best_s_est2: Optional[E2BinnedCMIEstimate] = None
                    for k in range(d_eff):
                        est2_k = estimate_cmi_e2_binned(
                            U_j[:, s_idx], y_tr, X_tr[:, k], n_bins=n_bins, k_mi=e2_k_mi, apply_jitter=False
                        )
                        val_k = est2_k.cmi_raw_renorm
                        if np.isfinite(val_k) and val_k < best_raw:
                            best_raw = val_k
                            best_k = k
                            best_s_est2 = est2_k
                    assert best_s_est2 is not None
                    s_raw, s_pos = best_s_est2.cmi_raw_renorm, best_s_est2.cmi_pos_renorm
                    s_argmin = best_k
                elif scheme == "Z1-TopCorr":
                    assert abs_corr_sent is not None
                    s_cond = select_top_corr_indices(abs_corr_sent[s_idx], m=1, exclude_idx=None)
                    est2_s = estimate_cmi_e2_binned(
                        U_j[:, s_idx], y_tr, X_tr[:, s_cond[0]], n_bins=n_bins, k_mi=e2_k_mi, apply_jitter=False
                    )
                    s_raw, s_pos = est2_s.cmi_raw_renorm, est2_s.cmi_pos_renorm
                else:
                    raise ValueError(f"Sentinels not supported for E2 scheme {scheme!r}")

            sentinel_evals.append(
                evaluate_sentinel_upper_half(
                    real_scores_pos=cmi_pos,
                    sentinel_score_raw=s_raw,
                    sentinel_score_pos=s_pos,
                    sentinel_idx=s_idx,
                    argmin_partner=s_argmin,
                )
            )

    finite_raw = cmi_raw[np.isfinite(cmi_raw)]
    finite_pos = cmi_pos[np.isfinite(cmi_pos)]
    neg_raw_pct = 100.0 * float(np.mean(finite_raw < 0.0)) if finite_raw.size > 0 else np.nan
    zero_cmi_pct = 100.0 * float(np.mean(finite_pos == 0.0)) if finite_pos.size > 0 else np.nan
    ranks = scipy_stats.rankdata(-np.nan_to_num(cmi_pos, nan=-1.0), method="average").astype(np.float64)
    conc = compute_concentration_preview(np.nan_to_num(cmi_pos, nan=0.0))

    return FoldCMIResult(
        scheme=scheme,
        estimator=est_u,
        param=param_used,
        cmi_raw=cmi_raw,
        cmi_pos=cmi_pos,
        ranks=ranks,
        cond_indices=cond_indices,
        argmin_partners=argmin_partners,
        neg_raw_pct=neg_raw_pct,
        zero_cmi_pct=zero_cmi_pct,
        zero_radius_count_total=zero_radius_total,
        singleton_ignored_sample_pct=singleton_pct,
        effective_sample_coverage_pct=eff_cov_pct,
        k_clamped_any=k_clamped_any,
        concentration_preview=conc,
        e2_cmi_raw_orig_denom=e2_raw_orig,
        e2_cmi_pos_orig_denom=e2_pos_orig,
        e2_bin_skip_rate_pct_mean=float(np.mean(e2_skip_rates)) if e2_skip_rates else np.nan,
        e2_effective_sample_coverage_pct_mean=float(np.mean(e2_cov_rates)) if e2_cov_rates else np.nan,
        sentinel_evals=sentinel_evals,
    )


# ---------------------------------------------------------------------------
# One-Sided Exact Paired Sign Test & Holm-Bonferroni Adjustment (v0.7)
# ---------------------------------------------------------------------------

@dataclass
class PairedSignTestResult:
    """Result of one-sided exact paired sign test (v0.7 formal hypothesis).

    Formal statistical hypothesis:
        H0: P(D > 0 | D != 0) <= 0.5
        H1: P(D > 0 | D != 0) >  0.5
    Note: `median_d` and `iqr_d` are descriptive statistics ONLY and are NOT the
    direct target parameter of the zero-excluded exact paired sign test.
    """

    n_reps: int
    n_pos: int
    n_neg: int
    n_zero: int
    n_eff: int
    pos_rep_ratio_total: float       # n_pos / n_reps
    pos_rep_ratio_eff: float         # n_pos / n_eff (NaN when n_eff == 0)
    median_d: float                  # descriptive only
    iqr_d: float                     # descriptive only
    mean_d: float                    # descriptive only
    std_d: float                     # descriptive only
    p_raw: float                     # 1.0 when n_eff == 0
    n_eff_is_zero: bool


def one_sided_exact_paired_sign_test(
    diffs: Sequence[float] | np.ndarray,
    zero_tol: float = 0.0,
) -> PairedSignTestResult:
    """Perform one-sided exact paired sign test testing H1: P(D > 0 | D != 0) > 0.5.

    Exact zeros (|d_r| <= zero_tol) are excluded from n_eff; when n_eff == 0, p_raw = 1.0.
    """
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"diffs must be a non-empty 1D array, got shape={arr.shape}")
    if np.any(~np.isfinite(arr)):
        raise ValueError("diffs contains NaN or Inf values")
    if zero_tol < 0.0:
        raise ValueError(f"zero_tol must be >= 0, got {zero_tol!r}")

    n_reps = int(arr.size)
    n_pos = int(np.sum(arr > zero_tol))
    n_neg = int(np.sum(arr < -zero_tol))
    n_zero = n_reps - n_pos - n_neg
    n_eff = n_pos + n_neg

    pos_ratio_total = float(n_pos) / float(n_reps)
    if n_eff == 0:
        pos_ratio_eff = np.nan
        p_raw = 1.0
        n_eff_zero = True
    else:
        pos_ratio_eff = float(n_pos) / float(n_eff)
        p_raw = float(scipy_stats.binomtest(n_pos, n_eff, p=0.5, alternative="greater").pvalue)
        n_eff_zero = False

    q25, q50, q75 = np.percentile(arr, [25, 50, 75])
    ddof = 1 if n_reps > 1 else 0
    return PairedSignTestResult(
        n_reps=n_reps,
        n_pos=n_pos,
        n_neg=n_neg,
        n_zero=n_zero,
        n_eff=n_eff,
        pos_rep_ratio_total=pos_ratio_total,
        pos_rep_ratio_eff=pos_ratio_eff,
        median_d=float(q50),
        iqr_d=float(q75 - q25),
        mean_d=float(np.mean(arr)),
        std_d=float(np.std(arr, ddof=ddof)),
        p_raw=p_raw,
        n_eff_is_zero=n_eff_zero,
    )


def holm_bonferroni_adjust(p_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Step-down Holm-Bonferroni multiple-testing p-value adjustment (clamped to [0, 1])."""
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"p_values must be 1D, got shape={p.shape}")
    m = int(p.size)
    if m == 0:
        return np.empty(0, dtype=np.float64)
    if np.any((p[np.isfinite(p)] < 0.0) | (p[np.isfinite(p)] > 1.0)):
        raise ValueError("All finite p_values must lie in [0, 1]")

    adj = np.full(m, np.nan, dtype=np.float64)
    valid_idx = np.where(np.isfinite(p))[0]
    m_valid = int(valid_idx.size)
    if m_valid == 0:
        return adj

    p_valid = p[valid_idx]
    order = np.argsort(p_valid, kind="mergesort")
    sorted_p = p_valid[order]
    adj_sorted = np.empty(m_valid, dtype=np.float64)
    running_max = 0.0
    for rank_i in range(m_valid):
        val = float(sorted_p[rank_i]) * float(m_valid - rank_i)
        if val > running_max:
            running_max = val
        adj_sorted[rank_i] = min(1.0, running_max)

    adj_valid = np.empty(m_valid, dtype=np.float64)
    adj_valid[order] = adj_sorted
    adj[valid_idx] = adj_valid
    return adj


def run_sign_test_holm_family(
    family_name: str,
    named_diffs: Sequence[Tuple[str, Sequence[float] | np.ndarray]],
    alpha: float = 0.05,
    zero_tol: float = 0.0,
) -> List[Dict[str, Any]]:
    """Run one-sided exact paired sign tests over a pre-registered family with Holm adjustment."""
    if not named_diffs:
        raise ValueError("named_diffs cannot be empty")
    m = len(named_diffs)
    raw_results = [
        (label, one_sided_exact_paired_sign_test(diffs, zero_tol=zero_tol))
        for label, diffs in named_diffs
    ]
    p_holm = holm_bonferroni_adjust([res.p_raw for _, res in raw_results])

    rows: List[Dict[str, Any]] = []
    for (label, res), ph in zip(raw_results, p_holm.tolist()):
        rows.append(
            {
                "family_name": family_name,
                "family_size_m": m,
                "config_label": label,
                "n_reps": res.n_reps,
                "n_pos": res.n_pos,
                "n_neg": res.n_neg,
                "n_zero": res.n_zero,
                "n_eff": res.n_eff,
                "pos_rep_ratio_total": res.pos_rep_ratio_total,
                "pos_rep_ratio_eff": res.pos_rep_ratio_eff,
                "median_d": res.median_d,
                "iqr_d": res.iqr_d,
                "mean_d": res.mean_d,
                "std_d": res.std_d,
                "p_raw": res.p_raw,
                "p_holm": float(ph),
                "significant_holm": bool(ph < alpha),
                "n_eff_is_zero": res.n_eff_is_zero,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Synthetic Ground-Truth Benchmarks S1 & S2 (Linear / XOR) + Stratified Subsampling
# ---------------------------------------------------------------------------

def generate_s1_dataset(
    n_samples: int = 400,
    d_total: int = 4,
    rep_idx: int = 0,
    rho: float = S1_RHO,
    flip_rate: float = S1_FLIP_RATE,
    base_seed: int = BASE_SEED,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Generate S1 benchmark: X1 (signal), X2 (rho-redundant), X3..Xd (i.i.d. N(0,1) noise)."""
    if d_total < 2:
        raise ValueError(f"S1 requires d_total >= 2, got {d_total}")
    seed = derive_synth_rep_seed("s1", rep_idx, f"d_{int(d_total)}", f"n_{int(n_samples)}", base_seed=base_seed)
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, size=int(n_samples))
    x2 = float(rho) * x1 + math.sqrt(1.0 - float(rho) ** 2) * rng.normal(0.0, 1.0, size=int(n_samples))
    cols = [x1, x2]
    d_noise = int(d_total) - 2
    if d_noise > 0:
        cols.append(rng.normal(0.0, 1.0, size=(int(n_samples), d_noise)))
    X = np.column_stack(cols).astype(np.float64)
    y_star = (x1 > 0.0).astype(np.int64)
    flip = rng.random(int(n_samples)) < float(flip_rate)
    y = np.where(flip, 1 - y_star, y_star).astype(np.int64)
    meta = {
        "benchmark": "S1",
        "rep_idx": int(rep_idx),
        "seed": int(seed),
        "n_samples": int(n_samples),
        "d_total": int(d_total),
        "d_noise": d_noise,
        "rho": float(rho),
        "flip_rate": float(flip_rate),
    }
    return X, y, meta


def generate_s2_dataset(
    mode: str = "xor",
    rep_idx: int = 0,
    n_samples: int = S2_N,
    rho: float = S2_RHO,
    flip_rate: float = S2_FLIP_RATE,
    base_seed: int = BASE_SEED,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Generate S2 benchmark (5D): X1 (signal), X2 (0.90-copy of X1), X3 (complementary), X4/X5 (noise)."""
    mode_l = mode.strip().lower()
    if mode_l not in ("linear", "xor"):
        raise ValueError(f"mode must be 'linear' or 'xor', got {mode!r}")
    seed = derive_synth_rep_seed(f"s2_{mode_l}", rep_idx, f"n_{int(n_samples)}", base_seed=base_seed)
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, size=int(n_samples))
    x2 = float(rho) * x1 + math.sqrt(1.0 - float(rho) ** 2) * rng.normal(0.0, 1.0, size=int(n_samples))
    x3 = rng.normal(0.0, 1.0, size=int(n_samples))
    x4 = rng.normal(0.0, 1.0, size=int(n_samples))
    x5 = rng.normal(0.0, 1.0, size=int(n_samples))
    X = np.column_stack([x1, x2, x3, x4, x5]).astype(np.float64)

    if mode_l == "linear":
        y_star = ((x1 + S2_LINEAR_COEF_X3 * x3) > 0.0).astype(np.int64)
    else:
        y_star = ((x1 * x3) > 0.0).astype(np.int64)
    flip = rng.random(int(n_samples)) < float(flip_rate)
    y = np.where(flip, 1 - y_star, y_star).astype(np.int64)

    meta = {
        "benchmark": f"S2-{mode_l.upper()}",
        "mode": mode_l,
        "rep_idx": int(rep_idx),
        "seed": int(seed),
        "n_samples": int(n_samples),
        "d_total": 5,
        "rho": float(rho),
        "flip_rate": float(flip_rate),
        "oracle_cond_map": {0: (2,), 1: (2,), 2: (0,), 3: (4,), 4: (3,)} if mode_l == "xor" else None,
    }
    return X, y, meta


def compute_s2_xor_oracle_paired_diff(
    mean_cmi_raw_5fold: Sequence[float] | np.ndarray,
) -> float:
    """Compute S2-XOR Oracle paired synergy detection difference for one independent repetition.

    d_r^XOR = min(I_raw(X1; Y | X3), I_raw(X3; Y | X1)) - max(I_raw(X4; Y | X5), I_raw(X5; Y | X4))
    where indices are X1=0, X2=1, X3=2, X4=3, X5=4.
    """
    arr = np.asarray(mean_cmi_raw_5fold, dtype=np.float64)
    if arr.shape != (5,):
        raise ValueError(f"Expected 5D S2-XOR feature score vector, got shape={arr.shape}")
    return float(min(arr[0], arr[2]) - max(arr[3], arr[4]))


def stratified_subsample_indices(
    y_train: np.ndarray,
    fraction: float,
    seed: int,
) -> np.ndarray:
    """Deterministically stratify-subsample training indices for 50% / 75% / 100% sensitivity."""
    y_arr = np.asarray(y_train, dtype=np.int64)
    if y_arr.ndim != 1 or y_arr.size == 0:
        raise ValueError("y_train must be a non-empty 1D array")
    frac = float(fraction)
    if not (0.0 < frac <= 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction!r}")
    if frac >= 1.0:
        return np.arange(y_arr.size, dtype=np.int64)

    rng = np.random.default_rng(int(seed))
    chosen: List[np.ndarray] = []
    for c in np.unique(y_arr):
        cls_idx = np.where(y_arr == c)[0]
        n_c = cls_idx.size
        n_take = max(min(2, n_c), int(round(frac * float(n_c))))
        n_take = min(n_take, n_c)
        picked = rng.choice(cls_idx, size=n_take, replace=False)
        chosen.append(picked)
    out = np.concatenate(chosen).astype(np.int64)
    out.sort()
    return out


# ---------------------------------------------------------------------------
# Cross-Fold Stability & MI-vs-CMI Rank Shift Diagnostics
# ---------------------------------------------------------------------------

def _topk_indices_deterministic(scores: np.ndarray, k: int) -> np.ndarray:
    d = int(scores.size)
    clean = np.where(np.isfinite(scores), scores, -np.inf)
    idxs = np.arange(d, dtype=np.int64)
    order = np.lexsort((idxs, -clean))
    return order[:k]


def compute_cross_fold_cmi_stability(
    cmi_pos_matrix: np.ndarray,
    include_top25: Optional[bool] = None,
) -> Dict[str, float]:
    """Compute pairwise cross-fold Spearman, Kendall, and real-feature Top-50% / Top-25% Jaccard."""
    mat = np.asarray(cmi_pos_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] < 2:
        raise ValueError(f"cmi_pos_matrix must be 2D with shape (>=2, >=2), got {mat.shape}")
    n_folds, d_eff = mat.shape
    if include_top25 is None:
        include_top25 = bool(d_eff >= 30)

    k50 = max(1, int(math.ceil(0.50 * float(d_eff))))
    k25 = max(1, int(math.ceil(0.25 * float(d_eff))))

    top50_sets = [set(_topk_indices_deterministic(mat[g], k50).tolist()) for g in range(n_folds)]
    top25_sets = (
        [set(_topk_indices_deterministic(mat[g], k25).tolist()) for g in range(n_folds)]
        if include_top25
        else []
    )

    spear_vals: List[float] = []
    kend_vals: List[float] = []
    j50_vals: List[float] = []
    j25_vals: List[float] = []

    for i in range(n_folds):
        for j in range(i + 1, n_folds):
            fin = np.isfinite(mat[i]) & np.isfinite(mat[j])
            if int(np.sum(fin)) >= 2 and np.ptp(mat[i, fin]) > 0.0 and np.ptp(mat[j, fin]) > 0.0:
                rho = float(scipy_stats.spearmanr(mat[i, fin], mat[j, fin]).statistic)
                tau = float(scipy_stats.kendalltau(mat[i, fin], mat[j, fin]).statistic)
                if np.isfinite(rho):
                    spear_vals.append(rho)
                if np.isfinite(tau):
                    kend_vals.append(tau)
            j50_vals.append(float(len(top50_sets[i] & top50_sets[j])) / float(len(top50_sets[i] | top50_sets[j])))
            if include_top25:
                j25_vals.append(float(len(top25_sets[i] & top25_sets[j])) / float(len(top25_sets[i] | top25_sets[j])))

    def _agg(vals: List[float], prefix: str) -> Dict[str, float]:
        if not vals:
            return {f"{prefix}_mean": np.nan, f"{prefix}_std": np.nan, f"{prefix}_min": np.nan}
        a = np.asarray(vals, dtype=np.float64)
        ddof = 1 if a.size > 1 else 0
        return {
            f"{prefix}_mean": float(np.mean(a)),
            f"{prefix}_std": float(np.std(a, ddof=ddof)),
            f"{prefix}_min": float(np.min(a)),
        }

    out: Dict[str, float] = {
        "n_fold_pairs": float(n_folds * (n_folds - 1) // 2),
        "n_valid_spearman_pairs": float(len(spear_vals)),
        "top50_k": float(k50),
        "top50_jaccard_mean": float(np.mean(j50_vals)),
        "top50_jaccard_min": float(np.min(j50_vals)),
    }
    out.update(_agg(spear_vals, "spearman"))
    out.update(_agg(kend_vals, "kendall"))
    if include_top25:
        out["top25_k"] = float(k25)
        out["top25_jaccard_mean"] = float(np.mean(j25_vals))
        out["top25_jaccard_min"] = float(np.min(j25_vals))
    else:
        out["top25_k"] = np.nan
        out["top25_jaccard_mean"] = np.nan
        out["top25_jaccard_min"] = np.nan
    return out


def compute_paired_ranking_agreement(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
) -> Dict[str, float]:
    """Compute same-fold Spearman & Kendall ranking agreement between two score matrices."""
    A = np.asarray(mat_a, dtype=np.float64)
    B = np.asarray(mat_b, dtype=np.float64)
    if A.ndim != 2 or A.shape != B.shape:
        raise ValueError(f"Expected matching 2D arrays, got {A.shape} vs {B.shape}")
    rhos: List[float] = []
    taus: List[float] = []
    for g in range(A.shape[0]):
        fin = np.isfinite(A[g]) & np.isfinite(B[g])
        if int(np.sum(fin)) >= 2 and np.ptp(A[g, fin]) > 0.0 and np.ptp(B[g, fin]) > 0.0:
            r = float(scipy_stats.spearmanr(A[g, fin], B[g, fin]).statistic)
            t = float(scipy_stats.kendalltau(A[g, fin], B[g, fin]).statistic)
            if np.isfinite(r):
                rhos.append(r)
            if np.isfinite(t):
                taus.append(t)
    return {
        "n_folds": float(A.shape[0]),
        "n_valid_folds": float(len(rhos)),
        "spearman_mean": float(np.mean(rhos)) if rhos else np.nan,
        "spearman_min": float(np.min(rhos)) if rhos else np.nan,
        "kendall_mean": float(np.mean(taus)) if taus else np.nan,
        "kendall_min": float(np.min(taus)) if taus else np.nan,
    }


def compute_mi_vs_cmi_rank_shifts(
    mi_pos_matrix: np.ndarray,
    cmi_pos_matrix: np.ndarray,
    feature_names: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Compute per-feature mean rank shift from Z0-MI to CMI (positive = rose in CMI)."""
    M = np.asarray(mi_pos_matrix, dtype=np.float64)
    C = np.asarray(cmi_pos_matrix, dtype=np.float64)
    if M.ndim != 2 or M.shape != C.shape:
        raise ValueError(f"Shape mismatch: MI={M.shape}, CMI={C.shape}")
    n_folds, d_eff = M.shape
    names = list(feature_names) if feature_names is not None else [f"f{j}" for j in range(d_eff)]
    if len(names) != d_eff:
        raise ValueError(f"feature_names length {len(names)} != d_eff {d_eff}")

    ranks_mi = np.vstack([scipy_stats.rankdata(-M[g], method="average") for g in range(n_folds)])
    ranks_cmi = np.vstack([scipy_stats.rankdata(-C[g], method="average") for g in range(n_folds)])

    rows: List[Dict[str, Any]] = []
    for j in range(d_eff):
        mean_r_mi = float(np.mean(ranks_mi[:, j]))
        mean_r_cmi = float(np.mean(ranks_cmi[:, j]))
        rows.append(
            {
                "feature_idx": j,
                "feature_name": names[j],
                "mi_pos_mean": float(np.mean(M[:, j])),
                "cmi_pos_mean": float(np.mean(C[:, j])),
                "rank_mi_mean": mean_r_mi,
                "rank_cmi_mean": mean_r_cmi,
                "rank_shift_mi_minus_cmi": mean_r_mi - mean_r_cmi,  # >0 means rose in CMI
            }
        )
    return rows