"""Stage 3 Core Module: Cost-Sensitive KNN Inference (Bayes Minimum Risk) on Frozen LCC-Shell.

Implements frozen Stage 3 specification (`docs/lcc_shell_stage3_cost_sensitive_spec_v1.2_frozen.md`):
  - Fixed target-class specifications verified from local frozen `data/phase2/` metadata
    (zero dynamic per-fold target switching; zero hardcoded label guessing);
  - One-vs-Rest asymmetric cost matrix builder M(i, c) for r in {1, 2, 5, 10};
  - Model-agnostic 3-level deterministic Bayes Minimum Risk decision & unified argmax
    tie-breaking rule applicable to all 9 models (8 formal models + `Const-MinRisk`),
    with mandatory near-tie counting (`n_near_ties`);
  - Unified fold probability generator for all 9 models on top of frozen Stage 1
    `src/msni/lcc_shell.py` and Stage 2 `src/msni/prob_calibration.py`;
  - Dual `MeanCost` aggregation helpers (50-fold equal-weight fold mean + 10-repeat
    OOF sample-weighted mean), `Target Recall`, `Non-Target FPR`, and `CS-Accuracy`.

Literature & Naming Boundary
----------------------------
- `Direct-CS-kNN_Raw` (K_c / K) and `Direct-CS-kNN_Lap1pc` ((K_c + 1)/(K + C)) represent
  the unsmoothed and Laplace-smoothed variants of Direct-CS-KNN.
- `DW-kNN-CS_Lap0.25` is a Euclidean inverse-distance weighted reference constructed in
  this work; it is NOT a reproduction of Zhang (2020) original `Distance-CS-KNN`
  (which defines a cost-sensitive distance function).

Isolation Guarantee
-------------------
Read-only isolation from `src/sni/` and all frozen Step 2.1 / Stage 1 / Stage 2 modules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np

from . import baselines, lcc_shell, prob_calibration as pc

DEFAULT_TIE_TOL: float = 1e-12
STAGE2_FROZEN_SMOOTH_ALPHA: float = 0.25

FORMAL_8_MODELS: Tuple[str, ...] = (
    "Direct-CS-kNN_Raw",
    "Direct-CS-kNN_Lap1pc",
    "kNN-CS_Lap0.25",
    "DW-kNN-CS_Lap0.25",
    "SNI-CS_Raw",
    "SNI-CS_Lap0.25",
    "LCC-CS_Raw",
    "LCC-CS_Lap0.25",
)

ALL_9_MODELS: Tuple[str, ...] = ("Const-MinRisk",) + FORMAL_8_MODELS


@dataclass(frozen=True)
class TargetClassSpec:
    """Immutable, verified target-class specification for one frozen dataset."""

    dataset: str
    scene: str             # "F2" or "F3_Heart"
    group: str             # "binary_f2", "binary_f3", "multi_f2"
    n_classes: int
    target_class_id: int
    expected_class_name: str
    role: str              # "domain_high_risk", "designated_focus", "designated_minority"
    global_target_count: int
    min_test_fold_count: int


# Verified directly from local frozen `data/phase2/` metadata on 2026-12-27
FROZEN_TARGET_CLASS_SPECS: Mapping[str, TargetClassSpec] = {
    "breast_cancer": TargetClassSpec(
        dataset="breast_cancer", scene="F2", group="binary_f2", n_classes=2,
        target_class_id=0, expected_class_name="malignant", role="domain_high_risk",
        global_target_count=212, min_test_fold_count=42,
    ),
    "ionosphere": TargetClassSpec(
        dataset="ionosphere", scene="F2", group="binary_f2", n_classes=2,
        target_class_id=0, expected_class_name="b", role="domain_high_risk",
        global_target_count=126, min_test_fold_count=25,
    ),
    "sonar": TargetClassSpec(
        dataset="sonar", scene="F2", group="binary_f2", n_classes=2,
        target_class_id=0, expected_class_name="Mine", role="domain_high_risk",
        global_target_count=111, min_test_fold_count=22,
    ),
    "pima": TargetClassSpec(
        dataset="pima", scene="F2", group="binary_f2", n_classes=2,
        target_class_id=1, expected_class_name="tested_positive", role="domain_high_risk",
        global_target_count=268, min_test_fold_count=53,
    ),
    "heart": TargetClassSpec(
        dataset="heart", scene="F3_Heart", group="binary_f3", n_classes=2,
        target_class_id=1, expected_class_name="present", role="domain_high_risk",
        global_target_count=120, min_test_fold_count=24,
    ),
    "iris": TargetClassSpec(
        dataset="iris", scene="F2", group="multi_f2", n_classes=3,
        target_class_id=2, expected_class_name="virginica", role="designated_focus",
        global_target_count=50, min_test_fold_count=10,
    ),
    "wine": TargetClassSpec(
        dataset="wine", scene="F2", group="multi_f2", n_classes=3,
        target_class_id=2, expected_class_name="class_2", role="designated_minority",
        global_target_count=48, min_test_fold_count=9,
    ),
    "glass": TargetClassSpec(
        dataset="glass", scene="F2", group="multi_f2", n_classes=6,
        target_class_id=4, expected_class_name="tableware", role="designated_minority",
        global_target_count=9, min_test_fold_count=1,
    ),
    "vehicle": TargetClassSpec(
        dataset="vehicle", scene="F2", group="multi_f2", n_classes=4,
        target_class_id=3, expected_class_name="van", role="designated_minority",
        global_target_count=199, min_test_fold_count=39,
    ),
}


def verify_dataset_target_spec(
    ds_key: str,
    class_names: Sequence[str],
    y_all: np.ndarray,
) -> TargetClassSpec:
    """Validate that loaded frozen dataset matches the locked `TargetClassSpec` exactly."""
    if ds_key not in FROZEN_TARGET_CLASS_SPECS:
        raise KeyError(f"Unknown frozen dataset key: {ds_key!r}")
    spec = FROZEN_TARGET_CLASS_SPECS[ds_key]
    if len(class_names) != spec.n_classes:
        raise ValueError(f"{ds_key}: expected {spec.n_classes} classes, got {len(class_names)}")
    actual_name = str(class_names[spec.target_class_id])
    if actual_name != spec.expected_class_name:
        raise ValueError(
            f"{ds_key}: expected class_names[{spec.target_class_id}]=={spec.expected_class_name!r}, "
            f"got {actual_name!r}"
        )
    actual_cnt = int(np.sum(np.asarray(y_all, dtype=np.int64) == spec.target_class_id))
    if actual_cnt != spec.global_target_count:
        raise ValueError(
            f"{ds_key}: expected global target count {spec.global_target_count}, got {actual_cnt}"
        )
    return spec


def build_cost_matrix(
    n_classes: int,
    target_class_id: int,
    cost_ratio: float,
) -> np.ndarray:
    """Build C x C cost matrix M where M[i, c] = cost of predicting i when true class is c.

    - M[c, c] = 0.0 (correct classification has zero cost);
    - M[i, target_class_id] = cost_ratio for all i != target_class_id (missing target class);
    - M[i, c] = 1.0 for all other misclassifications i != c, c != target_class_id.
    When `cost_ratio == 1.0`, yields the exact 0-1 cost matrix.
    """
    C = int(n_classes)
    t_id = int(target_class_id)
    r = float(cost_ratio)
    if C < 2:
        raise ValueError(f"n_classes must be >= 2, got {C}")
    if not (0 <= t_id < C):
        raise ValueError(f"target_class_id {t_id} out of range [0, {C})")
    if not np.isfinite(r) or r <= 0.0:
        raise ValueError(f"cost_ratio must be finite and > 0, got {r}")

    M = np.ones((C, C), dtype=np.float64)
    M[:, t_id] = r
    np.fill_diagonal(M, 0.0)
    return M


def _validate_proba(proba: np.ndarray) -> np.ndarray:
    P = np.asarray(proba, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] < 2:
        raise ValueError(f"Expected 2D probability array (N, C>=2), got shape {P.shape}")
    if not np.all(np.isfinite(P)):
        raise ValueError("Probabilities contain non-finite values.")
    if np.any(P < -1e-12):
        raise ValueError(f"Probabilities contain negative values: min={float(np.min(P))}")
    row_sums = np.sum(P, axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-7):
        raise ValueError(f"Probability rows must sum to 1.0, max dev={float(np.max(np.abs(row_sums - 1.0)))}")
    return P


def _validate_cost_matrix(cost_matrix: np.ndarray, n_classes: int) -> np.ndarray:
    M = np.asarray(cost_matrix, dtype=np.float64)
    if M.shape != (n_classes, n_classes):
        raise ValueError(f"Expected cost_matrix shape ({n_classes}, {n_classes}), got {M.shape}")
    if not np.all(np.isfinite(M)) or np.any(M < 0.0):
        raise ValueError("cost_matrix must be finite and non-negative.")
    if not np.allclose(np.diag(M), 0.0, atol=1e-15):
        raise ValueError("cost_matrix diagonal must be zero.")
    return M


def _select_min_with_unified_tiebreak(
    scores: np.ndarray,
    train_class_counts: np.ndarray,
    tie_tol: float = DEFAULT_TIE_TOL,
) -> Tuple[np.ndarray, int]:
    """Model-agnostic 3-level deterministic argmin selection across rows of `scores`.

    Level 1: Near-tie set T = {i : scores[q, i] - min_j scores[q, j] <= tie_tol};
             if |T| > 1, increment `n_near_ties`.
    Level 2: Highest training-fold class frequency `train_class_counts[i]`.
    Level 3: Smallest integer `class_id`.
    """
    S = np.asarray(scores, dtype=np.float64)
    tc = np.asarray(train_class_counts, dtype=np.int64)
    n_q, n_c = S.shape
    if tc.shape != (n_c,):
        raise ValueError(f"Expected train_class_counts shape ({n_c},), got {tc.shape}")

    y_pred = np.empty(n_q, dtype=np.int64)
    n_near_ties = 0
    for q in range(n_q):
        row = S[q]
        r_min = float(np.min(row))
        tied = np.where((row - r_min) <= tie_tol)[0]
        if tied.size == 1:
            y_pred[q] = int(tied[0])
            continue
        n_near_ties += 1
        tc_tied = tc[tied]
        max_tc = int(np.max(tc_tied))
        tied = tied[tc_tied == max_tc]
        y_pred[q] = int(tied[0])
    return y_pred, n_near_ties


def bayes_minimum_risk_predict(
    proba: np.ndarray,
    cost_matrix: np.ndarray,
    train_class_counts: np.ndarray,
    tie_tol: float = DEFAULT_TIE_TOL,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Predict Bayes Minimum Risk classes using the unified model-agnostic 3-level tie rule.

    Expected risk for action i on query q:
        R(i | x_q) = sum_c P(c | x_q) * M[i, c] = (P @ M.T)[q, i]

    Returns (y_pred, expected_risks, n_near_ties).
    """
    P = _validate_proba(proba)
    M = _validate_cost_matrix(cost_matrix, P.shape[1])
    R = P @ M.T
    y_pred, n_near_ties = _select_min_with_unified_tiebreak(R, train_class_counts, tie_tol=tie_tol)
    return y_pred, R, n_near_ties


def argmax_predict_unified(
    proba: np.ndarray,
    train_class_counts: np.ndarray,
    tie_tol: float = DEFAULT_TIE_TOL,
) -> Tuple[np.ndarray, int]:
    """Standard probability argmax using the exact same model-agnostic 3-level tie rule."""
    P = _validate_proba(proba)
    return _select_min_with_unified_tiebreak(1.0 - P, train_class_counts, tie_tol=tie_tol)


def make_const_prior_proba(
    train_class_counts: np.ndarray,
    n_queries: int,
) -> np.ndarray:
    """Tile strictly training-fold class prior pi_c to shape (n_queries, C) for `Const-MinRisk`."""
    tc = np.asarray(train_class_counts, dtype=np.float64)
    tot = float(np.sum(tc))
    if tot <= 0.0:
        raise ValueError("train_class_counts must have positive sum.")
    pi = tc / tot
    return np.broadcast_to(pi[None, :], (int(n_queries), tc.shape[0])).copy()


def compute_all_9_stage3_probabilities_on_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    n_classes: int,
    k: int,
) -> Dict[str, Any]:
    """Compute posterior probability matrices for all 9 Stage 3 models on one preprocessed fold.

    Uses frozen Stage 1 `lcc_shell.py` (gamma=0.01, tie_ridge=1e-4, tau=1e-3, max_iter=2000)
    and frozen Stage 2 `prob_calibration.py` (`m=0.25` uniform Kish-ESS Dirichlet shrinkage).
    Computes exact Euclidean top-K neighbors and the LCC-Shell QP only ONCE per fold.
    """
    y_tr = np.asarray(y_train, dtype=np.int64)
    n_c = int(n_classes)
    n_te = int(X_test.shape[0])
    k_eff = min(int(k), int(X_train.shape[0]))
    train_counts = np.bincount(y_tr, minlength=n_c)

    cand_idx, cand_dists = baselines.find_exact_k_neighbors(
        X_train, X_test, k=k_eff, metric="euclidean"
    )
    cand_y = y_tr[cand_idx]
    all_act = np.ones((n_te, k_eff), dtype=bool)

    base_preds, _ = baselines.evaluate_baselines_on_fold(
        X_train, y_tr, X_test, n_classes=n_c, k=k_eff,
        distance_metric="euclidean", include_dw_knn=True,
        precomputed_neighbors=(cand_idx, cand_dists),
    )
    ess_knn = np.full(n_te, float(k_eff), dtype=np.float64)

    zero_m = cand_dists == 0.0
    has_z = np.any(zero_m, axis=1)
    w_dw = np.zeros((n_te, k_eff), dtype=np.float64)
    act_dw = all_act.copy()
    if np.any(has_z):
        w_dw[has_z] = zero_m[has_z].astype(np.float64)
        act_dw[has_z] = zero_m[has_z]
    if np.any(~has_z):
        w_dw[~has_z] = 1.0 / cand_dists[~has_z]
    ess_dw = pc.compute_kish_ess(w_dw, act_dw)

    slot_counts, _ = baselines.compute_shell_slots_by_index(X_train, X_test, cand_idx)
    in_shell = slot_counts > 0
    ess_sni = pc.compute_kish_ess(slot_counts.astype(np.float64), in_shell)

    lcc_out = lcc_shell.evaluate_lcc_shell_on_fold(
        X_train, y_tr, X_test, n_classes=n_c, k=k_eff,
        precomputed_neighbors=(cand_idx, cand_dists),
    )
    ess_lcc = lcc_out["ess"]

    knn_raw_yp, knn_raw_pr = base_preds["kNN"]
    dw_raw_yp, dw_raw_pr = base_preds["DW-kNN"]
    sni_raw_yp, sni_raw_pr = base_preds["SNI-Multi"]
    lcc_raw_yp, lcc_raw_pr = lcc_out["predictions"]["LCC-W"]

    alpha = STAGE2_FROZEN_SMOOTH_ALPHA
    probas: Dict[str, np.ndarray] = {
        "Const-MinRisk": make_const_prior_proba(train_counts, n_te),
        "Direct-CS-kNN_Raw": knn_raw_pr.copy(),
        "Direct-CS-kNN_Lap1pc": pc.smooth_probabilities(knn_raw_pr, ess_knn, method="laplace_1pc", alpha=0.0),
        "kNN-CS_Lap0.25": pc.smooth_probabilities(knn_raw_pr, ess_knn, method="laplace", alpha=alpha),
        "DW-kNN-CS_Lap0.25": pc.smooth_probabilities(dw_raw_pr, ess_dw, method="laplace", alpha=alpha),
        "SNI-CS_Raw": sni_raw_pr.copy(),
        "SNI-CS_Lap0.25": pc.smooth_probabilities(sni_raw_pr, ess_sni, method="laplace", alpha=alpha),
        "LCC-CS_Raw": lcc_raw_pr.copy(),
        "LCC-CS_Lap0.25": pc.smooth_probabilities(lcc_raw_pr, ess_lcc, method="laplace", alpha=alpha),
    }

    step21_ref_preds: Dict[str, np.ndarray] = {
        "Direct-CS-kNN_Raw": knn_raw_yp,
        "Direct-CS-kNN_Lap1pc": pc.predict_from_smoothed_proba(
            probas["Direct-CS-kNN_Lap1pc"], train_counts, all_act, cand_y, cand_dists
        ),
        "kNN-CS_Lap0.25": pc.predict_from_smoothed_proba(
            probas["kNN-CS_Lap0.25"], train_counts, all_act, cand_y, cand_dists
        ),
        "DW-kNN-CS_Lap0.25": pc.predict_from_smoothed_proba(
            probas["DW-kNN-CS_Lap0.25"], train_counts, act_dw, cand_y, cand_dists
        ),
        "SNI-CS_Raw": sni_raw_yp,
        "SNI-CS_Lap0.25": pc.predict_from_smoothed_proba(
            probas["SNI-CS_Lap0.25"], train_counts, in_shell, cand_y, cand_dists
        ),
        "LCC-CS_Raw": lcc_raw_yp,
        "LCC-CS_Lap0.25": pc.predict_from_smoothed_proba(
            probas["LCC-CS_Lap0.25"], train_counts, lcc_out["active_mask"], cand_y, cand_dists
        ),
    }

    return {
        "probas": probas,
        "train_counts": train_counts,
        "step21_ref_preds": step21_ref_preds,
    }


def evaluate_cost_sensitive_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cost_matrix: np.ndarray,
    target_class_id: int,
) -> Dict[str, float]:
    """Compute fold-level or OOF-level cost-sensitive metrics."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    M = np.asarray(cost_matrix, dtype=np.float64)
    t_id = int(target_class_id)
    n = int(y_t.shape[0])
    if n == 0:
        raise ValueError("Empty y_true array.")

    sample_costs = M[y_p, y_t]
    total_cost = float(np.sum(sample_costs))
    mean_cost = total_cost / float(n)
    cs_accuracy = 100.0 * float(np.mean(y_p == y_t))

    is_target = y_t == t_id
    pred_target = y_p == t_id
    n_target = int(np.sum(is_target))
    n_non_target = n - n_target

    target_recall = (
        100.0 * float(np.sum(is_target & pred_target)) / float(n_target)
        if n_target > 0 else float("nan")
    )
    non_target_fpr = (
        100.0 * float(np.sum((~is_target) & pred_target)) / float(n_non_target)
        if n_non_target > 0 else float("nan")
    )

    return {
        "mean_cost": mean_cost,
        "total_cost": total_cost,
        "target_recall": target_recall,
        "non_target_fpr": non_target_fpr,
        "cs_accuracy": cs_accuracy,
    }


def summarize_oof_repeats(
    y_true_all: np.ndarray,
    oof_preds_by_repeat: Sequence[np.ndarray],
    cost_matrix: np.ndarray,
    target_class_id: int,
) -> Dict[str, float]:
    """Compute 10-repeat OOF sample-weighted MeanCost, TotalCost, Target Recall, and Non-Target FPR."""
    n_rep = len(oof_preds_by_repeat)
    if n_rep == 0:
        raise ValueError("oof_preds_by_repeat must be non-empty.")
    mc = np.empty(n_rep, dtype=np.float64)
    tc = np.empty(n_rep, dtype=np.float64)
    rec = np.empty(n_rep, dtype=np.float64)
    fpr = np.empty(n_rep, dtype=np.float64)
    for r, yp in enumerate(oof_preds_by_repeat):
        ev = evaluate_cost_sensitive_predictions(y_true_all, yp, cost_matrix, target_class_id)
        mc[r] = ev["mean_cost"]
        tc[r] = ev["total_cost"]
        rec[r] = ev["target_recall"]
        fpr[r] = ev["non_target_fpr"]

    ddof = 1 if n_rep > 1 else 0
    return {
        "mean_cost_oof": float(np.mean(mc)),
        "mean_cost_oof_std": float(np.std(mc, ddof=ddof)),
        "total_cost_oof": float(np.mean(tc)),
        "total_cost_oof_std": float(np.std(tc, ddof=ddof)),
        "target_recall_oof": float(np.mean(rec)),
        "non_target_fpr_oof": float(np.mean(fpr)),
    }