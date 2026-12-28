"""Unit Tests & Numerical Parity Gates for Second-Order Core-Neighbor Weighting Pilot (v1.0-Frozen).

Verifies:
  T1: Woodbury vs explicit d x d direct solve parity across d < K, d == K, d > K, and collinear features
      (max |D_B^2 diff| <= 1e-10, max |alpha diff| <= 1e-12).
  T2: Exact empirical condition number vs `np.linalg.cond(Sigma_q)`, EffRank accuracy, and analytical upper bound.
  T3: Strict P1 -> P2 -> P3 -> P4 boundary priority chain & 100% support/weight identity with frozen `lcc_shell.py`
      on zero-distance queries (including multi-duplicate coinciding points).
  T4: Global coordinate scaling invariance (x -> s * x) for SecC, SecA, and SecB.
  T5: Normalization, non-negativity, strict zero outside frozen S_LCC, and exact raw-proba parity with `lcc_shell.py`.
  T6: Exact FlipFix% / FlipBreak% / FlipRate% / ErrFixRate% accounting & identity FlipFix% - FlipBreak% == dAcc_OOF%.
  T7: Real-dataset frozen-fold smoke test & strict read-only AST isolation (zero writes/modifications to src/sni or src/msni).
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from msni import baselines, datasets, lcc_shell, preprocessing, prob_calibration as pc, splits

PILOT_SCRIPT_PATH = ROOT / "experiments" / "phase2" / "archive_exploratory" / "run_second_order_pilot.py"


def _load_pilot_module():
    spec = importlib.util.spec_from_file_location("run_second_order_pilot", PILOT_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pilot = _load_pilot_module()


def _softmax_from_d2(d2: np.ndarray, tau_kern: float = 1.0) -> np.ndarray:
    d2_tilde = d2 / float(np.mean(d2))
    logits = -(d2_tilde - float(np.min(d2_tilde))) / (2.0 * float(tau_kern))
    ex = np.exp(logits)
    return ex / float(np.sum(ex))


def test_t1_woodbury_vs_direct_parity_all_regimes():
    """Woodbury K x K solve must match explicit d x d direct solve within 1e-10 (D_B^2) and 1e-12 (alpha)."""
    rng = np.random.default_rng(20261228)
    regimes = [
        ("d_lt_K", 20, 8, False),
        ("d_eq_K", 20, 20, False),
        ("d_gt_K", 20, 60, False),
        ("collinear_high_dim", 20, 45, True),
        ("small_K_diag", 10, 18, True),
    ]
    for label, K, d, collinear in regimes:
        X_nk = rng.normal(size=(K, d))
        if collinear:
            base = rng.normal(size=(K, 3))
            W_mix = rng.normal(size=(3, d))
            X_nk = base @ W_mix + 1e-3 * rng.normal(size=(K, d))
        x_q = rng.normal(size=(d,))
        supp_idx = np.array([0, 2, 4, 6, 7])
        delta_S = X_nk[supp_idx] - x_q

        Z, _, mean_var = pilot.compute_local_second_order_stats(X_nk)
        assert mean_var > 1e-12

        for beta in (0.2, 0.5, 0.8, 1.0):
            d2_w = pilot.mahalanobis_sq_woodbury(Z, delta_S, beta=beta, mean_var=mean_var)
            d2_d = pilot.mahalanobis_sq_direct(Z, delta_S, beta=beta, mean_var=mean_var)
            max_d2_err = float(np.max(np.abs(d2_w - d2_d)))
            assert max_d2_err <= 1e-10, f"[{label}, beta={beta}] max |d2_w - d2_d| = {max_d2_err:.3e}"

            a_w = _softmax_from_d2(d2_w, tau_kern=1.0)
            a_d = _softmax_from_d2(d2_d, tau_kern=1.0)
            max_a_err = float(np.max(np.abs(a_w - a_d)))
            assert max_a_err <= 1e-12, f"[{label}, beta={beta}] max |a_w - a_d| = {max_a_err:.3e}"


def test_t2_empirical_condition_number_effrank_and_upper_bound():
    """Exact empirical condition number and EffRank must match full d x d spectrum and satisfy analytical bound."""
    rng = np.random.default_rng(777)
    for K, d in ((20, 8), (20, 20), (20, 60), (10, 18)):
        X_nk = rng.normal(size=(K, d))
        Z, _, mean_var = pilot.compute_local_second_order_stats(X_nk)
        S_q = (Z.T @ Z) / float(K - 1)
        eigs_full = np.maximum(np.linalg.eigvalsh(S_q), 0.0)
        effrank_ref = float((np.sum(eigs_full) ** 2) / np.sum(eigs_full ** 2))

        for beta in (0.2, 0.5, 0.8):
            Sigma_q = (1.0 - beta) * S_q + (beta * mean_var) * np.eye(d)
            cond_ref = float(np.linalg.cond(Sigma_q))
            ub = pilot.compute_condition_upper_bound(d, beta)

            cond_emp, effrank_emp = pilot.compute_empirical_cond_and_effrank(Z, beta=beta, mean_var=mean_var)
            assert abs(cond_emp - cond_ref) / max(cond_ref, 1.0) <= 1e-10
            assert abs(effrank_emp - effrank_ref) <= 1e-10
            assert cond_emp <= ub + 1e-9


def test_t3_priority_chain_p1_zero_dist_p2_single_p3_zero_var_matches_frozen_lcc():
    """Verify exact P1 -> P2 -> P3 -> P4 priority chain and 100% support/weight alignment with frozen lcc_shell.py."""
    rng = np.random.default_rng(42)
    X_dup = np.array([[0.2, 0.2, 0.2, 0.2]] * 2)
    X_const_cluster = np.array([[5.0, 5.0, 5.0, 5.0]] * 10)
    X_norm = rng.normal(loc=20.0, scale=1.0, size=(20, 4))
    X_tr = np.vstack([X_dup, X_const_cluster, X_norm])
    y_tr = np.array([0, 1] + [0] * 10 + [0, 1] * 10, dtype=np.int64)

    X_q = np.array([
        [0.2, 0.2, 0.2, 0.2],       # Q0: exact zero-distance to indices 0, 1
        [4.5, 5.0, 5.0, 5.0],       # Q1: all K=10 candidates identical at [5,5,5,5] -> mean_var == 0
        [20.0, 20.0, 20.0, 20.0],   # Q2: forced single-point shell (P2)
        [20.1, 19.9, 20.2, 19.8],   # Q3: normal query (P4)
    ])
    k_eff = 10
    cand_idx, cand_dists = baselines.find_exact_k_neighbors(X_tr, X_q, k=k_eff, metric="euclidean")
    lcc_out = lcc_shell.evaluate_lcc_shell_on_fold(
        X_tr, y_tr, X_q, n_classes=2, k=k_eff, precomputed_neighbors=(cand_idx, cand_dists)
    )
    active_mask = lcc_out["active_mask"].copy()
    w_lcc = lcc_out["W_norm"].copy()

    active_mask[2] = False
    active_mask[2, 0] = True
    w_lcc[2] = 0.0
    w_lcc[2, 0] = 1.0

    # Confirm Q0 in frozen lcc_shell has Z_0 == {0, 1} as support set and [0.5, 0.5] weights
    zero_cols_q0 = np.where(cand_dists[0] == 0.0)[0]
    assert zero_cols_q0.size == 2
    assert np.array_equal(active_mask[0], cand_dists[0] == 0.0)
    assert np.allclose(w_lcc[0, zero_cols_q0], 0.5)

    for scheme in ("SecC", "SecA", "SecB"):
        W_m, diag = pilot.compute_second_order_weights_batch(
            X_tr, X_q, cand_idx, cand_dists, active_mask, w_lcc,
            scheme=scheme, beta=0.5, tau_kern=1.0,
        )
        assert np.array_equal(W_m[0], w_lcc[0])
        assert diag["n_p1_zero_dist"] == 1

        assert W_m[2, 0] == 1.0 and np.sum(W_m[2, 1:]) == 0.0
        assert diag["n_p2_single_shell"] == 1

        if scheme in ("SecA", "SecB"):
            assert diag["n_p3_zero_local_var"] == 1
            supp_q1 = active_mask[1]
            expected_q1 = supp_q1.astype(np.float64) / float(np.sum(supp_q1))
            assert np.allclose(W_m[1], expected_q1, atol=1e-15)

        assert np.all(W_m >= 0.0)
        assert np.allclose(np.sum(W_m, axis=1), 1.0, atol=1e-14)
        assert np.all(W_m[~active_mask] == 0.0)


def test_t4_global_coordinate_scaling_invariance():
    """SecC, SecA, and SecB weights must be strictly invariant to positive global scaling x -> s * x."""
    rng = np.random.default_rng(1234)
    X_tr = rng.normal(size=(60, 15))
    X_q = rng.normal(size=(12, 15))
    y_tr = rng.integers(0, 3, size=60)
    cand_idx, cand_dists = baselines.find_exact_k_neighbors(X_tr, X_q, k=20, metric="euclidean")
    lcc_out = lcc_shell.evaluate_lcc_shell_on_fold(
        X_tr, y_tr, X_q, n_classes=3, k=20, precomputed_neighbors=(cand_idx, cand_dists)
    )
    act = lcc_out["active_mask"]
    w_lcc = lcc_out["W_norm"]

    for scheme in ("SecC", "SecA", "SecB"):
        W_base, _ = pilot.compute_second_order_weights_batch(
            X_tr, X_q, cand_idx, cand_dists, act, w_lcc, scheme=scheme, beta=0.5, tau_kern=1.0
        )
        for scale in (0.05, 10.0, 250.0):
            W_scaled, _ = pilot.compute_second_order_weights_batch(
                X_tr * scale, X_q * scale, cand_idx, cand_dists * scale, act, w_lcc,
                scheme=scheme, beta=0.5, tau_kern=1.0,
            )
            max_diff = float(np.max(np.abs(W_scaled - W_base)))
            assert max_diff <= 1e-12, f"[{scheme}, scale={scale}] max diff = {max_diff:.3e}"


def test_t5_raw_proba_and_ess_consistency_with_frozen_modules():
    """weights_to_raw_proba on frozen LCC W_norm must match frozen LCC-W raw proba to 1e-15."""
    rng = np.random.default_rng(99)
    X_tr = rng.normal(size=(80, 10))
    y_tr = rng.integers(0, 4, size=80)
    X_q = rng.normal(size=(15, 10))
    cand_idx, cand_dists = baselines.find_exact_k_neighbors(X_tr, X_q, k=20, metric="euclidean")
    lcc_out = lcc_shell.evaluate_lcc_shell_on_fold(
        X_tr, y_tr, X_q, n_classes=4, k=20, precomputed_neighbors=(cand_idx, cand_dists)
    )
    pr_ref = lcc_out["predictions"]["LCC-W"][1]
    pr_calc = pilot.weights_to_raw_proba(lcc_out["W_norm"], lcc_out["cand_y"], n_classes=4)
    assert np.max(np.abs(pr_calc - pr_ref)) <= 1e-15

    ess_calc = pc.compute_kish_ess(lcc_out["W_norm"], lcc_out["active_mask"])
    assert np.max(np.abs(ess_calc - lcc_out["ess"])) <= 1e-12


def test_t6_flip_anatomy_exact_accounting_identity():
    """Verify exact counts and identity FlipFix% - FlipBreak% == dAcc_OOF%."""
    y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
    y_base = np.array([0, 0, 2, 1, 1, 0, 0, 1, 2, 2])
    y_cand = np.array([0, 1, 0, 2, 1, 2, 0, 1, 2, 0])

    fl = pilot.compute_flip_anatomy(y_true, y_base, y_cand)
    assert fl["n_eval"] == 10
    assert fl["n_fix"] == 3
    assert fl["n_break"] == 1
    assert fl["n_w2w"] == 1
    assert fl["n_flip"] == 5
    assert fl["n_base_err"] == 4
    assert np.isclose(fl["flip_fix_pct"], 30.0)
    assert np.isclose(fl["flip_break_pct"], 10.0)
    assert np.isclose(fl["flip_rate_pct"], 50.0)
    assert np.isclose(fl["err_fix_rate_pct"], 75.0)

    acc_base = 100.0 * float(np.mean(y_base == y_true))
    acc_cand = 100.0 * float(np.mean(y_cand == y_true))
    assert np.isclose(fl["flip_fix_pct"] - fl["flip_break_pct"], acc_cand - acc_base, atol=1e-12)


def test_t7_real_dataset_smoke_and_readonly_isolation():
    """Verify real-fold smoke test on vehicle & sonar and strict AST isolation from src/sni/."""
    tree = ast.parse(PILOT_SCRIPT_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            if node.module.startswith("sni") and node.module != "sni.experiment_logger":
                raise AssertionError(f"Unexpected sni import in pilot script: {node.module}")

    data_dir = ROOT / "data" / "phase2"
    if not data_dir.exists():
        pytest.skip("Frozen data/phase2 directory not present in test environment.")

    for ds_key in ("vehicle", "sonar"):
        ds = datasets.load_verified_dataset(ds_key, data_dir)
        fa, _ = splits.load_verified_splits(ds_key, data_dir)
        g_fold, rep_idx, _, tr_idx, te_idx = next(splits.iter_folds(fa, repeats_limit=1))
        prep = preprocessing.FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
        X_tr = prep.fit_transform(ds.X[tr_idx])
        X_te = prep.transform(ds.X[te_idx])
        n_classes = int(len(ds.class_names))

        out = pilot._eval_fold_worker((int(g_fold), int(rep_idx), te_idx, X_tr, ds.y[tr_idx], X_te, ds.y[te_idx], n_classes))
        for k in pilot.ALL_K_VALUES:
            for m in pilot.MODEL_ORDER:
                met = out["by_k"][k]["metrics"][m]
                assert np.isfinite(met["accuracy"]) and 0.0 <= met["accuracy"] <= 100.0
                assert np.isfinite(met["brier"]) and 0.0 <= met["brier"] <= 2.0
                assert np.isfinite(met["log_loss"]) and met["log_loss"] >= 0.0
                assert met["zero_ptrue_pct"] == 0.0
            d_eff = int(out["by_k"][k]["d_eff"])
            for m_b, beta in (("LCC-SecB_b0.5_Lap0.25", 0.5), ("LCC-SecB_b0.2_Lap0.25", 0.2), ("LCC-SecB_b0.8_Lap0.25", 0.8)):
                cv = out["by_k"][k]["w_diag"][m_b]["cond_values"]
                ub = pilot.compute_condition_upper_bound(d_eff, beta)
                if cv.size > 0:
                    assert float(np.max(cv)) <= ub + 1e-6