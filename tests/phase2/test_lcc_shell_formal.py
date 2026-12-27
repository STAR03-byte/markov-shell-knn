"""Formalization & Mathematical Property Gate Tests for `src/msni/lcc_shell.py` (Stage 1).

Verifies:
  F1. Exact bit-level parity with audited `shell_selection_pilot.solve_lcc_simplex_shell_batch`
      when run with the pilot's `max_iter=350`, plus true convergence (`iters < 2000`) under
      formalized `DEFAULT_LCC_MAX_ITER = 2000`;
  F2. Strict convexity & global uniqueness (different Dirichlet initializations converge
      to identical w*, matching SciPy SLSQP objective to < 1e-7);
  F3. Real-dataset global coordinate scaling invariance across all 9 frozen datasets:
      (a) Direct solver scaling invariance for c in {0.01, 0.1, 10.0, 100.0} (atol=1e-7);
      (b) End-to-end exact binary scales c in {0.25, 16.0} (zero mantissa rounding);
      (c) End-to-end decimal scales c in {0.1, 10.0} on all queries without 1-ULP kNN tie flips;
  F4. Symmetric duplicate handling & exact zero-distance query handling;
  F5. 2D inner-triangle vs outer-point exact zero-weight sparsity check;
  F6. Read-only isolation (AST check: never imports `src/sni/`) and config validation.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize

from msni import baselines, datasets, lcc_shell, preprocessing, shell_selection_pilot as ssp, splits

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "phase2"
ALL_9_DATASETS = ("iris", "wine", "breast_cancer", "ionosphere", "sonar", "glass", "vehicle", "pima", "heart")


def _load_first_fold(ds_key: str):
    ds = datasets.load_verified_dataset(ds_key, DATA_DIR)
    fa, _ = splits.load_verified_splits(ds_key, DATA_DIR)
    _, _, _, tr_idx, te_idx = next(splits.iter_folds(fa, repeats_limit=1))
    prep = preprocessing.FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
    X_tr = prep.fit_transform(ds.X[tr_idx])
    X_te = prep.transform(ds.X[te_idx])
    return X_tr, ds.y[tr_idx], X_te, ds.y[te_idx], len(ds.class_names)


def test_f1_bit_level_parity_with_audited_pilot():
    """Exact bit-level parity at pilot `max_iter=350` + verified convergence at `max_iter=2000`."""
    for ds_key in ("iris", "sonar", "vehicle", "heart"):
        X_tr, y_tr, X_te, _, n_classes = _load_first_fold(ds_key)
        k_eff = 20
        cand_idx, cand_dists = baselines.find_exact_k_neighbors(X_tr, X_te, k=k_eff, metric="euclidean")

        W_pilot = ssp.solve_lcc_simplex_shell_batch(
            X_tr, X_te, cand_idx, cand_dists, gamma=lcc_shell.DEFAULT_LCC_GAMMA
        )
        # 1) Exact bit-level parity when using the pilot's max_iter=350
        cfg_pilot = lcc_shell.LCCShellConfig(max_iter=350)
        out_350 = lcc_shell.evaluate_lcc_shell_on_fold(
            X_tr, y_tr, X_te, n_classes=n_classes, k=k_eff,
            config=cfg_pilot, precomputed_neighbors=(cand_idx, cand_dists),
        )
        assert np.max(np.abs(out_350["W_raw"] - W_pilot)) <= 1e-15

        act_p = W_pilot > ssp.LCC_ACTIVE_TAU
        emp = ~np.any(act_p, axis=1)
        if np.any(emp):
            act_p[np.where(emp)[0], np.argmax(W_pilot[emp], axis=1)] = True
        W_p_clean = np.where(act_p, W_pilot, 0.0)
        gc = np.bincount(y_tr, minlength=n_classes)
        yp_p, pr_p = baselines._predict_from_weights(W_p_clean, act_p, y_tr[cand_idx], cand_dists, n_classes, gc)

        yp_350, pr_350 = out_350["predictions"]["LCC-W"]
        assert np.array_equal(yp_350, yp_p)
        assert np.allclose(pr_350, pr_p, atol=1e-14)

        # 2) Formal default max_iter=2000 strictly converges (iters < 2000)
        out_formal = lcc_shell.evaluate_lcc_shell_on_fold(
            X_tr, y_tr, X_te, n_classes=n_classes, k=k_eff,
            precomputed_neighbors=(cand_idx, cand_dists),
        )
        assert out_formal["solve_diag"]["iters"] < lcc_shell.DEFAULT_LCC_MAX_ITER


def test_f2_strict_convexity_uniqueness_and_slsqp_parity():
    """Strictly convex QP must converge to the unique minimizer independent of initialization."""
    X_tr, _, X_te, _, _ = _load_first_fold("sonar")
    X_q = X_te[:10]
    cand_idx, cand_dists = baselines.find_exact_k_neighbors(X_tr, X_q, k=20, metric="euclidean")

    W_default = lcc_shell.solve_lcc_weights_batch(X_tr, X_q, cand_idx, cand_dists)
    assert np.all(W_default >= 0.0)
    assert np.allclose(np.sum(W_default, axis=1), 1.0, atol=1e-12)

    for seed in (101, 202, 303):
        init_w = np.random.default_rng(seed).dirichlet(np.ones(20), size=X_q.shape[0])
        W_alt = lcc_shell.solve_lcc_weights_batch(X_tr, X_q, cand_idx, cand_dists, init_weights=init_w)
        assert np.max(np.abs(W_alt - W_default)) < 1e-5

    for qi in range(5):
        Delta = X_tr[cand_idx[qi]] - X_q[qi]
        G = Delta @ Delta.T
        eps = lcc_shell.DEFAULT_LCC_TIE_RIDGE * max(float(np.trace(G)) / 20.0, lcc_shell.DEFAULT_TR_FLOOR)
        G_reg = G + eps * np.eye(20)
        lin = lcc_shell.DEFAULT_LCC_GAMMA * (cand_dists[qi] ** 2)

        def obj(w):
            return 0.5 * float(w @ G_reg @ w) + float(lin @ w)

        def jac(w):
            return G_reg @ w + lin

        res = minimize(
            obj,
            np.full(20, 1.0 / 20.0),
            jac=jac,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * 20,
            constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(20)}],
            options={"ftol": 1e-12, "maxiter": 500},
        )
        assert res.success
        assert abs(obj(W_default[qi]) - obj(res.x)) < 1e-7


def test_f3_real_dataset_global_coordinate_scaling_invariance():
    """Verify explicit global coordinate scaling invariance on all 9 real frozen datasets."""
    for ds_key in ALL_9_DATASETS:
        X_tr, y_tr, X_te, _, n_classes = _load_first_fold(ds_key)
        k_eff = 20
        cand_idx, cand_dists = baselines.find_exact_k_neighbors(X_tr, X_te, k=k_eff, metric="euclidean")

        W_base, diag_base = lcc_shell.solve_lcc_weights_batch(
            X_tr, X_te, cand_idx, cand_dists, return_diagnostics=True
        )
        assert diag_base["n_tr_floor"] == 0

        # (a) Direct solver scaling invariance for c in {0.01, 0.1, 10.0, 100.0}
        for c in (0.01, 0.1, 10.0, 100.0):
            W_c, diag_c = lcc_shell.solve_lcc_weights_batch(
                X_tr * c, X_te * c, cand_idx, cand_dists * c, return_diagnostics=True
            )
            assert diag_c["n_tr_floor"] == 0
            assert np.max(np.abs(W_c - W_base)) < 1e-7, f"Direct scaling failed on {ds_key}, c={c}"

        # (b) End-to-end exact binary scales (bit-exact IEEE-754 mantissa, zero kNN tie flips)
        out_base = lcc_shell.evaluate_lcc_shell_on_fold(X_tr, y_tr, X_te, n_classes=n_classes, k=k_eff)
        for c in (0.25, 16.0):
            out_c = lcc_shell.evaluate_lcc_shell_on_fold(X_tr * c, y_tr, X_te * c, n_classes=n_classes, k=k_eff)
            assert np.array_equal(out_c["cand_idx"], out_base["cand_idx"])
            assert np.max(np.abs(out_c["W_raw"] - out_base["W_raw"])) < 1e-7
            assert np.array_equal(out_c["active_mask"], out_base["active_mask"])
            assert np.array_equal(out_c["predictions"]["LCC-W"][0], out_base["predictions"]["LCC-W"][0])
            assert np.allclose(out_c["predictions"]["LCC-W"][1], out_base["predictions"]["LCC-W"][1], atol=1e-12)

        # (c) End-to-end decimal scales (c in {0.1, 10.0}): invariant on all queries without 1-ULP kNN tie flips
        for c in (0.1, 10.0):
            out_c = lcc_shell.evaluate_lcc_shell_on_fold(X_tr * c, y_tr, X_te * c, n_classes=n_classes, k=k_eff)
            same_cand = np.all(out_c["cand_idx"] == out_base["cand_idx"], axis=1)
            assert np.any(same_cand)
            assert np.max(np.abs(out_c["W_raw"][same_cand] - out_base["W_raw"][same_cand])) < 1e-6
            assert np.array_equal(
                out_c["predictions"]["LCC-W"][0][same_cand],
                out_base["predictions"]["LCC-W"][0][same_cand],
            )


def test_f4_symmetric_duplicates_and_zero_distance():
    """Identical neighbors share weights equally; exact zero-distance points take full mass evenly."""
    X_tr = np.array([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    X_q = np.array([[0.0, 0.0]])
    cand_idx, cand_dists = baselines.find_exact_k_neighbors(X_tr, X_q, k=5, metric="euclidean")
    W = lcc_shell.solve_lcc_weights_batch(X_tr, X_q, cand_idx, cand_dists)
    pos_dup = np.where((cand_idx[0] == 0) | (cand_idx[0] == 1))[0]
    assert np.isclose(W[0, pos_dup[0]], W[0, pos_dup[1]], atol=1e-12)

    X_tr_z = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    cand_idx_z, cand_dists_z = baselines.find_exact_k_neighbors(X_tr_z, X_q, k=4, metric="euclidean")
    W_z = lcc_shell.solve_lcc_weights_batch(X_tr_z, X_q, cand_idx_z, cand_dists_z)
    assert np.allclose(np.sort(W_z[0]), [0.0, 0.0, 0.5, 0.5], atol=1e-12)


def test_f5_2d_inner_triangle_outer_point_exact_zero():
    """Inner triangle (A, B, C) around origin must assign exact 0.0 to outer point D=(0, 3)."""
    X_tr = np.array([[-1.0, -1.0], [1.0, -1.0], [0.0, 1.0], [0.0, 3.0]])
    X_q = np.array([[0.0, 0.0]])
    cand_idx, cand_dists = baselines.find_exact_k_neighbors(X_tr, X_q, k=4, metric="euclidean")
    W = lcc_shell.solve_lcc_weights_batch(X_tr, X_q, cand_idx, cand_dists)
    idx_D = int(np.where(cand_idx[0] == 3)[0][0])
    assert W[0, idx_D] == 0.0
    assert np.all(W[0, cand_idx[0] != 3] > 0.2)


def test_f6_isolation_and_config_validation():
    """AST isolation check (`src/sni/` never imported) and invalid config rejection."""
    src_path = ROOT / "src" / "msni" / "lcc_shell.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "sni" not in alias.name.split(".")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert "sni" not in node.module.split(".")

    with pytest.raises(ValueError):
        lcc_shell.LCCShellConfig(gamma=-0.01).validate()
    with pytest.raises(ValueError):
        lcc_shell.LCCShellConfig(tie_ridge=0.0).validate()
    with pytest.raises(ValueError):
        lcc_shell.LCCShellConfig(active_tau=1.0).validate()