"""Verification tests for Small-Scale Shell-Selection Pilot (Candidate B: Joint-SNI & Candidate D1: LCC-Shell).

Checks:
1. Point-by-point exact slot-count, probability, and prediction parity of `JointSNI(lam=0.0)` vs
   frozen Step 2.1 `baselines.compute_shell_slots_by_index` & `SNI-Multi`;
2. Genuine selection change when `lam > 0` (outer fake direct neighbor filtered out in 2D hand case);
3. Discrete `diff == 0` TieSplit breaks 1-NN monopoly while preserving exact total slot mass;
4. Delaunay-lifted `LCC-Shell` exact geometric shielding (2D inner triangle shields all outer points
   with exact w_j == 0), scale invariance (multiplying coords by 10x leaves weights identical),
   symmetric discrete tie-splitting, and FISTA-vs-SLSQP QP optimality parity;
5. Real frozen dataset fold-0 exact lam=0 parity smoke test;
6. Read-only AST isolation gate (no `src/sni/` imports).
"""

from __future__ import annotations

import ast
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from msni import baselines, shell_selection_pilot as ssp


def test_gate1_joint_sni_lam0_exact_point_by_point_parity():
    rng = np.random.default_rng(2026)
    X_tr = rng.uniform(0.0, 1.0, size=(80, 10))
    y_tr = rng.integers(0, 3, size=80, dtype=np.int64)
    X_te = rng.uniform(0.0, 1.0, size=(25, 10))
    X_tr[:5, 0] = X_te[0, 0]

    for k in (5, 10, 20):
        ci, cd = baselines.find_exact_k_neighbors(X_tr, X_te, k=k, metric="euclidean")
        ref_slots, _ = baselines.compute_shell_slots_by_index(X_tr, X_te, ci)
        ref_preds, _ = baselines.evaluate_baselines_on_fold(
            X_tr, y_tr, X_te, n_classes=3, k=k, precomputed_neighbors=(ci, cd)
        )

        sw0, _ = ssp.compute_joint_shell_slots(X_tr, X_te, ci, cd, lam=0.0, tie_split=False)
        assert np.array_equal(sw0.astype(np.int64), ref_slots)

        out = ssp.evaluate_shell_selection_pilot_on_fold(X_tr, y_tr, X_te, n_classes=3, k=k)
        jm = out["models"]["JointSNI-Multi_lam0.00"]
        js = out["models"]["JointSNI-Set_lam0.00"]
        assert np.array_equal(jm.y_pred, ref_preds["SNI-Multi"][0])
        assert np.allclose(jm.proba, ref_preds["SNI-Multi"][1], rtol=0.0, atol=1e-15)
        assert np.array_equal(js.y_pred, ref_preds["SNI-Set"][0])
        assert np.allclose(js.proba, ref_preds["SNI-Set"][1], rtol=0.0, atol=1e-15)


def test_gate2_joint_sni_filters_far_fake_direct_neighbor():
    X_tr = np.array([
        [0.20, 0.00],
        [0.10, 5.00],
        [-0.30, 0.00],
    ], dtype=np.float64)
    X_q = np.array([[0.0, 0.0]], dtype=np.float64)
    ci, cd = baselines.find_exact_k_neighbors(X_tr, X_q, k=3, metric="euclidean")

    sw0, _ = ssp.compute_joint_shell_slots(X_tr, X_q, ci, cd, lam=0.0, tie_split=False)
    sw5, _ = ssp.compute_joint_shell_slots(X_tr, X_q, ci, cd, lam=0.5, tie_split=False)
    far_pos = int(np.where(ci[0] == 1)[0][0])
    near_pos = int(np.where(ci[0] == 0)[0][0])
    assert sw0[0, far_pos] == 1.0
    assert sw5[0, far_pos] == 0.0 and sw5[0, near_pos] >= 2.0


def test_gate3_tiesplit_breaks_discrete_1nn_monopoly_and_conserves_slots():
    X_tr = np.array([
        [0.0, 0.00],
        [0.0, 0.10],
        [0.0, 0.20],
        [1.0, 0.50],
    ], dtype=np.float64)
    X_q = np.array([[0.0, 0.05]], dtype=np.float64)
    ci, cd = baselines.find_exact_k_neighbors(X_tr, X_q, k=4, metric="euclidean")

    sw_orig, ms_orig = ssp.compute_joint_shell_slots(X_tr, X_q, ci, cd, lam=0.0, tie_split=False)
    sw_ts, ms_ts = ssp.compute_joint_shell_slots(X_tr, X_q, ci, cd, lam=0.0, tie_split=True)
    assert np.array_equal(ms_orig, ms_ts)
    assert np.isclose(np.sum(sw_ts[0]), np.sum(sw_orig[0]), atol=1e-12)
    assert sw_ts[0, 0] < sw_orig[0, 0]
    assert int(np.sum(sw_ts[0] > 0.0)) == 3


def test_gate4_lcc_shell_exact_shielding_scale_invariance_and_qp_optimality():
    X_tr = np.array([
        [-1.0, -1.0],
        [1.0, -1.0],
        [0.0, 1.0],
        [-3.0, -3.0],
        [3.0, -3.0],
        [0.0, 4.0],
    ], dtype=np.float64)
    X_q = np.array([[0.0, 0.0]], dtype=np.float64)
    ci, cd = baselines.find_exact_k_neighbors(X_tr, X_q, k=6, metric="euclidean")
    W1 = ssp.solve_lcc_simplex_shell_batch(X_tr, X_q, ci, cd, gamma=0.05)
    assert np.isclose(np.sum(W1[0, :3]), 1.0, atol=1e-6)
    assert np.all(W1[0, 3:] == 0.0)

    ci10, cd10 = baselines.find_exact_k_neighbors(X_tr * 10.0, X_q * 10.0, k=6, metric="euclidean")
    W10 = ssp.solve_lcc_simplex_shell_batch(X_tr * 10.0, X_q * 10.0, ci10, cd10, gamma=0.05)
    assert np.allclose(W1, W10, rtol=0.0, atol=1e-7)

    X_tie = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [3.0, 0.0]], dtype=np.float64)
    ci_t, cd_t = baselines.find_exact_k_neighbors(X_tie, X_q, k=4, metric="euclidean")
    Wt = ssp.solve_lcc_simplex_shell_batch(X_tie, X_q, ci_t, cd_t, gamma=0.05)
    assert np.allclose(Wt[0, :3], 1.0 / 3.0, atol=1e-6) and Wt[0, 3] == 0.0

    rng = np.random.default_rng(77)
    Xr = rng.uniform(size=(120, 30))
    Xqr = rng.uniform(size=(5, 30))
    cir, cdr = baselines.find_exact_k_neighbors(Xr, Xqr, k=20, metric="euclidean")
    Wf = ssp.solve_lcc_simplex_shell_batch(Xr, Xqr, cir, cdr, gamma=0.05)
    for q in range(5):
        D = Xr[cir[q]] - Xqr[q]
        G = D @ D.T
        G += (1e-4 * np.trace(G) / 20.0) * np.eye(20)
        lin = 0.05 * (cdr[q] ** 2)
        res = minimize(
            lambda w: 0.5 * float(w @ G @ w) + float(lin @ w),
            np.full(20, 1.0 / 20.0),
            jac=lambda w: G @ w + lin,
            bounds=[(0.0, 1.0)] * 20,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(20)},
            method="SLSQP",
            options={"ftol": 1e-12, "maxiter": 500},
        )
        obj_f = 0.5 * float(Wf[q] @ G @ Wf[q]) + float(lin @ Wf[q])
        obj_s = 0.5 * float(res.x @ G @ res.x) + float(lin @ res.x)
        assert abs(obj_f - obj_s) < 1e-5


def test_gate5_real_frozen_fold0_exact_lam0_parity():
    data_dir = ROOT / "data" / "phase2"
    if not (data_dir / "manifest.json").exists():
        pytest.skip("Local data/phase2/manifest.json not present")
    from msni import datasets, preprocessing, splits

    for ds_key in ssp.PILOT_DATASETS:
        ds = datasets.load_verified_dataset(ds_key, data_dir)
        fa, _ = splits.load_verified_splits(ds_key, data_dir)
        _, _, _, tr_i, te_i = next(splits.iter_folds(fa, repeats_limit=1))
        X_tr, X_te, _ = preprocessing.preprocess_fold(
            ds.X[tr_i], ds.X[te_i], norm_mode="minmax_01", drop_zero_variance=True
        )
        out = ssp.evaluate_shell_selection_pilot_on_fold(
            X_tr, ds.y[tr_i], X_te, n_classes=len(ds.class_names), k=10
        )
        assert np.array_equal(out["models"]["JointSNI-Multi_lam0.00"].y_pred, out["models"]["SNI-Multi"].y_pred)
        assert np.allclose(out["models"]["JointSNI-Multi_lam0.00"].proba, out["models"]["SNI-Multi"].proba, atol=1e-15)


def test_gate6_readonly_isolation_ast_gate():
    mod_path = Path(ssp.__file__).resolve()
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("sni")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("sni")