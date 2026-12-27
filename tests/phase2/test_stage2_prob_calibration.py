"""Unit & Property Gate Tests for Stage 2 Probability Smoothing & ECE (`src/msni/prob_calibration.py`)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from msni import datasets, lcc_shell, preprocessing, prob_calibration as pc, splits

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "phase2"


def test_c1_kish_ess_identities():
    w = np.array([
        [0.25, 0.25, 0.25, 0.25],
        [1.0, 0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0, 0.0],
        [2.0, 2.0, 0.0, 0.0],
    ])
    act = w > 0.0
    ess = pc.compute_kish_ess(w, act)
    assert np.allclose(ess, [4.0, 1.0, 2.0, 2.0], atol=1e-12)


def test_c2_laplace_order_preserving_and_no_zeros():
    rng = np.random.default_rng(42)
    raw = rng.dirichlet([0.3, 0.3, 0.3], size=50)
    raw[0] = [1.0, 0.0, 0.0]
    raw[1] = [0.0, 1.0, 0.0]
    ne = np.full(50, 4.0)

    for method, alpha in (("laplace", 1.0), ("laplace", 2.0), ("laplace_1pc", 0.0)):
        ps = pc.smooth_probabilities(raw, ne, method=method, alpha=alpha)
        assert np.all(ps > 0.0)
        assert np.allclose(np.sum(ps, axis=1), 1.0, atol=1e-12)
        assert np.array_equal(np.argmax(ps, axis=1), np.argmax(raw, axis=1))


def test_c3_prior_smoothing_closed_form():
    raw = np.array([[1.0, 0.0], [0.25, 0.75]])
    ne = np.array([4.0, 4.0])
    prior = np.array([0.65, 0.35])
    ps = pc.smooth_probabilities(raw, ne, method="prior", alpha=1.0, class_prior=prior)
    expected = np.array([
        [(4.0 * 1.0 + 0.65) / 5.0, (0.0 + 0.35) / 5.0],
        [(4.0 * 0.25 + 0.65) / 5.0, (4.0 * 0.75 + 0.35) / 5.0],
    ])
    assert np.allclose(ps, expected, atol=1e-14)
    assert np.all(ps > 0.0)


def test_c4_ece_analytical_cases():
    y_t = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 0])
    y_p = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 1])  # 8/10 = 0.8
    P = np.zeros((10, 2))
    for i in range(10):
        P[i, y_p[i]] = 0.8
        P[i, 1 - y_p[i]] = 0.2
    assert np.isclose(pc.compute_ece(y_t, y_p, P, n_bins=10), 0.0, atol=1e-12)

    y_t2 = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    y_p2 = np.array([0, 0, 0, 1, 1, 1, 1, 0, 0, 0])  # exact 5/10 = 0.5
    P2 = np.zeros((10, 2))
    for i in range(10):
        P2[i, y_p2[i]] = 0.9
        P2[i, 1 - y_p2[i]] = 0.1
    assert np.isclose(pc.compute_ece(y_t2, y_p2, P2, n_bins=10), 0.4, atol=1e-12)


def test_c5_real_fold_integration_and_isolation():
    src_path = ROOT / "src" / "msni" / "prob_calibration.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "sni" not in alias.name.split(".")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert "sni" not in node.module.split(".")

    for ds_key in ("iris", "pima"):
        ds = datasets.load_verified_dataset(ds_key, DATA_DIR)
        fa, _ = splits.load_verified_splits(ds_key, DATA_DIR)
        _, _, _, tr, te = next(splits.iter_folds(fa, repeats_limit=1))
        prep = preprocessing.FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
        X_tr, X_te = prep.fit_transform(ds.X[tr]), prep.transform(ds.X[te])
        y_tr, y_te = ds.y[tr], ds.y[te]
        nc = len(ds.class_names)
        gc = np.bincount(y_tr, minlength=nc)
        prior = pc.compute_training_prior(y_tr, nc)

        out = lcc_shell.evaluate_lcc_shell_on_fold(X_tr, y_tr, X_te, n_classes=nc, k=20)
        yp_raw, pr_raw = out["predictions"]["LCC-W"]
        pr_lap = pc.smooth_probabilities(pr_raw, out["ess"], method="laplace", alpha=1.0)
        yp_lap = pc.predict_from_smoothed_proba(pr_lap, gc, out["active_mask"], out["cand_y"], out["cand_dists"])
        assert np.array_equal(yp_lap, yp_raw)
        assert pc.compute_zero_ptrue_rate(y_te, pr_lap) == 0.0

        pr_pri = pc.smooth_probabilities(pr_raw, out["ess"], method="prior", alpha=1.0, class_prior=prior)
        yp_pri = pc.predict_from_smoothed_proba(pr_pri, gc, out["active_mask"], out["cand_y"], out["cand_dists"])
        assert pc.compute_zero_ptrue_rate(y_te, pr_pri) == 0.0
        ece_pri = pc.compute_ece(y_te, yp_pri, pr_pri, n_bins=10)
        assert 0.0 <= ece_pri <= 1.0