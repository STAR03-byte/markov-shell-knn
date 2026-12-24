"""Step 2.3 (v0.4 Final): Mandatory 10-Gate Unit & Integration Test Suite
for src/msni/geom_shield.py.

Covers all 10 mandated gates in docs/step_2_3_protocol_v0.4.md Section 5.2.
"""

from __future__ import annotations

import ast
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
DATA_DIR = ROOT / "data" / "phase2"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from msni import baselines, datasets, geom_shield as gs, preprocessing, splits


def test_gate1_2d_analytical_geometry_hand_calculated() -> None:
    """Gate 1: Hand-calculated 2D geometry covering obtuse (GG+RNG blocked),
    acute-inside-lune (GG kept, RNG blocked), exact right angle on Gabriel sphere
    (GG kept under strict open ball), and collinear midpoint (both blocked)."""
    q = np.array([[0.0, 0.0]], dtype=np.float64)
    X_tr = np.array(
        [
            [1.0, 0.0],    # 0: m1 (1-NN, always survives)
            [2.0, 0.0],    # 1: collinear (GG & RNG blocked by 0)
            [1.0, 1.0],    # 2: exact right angle (on Gabriel sphere: GG kept, RNG blocked)
            [0.7, -1.0],   # 3: acute inside RNG lune (lower half-plane: GG kept, RNG blocked)
            [1.4, 0.4],    # 4: obtuse inside Gabriel ball (GG & RNG blocked by 0)
            [-1.5, 0.0],   # 5: opposite side, unblocked (GG & RNG kept)
        ],
        dtype=np.float64,
    )
    cand_idx, _ = baselines.find_exact_k_neighbors(X_tr, q, k=6, metric="euclidean")
    gg_mask, rng_mask = gs.extract_gabriel_and_rng_masks(X_tr, q, cand_idx)

    gg_surv = set(cand_idx[0, gg_mask[0]].tolist())
    rng_surv = set(cand_idx[0, rng_mask[0]].tolist())

    assert gg_surv == {0, 2, 3, 5}, f"Unexpected GG survivors: {gg_surv}"
    assert rng_surv == {0, 5}, f"Unexpected RNG survivors: {rng_surv}"


def test_gate2_local_topk_exact_equivalence_property1() -> None:
    """Gate 2: Verify Property 1 — scanning only S_0 \\ {x_j} is 100% bit-for-bit
    equivalent to scanning the full training set D_tr \\ {x_j} for query-incident
    edges (x_q, x_j), including exact distance ties on the K-th boundary."""
    rng = np.random.default_rng(202623)

    for d in (2, 5, 15, 40):
        X_tr = rng.uniform(0.0, 1.0, size=(80, d))
        X_q = rng.uniform(0.0, 1.0, size=(20, d))
        for k in (5, 10, 20):
            cand_idx, _ = baselines.find_exact_k_neighbors(X_tr, X_q, k=k, metric="euclidean")
            gg_loc, rng_loc = gs.extract_gabriel_and_rng_masks(X_tr, X_q, cand_idx)
            gg_full, rng_full = gs.extract_gabriel_and_rng_masks_full_train(X_tr, X_q, cand_idx)
            assert np.array_equal(gg_loc, gg_full), f"GG mismatch at d={d}, K={k}"
            assert np.array_equal(rng_loc, rng_full), f"RNG mismatch at d={d}, K={k}"

    q = np.array([[0.0, 0.0]], dtype=np.float64)
    angles = np.linspace(0.0, 2.0 * np.pi, 10, endpoint=False)
    ring_r2 = np.column_stack([2.0 * np.cos(angles), 2.0 * np.sin(angles)])
    inner = np.array([[0.8, 0.0], [0.0, 0.9], [-0.7, -0.2]], dtype=np.float64)
    X_tie = np.vstack([inner, ring_r2])
    cand_idx, _ = baselines.find_exact_k_neighbors(X_tie, q, k=6, metric="euclidean")
    gg_loc, rng_loc = gs.extract_gabriel_and_rng_masks(X_tie, q, cand_idx)
    gg_full, rng_full = gs.extract_gabriel_and_rng_masks_full_train(X_tie, q, cand_idx)
    assert np.array_equal(gg_loc, gg_full)
    assert np.array_equal(rng_loc, rng_full)


def test_gate3_nesting_1nn_survival_and_duplicate_zero_dist_safety() -> None:
    """Gate 3: Verify Properties 2, 3, and 4 — strict nesting N_RNG <= N_GG <= S_0,
    all 1-NNs always survive & non-empty, duplicate training points and zero-distance
    query coincidences never mutually annihilate."""
    rng = np.random.default_rng(999)
    X_tr = rng.normal(size=(60, 6))
    X_q = rng.normal(size=(25, 6))
    cand_idx, _ = baselines.find_exact_k_neighbors(X_tr, X_q, k=15, metric="euclidean")
    gg_mask, rng_mask = gs.extract_gabriel_and_rng_masks(X_tr, X_q, cand_idx)

    assert np.all(gg_mask | (~rng_mask))
    assert np.all(gg_mask[:, 0])
    assert np.all(rng_mask[:, 0])
    assert np.all(np.sum(rng_mask, axis=1) >= 1)

    q = np.array([[0.0, 0.0]], dtype=np.float64)
    X_dup = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 2.0],
            [0.0, 2.0],
            [2.0, 0.0],
        ],
        dtype=np.float64,
    )
    c_dup, _ = baselines.find_exact_k_neighbors(X_dup, q, k=5, metric="euclidean")
    gg_d, rng_d = gs.extract_gabriel_and_rng_masks(X_dup, q, c_dup)
    assert set(c_dup[0, gg_d[0]].tolist()) == {0, 1, 2, 3}
    assert set(c_dup[0, rng_d[0]].tolist()) == {0, 1, 2, 3}

    X_zero = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float64,
    )
    c_z, _ = baselines.find_exact_k_neighbors(X_zero, q, k=4, metric="euclidean")
    gg_z, rng_z = gs.extract_gabriel_and_rng_masks(X_zero, q, c_z)
    assert np.all(gg_z[0])
    assert np.all(rng_z[0])


def test_gate4_no_pruning_exact_degeneration_identities() -> None:
    """Gate 4: When |N_GG| == |N_RNG| == K_eff (no pruning), GG/RNG-kNN == kNN,
    GG/RNG-SNI-Multi == SNI-Multi, GG/RNG-SNI-Set == SNI-Set (atol=1e-12)."""
    X_tr = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    y_tr = np.array([0, 1, 0, 1, 2, 2], dtype=np.int64)
    X_q = np.array([[0.0, 0.0, 0.0], [0.05, -0.04, 0.02]], dtype=np.float64)

    res = gs.evaluate_geom_shield_on_fold(X_tr, y_tr, X_q, n_classes=3, k=6)
    assert np.all(res.gg_mask)
    assert np.all(res.rng_mask)
    assert np.all(res.sample_diag["no_pruning_gg"] == 1.0)
    assert np.all(res.sample_diag["no_pruning_rng"] == 1.0)

    for geo in ("GG", "RNG"):
        assert np.array_equal(res.predictions[f"{geo}-kNN"][0], res.predictions["kNN"][0])
        assert np.allclose(res.predictions[f"{geo}-kNN"][1], res.predictions["kNN"][1], atol=1e-12)
        assert np.array_equal(res.predictions[f"{geo}-SNI-Multi"][0], res.predictions["SNI-Multi"][0])
        assert np.allclose(res.predictions[f"{geo}-SNI-Multi"][1], res.predictions["SNI-Multi"][1], atol=1e-12)
        assert np.array_equal(res.predictions[f"{geo}-SNI-Set"][0], res.predictions["SNI-Set"][0])
        assert np.allclose(res.predictions[f"{geo}-SNI-Set"][1], res.predictions["SNI-Set"][1], atol=1e-12)
        assert np.array_equal(res.predictions[f"SizeMatched-kNN({geo})"][0], res.predictions["kNN"][0])
        assert np.allclose(res.predictions[f"SizeMatched-kNN({geo})"][1], res.predictions["kNN"][1], atol=1e-12)


def test_gate5_scalar_vs_vectorized_exact_equivalence() -> None:
    """Gate 5: Vectorized batch mask extraction matches explicit triple-loop scalar
    reference bit-for-bit on synthetic data and frozen iris/sonar/heart fold 0."""
    rng = np.random.default_rng(777)
    X_tr = rng.uniform(0.0, 1.0, size=(50, 8))
    X_q = rng.uniform(0.0, 1.0, size=(15, 8))
    c_idx, _ = baselines.find_exact_k_neighbors(X_tr, X_q, k=20, metric="euclidean")
    gg_v, rng_v = gs.extract_gabriel_and_rng_masks(X_tr, X_q, c_idx)
    gg_s, rng_s = gs.extract_gabriel_and_rng_masks_scalar(X_tr, X_q, c_idx)
    assert np.array_equal(gg_v, gg_s)
    assert np.array_equal(rng_v, rng_s)

    for ds_key in ("iris", "sonar", "heart"):
        ds = datasets.load_verified_dataset(ds_key, DATA_DIR)
        fa, _ = splits.load_verified_splits(ds_key, DATA_DIR)
        _, _, _, tr_idx, te_idx = next(splits.iter_folds(fa, repeats_limit=1))
        prep = preprocessing.FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
        X_tr_r = prep.fit_transform(ds.X[tr_idx])
        X_te_r = prep.transform(ds.X[te_idx])
        ci, _ = baselines.find_exact_k_neighbors(X_tr_r, X_te_r, k=20, metric="euclidean")
        gg_v, rng_v = gs.extract_gabriel_and_rng_masks(X_tr_r, X_te_r, ci)
        gg_s, rng_s = gs.extract_gabriel_and_rng_masks_scalar(X_tr_r, X_te_r, ci)
        assert np.array_equal(gg_v, gg_s), f"GG scalar/vec mismatch on {ds_key}"
        assert np.array_equal(rng_v, rng_s), f"RNG scalar/vec mismatch on {ds_key}"


def test_gate6_squared_distance_tolerance_boundary_and_scale_audit() -> None:
    """Gate 6: Verify eps_geo = 1e-12 boundary behavior on exact Gabriel sphere and
    RNG lune boundaries across perturbations {-1e-8, -1e-11, -1e-14, 0, +1e-14, +1e-8},
    plus cross-scale audit on frozen iris/sonar fold 0."""
    q = np.array([[0.0, 0.0]], dtype=np.float64)
    m_pt = np.array([1.0, 0.0], dtype=np.float64)

    for delta_d2, expect_gg_blocked in (
        (-1e-8, True),
        (-1e-11, True),
        (-1e-14, False),
        (0.0, False),
        (1e-14, False),
        (1e-8, False),
    ):
        dx = -delta_d2 / 2.0
        j_pt = np.array([1.0 + dx, 1.0], dtype=np.float64)
        X_tr = np.vstack([m_pt, j_pt])
        c_idx = np.array([[0, 1]], dtype=np.int64)
        gg_m, _ = gs.extract_gabriel_and_rng_masks(X_tr, q, c_idx, eps_geo=gs.DEFAULT_GEO_EPS)
        assert (not bool(gg_m[0, 1])) == expect_gg_blocked, f"GG boundary fail at delta_d2={delta_d2}"

    for delta_d2, expect_rng_blocked in (
        (-1e-8, True),
        (-1e-11, True),
        (-1e-14, False),
        (0.0, False),
        (1e-14, False),
        (1e-8, False),
    ):
        r2 = 1.0 - delta_d2
        x = (r2 + 0.5) / 2.0
        y = float(np.sqrt(r2 - x * x))
        j_pt = np.array([x, y], dtype=np.float64)
        X_tr = np.vstack([m_pt, j_pt])
        c_idx = np.array([[0, 1]], dtype=np.int64)
        _, rng_m = gs.extract_gabriel_and_rng_masks(X_tr, q, c_idx, eps_geo=gs.DEFAULT_GEO_EPS)
        assert (not bool(rng_m[0, 1])) == expect_rng_blocked, f"RNG boundary fail at delta_d2={delta_d2}"

    for ds_key in ("iris", "sonar"):
        ds = datasets.load_verified_dataset(ds_key, DATA_DIR)
        fa, _ = splits.load_verified_splits(ds_key, DATA_DIR)
        _, _, _, tr_idx, te_idx = next(splits.iter_folds(fa, repeats_limit=1))
        prep = preprocessing.FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
        X_tr_r = prep.fit_transform(ds.X[tr_idx])
        X_te_r = prep.transform(ds.X[te_idx])
        ci, _ = baselines.find_exact_k_neighbors(X_tr_r, X_te_r, k=30, metric="euclidean")
        audit = gs.audit_squared_distance_scale(X_tr_r, X_te_r, ci, eps_geo=gs.DEFAULT_GEO_EPS)
        assert audit["n_triples"] > 0
        assert np.isfinite(audit["min_pos_dq2"]) and audit["min_pos_dq2"] > 0.0
        assert audit["max_dq2"] >= audit["min_pos_dq2"]
        assert 0.0 <= audit["gg_near_boundary_pct"] <= 100.0
        assert 0.0 <= audit["rng_near_boundary_pct"] <= 100.0


def test_gate7_sizematched_zero_leakage_keff_and_collapse_vs_agree1nn() -> None:
    """Gate 7: Verify SizeMatched-kNN exact size matching, zero label leakage,
    K_eff denominator when K > n_train, and explicit separation of CollapseTo1NN%
    vs Agree_1NN%."""
    X_tr = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.2],
            [-1.3, 0.0],
            [2.0, 0.0],
        ],
        dtype=np.float64,
    )
    y_tr = np.array([0, 0, 0, 1], dtype=np.int64)
    X_q = np.array([[0.0, 0.0]], dtype=np.float64)

    res = gs.evaluate_geom_shield_on_fold(X_tr, y_tr, X_q, n_classes=2, k=10)
    assert res.k_eff == 4
    assert res.sample_diag["n_gg"][0] == 3.0
    assert np.isclose(res.sample_diag["rho_gg"][0], 3.0 / 4.0)
    assert res.sample_diag["no_pruning_gg"][0] == 0.0
    assert res.sample_diag["collapse_1nn_gg"][0] == 0.0
    assert res.sample_diag["gg_agree_1nn_knn"][0] == 1.0
    assert res.sample_diag["gg_agree_1nn_multi"][0] == 1.0

    res_np = gs.evaluate_geom_shield_on_fold(X_tr[:3], y_tr[:3], X_q, n_classes=2, k=10)
    assert res_np.k_eff == 3
    assert res_np.sample_diag["no_pruning_gg"][0] == 1.0
    assert np.isclose(res_np.sample_diag["rho_gg"][0], 1.0)

    res_flip = gs.evaluate_geom_shield_on_fold(X_tr, 1 - y_tr, X_q, n_classes=2, k=10)
    assert np.array_equal(res.gg_mask, res_flip.gg_mask)
    assert np.array_equal(res.rng_mask, res_flip.rng_mask)

    X_sm = np.array([[1.0, 0.0], [2.0, 0.0], [0.0, 2.5]], dtype=np.float64)
    y_sm = np.array([0, 1, 0], dtype=np.int64)
    res_sm = gs.evaluate_geom_shield_on_fold(X_sm, y_sm, X_q, n_classes=2, k=3)
    assert res_sm.sample_diag["n_gg"][0] == 2.0
    assert np.allclose(res_sm.predictions["GG-kNN"][1][0], [1.0, 0.0])
    assert np.allclose(res_sm.predictions["SizeMatched-kNN(GG)"][1][0], [0.5, 0.5])


def test_gate8_frozen_shell_lower_bound_and_defensive_empty_shell_fallback() -> None:
    """Gate 8 (v0.4): Frozen non-strict shell lower bound (|S_slots| >= d_eff) +
    defensive empty-shell fallback coverage (not reachable in normal non-empty runs)."""
    X_tr = np.array(
        [
            [0.5, 0.7, 0.2],
            [0.5, 0.9, 0.1],
            [0.5, 0.8, 0.3],
        ],
        dtype=np.float64,
    )
    y_tr = np.array([0, 1, 1], dtype=np.int64)
    X_q = np.array([[0.5, 0.5, 0.5]], dtype=np.float64)

    res = gs.evaluate_geom_shield_on_fold(X_tr, y_tr, X_q, n_classes=2, k=3)
    d_eff = 3
    for gl in ("gg", "rng"):
        s_slots = int(res.sample_diag[f"{gl}_s_slots"][0])
        miss = int(res.sample_diag[f"{gl}_miss_sides"][0])
        assert s_slots >= d_eff
        assert s_slots + miss == 2 * d_eff
        assert s_slots == 4 and miss == 2
        assert res.sample_diag[f"{gl}_empty_shell"][0] == 0.0
        assert np.isfinite(res.sample_diag[f"{gl}_ess_multi"][0])
        assert np.isfinite(res.sample_diag[f"{gl}_max_share_multi"][0])

    # Defensive branch coverage (explicitly non-reachable in normal frozen runs)
    zero_slots = np.array([[0, 0, 0], [2, 1, 0]], dtype=np.int64)
    cand_y = np.array([[1, 0, 0], [0, 1, 1]], dtype=np.int64)
    cand_dists = np.array([[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]], dtype=np.float64)
    global_cc = np.array([10, 5], dtype=np.int64)

    for mode in ("multi", "set"):
        yp, pb, diag = gs.predict_and_diagnose_from_slot_counts(
            slot_counts=zero_slots,
            cand_y=cand_y,
            cand_dists=cand_dists,
            n_classes=2,
            global_class_counts=global_cc,
            d_eff=3,
            mode=mode,
        )
        assert bool(diag["empty_shell"][0]) is True
        assert int(yp[0]) == 1
        assert np.allclose(pb[0], [0.0, 1.0])
        assert np.isnan(diag["ess"][0])
        assert np.isnan(diag["max_vote_share"][0])
        assert int(diag["s_slots"][0]) + int(diag["miss_sides"][0]) == 6
        assert bool(diag["empty_shell"][1]) is False
        assert np.isfinite(diag["ess"][1]) and np.isfinite(diag["max_vote_share"][1])


def test_gate9_real_frozen_datasets_integration_smoke() -> None:
    """Gate 9: Integration smoke test on frozen iris, sonar, and heart fold 0."""
    for ds_key in ("iris", "sonar", "heart"):
        ds = datasets.load_verified_dataset(ds_key, DATA_DIR)
        fa, _ = splits.load_verified_splits(ds_key, DATA_DIR)
        _, _, _, tr_idx, te_idx = next(splits.iter_folds(fa, repeats_limit=1))
        prep = preprocessing.FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
        X_tr = prep.fit_transform(ds.X[tr_idx])
        X_te = prep.transform(ds.X[te_idx])
        y_tr = ds.y[tr_idx]
        n_classes = len(ds.class_names)

        res = gs.evaluate_geom_shield_on_fold(X_tr, y_tr, X_te, n_classes=n_classes, k=20)
        assert set(res.predictions.keys()) == set(gs.ALL_12_MODELS)

        for algo, (yp, pb) in res.predictions.items():
            assert yp.shape == (X_te.shape[0],), f"{ds_key}/{algo} pred shape error"
            assert pb.shape == (X_te.shape[0], n_classes), f"{ds_key}/{algo} proba shape error"
            assert np.all(np.isfinite(pb)), f"{ds_key}/{algo} non-finite proba"
            assert np.all(pb >= -1e-12) and np.all(pb <= 1.0 + 1e-12)
            assert np.allclose(np.sum(pb, axis=1), 1.0, atol=1e-12)

        d_eff = res.d_eff
        for gl in ("gg", "rng"):
            assert np.all(res.sample_diag[f"{gl}_s_slots"] >= d_eff)
            assert np.all(
                res.sample_diag[f"{gl}_s_slots"] + res.sample_diag[f"{gl}_miss_sides"] == 2 * d_eff
            )
            assert float(np.mean(res.sample_diag[f"{gl}_empty_shell"])) == 0.0
            assert np.all(np.isfinite(res.sample_diag[f"{gl}_ess_multi"]))
            assert np.all(np.isfinite(res.sample_diag[f"{gl}_max_share_multi"]))


def test_gate10_readonly_isolation_ast_audit() -> None:
    """Gate 10: Static AST audit confirming src/msni/geom_shield.py never imports
    src/sni/ and locks eps_geo = 1e-12 and shell tol = 0.0."""
    mod_path = ROOT / "src" / "msni" / "geom_shield.py"
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("sni"), f"Forbidden sni import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("sni"), f"Forbidden sni from-import: {mod}"

    assert gs.DEFAULT_GEO_EPS == 1e-12
    assert gs.DEFAULT_SHELL_TOL == 0.0