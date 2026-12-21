"""Unit & integration tests for Step 2.2C-Proto (v0.4 Final): Chained Sequential Attribute Filtering."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from msni import baselines, chained_filter as cf, datasets, metrics, preprocessing, splits


# ---------------------------------------------------------------------------
# Textbook Scalar Reference (for exact bit-for-bit parity checks)
# ---------------------------------------------------------------------------

def _scalar_reference_single(
    x_tr_cand: np.ndarray,
    x_q: np.ndarray,
    cand_idx: np.ndarray,
    cand_dists: np.ndarray,
    feature_order: np.ndarray,
    k_min: int,
    selector: str,
    tie_policy: str,
    schedule: str,
):
    k_eff, d_eff = x_tr_cand.shape
    active = list(range(k_eff))
    if k_eff <= k_min:
        return {
            "final_local": sorted(active),
            "stop_depth": 0,
            "early_stop": False,
            "step_r": [],
            "side_absent": 0,
            "ceiling_plateau": 0,
            "tie_expand": 0,
            "tie_skip": 0,
            "uni_miss": 0,
        }

    c_curve = cf.compute_dim_adaptive_curve(k_eff, k_min, d_eff)
    step_r = []
    side_absent = 0
    ceiling_plateau = 0
    tie_expand = 0
    tie_skip = 0
    uni_miss = 0
    stop_depth = 0

    for t in range(1, d_eff + 1):
        a_t = int(feature_order[t - 1])
        prev_size = len(active)
        if schedule == "fixed_half":
            m_t = max(k_min, (prev_size + 1) // 2)
        else:
            m_t = min(prev_size, int(c_curve[t - 1]))

        diffs = {p: float(x_tr_cand[p, a_t] - x_q[a_t]) for p in active}
        abs_d = {p: abs(diffs[p]) for p in active}

        def key_fn(p):
            return (abs_d[p], float(cand_dists[p]), int(cand_idx[p]))

        E = sorted([p for p in active if diffs[p] == 0.0], key=key_fn)
        L = sorted([p for p in active if diffs[p] < 0.0], key=key_fn)
        R = sorted([p for p in active if diffs[p] > 0.0], key=key_fn)

        if len(L) == 0 or len(R) == 0:
            side_absent += 1
        if m_t == prev_size:
            ceiling_plateau += 1

        if selector == "nearest_1d":
            ordered = sorted(active, key=key_fn)
            if tie_policy == "tie_cut":
                new_active = ordered[:m_t]
            else:
                delta_star = abs_d[ordered[m_t - 1]]
                new_active = [p for p in ordered if abs_d[p] <= delta_star]
                if len(new_active) > m_t:
                    tie_expand += 1
                if m_t < prev_size and len(new_active) == prev_size:
                    tie_skip += 1
        else:
            n_E = min(len(E), m_t)
            chosen = list(E[:n_E])
            q_t = m_t - n_E
            if q_t > 0 and min(len(L), len(R)) < (q_t + 1) // 2:
                uni_miss += 1
            li, ri = 0, 0
            while q_t >= 2 and li < len(L) and ri < len(R):
                chosen.append(L[li])
                chosen.append(R[ri])
                li += 1
                ri += 1
                q_t -= 2
            if q_t == 1 and li < len(L) and ri < len(R):
                if key_fn(L[li]) < key_fn(R[ri]):
                    chosen.append(L[li])
                    li += 1
                else:
                    chosen.append(R[ri])
                    ri += 1
                q_t = 0
            if q_t > 0:
                if li < len(L):
                    chosen.extend(L[li : li + q_t])
                else:
                    chosen.extend(R[ri : ri + q_t])
            new_active = chosen

        curr_size = len(new_active)
        step_r.append((prev_size - curr_size) / prev_size)
        active = new_active
        stop_depth = t
        if curr_size <= k_min:
            break

    return {
        "final_local": sorted(active),
        "stop_depth": stop_depth,
        "early_stop": bool(stop_depth < d_eff and len(active) <= k_min),
        "step_r": step_r,
        "side_absent": side_absent,
        "ceiling_plateau": ceiling_plateau,
        "tie_expand": tie_expand,
        "tie_skip": tie_skip,
        "uni_miss": uni_miss,
    }


# ---------------------------------------------------------------------------
# Gate 1: Strict Nesting & Index Validity
# ---------------------------------------------------------------------------

def test_gate1_strict_nesting_and_index_validity():
    rng = np.random.default_rng(7)
    X_tr = rng.uniform(0.0, 1.0, size=(40, 8))
    y_tr = rng.integers(0, 3, size=40)
    X_te = rng.uniform(0.0, 1.0, size=(12, 8))
    order = np.arange(8)

    for selector, tie_policy, schedule in cf.VALID_CONFIGS:
        res = cf.run_chained_filter_fold(
            X_tr, y_tr, X_te, n_classes=3, k=20, k_min=3,
            feature_order=order, selector=selector, tie_policy=tie_policy,
            schedule=schedule, return_trace=True,
        )
        assert res.trace_masks is not None
        assert len(res.trace_masks) >= 2
        for t in range(1, len(res.trace_masks)):
            prev_m = res.trace_masks[t - 1]
            curr_m = res.trace_masks[t]
            assert np.all(prev_m | ~curr_m), "Nesting invariant S_t subseteq S_{t-1} violated!"
        assert np.all(res.final_sizes >= 3)
        assert np.all(res.final_sizes <= 20)
        assert np.allclose(res.retention_ratios, res.final_sizes / 20.0, atol=1e-12)
        for i in range(X_te.shape[0]):
            final_idx = res.cand_idx[i, res.active_mask[i]]
            assert len(set(final_idx.tolist())) == int(res.final_sizes[i])


# ---------------------------------------------------------------------------
# Gate 2: Hand-Calculated Exact Verification (incl. [0, 1, 1, 1], m=2 TieSkip)
# ---------------------------------------------------------------------------

def test_gate2_hand_calculated_nearest_1d_tie_cut_and_tie_keep():
    X_tr = np.array([
        [0.0, 0.0],
        [1.0, 0.1],
        [-1.0, 0.2],
        [1.0, 0.3],
    ], dtype=np.float64)
    y_tr = np.array([0, 1, 1, 0], dtype=np.int64)
    X_q = np.array([[0.0, 0.0]], dtype=np.float64)

    res_cut = cf.run_chained_filter_fold(
        X_tr, y_tr, X_q, n_classes=2, k=4, k_min=2,
        feature_order=[0, 1], selector="nearest_1d", tie_policy="tie_cut",
        schedule="fixed_half",
    )
    assert sorted(res_cut.cand_idx[0, res_cut.active_mask[0]].tolist()) == [0, 1]
    assert int(res_cut.stop_depths[0]) == 1
    assert bool(res_cut.early_stop[0]) is True
    assert res_cut.tie_expand_steps is None and res_cut.tie_skip_steps is None

    # Deltas on feature 0 are [0, 1, 1, 1] with m_1 = 2 -> delta* = 1.0 covers all 4 points!
    res_keep = cf.run_chained_filter_fold(
        X_tr, y_tr, X_q, n_classes=2, k=4, k_min=2,
        feature_order=[0, 1], selector="nearest_1d", tie_policy="tie_keep",
        schedule="fixed_half",
    )
    assert sorted(res_keep.cand_idx[0, res_keep.active_mask[0]].tolist()) == [0, 1]
    assert int(res_keep.stop_depths[0]) == 2
    assert bool(res_keep.early_stop[0]) is False
    assert int(res_keep.tie_expand_steps[0]) == 1
    assert int(res_keep.tie_skip_steps[0]) == 1
    assert int(res_keep.ceiling_plateau_steps[0]) == 0
    assert np.allclose(res_keep.step_shrink_rates[0], [0.0, 0.5], atol=1e-12)


def test_gate2_hand_calculated_bilateral_balanced_all_branches():
    X_tr = np.array([
        [-0.2, 0.0],
        [0.2, 0.1],
        [0.0, 0.5],
        [-0.4, 0.0],
        [0.3, 0.0],
        [-0.6, 0.0],
    ], dtype=np.float64)
    y_tr = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
    X_q = np.array([[0.0, 0.0]], dtype=np.float64)

    res = cf.run_chained_filter_fold(
        X_tr, y_tr, X_q, n_classes=2, k=6, k_min=4,
        feature_order=[0, 1], selector="bilateral_balanced", tie_policy="tie_cut",
        schedule="fixed_half",
    )
    assert sorted(res.cand_idx[0, res.active_mask[0]].tolist()) == [0, 1, 2, 4]
    assert int(res.uni_miss_steps[0]) == 0
    assert int(res.side_absent_steps[0]) == 0

    res_odd = cf.run_chained_filter_fold(
        X_tr[:4], y_tr[:4], X_q, n_classes=2, k=4, k_min=2,
        feature_order=[0, 1], selector="bilateral_balanced", tie_policy="tie_cut",
        schedule="fixed_half",
    )
    assert sorted(res_odd.cand_idx[0, res_odd.active_mask[0]].tolist()) == [0, 2]
    assert int(res_odd.uni_miss_steps[0]) == 0


# ---------------------------------------------------------------------------
# Gate 3: Defensive Error Raising on Illegal Configurations
# ---------------------------------------------------------------------------

def test_gate3_illegal_configs_raise_value_error():
    X_tr = np.zeros((10, 4))
    y_tr = np.zeros(10, dtype=np.int64)
    X_q = np.zeros((2, 4))

    with pytest.raises(ValueError, match="Forbidden configuration"):
        cf.run_chained_filter_fold(
            X_tr, y_tr, X_q, n_classes=2, k=5, k_min=3,
            feature_order=[0, 1, 2, 3], selector="bilateral_balanced",
            tie_policy="tie_keep", schedule="fixed_half",
        )
    with pytest.raises(ValueError):
        cf.validate_chained_config("unknown", "tie_cut", "fixed_half", 5, 3)
    with pytest.raises(ValueError):
        cf.validate_chained_config("nearest_1d", "tie_cut", "fixed_half", 5, 0)
    with pytest.raises(ValueError):
        cf.validate_chained_config("nearest_1d", "tie_cut", "fixed_half", 0, 3)
    with pytest.raises(ValueError):
        cf.validate_feature_order([0, 1, 1, 3], d_eff=4)
    with pytest.raises(ValueError):
        cf.validate_feature_order([0, 1, 2], d_eff=4)


# ---------------------------------------------------------------------------
# Gate 4: dim_adaptive Anchor, Absolute Curve Under tie_keep, CeilingPlateau Separation
# ---------------------------------------------------------------------------

def test_gate4_dim_adaptive_anchor_absolute_curve_and_plateau_separation():
    for d_eff in [4, 8, 9, 13, 18, 30, 33, 60]:
        for k, k_min in cf.K_KMIN_GRID:
            curve = cf.compute_dim_adaptive_curve(k, k_min, d_eff)
            assert curve.shape == (d_eff,)
            assert int(curve[-1]) == k_min
            assert np.all(np.diff(curve) <= 0)

    curve_60 = cf.compute_dim_adaptive_curve(5, 3, 60)
    assert int(curve_60[0]) == 5

    X_tr = np.array([
        [0.0, 0.1, 0.1, 0.1],
        [0.0, 0.2, 0.2, 0.2],
        [0.0, 0.3, 0.3, 0.3],
        [0.0, 0.4, 0.4, 0.4],
        [0.0, 0.5, 0.5, 0.5],
        [0.0, 0.6, 0.6, 0.6],
    ], dtype=np.float64)
    y_tr = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    X_q = np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float64)

    curve_4 = cf.compute_dim_adaptive_curve(6, 2, 4)
    assert curve_4.tolist() == [5, 4, 3, 2]

    res = cf.run_chained_filter_fold(
        X_tr, y_tr, X_q, n_classes=2, k=6, k_min=2,
        feature_order=[0, 1, 2, 3], selector="nearest_1d", tie_policy="tie_keep",
        schedule="dim_adaptive", return_trace=True,
    )
    sizes_trace = [int(m.sum()) for m in res.trace_masks]
    assert sizes_trace == [6, 6, 4, 3, 2]
    assert int(res.tie_skip_steps[0]) == 1
    assert int(res.ceiling_plateau_steps[0]) == 0


# ---------------------------------------------------------------------------
# Gate 5: Dual Unilateral Missingness Diagnostics (SideAbsent vs UniMissStep)
# ---------------------------------------------------------------------------

def test_gate5_side_absent_vs_uni_miss_step():
    # Case A: |E| >= m_t and |L| = 0 -> SideAbsent = 1, q_t = max(0, m_t - |E|) = 0 -> UniMissStep = 0
    X_tr_a = np.array([
        [0.0, 0.1],
        [0.0, 0.2],
        [0.0, 0.3],
        [0.5, 0.4],
    ], dtype=np.float64)
    y_tr_a = np.array([0, 0, 1, 1], dtype=np.int64)
    X_q = np.array([[0.0, 0.0]], dtype=np.float64)

    res_a = cf.run_chained_filter_fold(
        X_tr_a, y_tr_a, X_q, n_classes=2, k=4, k_min=2,
        feature_order=[0, 1], selector="bilateral_balanced", tie_policy="tie_cut",
        schedule="fixed_half",
    )
    assert int(res_a.stop_depths[0]) == 1
    assert int(res_a.side_absent_steps[0]) == 1
    assert int(res_a.uni_miss_steps[0]) == 0

    # Case B: |E| = 0, |L| = 1, |R| = 5, m_1 = 4 -> SideAbsent = 0, yet L exhausted -> UniMissStep = 1
    X_tr_b = np.array([
        [-0.1, 0.0],
        [0.1, 0.0],
        [0.2, 0.0],
        [0.3, 0.0],
        [0.4, 0.0],
        [0.5, 0.0],
    ], dtype=np.float64)
    y_tr_b = np.array([0, 1, 1, 1, 0, 0], dtype=np.int64)
    res_b = cf.run_chained_filter_fold(
        X_tr_b, y_tr_b, X_q, n_classes=2, k=6, k_min=4,
        feature_order=[0, 1], selector="bilateral_balanced", tie_policy="tie_cut",
        schedule="fixed_half",
    )
    assert int(res_b.stop_depths[0]) == 1
    assert int(res_b.side_absent_steps[0]) == 0
    assert int(res_b.uni_miss_steps[0]) == 1
    assert sorted(res_b.cand_idx[0, res_b.active_mask[0]].tolist()) == [0, 1, 2, 3]


# ---------------------------------------------------------------------------
# Gate 6: Degeneracy, SizeMatched-kNN, Paired Repeat Delta & Sensitivity Identities
# ---------------------------------------------------------------------------

def test_gate6_degeneracy_size_matched_and_paired_metrics():
    # Programmatic zero-test-label signature check
    assert "y_test" not in inspect.signature(cf.predict_size_matched_knn).parameters
    assert "y_test" not in inspect.signature(cf.run_chained_filter_fold).parameters

    rng = np.random.default_rng(42)
    X_tr = rng.uniform(0.0, 1.0, size=(30, 6))
    y_tr = rng.integers(0, 3, size=30)
    X_te = rng.uniform(0.0, 1.0, size=(10, 6))

    # 1) K <= k_min -> T=0, exact parity with frozen kNN(K=5)
    base_preds, _ = baselines.evaluate_baselines_on_fold(
        X_tr, y_tr, X_te, n_classes=3, k=5, distance_metric="euclidean", include_dw_knn=False
    )
    res_deg = cf.run_chained_filter_fold(
        X_tr, y_tr, X_te, n_classes=3, k=5, k_min=5,
        feature_order=np.arange(6), selector="nearest_1d", tie_policy="tie_cut",
        schedule="fixed_half",
    )
    assert np.all(res_deg.stop_depths == 0)
    assert np.array_equal(res_deg.y_pred, base_preds["kNN"][0])
    assert np.allclose(res_deg.proba, base_preds["kNN"][1], atol=1e-12)
    assert np.array_equal(res_deg.size_matched_y_pred, base_preds["kNN"][0])
    assert np.allclose(res_deg.size_matched_proba, base_preds["kNN"][1], atol=1e-12)

    # 2) Constant |S_final| == 3 -> SizeMatched-kNN exact parity with frozen kNN(K=3)
    base_k3, _ = baselines.evaluate_baselines_on_fold(
        X_tr, y_tr, X_te, n_classes=3, k=3, distance_metric="euclidean", include_dw_knn=False
    )
    res_m3 = cf.run_chained_filter_fold(
        X_tr, y_tr, X_te, n_classes=3, k=20, k_min=3,
        feature_order=np.arange(6), selector="nearest_1d", tie_policy="tie_cut",
        schedule="fixed_half",
    )
    assert np.all(res_m3.final_sizes == 3)
    assert np.array_equal(res_m3.size_matched_y_pred, base_k3["kNN"][0])
    assert np.allclose(res_m3.size_matched_proba, base_k3["kNN"][1], atol=1e-12)

    # 3) Repeat-paired delta statistics (Delta_r = A_r - B_r)
    a = np.array([0.80, 0.82, 0.84, 0.86, 0.88])
    b = np.array([0.78, 0.80, 0.82, 0.84, 0.86])
    delta_res = cf.compute_paired_repeat_delta(a, b)
    assert np.isclose(delta_res["delta_mean"], 0.02, atol=1e-12)
    assert np.isclose(delta_res["delta_std"], 0.0, atol=1e-12)

    # 4) Strictly paired Jaccard & Flip identity
    m0 = np.array([[True, True, False, False], [True, False, True, False]])
    m1 = np.array([[True, False, True, False], [True, False, True, False]])
    y0 = np.array([0, 1])
    y1 = np.array([1, 1])
    jacc, flips = cf.compute_fold_order_pair_arrays([m0, m1], [y0, y1])
    assert np.allclose(jacc, [[1.0 / 3.0, 1.0]], atol=1e-12)
    assert np.allclose(flips, [[1.0, 0.0]], atol=1e-12)
    summary = cf.summarize_order_sensitivity(jacc, flips, [0.80, 0.85])
    assert np.isclose(summary["jaccard_mean"], 2.0 / 3.0, atol=1e-12)
    assert np.isclose(summary["jaccard_min"], 1.0 / 3.0, atol=1e-12)
    assert np.isclose(summary["flip_mean"], 0.5, atol=1e-12)
    assert np.isclose(summary["flip_max"], 0.5, atol=1e-12)
    assert np.isclose(summary["acc_order_range"], 0.05, atol=1e-12)

    # 5) Five-number final size summary
    fs = cf.compute_final_size_summary([3, 3, 4, 5, 8])
    assert fs["min"] == 3.0 and fs["median"] == 4.0 and fs["max"] == 8.0


# ---------------------------------------------------------------------------
# Gate 7: Stable SHA-256 Sub-Seeds & Deduplicated 7 Feature Orders (incl. Iris d=4)
# ---------------------------------------------------------------------------

def test_gate7_sha256_seeds_and_unique_seven_orders():
    seeds = cf.verify_unique_dataset_seeds(cf.ALL_PROTO_DATASETS, base_seed=2026)
    assert len(seeds) == 9
    assert len(set(seeds.values())) == 9
    assert cf.derive_dataset_seed("Iris") == cf.derive_dataset_seed("  iris  ")

    for name, d_eff in [("iris", 4), ("pima", 8), ("wine", 13), ("ionosphere", 33), ("sonar", 60)]:
        orders1 = cf.generate_unique_feature_orders(name, d_eff, base_seed=2026)
        orders2 = cf.generate_unique_feature_orders(name, d_eff, base_seed=2026)
        assert tuple(orders1.keys()) == cf.ORDER_NAMES
        unique_tuples = {tuple(v.tolist()) for v in orders1.values()}
        assert len(unique_tuples) == 7
        assert tuple(orders1["orig"].tolist()) == tuple(range(d_eff))
        assert tuple(orders1["rev"].tolist()) == tuple(range(d_eff - 1, -1, -1))
        for k_ord in cf.ORDER_NAMES:
            assert np.array_equal(orders1[k_ord], orders2[k_ord])

    with pytest.raises(ValueError):
        cf.generate_unique_feature_orders("tiny", d_eff=3)


# ---------------------------------------------------------------------------
# Gate 8: Vectorized-vs-Scalar Exhaustive Parity, Isolation & Heart Lock
# ---------------------------------------------------------------------------

def test_gate8_vectorized_matches_scalar_reference_all_configs():
    rng = np.random.default_rng(202604)
    for k, k_min in [(5, 3), (10, 3), (10, 5), (20, 5)]:
        for d_eff in [4, 13]:
            X_tr = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=(30, d_eff))
            X_tr[:, 0] = rng.normal(size=30)
            y_tr = rng.integers(0, 3, size=30)
            X_te = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=(12, d_eff))
            X_te[:, 0] = rng.normal(size=12)
            cand_idx, cand_dists = baselines.find_exact_k_neighbors(X_tr, X_te, k=k, metric="euclidean")
            perm_cols = rng.permutation(k)
            shuf_idx = cand_idx[:, perm_cols]
            shuf_dists = cand_dists[:, perm_cols]
            feat_order = rng.permutation(d_eff)

            for selector, tie_policy, schedule in cf.VALID_CONFIGS:
                res = cf.run_chained_filter_fold(
                    X_tr, y_tr, X_te, n_classes=3, k=k, k_min=k_min,
                    feature_order=feat_order, selector=selector,
                    tie_policy=tie_policy, schedule=schedule,
                    precomputed_neighbors=(shuf_idx, shuf_dists),
                )
                for i in range(X_te.shape[0]):
                    ref = _scalar_reference_single(
                        X_tr[shuf_idx[i]], X_te[i], shuf_idx[i], shuf_dists[i],
                        feat_order, k_min, selector, tie_policy, schedule,
                    )
                    vec_local = sorted(np.where(res.active_mask[i])[0].tolist())
                    assert vec_local == ref["final_local"]
                    assert int(res.stop_depths[i]) == ref["stop_depth"]
                    assert bool(res.early_stop[i]) == ref["early_stop"]
                    assert int(res.side_absent_steps[i]) == ref["side_absent"]
                    assert int(res.ceiling_plateau_steps[i]) == ref["ceiling_plateau"]
                    if selector == "nearest_1d" and tie_policy == "tie_keep":
                        assert int(res.tie_expand_steps[i]) == ref["tie_expand"]
                        assert int(res.tie_skip_steps[i]) == ref["tie_skip"]
                    if selector == "bilateral_balanced":
                        assert int(res.uni_miss_steps[i]) == ref["uni_miss"]
                    if ref["stop_depth"] > 0:
                        assert np.allclose(
                            res.step_shrink_rates[i, : ref["stop_depth"]],
                            ref["step_r"],
                            atol=1e-12,
                        )


def test_gate8_code_isolation_and_heart_boundary_lock():
    assert cf.HEART_BOUNDARY_CONFIG == {
        "dataset": "heart",
        "k": 20,
        "k_min": 5,
        "selector": "nearest_1d",
        "tie_policy": "tie_cut",
        "schedule": "fixed_half",
        "order_name": "orig",
    }
    assert len(cf.CORE_F2_DATASETS) == 8
    assert cf.HEART_BOUNDARY_DATASET not in cf.CORE_F2_DATASETS

    cf_path = Path(cf.__file__).resolve()
    tree = ast.parse(cf_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("sni"), "chained_filter must not import src/sni"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("sni"), "chained_filter must not import src/sni"


# ---------------------------------------------------------------------------
# Gate 9: Real Frozen Data Integration Smoke Test (Iris + Heart)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not (ROOT / "data" / "phase2" / "manifest.json").exists(),
    reason="Frozen phase2 data directory not found",
)
def test_gate9_real_frozen_iris_and_heart_smoke():
    data_dir = ROOT / "data" / "phase2"

    # Iris first fold smoke across all 6 valid configs
    ds_iris = datasets.load_verified_dataset("iris", data_dir)
    sp_iris, _ = splits.load_verified_splits("iris", data_dir)
    n_cls_iris = len(ds_iris.class_names)
    _, _, _, tr_idx, te_idx = next(splits.iter_folds(sp_iris, repeats_limit=1))
    X_tr, X_te, _ = preprocessing.preprocess_fold(
        ds_iris.X[tr_idx], ds_iris.X[te_idx], norm_mode="minmax_01", drop_zero_variance=True
    )
    y_tr, y_te = ds_iris.y[tr_idx], ds_iris.y[te_idx]
    orders_iris = cf.generate_unique_feature_orders("iris", X_tr.shape[1])

    for selector, tie_policy, schedule in cf.VALID_CONFIGS:
        res = cf.run_chained_filter_fold(
            X_tr, y_tr, X_te, n_classes=n_cls_iris, k=20, k_min=5,
            feature_order=orders_iris["orig"], selector=selector,
            tie_policy=tie_policy, schedule=schedule,
        )
        metrics.validate_probabilities(res.proba, X_te.shape[0], n_cls_iris)
        metrics.validate_probabilities(res.size_matched_proba, X_te.shape[0], n_cls_iris)
        m_ch = metrics.evaluate_predictions(y_te, res.y_pred, res.proba)
        m_sm = metrics.evaluate_predictions(y_te, res.size_matched_y_pred, res.size_matched_proba)
        assert 0.0 <= m_ch["accuracy"] <= 100.0 and 0.0 <= m_sm["accuracy"] <= 100.0

    # Heart single locked boundary config smoke
    ds_heart = datasets.load_verified_dataset("heart", data_dir)
    sp_heart, _ = splits.load_verified_splits("heart", data_dir)
    n_cls_heart = len(ds_heart.class_names)
    _, _, _, tr_h, te_h = next(splits.iter_folds(sp_heart, repeats_limit=1))
    Xh_tr, Xh_te, _ = preprocessing.preprocess_fold(
        ds_heart.X[tr_h], ds_heart.X[te_h], norm_mode="minmax_01", drop_zero_variance=True
    )
    cfg = cf.HEART_BOUNDARY_CONFIG
    res_h = cf.run_chained_filter_fold(
        Xh_tr, ds_heart.y[tr_h], Xh_te, n_classes=n_cls_heart,
        k=cfg["k"], k_min=cfg["k_min"],
        feature_order=np.arange(Xh_tr.shape[1]),
        selector=cfg["selector"], tie_policy=cfg["tie_policy"], schedule=cfg["schedule"],
    )
    assert np.all(res_h.final_sizes == cfg["k_min"])
    metrics.validate_probabilities(res_h.proba, Xh_te.shape[0], n_cls_heart)