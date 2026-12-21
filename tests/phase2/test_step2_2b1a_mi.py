"""Unit & integration tests for Step 2.2B-1A (v0.3 Final): Marginal MI & Native Slot-Weighted SNI."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from msni import baselines, datasets, feature_mi as fmi, metrics, preprocessing, splits


# ---------------------------------------------------------------------------
# Gate 1: Uniform Weights Exact Parity with Frozen Step 2.1 SNI-Multi
# ---------------------------------------------------------------------------

def test_gate1_uniform_weights_parity_synthetic_and_frozen():
    rng = np.random.default_rng(101)
    X_tr = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=(40, 8))
    y_tr = rng.integers(0, 3, size=40)
    X_te = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=(15, 8))

    for k in (5, 10, 20):
        cand_idx, cand_dists = baselines.find_exact_k_neighbors(X_tr, X_te, k=k, metric="euclidean")
        base_preds, _ = baselines.evaluate_baselines_on_fold(
            X_tr, y_tr, X_te, n_classes=3, k=k,
            distance_metric="euclidean", include_dw_knn=False,
            precomputed_neighbors=(cand_idx, cand_dists),
        )
        base_counts, _ = baselines.compute_shell_slots_by_index(X_tr, X_te, cand_idx)
        slots = fmi.extract_per_dim_slot_counts(X_tr, X_te, cand_idx, cand_dists)
        assert np.array_equal(slots.base_slot_counts, base_counts)

        w_unif = np.full(8, 1.0 / 8.0, dtype=np.float64)
        pred = fmi.predict_slot_weighted_sni(slots, y_tr, n_classes=3, feature_weights=w_unif)
        assert np.array_equal(pred.y_pred, base_preds["SNI-Multi"][0])
        assert np.allclose(pred.proba, base_preds["SNI-Multi"][1], atol=1e-12)
        assert not np.any(pred.zero_weight_fallback)

    # Real frozen datasets parity check
    data_dir = ROOT / "data" / "phase2"
    if (data_dir / "manifest.json").exists():
        for ds_key in ("iris", "wine", "ionosphere"):
            ds = datasets.load_verified_dataset(ds_key, data_dir)
            sp, _ = splits.load_verified_splits(ds_key, data_dir)
            n_cls = len(ds.class_names)
            _, _, _, tr_i, te_i = next(splits.iter_folds(sp, repeats_limit=1))
            X_tr_f, X_te_f, _ = preprocessing.preprocess_fold(
                ds.X[tr_i], ds.X[te_i], norm_mode="minmax_01", drop_zero_variance=True
            )
            y_tr_f = ds.y[tr_i]
            cand_idx, cand_dists = baselines.find_exact_k_neighbors(
                X_tr_f, X_te_f, k=20, metric="euclidean"
            )
            base_preds, _ = baselines.evaluate_baselines_on_fold(
                X_tr_f, y_tr_f, X_te_f, n_classes=n_cls, k=20,
                distance_metric="euclidean", include_dw_knn=False,
                precomputed_neighbors=(cand_idx, cand_dists),
            )
            slots = fmi.extract_per_dim_slot_counts(X_tr_f, X_te_f, cand_idx, cand_dists)
            w_u = np.full(X_tr_f.shape[1], 1.0 / float(X_tr_f.shape[1]), dtype=np.float64)
            pred = fmi.predict_slot_weighted_sni(slots, y_tr_f, n_classes=n_cls, feature_weights=w_u)
            metrics.validate_probabilities(pred.proba, X_te_f.shape[0], n_cls)
            assert np.array_equal(pred.y_pred, base_preds["SNI-Multi"][0])
            assert np.allclose(pred.proba, base_preds["SNI-Multi"][1], atol=1e-12)


# ---------------------------------------------------------------------------
# Gate 2: Hand-Calculated Slot Weighting (Double-Slot c=2 & Single-Slot c=1)
# ---------------------------------------------------------------------------

def test_gate2_hand_calculated_slot_weighting_reversal():
    # Query at [0.5, 0.5]:
    #   dim 0 (q=0.5): diffs=[0.0, -0.5, +0.5] -> idx 0 takes BOTH left & right (c_{0,0}=2)
    #   dim 1 (q=0.5): diffs=[-0.5, -0.1, +0.1] -> idx 1 left (c_{1,1}=1), idx 2 right (c_{2,1}=1)
    # Unweighted: cls0=2/4=0.5, cls1=2/4=0.5 -> tie broken by train freq (cls1=2 > cls0=1) => pred 1
    # w=[0.8, 0.2]: w_0=1.6 (cls0), w_1=0.2 (cls1), w_2=0.2 (cls1) => proba=[0.8, 0.2], pred=0
    # w=[0.2, 0.8]: w_0=0.4 (cls0), w_1=0.8 (cls1), w_2=0.8 (cls1) => proba=[0.2, 0.8], pred=1
    X_tr = np.array([
        [0.5, 0.0],
        [0.0, 0.4],
        [1.0, 0.6],
    ], dtype=np.float64)
    y_tr = np.array([0, 1, 1], dtype=np.int64)
    X_q = np.array([[0.5, 0.5]], dtype=np.float64)

    cand_idx, cand_dists = baselines.find_exact_k_neighbors(X_tr, X_q, k=3, metric="euclidean")
    slots = fmi.extract_per_dim_slot_counts(X_tr, X_q, cand_idx, cand_dists)

    p_unif = fmi.predict_slot_weighted_sni(slots, y_tr, n_classes=2, feature_weights=[0.5, 0.5])
    assert int(p_unif.y_pred[0]) == 1
    assert np.allclose(p_unif.proba[0], [0.5, 0.5], atol=1e-12)

    p_high0 = fmi.predict_slot_weighted_sni(slots, y_tr, n_classes=2, feature_weights=[0.8, 0.2])
    assert int(p_high0.y_pred[0]) == 0
    assert np.allclose(p_high0.proba[0], [0.8, 0.2], atol=1e-12)

    p_high1 = fmi.predict_slot_weighted_sni(slots, y_tr, n_classes=2, feature_weights=[0.2, 0.8])
    assert int(p_high1.y_pred[0]) == 1
    assert np.allclose(p_high1.proba[0], [0.2, 0.8], atol=1e-12)


# ---------------------------------------------------------------------------
# Gate 3: Zero-Leakage Signature & Tampered Test-Set Invariance Audit
# ---------------------------------------------------------------------------

def test_gate3_zero_leakage_signature_and_invariance():
    sig = inspect.signature(fmi.estimate_fold_mi)
    assert list(sig.parameters.keys()) == ["X_train", "y_train", "n_neighbors", "random_state"]
    assert "X_test" not in sig.parameters and "y_test" not in sig.parameters

    rng = np.random.default_rng(123)
    X_tr_raw = rng.normal(size=(80, 5))
    y_tr = (X_tr_raw[:, 0] > 0).astype(np.int64)
    X_te_a = rng.normal(size=(20, 5))
    X_te_b = np.full((20, 5), 1e6, dtype=np.float64)

    X_tr_a, _, _ = preprocessing.preprocess_fold(X_tr_raw, X_te_a, norm_mode="minmax_01", drop_zero_variance=True)
    X_tr_b, _, _ = preprocessing.preprocess_fold(X_tr_raw, X_te_b, norm_mode="minmax_01", drop_zero_variance=True)
    seed = fmi.derive_fold_seed("synthetic", 0, tag="mi")
    r1 = fmi.estimate_fold_mi(X_tr_a, y_tr, n_neighbors=3, random_state=seed)
    r2 = fmi.estimate_fold_mi(X_tr_b, y_tr, n_neighbors=3, random_state=seed)
    assert np.array_equal(r1.mi_raw, r2.mi_raw)
    assert np.array_equal(r1.weights, r2.weights)


# ---------------------------------------------------------------------------
# Gate 4: Locked Synthetic DGP Signal-Redundancy-Noise Separation & Stability
# ---------------------------------------------------------------------------

def test_gate4_synthetic_dgp_signal_redundancy_noise_and_stability():
    X, y = fmi.generate_synthetic_dgp()
    assert X.shape == (400, 4) and y.shape == (400,)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=fmi.SYNTHETIC_DGP_SEED)
    mi_mat = np.empty((5, 4), dtype=np.float64)
    for f_idx, (tr_idx, _) in enumerate(skf.split(X, y)):
        x_min = X[tr_idx].min(axis=0)
        x_max = X[tr_idx].max(axis=0)
        X_tr_scaled = (X[tr_idx] - x_min) / (x_max - x_min)
        res = fmi.estimate_fold_mi(
            X_tr_scaled, y[tr_idx], n_neighbors=3, random_state=fmi.SYNTHETIC_DGP_SEED + f_idx
        )
        mi_mat[f_idx] = res.mi_raw
        assert res.mi_raw[0] > res.mi_raw[1] > max(res.mi_raw[2], res.mi_raw[3])
        assert min(res.mi_raw[0], res.mi_raw[1]) - max(res.mi_raw[2], res.mi_raw[3]) > 0.08

    assert float(np.mean(mi_mat[:, 2])) < 0.06
    assert float(np.mean(mi_mat[:, 3])) < 0.06

    stab = fmi.compute_cross_fold_stability(mi_mat, include_top25=False)
    assert stab["spearman_mean"] >= 0.80
    assert stab["spearman_min"] >= 0.60


# ---------------------------------------------------------------------------
# Gate 5: Degenerate MI, Zero-Weight Shell Fallback, Empty Shell & ESS vs MaxVoteShare
# ---------------------------------------------------------------------------

def test_gate5_fallbacks_and_ess_vs_max_vote_share():
    # 1) All-zero MI -> uniform fallback
    w_fb, is_zero = fmi.normalize_mi_weights([0.0, 0.0, 0.0, 0.0])
    assert is_zero is True
    assert np.allclose(w_fb, [0.25, 0.25, 0.25, 0.25], atol=1e-12)

    # 2) Zero-weight active shell (Branch B) -> fallback to unweighted SNI-Multi, ESS_1_nonfallback == NaN
    slots_zb = fmi.PerDimShellSlots(
        cand_idx=np.array([[0, 1]], dtype=np.int64),
        cand_dists=np.array([[0.1, 0.2]], dtype=np.float64),
        has_left=np.array([[True, False]], dtype=bool),
        left_pos=np.array([[0, 0]], dtype=np.int64),
        has_right=np.array([[True, False]], dtype=bool),
        right_pos=np.array([[1, 0]], dtype=np.int64),
        base_slot_counts=np.array([[1, 1]], dtype=np.int64),
        s_slots=np.array([2], dtype=np.int64),
        s_uniq=np.array([2], dtype=np.int64),
        empty_shell=np.array([False], dtype=bool),
        d_eff=2,
    )
    pred_zb = fmi.predict_slot_weighted_sni(
        slots_zb, y_train=np.array([0, 1]), n_classes=2, feature_weights=[0.0, 1.0]
    )
    assert bool(pred_zb.zero_weight_fallback[0]) is True
    assert bool(pred_zb.empty_shell[0]) is False
    assert np.allclose(pred_zb.proba[0], [0.5, 0.5], atol=1e-12)
    assert np.isclose(pred_zb.ess_1[0], pred_zb.ess_0[0], atol=1e-12)
    assert np.isnan(pred_zb.ess_1_nonfallback[0])

    # 3) Empty shell (Branch C) -> fallback to 1-NN, ESS & MaxVoteShare all NaN
    slots_emp = fmi.PerDimShellSlots(
        cand_idx=np.array([[0, 1]], dtype=np.int64),
        cand_dists=np.array([[0.1, 0.2]], dtype=np.float64),
        has_left=np.array([[False, False]], dtype=bool),
        left_pos=np.array([[0, 0]], dtype=np.int64),
        has_right=np.array([[False, False]], dtype=bool),
        right_pos=np.array([[0, 0]], dtype=np.int64),
        base_slot_counts=np.array([[0, 0]], dtype=np.int64),
        s_slots=np.array([0], dtype=np.int64),
        s_uniq=np.array([0], dtype=np.int64),
        empty_shell=np.array([True], dtype=bool),
        d_eff=2,
    )
    pred_emp = fmi.predict_slot_weighted_sni(
        slots_emp, y_train=np.array([1, 0]), n_classes=2, feature_weights=[0.7, 0.3]
    )
    assert bool(pred_emp.empty_shell[0]) is True
    assert bool(pred_emp.zero_weight_fallback[0]) is False
    assert int(pred_emp.y_pred[0]) == 1
    assert np.allclose(pred_emp.proba[0], [0.0, 1.0], atol=1e-12)
    assert np.isnan(pred_emp.ess_0[0]) and np.isnan(pred_emp.ess_1[0])
    assert np.isnan(pred_emp.max_share_0[0]) and np.isnan(pred_emp.max_share_1[0])

    # 4) ESS vs MaxVoteShare distinction: [0.5, 0.5] vs [0.5, 0.1x5]
    w_a = np.array([[0.5, 0.5, 0.0, 0.0, 0.0, 0.0]])
    w_b = np.array([[0.5, 0.1, 0.1, 0.1, 0.1, 0.1]])
    ess_a, ms_a = fmi._compute_ess_and_max_share_from_weights(w_a, w_a > 0)
    ess_b, ms_b = fmi._compute_ess_and_max_share_from_weights(w_b, w_b > 0)
    assert np.isclose(ms_a[0], 0.50, atol=1e-12) and np.isclose(ms_b[0], 0.50, atol=1e-12)
    assert np.isclose(ess_a[0], 2.00, atol=1e-12)
    assert np.isclose(ess_b[0], 10.0 / 3.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Gate 6: Weight Concentration Metric Identities
# ---------------------------------------------------------------------------

def test_gate6_concentration_metric_identities():
    c_unif = fmi.compute_weight_concentration([0.25, 0.25, 0.25, 0.25])
    assert np.isclose(c_unif["enf"], 4.0, atol=1e-12)
    assert np.isclose(c_unif["enf_ratio"], 1.0, atol=1e-12)
    assert np.isclose(c_unif["max_weight_share"], 0.25, atol=1e-12)
    assert np.isclose(c_unif["zero_weight_feat_pct"], 0.0, atol=1e-12)
    assert np.isclose(c_unif["norm_entropy"], 1.0, atol=1e-12)
    assert np.isclose(c_unif["gini"], 0.0, atol=1e-12)

    c_one = fmi.compute_weight_concentration([1.0, 0.0, 0.0, 0.0])
    assert np.isclose(c_one["enf"], 1.0, atol=1e-12)
    assert np.isclose(c_one["max_weight_share"], 1.0, atol=1e-12)
    assert np.isclose(c_one["zero_weight_feat_pct"], 75.0, atol=1e-12)
    assert np.isclose(c_one["norm_entropy"], 0.0, atol=1e-12)
    assert np.isclose(c_one["gini"], 0.75, atol=1e-12)


# ---------------------------------------------------------------------------
# Gate 7: PermMI 4-State Classification, With-Replacement Trajectory & RandW
# ---------------------------------------------------------------------------

def test_gate7_perm_mi_four_states_trajectories_and_rand_w():
    # State 1: all_equal_degenerate (U_g == 0, no trajectory)
    p_eq = fmi.generate_perm_mi_controls([0.25, 0.25, 0.25, 0.25], seed=1)
    assert p_eq.perm_status == fmi.PERM_STATUS_ALL_EQUAL
    assert p_eq.u_max_theoretical == 0 and p_eq.n_unique == 0 and p_eq.weights_list == []
    assert fmi.sample_perm_mi_trajectory_indices(p_eq.n_unique, traj_seed=2) is None

    # State 2: exhaustive_finite_enum (Iris-like 4D with 1 tie: 4!/2! - 1 = 11 < 20)
    w_iris_tie = np.array([0.4, 0.4, 0.2, 0.0], dtype=np.float64)
    orig_t = tuple(w_iris_tie.tolist())
    p_exh = fmi.generate_perm_mi_controls(w_iris_tie, seed=3)
    assert p_exh.perm_status == fmi.PERM_STATUS_EXHAUSTIVE
    assert p_exh.u_max_theoretical == 11 and p_exh.n_unique == 11
    uniq_t = {tuple(x.tolist()) for x in p_exh.weights_list}
    assert len(uniq_t) == 11 and orig_t not in uniq_t
    # Verify deterministic sampling WITH replacement trajectory construction
    t_idx = fmi.sample_perm_mi_trajectory_indices(p_exh.n_unique, traj_seed=4, m_draws=20)
    assert t_idx is not None and t_idx.shape == (20,)
    assert np.all((t_idx >= 0) & (t_idx < 11))
    assert len(set(t_idx.tolist())) < 20

    # State 3a: small multiset universe (d=4 distinct, N_uniq=24 <= 120, U_max=23 >= 20)
    w_4d = np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float64)
    p_sm = fmi.generate_perm_mi_controls(w_4d, seed=5)
    assert p_sm.perm_status == fmi.PERM_STATUS_SAMPLED_20 and p_sm.n_unique == 20
    enf_orig = fmi.compute_weight_concentration(w_4d)["enf"]
    for wp in p_sm.weights_list:
        assert tuple(wp.tolist()) != tuple(w_4d.tolist())
        assert np.isclose(fmi.compute_weight_concentration(wp)["enf"], enf_orig, atol=1e-12)

    # State 3b: large universe (d=13 distinct, normal sampled_20_unique)
    w_13d, _ = fmi.normalize_mi_weights(np.arange(1, 14, dtype=np.float64))
    p_lg = fmi.generate_perm_mi_controls(w_13d, seed=6)
    assert p_lg.perm_status == fmi.PERM_STATUS_SAMPLED_20 and p_lg.n_unique == 20
    assert len({tuple(x.tolist()) for x in p_lg.weights_list}) == 20

    # State 4: sampling_capped_unique (injected tiny max_attempts)
    p_cap = fmi.generate_perm_mi_controls(w_13d, seed=7, max_attempts=3)
    assert p_cap.perm_status == fmi.PERM_STATUS_CAPPED
    assert 1 <= p_cap.n_unique <= 3

    # High-dim multiset with 59 zeros and 1 one (N_uniq=60 <= 120, finishes instantaneously!)
    w_sparse60 = np.zeros(60, dtype=np.float64)
    w_sparse60[0] = 1.0
    p_sp = fmi.generate_perm_mi_controls(w_sparse60, seed=8)
    assert p_sp.perm_status == fmi.PERM_STATUS_SAMPLED_20 and p_sp.n_unique == 20
    assert len({tuple(x.tolist()) for x in p_sp.weights_list}) == 20

    # RandW deterministic reproducibility
    rw1 = fmi.generate_rand_weights(10, seed=99, m_draws=20)
    rw2 = fmi.generate_rand_weights(10, seed=99, m_draws=20)
    assert rw1.shape == (20, 10)
    assert np.array_equal(rw1, rw2)
    assert np.allclose(rw1.sum(axis=1), 1.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Gate 8: Empirical Distribution Position, Sensitivity Consistency & k_effective Audit
# ---------------------------------------------------------------------------

def test_gate8_distribution_position_consistency_and_k_effective():
    # Higher-is-better (Accuracy)
    dp_hi = fmi.compute_empirical_distribution_position(80.0, [70.0, 75.0, 80.0, 85.0], higher_is_better=True)
    assert np.isclose(dp_hi["mi_beat_draw_rate_pct"], 50.0, atol=1e-12)
    assert np.isclose(dp_hi["mi_vs_ctrl_percentile"], 62.5, atol=1e-12)
    assert np.isclose(dp_hi["mi_vs_ctrl_zscore"], (80.0 - 77.5) / np.std([70, 75, 80, 85], ddof=1), atol=1e-12)

    # Lower-is-better (Brier / Log-Loss)
    dp_lo = fmi.compute_empirical_distribution_position(0.2, [0.3, 0.4, 0.5, 0.6], higher_is_better=False)
    assert np.isclose(dp_lo["mi_beat_draw_rate_pct"], 100.0, atol=1e-12)
    assert np.isclose(dp_lo["mi_vs_ctrl_percentile"], 100.0, atol=1e-12)
    assert dp_lo["mi_vs_ctrl_zscore"] < 0.0

    # Zero-variance draws -> ZScore == NaN
    dp_zero = fmi.compute_empirical_distribution_position(0.5, [0.5, 0.5, 0.5], higher_is_better=True)
    assert np.isnan(dp_zero["mi_vs_ctrl_zscore"])
    assert np.isclose(dp_zero["mi_vs_ctrl_percentile"], 50.0, atol=1e-12)

    # Non-degenerate sensitivity consistency -> inconclusive on significance or sign flip
    assert fmi.evaluate_perm_attribution_consistency(1.5, 0.01, 1.4, 0.02, n_valid_folds=48) == "consistent"
    assert fmi.evaluate_perm_attribution_consistency(1.5, 0.01, 0.8, 0.08, n_valid_folds=48) == "inconclusive"
    assert fmi.evaluate_perm_attribution_consistency(0.1, 0.50, -0.1, 0.50, n_valid_folds=48) == "inconclusive"
    assert fmi.evaluate_perm_attribution_consistency(1.5, 0.01, 1.5, 0.01, n_valid_folds=1) == "inconclusive"

    # Per-class k_effective clamping audit
    y_clamp = np.array([0] * 1 + [1] * 3 + [2] * 10, dtype=np.int64)
    audit = fmi.compute_per_class_k_effective(y_clamp, n_neighbors=3)
    assert audit["per_class_train_counts"] == {0: 1, 1: 3, 2: 10}
    assert audit["per_class_k_effective"] == {0: 0, 1: 2, 2: 3}
    assert audit["k_clamped_any"] is True
    assert audit["k_effective_min"] == 0
    assert audit["rare_class_locality_warning"] is True

    # Real frozen Glass first-fold locality warning check
    data_dir = ROOT / "data" / "phase2"
    if (data_dir / "manifest.json").exists():
        ds_glass = datasets.load_verified_dataset("glass", data_dir)
        sp_glass, _ = splits.load_verified_splits("glass", data_dir)
        _, _, _, tr_i, te_i = next(splits.iter_folds(sp_glass, repeats_limit=1))
        Xg_tr, _, _ = preprocessing.preprocess_fold(
            ds_glass.X[tr_i], ds_glass.X[te_i], norm_mode="minmax_01", drop_zero_variance=True
        )
        res_g = fmi.estimate_fold_mi(
            Xg_tr, ds_glass.y[tr_i], n_neighbors=3, random_state=fmi.derive_fold_seed("glass", 0)
        )
        assert res_g.rare_class_locality_warning is True
        assert res_g.k_over_min_class_pct > 20.0
        assert len(res_g.per_class_k_effective) == 6


# ---------------------------------------------------------------------------
# Gate 9: Seed Uniqueness & Read-Only Code Isolation Audit
# ---------------------------------------------------------------------------

def test_gate9_seed_uniqueness_and_code_isolation():
    seeds = fmi.verify_unique_fold_seeds(fmi.F2_DATASETS, n_folds=50)
    assert len(seeds) == 8 * 50 * 4
    assert len(set(seeds.values())) == 8 * 50 * 4

    assert "heart" not in fmi.F2_DATASETS
    assert len(fmi.F2_DATASETS) == 8

    mod_path = Path(fmi.__file__).resolve()
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("sni"), "feature_mi must not import src/sni"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("sni"), "feature_mi must not import src/sni"