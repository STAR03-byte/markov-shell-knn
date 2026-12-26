"""Unit & integration test suite for Step 2.4 (v0.6 Frozen + Implementation Notes).

Covers all 7 required verification gates:
1. Four-state partition (`BothOccupied / LeftOnlyMiss / RightOnlyMiss / TwoSidedMiss == 0`),
   `StrictTwoSidedEqualDim%`, and slot conservation `|S_slots| + MissSides == 2 * d_eff`;
2. Present-side full set, bounded outside `O_tau`, and strict `O_tau == empty` boundary hand checks:
   (a) all-empty `O_tau` -> all 4 metrics strictly NaN & `EmptyOtauCount` exact,
   (b) mixed empty & non-empty `O_tau` -> `ValidMajorityRate% + MajorityTie% == 100%` strictly on
       non-empty sets without empty sets diluting ratios,
   (c) non-empty but all-tie `O_tau` -> `ValidMajorityRate% == 0%`, `MajorityTie% == 100%`,
       `MajorityMatch% == NaN`;
3. Query-clustered primary aggregation anti-duplication (10-miss vs 1-miss query gets equal weight)
   and `QueryEmptyOtauCount` + non-empty query `ValidMajorityRate% + MajorityTie% == 100%`;
4. Strict zero-denominator protection for `r_dK`, `r_dIn`, `r_1D` (exact NaN, zero epsilon, exact
   `ZeroDenom_*%` counts);
5. Zero-leakage probe boundary (`D_tr \\ S_0` only), sign convention / Holm family verification,
   and safe NaN returns on constant / empty strata & partial Spearman;
6. Real frozen dataset integration smoke test (`iris`, `ionosphere`, `heart` fold 0);
7. Read-only code isolation AST gate (zero `src/sni/` or `geom_shield` imports, zero shell-filling
   algorithm functions).
"""

from __future__ import annotations

import ast
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from msni import baselines, missing_side_diag as msd


# ---------------------------------------------------------------------------
# Gate 1: Four-State Partition, StrictTwoSidedEqualDim% & Slot Conservation
# ---------------------------------------------------------------------------

def test_gate1_four_state_partition_and_slot_conservation():
    X_tr = np.array([
        [0.2, 0.6, 0.1],
        [0.6, 0.7, 0.2],
        [0.8, 0.9, 0.4],
        [0.0, 0.5, 0.5],
        [0.0, 0.4, 0.6],
        [0.0, 0.6, 0.4],
    ], dtype=np.float64)
    X_q = np.array([
        [0.5, 0.5, 0.5],
        [0.0, 0.5, 0.5],
    ], dtype=np.float64)

    cand_idx = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    cand_dists = np.array([
        [np.linalg.norm(X_tr[j] - X_q[0]) for j in [0, 1, 2]],
        [np.linalg.norm(X_tr[j] - X_q[1]) for j in [3, 4, 5]],
    ], dtype=np.float64)

    st = msd.extract_missing_side_structure(X_tr, X_q, cand_idx, cand_dists)
    ref_slots, ref_diag = baselines.compute_shell_slots_by_index(X_tr, X_q, cand_idx)

    assert np.array_equal(st.slot_counts, ref_slots)
    assert np.array_equal(st.s_slots, ref_diag["s_slots"])
    assert np.array_equal(st.miss_sides, ref_diag["miss_sides"])
    assert np.all(st.s_slots + st.miss_sides == 2 * st.d_eff)
    assert np.all(~st.two_sided_miss)

    assert st.both_occupied[0].tolist() == [True, False, False]
    assert st.left_only_miss[0].tolist() == [False, True, False]
    assert st.right_only_miss[0].tolist() == [False, False, True]
    assert st.m1_one_sided_dims[0] == 2
    assert st.s_slots[0] == 4 and st.miss_sides[0] == 2
    assert np.isclose(st.miss_side_pct[0], 100.0 * 2.0 / 6.0, atol=1e-12)

    assert st.both_occupied[1].tolist() == [True, True, True]
    assert st.strict_two_sided_equal[1].tolist() == [True, False, False]
    assert st.m1_one_sided_dims[1] == 0
    assert st.s_slots[1] == 6 and st.miss_sides[1] == 0

    summ = msd.summarize_missing_distribution(st)
    assert summ["two_sided_miss_dim_pct"] == 0.0
    assert np.isclose(summ["strict_two_sided_equal_dim_pct"], 100.0 / 6.0, atol=1e-12)
    assert np.isclose(summ["any_miss_sample_pct"], 50.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Gate 2: Present Side, Bounded Outside O_tau & Strict O_tau == empty Hand Checks
# ---------------------------------------------------------------------------

def test_gate2_counterfactual_probe_and_empty_otau_boundaries():
    p_empty = msd.evaluate_candidate_set_purity(np.array([], dtype=np.int64), y_q=1)
    assert p_empty["is_nonempty"] is False
    assert np.isnan(p_empty["all_cand_match"])
    assert np.isnan(p_empty["valid_majority"])
    assert np.isnan(p_empty["majority_tie"])
    assert np.isnan(p_empty["majority_match"])

    p_tie = msd.evaluate_candidate_set_purity(np.array([0, 1], dtype=np.int64), y_q=1)
    assert p_tie["is_nonempty"] is True
    assert p_tie["all_cand_match"] == 0.5
    assert p_tie["valid_majority"] == 0.0 and p_tie["majority_tie"] == 1.0
    assert np.isnan(p_tie["majority_match"])

    p_win = msd.evaluate_candidate_set_purity(np.array([1, 1, 0], dtype=np.int64), y_q=1)
    assert p_win["valid_majority"] == 1.0 and p_win["majority_tie"] == 0.0
    assert p_win["majority_match"] == 1.0

    # --- Case (a): All-empty O_tau ---
    X_tr_a = np.array([[1.0], [1.0], [-10.0]], dtype=np.float64)
    y_tr_a = np.array([0, 1, 1], dtype=np.int64)
    X_q_a = np.array([[0.0]], dtype=np.float64)
    y_q_a = np.array([1], dtype=np.int64)
    cand_idx_a, cand_dists_a = baselines.find_exact_k_neighbors(X_tr_a, X_q_a, k=2, metric="euclidean")
    st_a = msd.extract_missing_side_structure(X_tr_a, X_q_a, cand_idx_a, cand_dists_a)
    pr_a = msd.run_counterfactual_probe_fold(X_tr_a, y_tr_a, X_q_a, y_q_a, st_a, np.array([0], dtype=np.int64))
    ev_a = msd.aggregate_counterfactual_event_descriptive(pr_a["event_records"])
    qc_a = msd.aggregate_counterfactual_query_clustered(pr_a["query_records"])

    assert ev_a["n_local_only_events"] == 1 and ev_a["n_global_extreme_events"] == 0
    assert ev_a["outside_nearest_label_match_pct"] == 100.0
    assert ev_a["present_side_valid_majority_rate_pct"] == 0.0
    assert ev_a["present_side_majority_tie_pct"] == 100.0
    assert np.isnan(ev_a["present_side_majority_match_pct"])
    for tk in ("tau_1.5", "tau_2.0"):
        assert ev_a[f"{tk}_event_nonempty_otau_count"] == 0
        assert ev_a[f"{tk}_event_empty_otau_count"] == 1
        assert ev_a[f"{tk}_bounded_outside_avail_pct"] == 0.0
        assert np.isnan(ev_a[f"{tk}_bounded_outside_all_cand_match_pct"])
        assert np.isnan(ev_a[f"{tk}_bounded_outside_valid_majority_rate_pct"])
        assert np.isnan(ev_a[f"{tk}_bounded_outside_majority_tie_pct"])
        assert np.isnan(ev_a[f"{tk}_bounded_outside_majority_match_pct"])
        assert qc_a[f"{tk}_query_nonempty_otau_count"] == 0
        assert qc_a[f"{tk}_query_empty_otau_count"] == 1
        assert np.isnan(qc_a[f"{tk}_bounded_outside_all_cand_match_pct"])
        assert np.isnan(qc_a[f"{tk}_bounded_outside_valid_majority_rate_pct"])
        assert np.isnan(qc_a[f"{tk}_bounded_outside_majority_tie_pct"])
        assert np.isnan(qc_a[f"{tk}_bounded_outside_majority_match_pct"])

    # --- Case (b): Mixed empty & non-empty O_tau ---
    X_tr_b = np.array([
        [1.0], [1.0], [-1.8],
        [101.0], [101.0], [98.8], [98.7], [98.6],
    ], dtype=np.float64)
    y_tr_b = np.array([0, 0, 1, 0, 0, 1, 1, 0], dtype=np.int64)
    X_q_b = np.array([[0.0], [100.0]], dtype=np.float64)
    y_q_b = np.array([1, 1], dtype=np.int64)
    ci_b, cd_b = baselines.find_exact_k_neighbors(X_tr_b, X_q_b, k=2, metric="euclidean")
    st_b = msd.extract_missing_side_structure(X_tr_b, X_q_b, ci_b, cd_b)
    pr_b = msd.run_counterfactual_probe_fold(X_tr_b, y_tr_b, X_q_b, y_q_b, st_b, np.array([0, 0], dtype=np.int64))
    ev_b = msd.aggregate_counterfactual_event_descriptive(pr_b["event_records"])
    qc_b = msd.aggregate_counterfactual_query_clustered(pr_b["query_records"])

    assert ev_b["tau_1.5_event_nonempty_otau_count"] == 1
    assert ev_b["tau_1.5_event_empty_otau_count"] == 1
    assert np.isclose(ev_b["tau_1.5_bounded_outside_avail_pct"], 50.0, atol=1e-12)
    assert np.isclose(ev_b["tau_1.5_bounded_outside_valid_majority_rate_pct"], 100.0, atol=1e-12)
    assert np.isclose(ev_b["tau_1.5_bounded_outside_majority_tie_pct"], 0.0, atol=1e-12)
    assert np.isclose(ev_b["tau_1.5_bounded_outside_majority_match_pct"], 100.0, atol=1e-12)
    assert qc_b["tau_1.5_query_nonempty_otau_count"] == 1 and qc_b["tau_1.5_query_empty_otau_count"] == 1
    assert np.isclose(
        qc_b["tau_1.5_bounded_outside_valid_majority_rate_pct"] + qc_b["tau_1.5_bounded_outside_majority_tie_pct"],
        100.0,
        atol=1e-12,
    )

    # --- Case (c): Non-empty O_tau where ALL non-empty sets are ties ---
    X_tr_c = np.array([[1.0], [1.0], [-1.2], [-1.3]], dtype=np.float64)
    y_tr_c = np.array([0, 0, 0, 1], dtype=np.int64)
    X_q_c = np.array([[0.0]], dtype=np.float64)
    y_q_c = np.array([1], dtype=np.int64)
    ci_c, cd_c = baselines.find_exact_k_neighbors(X_tr_c, X_q_c, k=2, metric="euclidean")
    st_c = msd.extract_missing_side_structure(X_tr_c, X_q_c, ci_c, cd_c)
    pr_c = msd.run_counterfactual_probe_fold(X_tr_c, y_tr_c, X_q_c, y_q_c, st_c, np.array([0], dtype=np.int64))
    ev_c = msd.aggregate_counterfactual_event_descriptive(pr_c["event_records"])
    qc_c = msd.aggregate_counterfactual_query_clustered(pr_c["query_records"])

    for agg in (ev_c, qc_c):
        assert np.isclose(agg["tau_1.5_bounded_outside_all_cand_match_pct"], 50.0, atol=1e-12)
        assert np.isclose(agg["tau_1.5_bounded_outside_valid_majority_rate_pct"], 0.0, atol=1e-12)
        assert np.isclose(agg["tau_1.5_bounded_outside_majority_tie_pct"], 100.0, atol=1e-12)
        assert np.isnan(agg["tau_1.5_bounded_outside_majority_match_pct"])


# ---------------------------------------------------------------------------
# Gate 3: Query-Clustered Anti-Duplication & QueryEmptyOtauCount
# ---------------------------------------------------------------------------

def test_gate3_query_clustered_equal_weights_and_empty_query_count():
    d = 10
    q0 = np.zeros(d)
    s0_q0 = np.vstack([np.full(d, 1.0), np.full(d, 1.05)])
    out_q0 = np.full((1, d), -1.1)

    q1 = np.full(d, 1000.0)
    c1_a = q1.copy(); c1_a[0] += 1.0; c1_a[1:] -= 0.1
    c1_b = q1.copy(); c1_b[0] += 1.05; c1_b[1:] += 0.1
    out_q1 = q1.copy(); out_q1[0] -= 1.1

    q2 = np.full(d, 5000.0)
    c2_a = q2.copy(); c2_a[0:2] += 1.0; c2_a[2:] -= 0.1
    c2_b = q2.copy(); c2_b[0:2] += 1.05; c2_b[2:] += 0.1
    out_q2 = q2.copy(); out_q2[0:2] -= 50.0

    X_tr = np.vstack([s0_q0, out_q0, c1_a, c1_b, out_q1, c2_a, c2_b, out_q2])
    y_tr = np.array([0, 0, 1, 0, 0, 0, 0, 0, 1], dtype=np.int64)
    X_q = np.vstack([q0, q1, q2])
    y_q = np.array([1, 1, 1], dtype=np.int64)

    ci, cd = baselines.find_exact_k_neighbors(X_tr, X_q, k=2, metric="euclidean")
    st = msd.extract_missing_side_structure(X_tr, X_q, ci, cd)
    assert st.m1_one_sided_dims.tolist() == [10, 1, 2]

    pr = msd.run_counterfactual_probe_fold(X_tr, y_tr, X_q, y_q, st, np.array([0, 0, 0], dtype=np.int64))
    ev = msd.aggregate_counterfactual_event_descriptive(pr["event_records"])
    qc = msd.aggregate_counterfactual_query_clustered(pr["query_records"])

    assert ev["n_local_only_events"] == 13 and qc["n_local_only_queries"] == 3
    assert np.isclose(ev["outside_nearest_label_match_pct"], 100.0 * 12.0 / 13.0, atol=1e-12)
    assert np.isclose(qc["outside_nearest_label_match_pct"], 100.0 * 2.0 / 3.0, atol=1e-12)

    assert qc["tau_1.5_query_nonempty_otau_count"] == 2
    assert qc["tau_1.5_query_empty_otau_count"] == 1
    assert np.isclose(ev["tau_1.5_bounded_outside_majority_match_pct"], 100.0 * 10.0 / 11.0, atol=1e-12)
    assert np.isclose(qc["tau_1.5_bounded_outside_majority_match_pct"], 50.0, atol=1e-12)
    assert np.isclose(
        qc["tau_1.5_bounded_outside_valid_majority_rate_pct"] + qc["tau_1.5_bounded_outside_majority_tie_pct"],
        100.0,
        atol=1e-12,
    )


# ---------------------------------------------------------------------------
# Gate 4: Strict Zero-Denominator Protection (Exact NaN, Zero Epsilon)
# ---------------------------------------------------------------------------

def test_gate4_zero_denominator_protection_exact_nan():
    # Direct helper checks for all zero denominators (no epsilon added)
    val_0, zd_0 = msd._safe_ratio_zero_guard(5.0, 0.0)
    assert np.isnan(val_0) and zd_0 is True
    val_pos, zd_pos = msd._safe_ratio_zero_guard(5.0, 2.0)
    assert np.isclose(val_pos, 2.5, atol=1e-12) and zd_pos is False

    # Probe propagation check: d_K == 0.0 and d_in == 0.0
    X_tr = np.array([
        [0.0, 1.0],
        [0.0, 1.0],
        [0.0, -2.0],
    ], dtype=np.float64)
    y_tr = np.array([0, 0, 1], dtype=np.int64)
    X_q = np.array([[0.0, 0.0]], dtype=np.float64)
    y_q = np.array([1], dtype=np.int64)
    ci = np.array([[0, 1]], dtype=np.int64)
    cd_zero = np.array([[0.0, 0.0]], dtype=np.float64)
    st_z = msd.extract_missing_side_structure(X_tr, X_q, ci, cd_zero)
    pr_z = msd.run_counterfactual_probe_fold(X_tr, y_tr, X_q, y_q, st_z, np.array([0], dtype=np.int64))
    ev_z = msd.aggregate_counterfactual_event_descriptive(pr_z["event_records"])
    qc_z = msd.aggregate_counterfactual_query_clustered(pr_z["query_records"])

    assert np.isnan(ev_z["r_dK_median"]) and ev_z["zero_denom_dK_pct"] == 100.0
    assert np.isnan(ev_z["r_dIn_median"]) and ev_z["zero_denom_dIn_pct"] == 100.0
    assert np.isclose(ev_z["r_1D_median"], 2.0, atol=1e-12) and ev_z["zero_denom_1D_pct"] == 0.0
    assert np.isnan(qc_z["r_dK_median"]) and qc_z["zero_denom_dK_pct"] == 100.0
    assert np.isnan(qc_z["r_dIn_median"]) and qc_z["zero_denom_dIn_pct"] == 100.0

    # Explicit 1D zero-denominator check in probe (forced zero 1D diff on present side)
    X_tr_1d = X_tr.copy()
    X_tr_1d[0, 1] = 0.0
    pr_1d = msd.run_counterfactual_probe_fold(X_tr_1d, y_tr, X_q, y_q, st_z, np.array([0], dtype=np.int64))
    ev_1d = msd.aggregate_counterfactual_event_descriptive(pr_1d["event_records"])
    assert np.isnan(ev_1d["r_1D_median"]) and ev_1d["zero_denom_1D_pct"] == 100.0


# ---------------------------------------------------------------------------
# Gate 5: Zero-Leakage Boundary, Sign Convention, Holm Scopes & NaN Safety
# ---------------------------------------------------------------------------

def test_gate5_zero_leakage_sign_convention_holm_and_nan_safety():
    assert msd.compute_sni_disadvantage_shift("accuracy", -2.5) == 2.5
    assert msd.compute_sni_disadvantage_shift("brier", +0.05) == 0.05
    assert msd.compute_sni_disadvantage_shift("log_loss", +0.10) == 0.10
    assert np.isnan(msd.compute_sni_disadvantage_shift("accuracy", np.nan))

    dummy_rows = [
        {"scene": "F2", "metric": "accuracy", "contrast": "HasMiss_vs_NoMiss", "sni_model": "SNI-Multi", "ref_model": "kNN", "p_raw": 0.01},
        {"scene": "F2", "metric": "accuracy", "contrast": "HasMiss_vs_NoMiss", "sni_model": "SNI-Multi", "ref_model": "kNN", "p_raw": 0.04},
        {"scene": "F2", "metric": "accuracy", "contrast": "HasMiss_vs_NoMiss", "sni_model": "SNI-Multi", "ref_model": "DW-kNN", "p_raw": 0.02},
        {"scene": "F2", "metric": "accuracy", "contrast": "HasMiss_vs_NoMiss", "sni_model": "SNI-Multi", "ref_model": "DW-kNN", "p_raw": np.nan},
        {"scene": "F3_Heart", "metric": "accuracy", "contrast": "HasMiss_vs_NoMiss", "sni_model": "SNI-Multi", "ref_model": "kNN", "p_raw": 0.01},
    ]
    adj_rows = msd.apply_step24_holm_families(dummy_rows)
    assert np.isclose(adj_rows[0]["p_holm_primary"], 0.02, atol=1e-12)
    assert np.isclose(adj_rows[1]["p_holm_primary"], 0.04, atol=1e-12)
    assert np.isclose(adj_rows[0]["p_holm_merged_refs"], 0.03, atol=1e-12)
    assert np.isclose(adj_rows[2]["p_holm_merged_refs"], 0.04, atol=1e-12)
    assert np.isnan(adj_rows[3]["p_holm_merged_refs"])
    assert np.isclose(adj_rows[4]["p_holm_primary"], 0.01, atol=1e-12)

    assert np.isnan(msd.safe_spearman(np.ones(10), np.arange(10)))
    assert np.isnan(msd.compute_partial_spearman(np.ones(10), np.arange(10), [np.arange(10)]))
    assert np.isnan(msd.safe_stratified_macro_f1(np.array([0, 0, 0]), np.array([0, 0, 0]), n_classes=2))
    nb_1 = msd.nadeau_bengio_corrected_t_test_valid_folds([np.nan, 0.5, np.nan])
    assert nb_1["n_valid_folds"] == 1 and np.isnan(nb_1["p_raw"])

    rng = np.random.default_rng(20264)
    z = rng.normal(size=300)
    x = 0.9 * z + 0.43 * rng.normal(size=300)
    y = 0.9 * z + 0.43 * rng.normal(size=300)
    raw_sp = msd.safe_spearman(x, y)
    part_sp = msd.compute_partial_spearman(x, y, [z])
    assert raw_sp > 0.65 and abs(part_sp) < 0.15


# ---------------------------------------------------------------------------
# Gate 6: Real Frozen Datasets Integration Smoke Test (Iris / Ionosphere / Heart)
# ---------------------------------------------------------------------------

def test_gate6_real_frozen_datasets_integration_smoke():
    data_dir = ROOT / "data" / "phase2"
    if not (data_dir / "manifest.json").exists():
        pytest.skip("Local data/phase2/manifest.json not present")

    from msni import datasets, preprocessing, splits

    for ds_key in ("iris", "ionosphere", "heart"):
        ds = datasets.load_verified_dataset(ds_key, data_dir)
        fa, _ = splits.load_verified_splits(ds_key, data_dir)
        _, _, _, tr_i, te_i = next(splits.iter_folds(fa, repeats_limit=1))
        X_tr, X_te, _ = preprocessing.preprocess_fold(
            ds.X[tr_i], ds.X[te_i], norm_mode="minmax_01", drop_zero_variance=True
        )
        res = msd.evaluate_fold_missing_side_diag(
            X_tr, ds.y[tr_i], X_te, ds.y[te_i], n_classes=len(ds.class_names), k=5
        )
        summ = res["missing_summary"]
        assert summ["two_sided_miss_dim_pct"] == 0.0
        assert np.all(np.isfinite(res["feature_morphology"]["feat_skew"]))
        assert np.all(np.isfinite(res["feature_morphology"]["feat_boundary_mass_pct"]))
        assert np.all(np.isfinite(res["feature_morphology"]["feat_unique_ratio"]))

        ev = msd.aggregate_counterfactual_event_descriptive(res["probe"]["event_records"])
        qc = msd.aggregate_counterfactual_query_clustered(res["probe"]["query_records"])
        for tk in ("tau_1.5", "tau_2.0"):
            if ev[f"{tk}_event_nonempty_otau_count"] > 0:
                assert np.isclose(
                    ev[f"{tk}_bounded_outside_valid_majority_rate_pct"] + ev[f"{tk}_bounded_outside_majority_tie_pct"],
                    100.0,
                    atol=1e-9,
                )
            if qc[f"{tk}_query_nonempty_otau_count"] > 0:
                assert np.isclose(
                    qc[f"{tk}_bounded_outside_valid_majority_rate_pct"] + qc[f"{tk}_bounded_outside_majority_tie_pct"],
                    100.0,
                    atol=1e-9,
                )


# ---------------------------------------------------------------------------
# Gate 7: Read-Only Code Isolation AST Gate (No src/sni, No geom_shield, No Fillers)
# ---------------------------------------------------------------------------

def test_gate7_readonly_isolation_ast_gate():
    assert msd.F2_DATASETS == ("iris", "wine", "breast_cancer", "ionosphere", "sonar", "glass", "vehicle", "pima")
    assert msd.F3_DATASETS == ("heart",)

    mod_path = Path(msd.__file__).resolve()
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))

    forbidden_func_prefixes = ("fill_", "impute_", "supplement_", "repair_", "patch_shell", "predict_filled")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("sni"), f"Forbidden import from src/sni: {alias.name}"
                assert "geom_shield" not in alias.name, f"Forbidden GG/RNG import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("sni"), f"Forbidden import from src/sni: {mod}"
            assert "geom_shield" not in mod, f"Forbidden GG/RNG import: {mod}"
            for alias in node.names:
                assert alias.name != "geom_shield", "Step 2.4 must NOT import geom_shield (GG/RNG)"
        elif isinstance(node, ast.FunctionDef):
            for pref in forbidden_func_prefixes:
                assert not node.name.startswith(pref), (
                    f"Step 2.4 read-only diagnostic module must NOT define shell-filling function: {node.name}"
                )