"""Unit & Small-Scale Integration Gate Tests for Stage 3 (`src/msni/cost_sensitive.py`).

Covers all v1.2-Frozen gate requirements BEFORE running the full 9-dataset experiment:
  S1. Frozen metadata lock verification across all 9 real datasets in `data/phase2/`;
  S2. Exact analytical Bayes Minimum Risk thresholds (r=2, 5, 10 binary & multiclass);
  S3. Unified 3-level deterministic tie-breaking rule & exact `n_near_ties` counter;
  S4. ALL 9 MODELS (`Const-MinRisk` + 8 formal models) sample-by-sample r=1 degeneracy
      equivalence against `argmax_predict_unified` on real frozen folds (iris, sonar,
      glass, pima, heart);
  S5. Zero-leakage verification for `Const-MinRisk` and exact `Direct-CS-kNN_Lap1pc`
      formula identity `(K_c + 1) / (K + C)`;
  S6. Dual `MeanCost` aggregation verification (equal-weight fold mean vs sample-weighted
      OOF mean on unequal fold sizes) + small-scale 1-repeat integration test;
  S7. AST read-only isolation check (`src/msni/cost_sensitive.py` never imports `src/sni/`).
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from msni import cost_sensitive as cs, datasets, preprocessing, splits

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "phase2"
ALL_9_DATASETS = (
    "breast_cancer", "ionosphere", "sonar", "pima", "heart",
    "iris", "wine", "glass", "vehicle",
)


def test_s1_verify_all_9_frozen_metadata_locks():
    """All 9 frozen datasets must match `FROZEN_TARGET_CLASS_SPECS` and have min test fold >= 1."""
    for ds_key in ALL_9_DATASETS:
        ds = datasets.load_verified_dataset(ds_key, DATA_DIR)
        spec = cs.verify_dataset_target_spec(ds_key, ds.class_names, ds.y)
        fa, _ = splits.load_verified_splits(ds_key, DATA_DIR)
        min_te = 10**9
        for _, _, _, _, te_idx in splits.iter_folds(fa):
            cnt = int(np.sum(ds.y[te_idx] == spec.target_class_id))
            min_te = min(min_te, cnt)
        assert min_te == spec.min_test_fold_count
        assert min_te >= 1


def test_s2_analytical_bayes_minimum_risk_thresholds():
    """Verify exact closed-form Bayes risk decisions for binary r=5, r=10 and multiclass r=5."""
    M5 = cs.build_cost_matrix(n_classes=2, target_class_id=1, cost_ratio=5.0)
    assert np.array_equal(M5, [[0.0, 5.0], [1.0, 0.0]])
    P = np.array([
        [0.85, 0.15],  # p1=0.15 < 1/6 -> predict 0
        [0.80, 0.20],  # p1=0.20 > 1/6 -> predict 1
        [0.95, 0.05],  # p1=0.05 < 1/6 -> predict 0
    ])
    yp, R, n_ties = cs.bayes_minimum_risk_predict(P, M5, train_class_counts=np.array([100, 50]))
    assert np.array_equal(yp, [0, 1, 0])
    assert n_ties == 0
    assert np.allclose(R[1], [1.00, 0.80], atol=1e-12)

    M10 = cs.build_cost_matrix(n_classes=2, target_class_id=0, cost_ratio=10.0)
    assert np.array_equal(M10, [[0.0, 1.0], [10.0, 0.0]])
    P10 = np.array([
        [0.08, 0.92],  # p0=0.08 < 1/11 -> predict 1
        [0.10, 0.90],  # p0=0.10 > 1/11 -> predict 0
    ])
    yp10, _, _ = cs.bayes_minimum_risk_predict(P10, M10, train_class_counts=np.array([50, 100]))
    assert np.array_equal(yp10, [1, 0])

    M_multi = cs.build_cost_matrix(n_classes=3, target_class_id=2, cost_ratio=5.0)
    expected_M = np.array([
        [0.0, 1.0, 5.0],
        [1.0, 0.0, 5.0],
        [1.0, 1.0, 0.0],
    ])
    assert np.array_equal(M_multi, expected_M)
    yp_m, R_m, _ = cs.bayes_minimum_risk_predict(
        np.array([[0.40, 0.35, 0.25]]), M_multi, train_class_counts=np.array([40, 40, 40])
    )
    assert yp_m[0] == 2
    assert np.allclose(R_m[0], [1.60, 1.65, 0.75], atol=1e-12)


def test_s3_unified_3level_tiebreak_and_counter():
    """Verify Level 1 near-tie counter, Level 2 train-count priority, and Level 3 min class_id."""
    M01 = cs.build_cost_matrix(n_classes=3, target_class_id=2, cost_ratio=1.0)
    P = np.array([
        [0.5, 0.5, 0.0],
        [0.0, 0.5, 0.5],
        [0.2, 0.7, 0.1],
    ])
    yp_a, _, ties_a = cs.bayes_minimum_risk_predict(P, M01, train_class_counts=np.array([30, 50, 30]))
    assert np.array_equal(yp_a, [1, 1, 1])
    assert ties_a == 2

    yp_b, _, ties_b = cs.bayes_minimum_risk_predict(P, M01, train_class_counts=np.array([40, 40, 40]))
    assert np.array_equal(yp_b, [0, 1, 1])
    assert ties_b == 2

    M5 = cs.build_cost_matrix(n_classes=2, target_class_id=1, cost_ratio=5.0)
    P_tie = np.array([[5.0 / 6.0, 1.0 / 6.0]])
    yp_c, _, ties_c = cs.bayes_minimum_risk_predict(P_tie, M5, train_class_counts=np.array([20, 80]))
    assert yp_c[0] == 1
    assert ties_c == 1


def test_s4_all_9_models_r1_degeneracy_equivalence_on_real_folds():
    """Mandatory gate: ALL 9 models at r=1 must match `argmax_predict_unified` sample-by-sample."""
    for ds_key in ("iris", "sonar", "glass", "pima", "heart"):
        ds = datasets.load_verified_dataset(ds_key, DATA_DIR)
        spec = cs.verify_dataset_target_spec(ds_key, ds.class_names, ds.y)
        fa, _ = splits.load_verified_splits(ds_key, DATA_DIR)
        _, _, _, tr_idx, te_idx = next(splits.iter_folds(fa, repeats_limit=1))
        prep = preprocessing.FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
        X_tr = prep.fit_transform(ds.X[tr_idx])
        X_te = prep.transform(ds.X[te_idx])
        y_tr = ds.y[tr_idx]

        fold_out = cs.compute_all_9_stage3_probabilities_on_fold(
            X_tr, y_tr, X_te, n_classes=spec.n_classes, k=20
        )
        probas = fold_out["probas"]
        tc = fold_out["train_counts"]
        M01 = cs.build_cost_matrix(spec.n_classes, spec.target_class_id, cost_ratio=1.0)

        assert set(probas.keys()) == set(cs.ALL_9_MODELS)
        for m_name in cs.ALL_9_MODELS:
            yp_cs, _, ties_cs = cs.bayes_minimum_risk_predict(probas[m_name], M01, tc)
            yp_arg, ties_arg = cs.argmax_predict_unified(probas[m_name], tc)
            assert np.array_equal(yp_cs, yp_arg), f"r=1 mismatch on {ds_key}/{m_name}"
            assert ties_cs == ties_arg


def test_s5_zero_leakage_const_minrisk_and_direct_lap1pc_exact_formula():
    """Verify `Const-MinRisk` uses strictly training counts and `Direct-CS-kNN_Lap1pc` == (K_c+1)/(K+C)."""
    ds = datasets.load_verified_dataset("pima", DATA_DIR)
    spec = cs.verify_dataset_target_spec("pima", ds.class_names, ds.y)
    fa, _ = splits.load_verified_splits("pima", DATA_DIR)
    _, _, _, tr_idx, te_idx = next(splits.iter_folds(fa, repeats_limit=1))
    prep = preprocessing.FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
    X_tr = prep.fit_transform(ds.X[tr_idx])
    X_te = prep.transform(ds.X[te_idx])
    y_tr = ds.y[tr_idx]
    k_val = 20

    fold_out = cs.compute_all_9_stage3_probabilities_on_fold(
        X_tr, y_tr, X_te, n_classes=spec.n_classes, k=k_val
    )
    expected_pi = np.bincount(y_tr, minlength=2).astype(np.float64) / float(len(y_tr))
    assert np.allclose(fold_out["probas"]["Const-MinRisk"], expected_pi[None, :], atol=1e-14)

    M5 = cs.build_cost_matrix(2, spec.target_class_id, cost_ratio=5.0)
    yp_const, _, _ = cs.bayes_minimum_risk_predict(
        fold_out["probas"]["Const-MinRisk"], M5, fold_out["train_counts"]
    )
    assert np.all(yp_const == 1)

    p_raw = fold_out["probas"]["Direct-CS-kNN_Raw"]
    K_c = np.round(p_raw * k_val)
    expected_lap1pc = (K_c + 1.0) / float(k_val + spec.n_classes)
    assert np.allclose(fold_out["probas"]["Direct-CS-kNN_Lap1pc"], expected_lap1pc, atol=1e-13)


def test_s6_dual_meancost_aggregation_and_small_scale_integration():
    """Verify fold-mean vs sample-weighted OOF MeanCost distinction + 1-repeat real integration."""
    M = cs.build_cost_matrix(n_classes=2, target_class_id=1, cost_ratio=3.0)
    y_true = np.array([0] * 10 + [1] * 20)
    y_pred = np.zeros(30, dtype=np.int64)
    ev0 = cs.evaluate_cost_sensitive_predictions(y_true[:10], y_pred[:10], M, target_class_id=1)
    ev1 = cs.evaluate_cost_sensitive_predictions(y_true[10:], y_pred[10:], M, target_class_id=1)
    fold_mean = 0.5 * (ev0["mean_cost"] + ev1["mean_cost"])
    oof_sum = cs.summarize_oof_repeats(y_true, [y_pred], M, target_class_id=1)
    assert np.isclose(fold_mean, 1.5, atol=1e-12)
    assert np.isclose(oof_sum["mean_cost_oof"], 2.0, atol=1e-12)
    assert np.isclose(oof_sum["total_cost_oof"], 60.0, atol=1e-12)

    for ds_key in ("sonar", "glass"):
        ds = datasets.load_verified_dataset(ds_key, DATA_DIR)
        spec = cs.verify_dataset_target_spec(ds_key, ds.class_names, ds.y)
        fa, _ = splits.load_verified_splits(ds_key, DATA_DIR)
        M5 = cs.build_cost_matrix(spec.n_classes, spec.target_class_id, cost_ratio=5.0)
        oof_pred = np.empty(ds.X.shape[0], dtype=np.int64)
        fold_mcs = []
        for _, _, _, tr_idx, te_idx in splits.iter_folds(fa, repeats_limit=1):
            prep = preprocessing.FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
            X_tr = prep.fit_transform(ds.X[tr_idx])
            X_te = prep.transform(ds.X[te_idx])
            out = cs.compute_all_9_stage3_probabilities_on_fold(
                X_tr, ds.y[tr_idx], X_te, n_classes=spec.n_classes, k=20
            )
            yp, _, _ = cs.bayes_minimum_risk_predict(
                out["probas"]["LCC-CS_Lap0.25"], M5, out["train_counts"]
            )
            oof_pred[te_idx] = yp
            ev = cs.evaluate_cost_sensitive_predictions(ds.y[te_idx], yp, M5, spec.target_class_id)
            assert np.isfinite(ev["mean_cost"]) and np.isfinite(ev["target_recall"])
            fold_mcs.append(ev["mean_cost"])
        oof_res = cs.summarize_oof_repeats(ds.y, [oof_pred], M5, spec.target_class_id)
        assert np.isfinite(oof_res["mean_cost_oof"]) and oof_res["mean_cost_oof"] >= 0.0
        assert abs(float(np.mean(fold_mcs)) - oof_res["mean_cost_oof"]) < 0.05


def test_s7_ast_isolation_from_phase1_sni():
    """Verify `src/msni/cost_sensitive.py` never imports `src/sni/`."""
    src_path = ROOT / "src" / "msni" / "cost_sensitive.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "sni" not in alias.name.split(".")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert "sni" not in node.module.split(".")