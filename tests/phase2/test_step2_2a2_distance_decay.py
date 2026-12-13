"""
Step 2.2A-2 样本级逆距离衰减 (*-Dist) 单元测试与集成门禁（10 项，严格对齐最终冻结版规范 v1.3）。
"""

import ast
from pathlib import Path

import numpy as np
import pytest

from msni import baselines
from msni.datasets import load_verified_dataset
from msni.dimcap import DEFAULT_SHELL_TOL, SNIDimCapClassifier, ShellExtractionResult, extract_shell_slots
from msni.distance_decay import (
    DistanceDecayShellClassifier,
    compute_distance_decay_weights_and_diag,
)
from msni.preprocessing import FoldPreprocessor
from msni.splits import iter_folds, load_verified_splits
from msni.stats import benjamini_hochberg_adjust, holm_bonferroni_adjust

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "phase2"


def test_equidistant_active_shell_degenerates_to_unweighted():
    """D1: 等距活跃壳退化恒等式（当活跃壳内样本距离全相等时，三种 *-Dist 严格退化为无距离衰减基线）。"""
    X_train = np.array(
        [
            [-1.0, 0.0],
            [+1.0, 0.0],
            [0.0, -1.0],
            [0.0, +1.0],
        ],
        dtype=np.float64,
    )
    y_train = np.array([0, 1, 1, 0], dtype=np.int64)
    X_test = np.array([[0.0, 0.0]], dtype=np.float64)

    base_preds, _ = baselines.evaluate_baselines_on_fold(
        X_train, y_train, X_test, n_classes=2, k=4, include_dw_knn=False
    )
    clf_dc = SNIDimCapClassifier(k=4, tol=0.0).fit(X_train, y_train, n_classes=2)
    proba_dc, pred_dc, _ = clf_dc.predict_proba_and_diag(X_test)

    ref_map = {
        "multi_dist": (base_preds["SNI-Multi"][1], base_preds["SNI-Multi"][0]),
        "set_dist": (base_preds["SNI-Set"][1], base_preds["SNI-Set"][0]),
        "dimcap_dist": (proba_dc, pred_dc),
    }

    for mode, (ref_proba, ref_pred) in ref_map.items():
        clf = DistanceDecayShellClassifier(k=4, mode=mode, tol=0.0).fit(
            X_train, y_train, n_classes=2
        )
        proba, pred, diag = clf.predict_proba_and_diag(X_test)
        assert np.allclose(proba, ref_proba, rtol=0.0, atol=1e-12), f"{mode} proba mismatch"
        assert np.array_equal(pred, ref_pred), f"{mode} pred mismatch"
        assert np.isclose(diag["ess_after"][0], diag["ess_before"][0], atol=1e-12)
        assert np.isclose(diag["mean_shell_dist_after"][0], 1.0, atol=1e-12)
        assert np.isclose(diag["mean_shell_dist_before"][0], 1.0, atol=1e-12)


def test_full_shell_set_dist_equals_dw_knn():
    """D2: 全候选入壳退化恒等式（当 S_uniq(y) == N_K(y) 时，SNI-Set-Dist 与 Step 2.1 DW-kNN 100% 一致）。"""
    # 4 个点分别占据 X_0 左/右与 X_1 左/右唯一最近邻，且距离各不相等，全部进入壳集合
    X_train = np.array(
        [
            [-0.2, +10.0],  # 赢 X_0 左槽, d = sqrt(100.04)
            [+0.5, -10.0],  # 赢 X_0 右槽, d = sqrt(100.25)
            [+10.0, -1.0],  # 赢 X_1 左槽, d = sqrt(101.00)
            [-10.0, +2.0],  # 赢 X_1 右槽, d = sqrt(104.00)
        ],
        dtype=np.float64,
    )
    y_train = np.array([0, 1, 1, 0], dtype=np.int64)
    X_test = np.array([[0.0, 0.0]], dtype=np.float64)

    shell_res = extract_shell_slots(X_train, X_test, k=4, tol=0.0)
    assert int(np.sum(shell_res.multi_counts[0] > 0)) == 4

    base_preds, _ = baselines.evaluate_baselines_on_fold(
        X_train, y_train, X_test, n_classes=2, k=4, include_dw_knn=True
    )
    pred_dw, proba_dw = base_preds["DW-kNN"]

    clf_set_dist = DistanceDecayShellClassifier(k=4, mode="set_dist", tol=0.0).fit(
        X_train, y_train, n_classes=2
    )
    proba_sd, pred_sd, _ = clf_set_dist.predict_proba_and_diag(X_test)

    assert np.allclose(proba_sd, proba_dw, rtol=0.0, atol=1e-12)
    assert np.array_equal(pred_sd, pred_dw)


def test_hand_calculated_weights_and_probability_reversal():
    """D3: 人工手算权重比例与距离衰减导致的预测类别反转验证。"""
    # T = (0, 0):
    # P0 = (-0.5, +0.5), cls 0, d0 = sqrt(0.5): 赢 X_0 左槽 -> m_multi=1, m_dimcap=1, m_set=1
    # P1 = (+2.5,  0.0), cls 1, d1 = 2.5:       赢 X_0 右槽 + X_1 双槽 -> m_multi=3, m_dimcap=2, m_set=1
    # 无衰减 SNI-Multi: P0=1 (cls 0) vs P1=3 (cls 1) -> 预测类 1
    # 加入 1/d 衰减后:
    #   multi_dist:  w0 = 1/sqrt(0.5) = sqrt(2) ≈ 1.4142, w1 = 3/2.5 = 1.2 -> p0 > 0.5, 预测反转为类 0
    #   dimcap_dist: w0 = sqrt(2), w1 = 2/2.5 = 0.8
    #   set_dist:    w0 = sqrt(2), w1 = 1/2.5 = 0.4
    X_train = np.array(
        [
            [-0.5, +0.5],
            [+2.5, 0.0],
        ],
        dtype=np.float64,
    )
    y_train = np.array([0, 1], dtype=np.int64)
    X_test = np.array([[0.0, 0.0]], dtype=np.float64)

    base_preds, _ = baselines.evaluate_baselines_on_fold(
        X_train, y_train, X_test, n_classes=2, k=2, include_dw_knn=False
    )
    assert int(base_preds["SNI-Multi"][0][0]) == 1

    expected_p0 = {
        "multi_dist": np.sqrt(2.0) / (np.sqrt(2.0) + 3.0 / 2.5),
        "dimcap_dist": np.sqrt(2.0) / (np.sqrt(2.0) + 2.0 / 2.5),
        "set_dist": np.sqrt(2.0) / (np.sqrt(2.0) + 1.0 / 2.5),
    }
    for mode, p0_exp in expected_p0.items():
        clf = DistanceDecayShellClassifier(k=2, mode=mode, tol=0.0).fit(
            X_train, y_train, n_classes=2
        )
        proba, pred, _ = clf.predict_proba_and_diag(X_test)
        assert np.isclose(proba[0, 0], p0_exp, atol=1e-12)
        assert np.isclose(proba[0, 1], 1.0 - p0_exp, atol=1e-12)
        assert int(pred[0]) == 0


def test_zero_distance_partial_active_shell_and_non_shell_zero():
    """
    D4: 精确零距离处理规则（v1.1 修订要点）：
    1) 候选集中存在多个完全重复零距离样本，但受 train_index 平局规则影响仅有部分进入活跃壳时，
       只有实际进入活跃壳的零距离样本参与分支 B，未入壳零距离样本权重为 0；
    2) 候选集有零距离样本但未进入活跃壳时，分支 A 正常执行无除零异常。
    """
    X_train = np.array(
        [
            [1.0, 1.0],  # idx 0: d=0, cls 0 -> 入壳
            [1.0, 1.0],  # idx 1: d=0, cls 0 -> 未入壳 (m=0)
            [1.0, 1.0],  # idx 2: d=0, cls 1 -> 未入壳 (m=0)
            [2.0, 2.0],  # idx 3: d=sqrt(2), cls 1 -> 未入壳 (m=0)
        ],
        dtype=np.float64,
    )
    y_train = np.array([0, 0, 1, 1], dtype=np.int64)
    X_test = np.array([[1.0, 1.0]], dtype=np.float64)

    for mode in ("multi_dist", "set_dist", "dimcap_dist"):
        clf = DistanceDecayShellClassifier(k=4, mode=mode, tol=0.0).fit(
            X_train, y_train, n_classes=2
        )
        proba, pred, diag = clf.predict_proba_and_diag(X_test)
        assert int(diag["zero_dist_active_count"][0]) == 1
        assert np.all(np.isfinite(proba))
        assert np.allclose(proba[0], np.array([1.0, 0.0]), atol=1e-12)
        assert int(pred[0]) == 0
        assert np.isclose(diag["ess_after"][0], 1.0, atol=1e-12)
        assert np.isclose(diag["mean_shell_dist_after"][0], 0.0, atol=1e-12)

    custom_shell = ShellExtractionResult(
        cand_indices=np.array([[0, 1, 2]], dtype=np.int64),
        cand_dists=np.array([[0.0, 1.0, 2.0]], dtype=np.float64),
        left_idx=np.array([[1, 1]], dtype=np.int64),
        right_idx=np.array([[2, 2]], dtype=np.int64),
        zero_diff_mask=np.zeros((1, 3, 2), dtype=bool),
        double_slot_mask=np.zeros((1, 2), dtype=bool),
        multi_counts=np.array([[0, 2, 2]], dtype=np.int64),
        dimcap_counts=np.array([[0, 2, 2]], dtype=np.int64),
        tol=0.0,
    )
    w, act, diag2 = compute_distance_decay_weights_and_diag(custom_shell, mode="multi_dist")
    assert int(diag2["zero_dist_active_count"][0]) == 0
    assert np.all(np.isfinite(w))
    assert np.allclose(w[0], np.array([0.0, 2.0, 1.0]), atol=1e-12)
    assert np.array_equal(act[0], np.array([False, True, True]))


def test_empty_shell_fallback_and_nan_diagnostics():
    """D5: 空壳回退 1-NN 独热概率且全部诊断比例/ESS/平均壳距离严格记为 NaN。"""
    X_tr = np.empty((3, 0), dtype=np.float64)
    X_te = np.empty((2, 0), dtype=np.float64)
    y_tr = np.array([1, 0, 0], dtype=np.int64)
    precomp = (
        np.array([[0, 1, 2], [2, 1, 0]], dtype=np.int64),
        np.array([[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]], dtype=np.float64),
    )

    for mode in ("multi_dist", "set_dist", "dimcap_dist"):
        clf = DistanceDecayShellClassifier(k=3, mode=mode, tol=0.0).fit(X_tr, y_tr, n_classes=2)
        proba, pred, diag = clf.predict_proba_and_diag(X_te, precomputed_neighbors=precomp)
        assert np.array_equal(pred, np.array([1, 0]))
        assert np.allclose(proba, np.array([[0.0, 1.0], [1.0, 0.0]]), atol=1e-12)
        assert np.all(diag["empty_shell"])
        for kname in (
            "ess_before",
            "ess_after",
            "ess_delta",
            "ess_ratio",
            "mean_shell_dist_before",
            "mean_shell_dist_after",
            "mean_shell_dist_ratio",
            "max_vote_share_before",
            "max_vote_share_after",
            "top_voter_is_1nn_before",
            "top_voter_is_1nn_after",
        ):
            assert np.all(np.isnan(diag[kname])), f"{kname} must be NaN on empty shell"


def test_ess_bounds_and_bidirectional_change():
    """D6: 验证 1 <= ESS_0, ESS_1 <= |S_uniq|，且 ESS 加权后既可能下降也可能上升（v1.2 修订）。"""
    sh_dec = ShellExtractionResult(
        cand_indices=np.array([[0, 1]], dtype=np.int64),
        cand_dists=np.array([[0.1, 10.0]], dtype=np.float64),
        left_idx=np.array([[0]], dtype=np.int64),
        right_idx=np.array([[1]], dtype=np.int64),
        zero_diff_mask=np.zeros((1, 2, 1), dtype=bool),
        double_slot_mask=np.zeros((1, 1), dtype=bool),
        multi_counts=np.array([[1, 1]], dtype=np.int64),
        dimcap_counts=np.array([[1, 1]], dtype=np.int64),
        tol=0.0,
    )
    _, _, d1 = compute_distance_decay_weights_and_diag(sh_dec, mode="multi_dist")
    assert np.isclose(d1["ess_before"][0], 2.0, atol=1e-12)
    assert 1.0 <= d1["ess_after"][0] < 2.0
    assert d1["ess_delta"][0] < 0.0

    sh_inc = ShellExtractionResult(
        cand_indices=np.array([[0, 1]], dtype=np.int64),
        cand_dists=np.array([[4.0, 1.0]], dtype=np.float64),
        left_idx=np.array([[0, 0]], dtype=np.int64),
        right_idx=np.array([[0, 1]], dtype=np.int64),
        zero_diff_mask=np.zeros((1, 2, 2), dtype=bool),
        double_slot_mask=np.zeros((1, 2), dtype=bool),
        multi_counts=np.array([[4, 1]], dtype=np.int64),
        dimcap_counts=np.array([[2, 1]], dtype=np.int64),
        tol=0.0,
    )
    _, _, d2 = compute_distance_decay_weights_and_diag(sh_inc, mode="multi_dist")
    assert np.isclose(d2["ess_before"][0], 25.0 / 17.0, atol=1e-12)
    assert np.isclose(d2["ess_after"][0], 2.0, atol=1e-12)
    assert d2["ess_delta"][0] > 0.0


def test_weighted_shell_distance_am_hm_inequality():
    """D7: 正距离活跃壳下，加权后平均壳距离 d_bar_w1 等于加权调和平均且严格 <= d_bar_w0。"""
    rng = np.random.default_rng(123)
    X_train = rng.uniform(0.0, 5.0, size=(25, 4))
    X_test = rng.uniform(0.0, 5.0, size=(10, 4)) + 0.0137
    shell_res = extract_shell_slots(X_train, X_test, k=10, tol=0.0)

    for mode in ("multi_dist", "set_dist", "dimcap_dist"):
        _, _, diag = compute_distance_decay_weights_and_diag(shell_res, mode=mode)
        valid = ~np.isnan(diag["mean_shell_dist_after"])
        assert np.all(valid)
        assert np.all(diag["mean_shell_dist_after"][valid] <= diag["mean_shell_dist_before"][valid] + 1e-12)


def test_phase1_and_step21_code_isolation():
    """D8: AST 检查 distance_decay.py 不导入 src/sni/，且不改变 baselines 模块状态。"""
    repo_root = Path(__file__).resolve().parents[2]
    src_text = (repo_root / "src/msni/distance_decay.py").read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("sni")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("sni")

    before_attrs = set(dir(baselines))
    X_tr = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 2.0]], dtype=np.float64)
    X_te = np.array([[0.5, 0.5]], dtype=np.float64)
    clf = DistanceDecayShellClassifier(k=3, mode="multi_dist").fit(
        X_tr, np.array([0, 1, 0]), n_classes=2
    )
    _ = clf.predict_proba_and_diag(X_te)
    assert set(dir(baselines)) == before_attrs


def test_real_iris_wine_heart_distance_decay_integration():
    """D9: 真实冻结 Iris、Wine、Heart 首折集成验证（K=5, 10，全部 3 种 *-Dist 模式）。"""
    if not (DATA_DIR / "manifest.json").exists():
        pytest.skip("Frozen Phase 2 data snapshot not found under data/phase2/.")

    for key in ("iris", "wine", "heart"):
        ds = load_verified_dataset(key, DATA_DIR)
        splits, _ = load_verified_splits(key, DATA_DIR)
        n_classes = len(ds.class_names)
        _, _, _, tr_idx, te_idx = next(iter_folds(splits, repeats_limit=1))

        prep = FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
        X_tr = prep.fit_transform(ds.X[tr_idx])
        X_te = prep.transform(ds.X[te_idx])
        y_tr = ds.y[tr_idx]

        precomp_10 = baselines.find_exact_k_neighbors(X_tr, X_te, k=10, metric="euclidean")
        for k in (5, 10):
            shell_res = extract_shell_slots(
                X_tr, X_te, k=k, distance_metric="euclidean", tol=DEFAULT_SHELL_TOL,
                precomputed_neighbors=precomp_10,
            )
            for mode in ("multi_dist", "set_dist", "dimcap_dist"):
                clf = DistanceDecayShellClassifier(k=k, mode=mode, tol=DEFAULT_SHELL_TOL)
                clf.fit(X_tr, y_tr, n_classes=n_classes)
                proba, pred, diag = clf.predict_proba_and_diag(
                    X_te, precomputed_neighbors=precomp_10, precomputed_shell=shell_res
                )
                assert proba.shape == (X_te.shape[0], n_classes)
                assert np.all(np.isfinite(proba))
                assert np.allclose(np.sum(proba, axis=1), 1.0, atol=1e-12)
                assert pred.shape == (X_te.shape[0],)
                non_empty = ~diag["empty_shell"]
                assert np.all(diag["ess_after"][non_empty] >= 1.0 - 1e-12)
                assert np.all(diag["ess_after"][non_empty] <= diag["s_uniq"][non_empty] + 1e-12)
                assert np.all(
                    diag["mean_shell_dist_after"][non_empty]
                    <= diag["mean_shell_dist_before"][non_empty] + 1e-12
                )


def test_f2_f3_combined_m72_and_exploratory_m36_holm():
    """D10: 验证 F2-2Var (m=64)、F3-2Var (m=8)、F2+F3-Combined-2Var (m=72) 与探索族 (m=36) 多重比较校正。"""
    p_f2 = np.linspace(0.001, 0.80, 64)
    p_f3 = np.linspace(0.002, 0.40, 8)
    p_comb = np.concatenate([p_f2, p_f3])
    assert p_comb.size == 72

    h_f2 = holm_bonferroni_adjust(p_f2)
    h_f3 = holm_bonferroni_adjust(p_f3)
    h_comb = holm_bonferroni_adjust(p_comb)
    bh_comb = benjamini_hochberg_adjust(p_comb)

    assert np.all(h_comb[:64] >= h_f2 - 1e-15)
    assert np.all(h_comb[64:] >= h_f3 - 1e-15)
    assert np.all((h_comb >= 0.0) & (h_comb <= 1.0))
    assert np.all((bh_comb >= 0.0) & (bh_comb <= 1.0))

    p_exp36 = np.linspace(0.001, 0.60, 36)
    h_exp36 = holm_bonferroni_adjust(p_exp36)
    assert h_exp36.size == 36
    assert np.all(np.diff(h_exp36) >= -1e-15)