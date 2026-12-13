"""
Step 2.2A 合成数据确定性单元测试（12 项，严格对齐规范 v1.4 第 5.1 节）。
所有用例均使用人工构造确定性数据，三类容差测试明确分离（U6a / U6b / U6c）。
"""

import ast
import json
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as scipy_stats

from msni import baselines
from msni.dimcap import (
    DEFAULT_SHELL_TOL,
    SNIDimCapClassifier,
    compute_sample_diag_from_shell,
    extract_shell_slots,
    summarize_vote_share_vector,
)
from msni.heart_diagnostics import (
    compute_agreement_and_error_overlap,
    compute_group_zero_diff_and_double_slot,
    compute_per_class_metrics,
    compute_shell_composition_per_sample,
    load_heart_feature_groups,
)
from msni.stats import (
    benjamini_hochberg_adjust,
    friedman_holm_posthoc,
    holm_bonferroni_adjust,
    nadeau_bengio_corrected_ci,
)


def test_dimcap_unique_shell_invariant():
    """U1: 唯一壳集合完全不变（dimcap_counts > 0 与 multi_counts > 0 掩码 100% 相等）。"""
    X_train = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 1.0],
            [3.0, 2.0, 1.0],
            [0.5, 2.0, 2.0],
        ],
        dtype=np.float64,
    )
    y_train = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
    X_test = np.array(
        [
            [1.0, 0.0, 1.0],   # 多维零差值重合
            [1.5, 0.5, 1.0],   # 部分零差值 + 严格左右
            [-1.0, 5.0, 1.0],  # 触发单侧缺失 + 零差值
        ],
        dtype=np.float64,
    )

    res = extract_shell_slots(X_train, X_test, k=5, tol=DEFAULT_SHELL_TOL)
    assert np.array_equal(res.dimcap_counts > 0, res.multi_counts > 0)

    clf = SNIDimCapClassifier(k=5, tol=DEFAULT_SHELL_TOL).fit(X_train, y_train, n_classes=2)
    _, _, diag = clf.predict_proba_and_diag(X_test)
    assert np.array_equal(diag["s_uniq"], np.sum(res.multi_counts > 0, axis=1))
    assert np.all(res.dimcap_counts <= res.multi_counts)


def test_dimcap_matches_multi_when_no_double_slot():
    """U2: 不存在同维双槽时，SNI-DimCap 与 Step 2.1 SNI-Multi 概率与预测严格一致。"""
    rng = np.random.default_rng(2026)
    X_train = rng.uniform(0.0, 10.0, size=(30, 5))
    y_train = rng.integers(0, 3, size=30, dtype=np.int64)
    # 施加无理偏移确保无任何精确坐标相等
    X_test = rng.uniform(0.0, 10.0, size=(12, 5)) + 0.123456789

    res = extract_shell_slots(X_train, X_test, k=10, tol=DEFAULT_SHELL_TOL)
    assert int(np.sum(res.double_slot_mask)) == 0
    assert np.array_equal(res.dimcap_counts, res.multi_counts)

    clf = SNIDimCapClassifier(k=10, tol=DEFAULT_SHELL_TOL).fit(X_train, y_train, n_classes=3)
    proba_dc, pred_dc, _ = clf.predict_proba_and_diag(X_test)

    base_preds, _ = baselines.evaluate_baselines_on_fold(
        X_train, y_train, X_test, n_classes=3, k=10, include_dw_knn=False
    )
    pred_multi, proba_multi = base_preds["SNI-Multi"]

    assert np.allclose(proba_dc, proba_multi, rtol=0.0, atol=1e-12)
    assert np.array_equal(pred_dc, pred_multi)


def test_dimcap_double_slot_counts_2_to_1():
    """U3: 同维双槽计票由 2 降为 1（含 2D 手算算例与容差带内双零差值平局打破）。"""
    # 1) 2D 算例 T_B = (1.5, 2.5):
    # P0=(2.0, 3.0) cls 0: diff=(+0.5, +0.5), d=sqrt(0.5)
    # P1=(2.5, 2.5) cls 1: diff=(+1.0,  0.0), d=1.0  -> 第 1 维精确重合触发双槽
    # P2=(3.0, 1.0) cls 0: diff=(+1.5, -1.5), d=sqrt(4.5)
    # P3=(4.0, 4.0) cls 1: diff=(+2.5, +1.5), d=sqrt(8.5)
    X_train = np.array(
        [
            [2.0, 3.0],
            [2.5, 2.5],
            [3.0, 1.0],
            [4.0, 4.0],
        ],
        dtype=np.float64,
    )
    y_train = np.array([0, 1, 0, 1], dtype=np.int64)
    X_test = np.array([[1.5, 2.5]], dtype=np.float64)

    res = extract_shell_slots(X_train, X_test, k=4, tol=0.0)
    assert np.array_equal(res.left_idx[0], np.array([-1, 1]))
    assert np.array_equal(res.right_idx[0], np.array([0, 1]))
    assert np.array_equal(res.double_slot_mask[0], np.array([False, True]))

    # 候选顺序与距离升序一致: [0, 1, 2, 3]
    assert np.array_equal(res.cand_indices[0], np.array([0, 1, 2, 3]))
    assert np.array_equal(res.multi_counts[0], np.array([1, 2, 0, 0]))
    assert np.array_equal(res.dimcap_counts[0], np.array([1, 1, 0, 0]))

    base_preds, _ = baselines.evaluate_baselines_on_fold(
        X_train, y_train, X_test, n_classes=2, k=4, include_dw_knn=False
    )
    _, proba_multi = base_preds["SNI-Multi"]
    assert np.allclose(proba_multi[0], np.array([1.0 / 3.0, 2.0 / 3.0]), atol=1e-12)

    clf = SNIDimCapClassifier(k=4, tol=0.0).fit(X_train, y_train, n_classes=2)
    proba_dc, _, diag = clf.predict_proba_and_diag(X_test)
    assert np.allclose(proba_dc[0], np.array([0.5, 0.5]), atol=1e-12)
    assert int(diag["s_slots_multi"][0]) == 3
    assert int(diag["s_votes_dimcap"][0]) == 2
    assert int(diag["double_slot_dims"][0]) == 1

    # 2) 正容差带内两个零差值候选分居不同符号位置：由全局距离打破平局，且满足充要恒等式
    tol = 1e-12
    X_tr2 = np.array(
        [
            [-0.4 * tol, 5.0],  # 零差值候选，但全局距离较远 (5.0)
            [+0.6 * tol, 1.0],  # 零差值候选，但全局距离更近 (1.0) -> 应同时赢得左右槽位
            [-2.0, 0.0],
        ],
        dtype=np.float64,
    )
    X_te2 = np.array([[0.0, 0.0]], dtype=np.float64)
    res2 = extract_shell_slots(X_tr2, X_te2, k=3, tol=tol)
    assert int(res2.left_idx[0, 0]) == 1
    assert int(res2.right_idx[0, 0]) == 1
    assert np.array_equal(res2.double_slot_mask, np.any(res2.zero_diff_mask, axis=1))


def test_dimcap_single_side_missing_and_empty_shell():
    """U4: 单侧缺失正常计票、恒等式成立，以及空壳回退 1-NN 且票权占比严格记 NaN。"""
    # 1) 单侧缺失（测试点在全部维度上均小于或大于全部训练点）
    X_train = np.array(
        [
            [1.0, 10.0, 5.0],
            [2.0, 11.0, 5.0],
            [3.0, 12.0, 6.0],
        ],
        dtype=np.float64,
    )
    y_train = np.array([0, 1, 0], dtype=np.int64)
    X_test = np.array(
        [
            [0.0, 20.0, 5.0],  # dim0 左缺失, dim1 右缺失, dim2 精确重合双槽
        ],
        dtype=np.float64,
    )
    clf = SNIDimCapClassifier(k=3, tol=0.0).fit(X_train, y_train, n_classes=2)
    _, _, diag = clf.predict_proba_and_diag(X_test)

    d_eff = 3
    assert int(diag["miss_sides"][0]) == 2
    assert int(diag["s_slots_multi"][0]) == 4
    assert int(diag["double_slot_dims"][0]) == 1
    assert int(diag["s_votes_dimcap"][0]) == 3
    assert int(diag["s_slots_multi"][0] + diag["miss_sides"][0]) == 2 * d_eff
    assert int(diag["s_slots_multi"][0] - diag["s_votes_dimcap"][0]) == int(diag["double_slot_dims"][0])
    assert not bool(diag["empty_shell"][0])

    # 2) 空壳场景（d_eff = 0 退化壳）：验证空壳回退 1-NN 独热概率且票权占比严格为 NaN（非 1.0）
    X_tr_empty = np.empty((3, 0), dtype=np.float64)
    X_te_empty = np.empty((2, 0), dtype=np.float64)
    y_tr_empty = np.array([1, 0, 0], dtype=np.int64)
    precomp_empty = (
        np.array([[0, 1, 2], [2, 1, 0]], dtype=np.int64),
        np.array([[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]], dtype=np.float64),
    )

    clf_e = SNIDimCapClassifier(k=3, tol=0.0).fit(X_tr_empty, y_tr_empty, n_classes=2)
    proba_e, pred_e, diag_e = clf_e.predict_proba_and_diag(
        X_te_empty, precomputed_neighbors=precomp_empty
    )
    assert np.array_equal(pred_e, np.array([1, 0]))
    assert np.allclose(proba_e, np.array([[0.0, 1.0], [1.0, 0.0]]), atol=1e-12)
    assert np.all(diag_e["empty_shell"])
    for key in (
        "max_vote_share_multi",
        "max_vote_share_dimcap",
        "max_vote_share_set",
        "top_voter_is_1nn_multi",
        "top_voter_is_1nn_dimcap",
        "shell_n_classes",
    ):
        assert np.all(np.isnan(diag_e[key])), f"{key} must be NaN on empty shell"


def test_phase1_and_step21_code_isolation():
    """U5: AST 检查新模块完全不导入/不修改 src/sni/，且不改变 baselines 模块状态。"""
    repo_root = Path(__file__).resolve().parents[2]
    for rel_path in ("src/msni/dimcap.py", "src/msni/heart_diagnostics.py"):
        src_text = (repo_root / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(src_text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("sni"), f"{rel_path} must not import sni"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("sni"), f"{rel_path} must not import from sni"

    before_attrs = set(dir(baselines))
    X_tr = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 2.0]], dtype=np.float64)
    X_te = np.array([[0.5, 0.5]], dtype=np.float64)
    _ = extract_shell_slots(X_tr, X_te, k=3, tol=DEFAULT_SHELL_TOL)
    after_attrs = set(dir(baselines))
    assert before_attrs == after_attrs


def test_positive_tolerance_seven_point_math():
    """U6a: 正容差数学测试（tol > 0，7 点唯一值网格；不与零容差基线做槽位比对）。"""
    tol = 1e-12
    eps = 1e-14
    deltas = np.array(
        [-tol - eps, -tol, -tol + eps, 0.0, tol - eps, tol, tol + eps],
        dtype=np.float64,
    )
    assert np.unique(deltas).size == 7

    # 基准点 y = (0.0, 0.0)；第 2 维设置递增正值使每个候选拥有严格不同的全局距离
    # 顺序（按距离升序）：索引 0..6 对应 deltas[0..6]
    y2 = np.array([10.0, 2.0, 3.0, 4.0, 5.0, 6.0, 11.0], dtype=np.float64)
    X_train = np.column_stack([deltas, y2])
    X_test = np.array([[0.0, 0.0]], dtype=np.float64)

    res = extract_shell_slots(X_train, X_test, k=7, tol=tol)

    # 1) 验证零差值候选判定：中间 5 个点 (-tol, -tol+eps, 0, tol-eps, tol) 属于零差值带，两端 2 个不属于
    expected_zero_by_orig = np.array([False, True, True, True, True, True, False])
    actual_zero_by_orig = np.zeros(7, dtype=bool)
    actual_zero_by_orig[res.cand_indices[0]] = res.zero_diff_mask[0, :, 0]
    assert np.array_equal(actual_zero_by_orig, expected_zero_by_orig)

    # 2) 零差值带内全局距离最小者是 orig_idx=1 (delta=-tol, y2=2.0)，应同时赢得左右槽位
    assert int(res.left_idx[0, 0]) == 1
    assert int(res.right_idx[0, 0]) == 1
    assert bool(res.double_slot_mask[0, 0]) is True

    # 3) 仅保留两端严格左右点 (-tol-eps 与 +tol+eps)：应无零差值候选且左右分别选中 0 和 1
    X_outer = np.array([[-tol - eps, 1.0], [tol + eps, 2.0]], dtype=np.float64)
    res_outer = extract_shell_slots(X_outer, X_test, k=2, tol=tol)
    assert not bool(np.any(res_outer.zero_diff_mask[0, :, 0]))
    assert int(res_outer.left_idx[0, 0]) == 0
    assert int(res_outer.right_idx[0, 0]) == 1
    assert bool(res_outer.double_slot_mask[0, 0]) is False


def test_zero_tolerance_three_point_math():
    """U6b: 零容差数学测试（tol = 0.0，3 个唯一值 {-eps, 0, +eps}）。"""
    eps = 1e-14
    X_test = np.array([[0.0, 0.0]], dtype=np.float64)

    # 含 0.0 情况：仅 delta=0.0 判定为零差值，左右均选中 0.0 触发双槽
    X_3 = np.array(
        [
            [-eps, 1.0],
            [0.0, 5.0],
            [+eps, 2.0],
        ],
        dtype=np.float64,
    )
    res = extract_shell_slots(X_3, X_test, k=3, tol=0.0)
    zero_by_orig = np.zeros(3, dtype=bool)
    zero_by_orig[res.cand_indices[0]] = res.zero_diff_mask[0, :, 0]
    assert np.array_equal(zero_by_orig, np.array([False, True, False]))
    assert int(res.left_idx[0, 0]) == 1
    assert int(res.right_idx[0, 0]) == 1
    assert bool(res.double_slot_mask[0, 0]) is True

    # 不含 0.0 情况：{-eps, +eps} 严格分属左右，不触发双槽
    X_2 = np.array([[-eps, 1.0], [+eps, 2.0]], dtype=np.float64)
    res2 = extract_shell_slots(X_2, X_test, k=2, tol=0.0)
    assert not bool(np.any(res2.zero_diff_mask[0, :, 0]))
    assert int(res2.left_idx[0, 0]) == 0
    assert int(res2.right_idx[0, 0]) == 1
    assert bool(res2.double_slot_mask[0, 0]) is False


def test_step21_baseline_consistency_at_tol_base():
    """U6c: Step 2.1 基线一致性测试（仅在 tol_exp = tol_base = 0.0 时逐项比对）。"""
    assert DEFAULT_SHELL_TOL == 0.0
    eps = 1e-14
    # 涵盖 3 点边界网格、精确相等、单侧缺失与完全重复特征向量
    X_train = np.array(
        [
            [-eps, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [+eps, 2.0, 1.0],
            [0.0, 1.0, 1.0],   # 与索引 1 特征完全重复
            [5.0, -3.0, 2.0],
            [-2.0, 4.0, 0.0],
        ],
        dtype=np.float64,
    )
    y_train = np.array([0, 1, 0, 1, 2, 2], dtype=np.int64)
    X_test = np.array(
        [
            [0.0, 1.0, 1.0],
            [0.0, 0.5, 1.0],
            [-10.0, 10.0, 1.0],
        ],
        dtype=np.float64,
    )

    res = extract_shell_slots(X_train, X_test, k=5, tol=DEFAULT_SHELL_TOL)
    base_counts, base_diag = baselines.compute_shell_slots_by_index(
        X_train, X_test, res.cand_indices
    )
    assert np.array_equal(res.multi_counts, base_counts)
    assert np.array_equal(np.sum(res.multi_counts > 0, axis=1), base_diag["s_uniq"])
    assert np.array_equal(np.sum(res.multi_counts, axis=1), base_diag["s_slots"])

    # 由 extract_shell_slots 派生的 SNI-Multi 概率与 Step 2.1 evaluate_baselines_on_fold 100% 一致
    global_counts = np.bincount(y_train, minlength=3)
    cand_y = y_train[res.cand_indices]
    pred_m_new, proba_m_new = baselines._predict_from_weights(
        res.multi_counts.astype(np.float64),
        res.multi_counts > 0,
        cand_y,
        res.cand_dists,
        3,
        global_counts,
    )
    base_preds, _ = baselines.evaluate_baselines_on_fold(
        X_train, y_train, X_test, n_classes=3, k=5, include_dw_knn=False
    )
    pred_m_base, proba_m_base = base_preds["SNI-Multi"]
    assert np.array_equal(pred_m_new, pred_m_base)
    assert np.allclose(proba_m_new, proba_m_base, rtol=0.0, atol=1e-12)


def test_per_sample_vote_share_calculation():
    """U7: 逐样本票权比例计算（空壳 NaN 剔除，严格区别于均值之比与空壳误记 1.0）。"""
    shares = np.array([1.0 / 2.0, 9.0 / 10.0, np.nan], dtype=np.float64)
    summary = summarize_vote_share_vector(shares)

    assert summary["n_valid"] == 2
    assert np.isclose(summary["mean"], 0.70, atol=1e-12)
    assert np.isclose(summary["median"], 0.70, atol=1e-12)
    assert np.isclose(summary["pct_gt_50"], 0.50, atol=1e-12)
    assert np.isclose(summary["pct_gt_75"], 0.50, atol=1e-12)
    # 明确不同于错误均值之比 (1+9)/(2+10)=0.8333 与空壳记 1.0 的 (0.5+0.9+1.0)/3=0.80
    assert not np.isclose(summary["mean"], 10.0 / 12.0, atol=1e-3)
    assert not np.isclose(summary["mean"], 0.80, atol=1e-3)

    # 全空壳边界
    empty_summary = summarize_vote_share_vector(np.array([np.nan, np.nan]))
    assert empty_summary["n_valid"] == 0
    assert np.isnan(empty_summary["mean"])


def test_heart_diagnostics_hand_verified():
    """U8: Heart 诊断指标手算正确（一致率/错误重合率、分组零差值与双槽、壳组成与 |S_uniq|/K）。"""
    # 1) 8 样本预测一致率与错误重合率手算
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    y_ref = np.array([0, 0, 1, 1, 1, 1, 0, 1], dtype=np.int64)  # 错: {2, 3, 6} (3)
    y_tgt = np.array([0, 1, 1, 0, 1, 1, 0, 1], dtype=np.int64)  # 错: {1, 2, 6} (3)
    # 一致样本: {0, 2, 4, 5, 6, 7} -> 6/8 = 0.75
    # 交集错: {2, 6} (2); 并集错: {1, 2, 3, 6} (4)
    ov = compute_agreement_and_error_overlap(y_true, y_ref, y_tgt)
    assert np.isclose(ov["pred_agreement"], 6.0 / 8.0, atol=1e-12)
    assert np.isclose(ov["err_jaccard"], 2.0 / 4.0, atol=1e-12)
    assert np.isclose(ov["err_cov_target_by_ref"], 2.0 / 3.0, atol=1e-12)
    assert np.isclose(ov["err_cov_ref_by_target"], 2.0 / 3.0, atol=1e-12)
    assert ov["n_both_correct"] == 4
    assert ov["n_both_wrong"] == 2
    assert ov["n_ref_only_wrong"] == 1
    assert ov["n_target_only_wrong"] == 1

    # 2) 2 连续 + 2 离散玩具集：分组零差值与双槽命中率 + 壳组成手算
    X_tr = np.array(
        [
            [0.1, 0.2, 0.0, 1.0],
            [0.4, 0.8, 0.0, 0.0],
            [0.7, 0.1, 1.0, 1.0],
            [0.9, 0.9, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    y_tr = np.array([0, 0, 1, 1], dtype=np.int64)
    X_te = np.array([[0.5, 0.5, 0.0, 1.0]], dtype=np.float64)

    res = extract_shell_slots(X_tr, X_te, k=4, tol=0.0)
    grp = compute_group_zero_diff_and_double_slot(
        res, {"continuous": [0, 1], "discrete": [2, 3]}
    )
    # 连续列没有任何相等值 -> cand_zero=0, dbl_hit=0
    assert np.isclose(grp["continuous"]["cand_zero_diff_rate"][0], 0.0, atol=1e-12)
    assert np.isclose(grp["continuous"]["double_slot_hit_rate"][0], 0.0, atol=1e-12)
    # 离散列：col2 有 2/4 相等，col3 有 2/4 相等 -> cand_zero=(2+2)/(2*4)=0.5; 两列均命中双槽 -> dbl_hit=1.0
    assert np.isclose(grp["discrete"]["cand_zero_diff_rate"][0], 0.5, atol=1e-12)
    assert np.isclose(grp["discrete"]["double_slot_hit_rate"][0], 1.0, atol=1e-12)

    comp = compute_shell_composition_per_sample(res, y_tr, n_classes=2)
    s_uniq = int(comp["s_uniq"][0])
    assert s_uniq >= 2
    assert np.isclose(comp["shell_to_k_ratio"][0], s_uniq / 4.0, atol=1e-12)
    assert comp["shell_n_classes"][0] == 2.0
    assert comp["is_pure_shell"][0] == 0.0
    assert comp["is_mixed_shell"][0] == 1.0
    assert np.isclose(np.sum(comp["uniq_class_props"][0]), 1.0, atol=1e-12)


def test_feature_grouping_and_confusion_metrics(tmp_path: Path):
    """U9: 特征分组（含后缀类型与折内删列重映射）及混淆矩阵/逐类指标（含零预测类）。"""
    mock_manifest = {
        "datasets": {
            "heart": {
                "feature_names": ["age", "sex", "chest", "ca", "oldpeak"],
                "feature_types": {
                    "age": "continuous",
                    "sex": "binary",
                    "chest": "nominal_4",
                    "ca": "ordinal_count_0_3",
                    "oldpeak": "continuous",
                },
            }
        }
    }
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(mock_manifest), encoding="utf-8")

    full = load_heart_feature_groups(mpath, kept_cols=None)
    assert full["continuous"] == [0, 4]
    assert full["discrete"] == [1, 2, 3]
    assert full["binary"] == [1]
    assert full["nominal"] == [2]
    assert full["ordinal"] == [3]

    # 模拟折内剔除列 1 (sex) 后重映射
    remapped = load_heart_feature_groups(mpath, kept_cols=[0, 2, 3, 4])
    assert remapped["feature_names"] == ["age", "chest", "ca", "oldpeak"]
    assert remapped["continuous"] == [0, 3]
    assert remapped["discrete"] == [1, 2]
    assert remapped["binary"] == []
    assert remapped["nominal"] == [1]
    assert remapped["ordinal"] == [2]

    # 含零预测类场景（全部预测为类 0）
    y_true = np.array([0, 0, 0, 1, 1], dtype=np.int64)
    y_pred = np.array([0, 0, 0, 0, 0], dtype=np.int64)
    cm_res = compute_per_class_metrics(y_true, y_pred, n_classes=2)
    assert np.array_equal(cm_res["confusion_matrix"], np.array([[3, 0], [2, 0]]))
    assert np.allclose(cm_res["pred_class_ratios"], np.array([1.0, 0.0]), atol=1e-12)
    assert np.allclose(cm_res["per_class_precision"], np.array([0.6, 0.0]), atol=1e-12)
    assert np.allclose(cm_res["per_class_recall"], np.array([1.0, 0.0]), atol=1e-12)
    assert np.allclose(cm_res["per_class_f1"], np.array([0.75, 0.0]), atol=1e-12)


def test_holm_bh_merged_aux_and_bonferroni_dunn_holm():
    """U10: Holm / BH（含 NaN 透传、F2+F3 36 项、合并辅助族与跨指标安全阀）、校正 CI 及正态近似控制算法比较。"""
    p_vec = [0.005, 0.02, 0.04, 0.20, np.nan]
    p_holm = holm_bonferroni_adjust(p_vec)
    p_bh = benjamini_hochberg_adjust(p_vec)

    assert np.allclose(p_holm[:4], np.array([0.02, 0.06, 0.08, 0.20]), atol=1e-12)
    assert np.isnan(p_holm[4])
    assert np.allclose(p_bh[:4], np.array([0.02, 0.04, 0.04 * 4.0 / 3.0, 0.20]), atol=1e-12)
    assert np.isnan(p_bh[4])

    # 检验 F2+F3 (m=36), F2-Aux (m=96), F3-Aux (m=12), AllMetrics (m=128, 144) 单调性与边界
    for m in (12, 36, 96, 128, 144):
        raw = np.linspace(0.0005, 0.5, m)
        adj_h = holm_bonferroni_adjust(raw)
        adj_b = benjamini_hochberg_adjust(raw)
        assert np.all((adj_h >= 0.0) & (adj_h <= 1.0))
        assert np.all((adj_b >= 0.0) & (adj_b <= 1.0))
        assert np.all(np.diff(adj_h) >= -1e-15)
        assert np.all(np.diff(adj_b) >= -1e-15)
        assert np.all(adj_h >= adj_b - 1e-15)

    # 验证 Nadeau & Bengio 校正 95% CI（5x10 折，corr_factor = 1/50 + 1/4 = 0.27, df = 49）
    rng = np.random.default_rng(42)
    a = rng.normal(0.82, 0.03, size=50)
    b = rng.normal(0.80, 0.03, size=50)
    lo, hi = nadeau_bengio_corrected_ci(a, b, n_splits=5, confidence=0.95)
    diffs = a - b
    se_exp = np.sqrt(0.27 * np.var(diffs, ddof=1))
    t_crit = scipy_stats.t.ppf(0.975, df=49)
    assert np.isclose(lo, np.mean(diffs) - t_crit * se_exp, atol=1e-12)
    assert np.isclose(hi, np.mean(diffs) + t_crit * se_exp, atol=1e-12)

    # 验证基于正态近似的 Bonferroni-Dunn 型控制算法比较（显著矩阵 vs 无差异矩阵）
    algos = ["kNN", "DW-kNN", "SNI-Multi", "SNI-Set", "SNI-DimCap"]
    # 显著情形：SNI-DimCap 始终排名第 1，其余依次排名 2..5
    sig_mat = np.tile(np.array([0.70, 0.75, 0.80, 0.85, 0.95]), (8, 1))
    res_sig = friedman_holm_posthoc(sig_mat, algos, control_algo="SNI-DimCap", higher_is_better=True)
    assert res_sig["method"] == "normal_approx_bonferroni_dunn_control_vs_all_holm"
    assert np.isclose(res_sig["se"], np.sqrt(5 * 6 / (6 * 8)), atol=1e-12)
    assert res_sig["omnibus_rejected"] is True
    assert res_sig["average_ranks"]["SNI-DimCap"] == 1.0
    pw_map = {item["other_algo"]: item for item in res_sig["pairwise"]}
    # 控制算法(rank=1) vs kNN(rank=5): z = -4 / sqrt(0.625)
    exp_z = -4.0 / np.sqrt(0.625)
    assert np.isclose(pw_map["kNN"]["z_stat"], exp_z, atol=1e-12)
    assert pw_map["kNN"]["rejected"] is True

    # 无差异情形：所有算法得分完全相同 -> 总体门控不通过且所有成对检验均为 False
    tie_mat = np.full((8, 5), 0.80, dtype=np.float64)
    res_tie = friedman_holm_posthoc(tie_mat, algos, control_algo="SNI-DimCap", higher_is_better=True)
    assert res_tie["omnibus_rejected"] is False
    assert all(not item["rejected"] for item in res_tie["pairwise"])