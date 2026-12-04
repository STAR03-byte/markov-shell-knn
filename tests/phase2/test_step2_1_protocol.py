import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from msni.baselines import compute_shell_slots_by_index, evaluate_baselines_on_fold
from msni.datasets import prepare_all_phase2_datasets, load_verified_dataset
from msni.metrics import (
    aggregate_shell_diagnostics,
    compute_clipped_log_loss,
    compute_multiclass_brier,
)
from msni.preprocessing import FoldPreprocessor, preprocess_fold
from msni.splits import (
    build_fold_assignment,
    iter_folds,
    load_verified_splits,
    prepare_all_phase2_splits,
)
from msni.stats import (
    compute_average_ranks,
    compute_win_tie_loss,
    friedman_test_across_datasets,
    nadeau_bengio_corrected_t_test,
)


def test_zero_leakage_imputation_and_zero_variance_drop():
    """验证训练折中位数填补与零方差剔除完全不受测试折影响（选项 A）。"""
    X_tr = np.array([
        [1.0, 0.0, np.nan, 10.0],
        [2.0, 0.0, 4.0, 20.0],
        [3.0, 0.0, 8.0, 30.0],
        [4.0, 0.0, 12.0, 40.0],
    ])
    X_te_a = np.array([[2.5, 0.0, np.nan, 25.0]])
    # 极端篡改测试集常量列与缺失列，不应影响训练集拟合的任何参数
    X_te_b = np.array([[2.5, 999.0, 1e6, 25.0]])

    X_tr_a, X_te_a_p, prep_a = preprocess_fold(X_tr, X_te_a, norm_mode="minmax_01", drop_zero_variance=True)
    X_tr_b, _, prep_b = preprocess_fold(X_tr, X_te_b, norm_mode="minmax_01", drop_zero_variance=True)

    assert np.array_equal(X_tr_a, X_tr_b)
    assert prep_a.original_dim_ == 4
    assert prep_a.effective_dim_ == 3
    assert prep_a.dropped_cols_ == [1]
    assert X_te_a_p.shape == (1, 3)
    assert not np.any(np.isnan(X_tr_a))
    assert not np.any(np.isnan(X_te_a_p))
    # 训练折列 2 的非空值为 [4, 8, 12]，中位数=8.0 -> minmax 映射为 (8-4)/(12-4)=0.5
    assert np.isclose(X_te_a_p[0, 1], 0.5)


def test_track_a_paper_zscore_range_and_track_b_minmax_rank_equivalence():
    """验证 Track A 两步归一化无 NaN 且在欧氏排序上与 Track B 一致（仅作数学自检）。"""
    rng = np.random.default_rng(7)
    X_tr = rng.normal(loc=[10, -5, 100], scale=[2, 0.5, 50], size=(40, 3))
    X_te = rng.normal(loc=[10, -5, 100], scale=[2, 0.5, 50], size=(10, 3))

    X_tr_a, X_te_a, _ = preprocess_fold(X_tr, X_te, norm_mode="paper_zscore_range")
    X_tr_b, X_te_b, _ = preprocess_fold(X_tr, X_te, norm_mode="minmax_01")

    assert not np.any(np.isnan(X_tr_a)) and not np.any(np.isnan(X_te_a))
    # 两步公式与 minmax_01 成正比例平移，故欧氏距离矩阵按同一正因子缩放
    d_a = np.linalg.norm(X_te_a[:, None, :] - X_tr_a[None, :, :], axis=2)
    d_b = np.linalg.norm(X_te_b[:, None, :] - X_tr_b[None, :, :], axis=2)
    ratios = d_a[d_b > 0] / d_b[d_b > 0]
    assert np.allclose(ratios, ratios[0], atol=1e-10)


def test_glass_like_5x10_stratified_splits_and_sha256_tamper_detection(tmp_path):
    """验证最小类=9 样本时 5×10 折每折全类覆盖，且 SHA-256 能检测文件篡改。"""
    y_glass_like = np.array([0] * 70 + [1] * 76 + [2] * 17 + [3] * 13 + [4] * 9 + [5] * 29)
    fa = build_fold_assignment(y_glass_like, n_splits=5, n_repeats=10, random_state=2026)
    assert fa.shape == (10, len(y_glass_like))

    for _, _, _, tr_idx, te_idx in iter_folds(fa):
        assert len(np.intersect1d(tr_idx, te_idx)) == 0
        assert len(tr_idx) + len(te_idx) == len(y_glass_like)
        counts = np.bincount(y_glass_like[te_idx], minlength=6)
        assert np.all(counts >= 1)

    # 在临时目录验证内置数据集 manifest 与 split SHA-256 校验与防篡改
    prepare_all_phase2_datasets(tmp_path, dataset_keys=("iris",), force_rebuild=True)
    prepare_all_phase2_splits(tmp_path, dataset_keys=("iris",), force_rebuild=True)
    ds = load_verified_dataset("iris", tmp_path)
    fa_iris, _ = load_verified_splits("iris", tmp_path)
    assert ds.X.shape == (150, 4) and fa_iris.shape == (10, 150)

    # 篡改 npz 文件字节 -> 必须触发 ValueError
    npz_file = tmp_path / "datasets" / "iris.npz"
    npz_file.write_bytes(npz_file.read_bytes() + b"corrupted")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_verified_dataset("iris", tmp_path)


def test_index_based_shell_counts_for_duplicate_feature_vectors():
    """验证两个不同训练样本具有完全相同特征向量时，按训练索引 j 区分计数，不错误合并。"""
    # 索引 0 与索引 1 坐标完全相同，索引 2 在右侧
    X_tr = np.array([
        [0.0, 0.0],
        [0.0, 0.0],
        [1.0, 1.0],
    ])
    X_q = np.array([[0.5, 0.5]])
    cand_idx = np.array([[0, 1, 2]])
    slot_counts, diag = compute_shell_slots_by_index(X_tr, X_q, cand_idx)

    # 坐标平局按 cand_idx 升序 -> 索引 0 占两维左槽，索引 1 不被合并进索引 0，索引 2 占两维右槽
    assert slot_counts.tolist() == [[2, 0, 2]]
    assert diag["s_uniq"].tolist() == [2]
    assert diag["s_slots"].tolist() == [4]
    assert diag["miss_sides"].tolist() == [0]
    assert diag["d_eff"].tolist() == [2]


def test_per_sample_shell_identity_with_varying_d_eff_across_folds():
    """验证跨折不同 d_eff 时，逐样本恒等式 |S_slots(y)| + MissSides(y) == 2*d_eff(y) 与 MissSide% 精确汇总。"""
    per_sample = {
        "s_uniq": np.array([2, 3]),
        "s_slots": np.array([6, 4]),       # 样本 0: d_eff=4 -> 2*d_eff=8 -> miss=2 (25%)
        "miss_sides": np.array([2, 2]),    # 样本 1: d_eff=3 -> 2*d_eff=6 -> miss=2 (33.333%)
        "d_eff": np.array([4, 3]),
        "repeat_pts": np.array([2, 1]),
        "max_rep": np.array([4, 2]),
        "empty_shell": np.array([False, False]),
    }
    agg = aggregate_shell_diagnostics(per_sample)
    expected_miss_pct = np.mean([2.0 / 8.0, 2.0 / 6.0]) * 100.0
    assert np.isclose(agg["miss_side_pct"], expected_miss_pct)
    assert agg["d_eff_min"] == 3.0 and agg["d_eff_max"] == 4.0

    # 破坏恒等式必须立刻抛 AssertionError
    bad = dict(per_sample)
    bad["miss_sides"] = np.array([1, 2])
    with pytest.raises(AssertionError):
        aggregate_shell_diagnostics(bad)


def test_baseline_probabilities_dw_knn_zero_distance_and_metrics():
    """验证 4 个基线概率合法性、DW-kNN 零距处理、Brier Score 与截断 Log-Loss。"""
    X_tr = np.array([
        [0.0, 0.0],  # exact zero distance to query 0 (class 1)
        [0.0, 0.0],  # exact zero distance to query 0 (class 0)
        [0.2, 0.2],  # class 0
        [0.8, 0.8],  # class 2
        [1.0, 1.0],  # class 2
    ])
    y_tr = np.array([1, 0, 0, 2, 2])
    X_te = np.array([
        [0.0, 0.0],  # hits Z_0 = {0, 1}
        [0.9, 0.9],  # normal non-zero distances
    ])

    preds, diag = evaluate_baselines_on_fold(
        X_tr, y_tr, X_te, n_classes=3, k=5, distance_metric="euclidean", include_dw_knn=True
    )
    assert set(preds.keys()) == {"kNN", "DW-kNN", "SNI-Multi", "SNI-Set"}
    assert np.array_equal(diag["s_slots"] + diag["miss_sides"], 2 * diag["d_eff"])

    # DW-kNN 对查询点 0 仅在 Z_0={0(cls 1), 1(cls 0)} 上等权 -> [0.5, 0.5, 0.0]
    _, p_dw = preds["DW-kNN"]
    assert np.allclose(p_dw[0], [0.5, 0.5, 0.0])

    y_te = np.array([0, 2])
    for name, (yp, prob) in preds.items():
        assert prob.shape == (2, 3)
        assert np.allclose(prob.sum(axis=1), 1.0)
        brier = compute_multiclass_brier(y_te, prob)
        ll = compute_clipped_log_loss(y_te, prob, eps=1e-6)
        assert 0.0 <= brier <= 2.0
        assert np.isfinite(ll) and ll > 0.0


def test_nadeau_bengio_50_folds_and_friedman_stats():
    """验证 Nadeau & Bengio 50 折校正系数 1/50 + 1/4 = 0.27、df=49 及多数据集统计接口。"""
    rng = np.random.default_rng(2026)
    scores_a = rng.normal(90.0, 1.5, size=50)
    scores_b = scores_a - 0.8 + rng.normal(0.0, 0.5, size=50)

    res = nadeau_bengio_corrected_t_test(scores_a, scores_b, n_splits=5)
    assert res["n_folds"] == 50
    assert res["df"] == 49
    assert np.isclose(res["correction_factor"], 1.0 / 50.0 + 1.0 / 4.0)
    assert np.isclose(res["correction_factor"], 0.27)
    assert "not treated as independent" in str(res["method_note"]).lower()

    mat = np.array([
        [95.0, 94.0, 96.0],
        [88.0, 89.0, 91.0],
        [80.0, 79.0, 82.0],
        [75.0, 76.0, 77.0],
    ])
    wtl = compute_win_tie_loss(mat[:, 2], mat[:, 0], higher_is_better=True)
    assert wtl == {"win": 4, "tie": 0, "loss": 0}
    fr = friedman_test_across_datasets(mat, ["A", "B", "C"], higher_is_better=True)
    assert fr["average_ranks"]["C"] == 1.0
    assert 0.0 <= fr["p_value"] <= 1.0