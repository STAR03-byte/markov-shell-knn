import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sni.shell_neighbor import OriginalSNI


def _toy_data():
    X = np.array([
        [4.2, 4.6],  # 0: P1, y=0
        [6.0, 5.5],  # 1: P2, y=1
        [3.5, 6.0],  # 2: P3, y=1
        [6.5, 4.5],  # 3: P4, y=1
        [5.5, 2.5],  # 4: P5, y=1
        [2.0, 2.0],  # 5: P6, y=0
        [8.0, 8.0],  # 6: P7, y=0
        [9.0, 5.0],  # 7: P8, y=0
    ])
    y = np.array([0, 1, 1, 1, 1, 0, 0, 0])
    return X, y


def test_toy_T_A_shell_and_tie_break():
    """验证 T_A=(5.0, 5.0) 的候选集、重复选点、两级平票打破与去重差异。"""
    X, y = _toy_data()
    x_q = np.array([5.0, 5.0])

    # 不去重（保留槽位）：P1 出现 2 次 (y=0)，P5 和 P2 各 1 次 (y=1) -> 2:2 平票
    # 全局频次 4:4 仍平票 -> 比壳内最小距离 d(P1) < d(P2) -> 预测 0
    m_keep = OriginalSNI(s=5, task="classification", deduplicate=False).fit(X, y)
    pred_keep, info = m_keep.predict_one(x_q)
    assert info["cand_indices"] == [0, 1, 3, 2, 4]
    assert info["per_dim_shell"] == [(0, 4), (0, 1)]
    assert info["repeat_counts"] == {0: 2, 4: 1, 1: 1}
    assert info["missing_sides"] == 0
    assert pred_keep == 0

    # 去重后投票：{P1(0), P5(1), P2(1)} -> 类 1 以 2:1 胜出 -> 预测 1
    m_dedup = OriginalSNI(s=5, task="classification", deduplicate=True).fit(X, y)
    pred_dedup, _ = m_dedup.predict_one(x_q)
    assert pred_dedup == 1


def test_toy_T_B_missing_side_and_exact_coord():
    """验证 T_B=(1.5, 2.5) 的单侧缺失(None)及坐标恰好相等(diff==0)边界。"""
    X, y = _toy_data()
    x_q = np.array([1.5, 2.5])

    m_keep = OriginalSNI(s=5, task="classification", deduplicate=False).fit(X, y)
    pred_keep, info = m_keep.predict_one(x_q)
    assert info["cand_indices"] == [5, 0, 4, 2, 3]
    # 维度1无左近邻 -> None；维度2中 P5 的 X_2 == 2.5 同时满足 <= 和 >=
    assert info["per_dim_shell"] == [(None, 5), (4, 4)]
    assert info["missing_sides"] == 1
    assert pred_keep == 1

    # 去重后 {P6(0), P5(1)} 平票，全局频次相同，d(P6) < d(P5) -> 预测 0
    m_dedup = OriginalSNI(s=5, task="classification", deduplicate=True).fit(X, y)
    pred_dedup, _ = m_dedup.predict_one(x_q)
    assert pred_dedup == 0


def test_tie_break_by_global_frequency():
    """验证 Section 4.3 第一级平票规则：优先选训练集全局频次更高的类别。"""
    X = np.array([
        [0.0, 0.0],  # 0, y=0 (离查询点更近)
        [2.0, 0.0],  # 1, y=1 (离查询点更远，但类1全局更多)
        [10.0, 10.0],  # 2, y=1
        [11.0, 11.0],  # 3, y=1
    ])
    y = np.array([0, 1, 1, 1])
    model = OriginalSNI(s=2, task="classification", deduplicate=True).fit(X, y)
    pred, _ = model.predict_one(np.array([0.8, 0.0]))
    assert pred == 1


def test_regression_edge_cases():
    """验证连续插补在 m=1 和零距离重合点时不出现除零或 NaN。"""
    X = np.array([[1.0, 1.0], [2.0, 2.0]])
    y = np.array([10.0, 20.0])

    # 重合点（距离为 0）
    model = OriginalSNI(s=1, task="regression").fit(X, y)
    pred_zero, _ = model.predict_one(np.array([1.0, 1.0]))
    assert pred_zero == pytest.approx(10.0)

    # 常规两壳点
    model2 = OriginalSNI(s=2, task="regression", deduplicate=True).fit(X, y)
    pred_mid, _ = model2.predict_one(np.array([1.5, 1.5]))
    assert pred_mid == pytest.approx(15.0)


def test_batch_predict_matches_scalar_on_iris_and_wine():
    """严格断言：向量化 predict_batch 与逐点 predict_one 输出 100% 一致。"""
    from sklearn.datasets import load_iris, load_wine
    from sni.knni import OriginalKNNI
    from sni.preprocessing import SNIScaler

    for loader in (load_iris, load_wine):
        X, y = loader(return_X_y=True)
        X_tr, y_tr = X[:-30], y[:-30]
        X_te = X[-30:]
        scaler = SNIScaler("minmax_01")
        X_tr = scaler.fit_transform(X_tr)
        X_te = scaler.transform(X_te)

        for metric in ("euclidean", "centered_euclidean"):
            for dedup in (False, True):
                sni = OriginalSNI(
                    s=10, task="classification", distance_metric=metric, deduplicate=dedup
                ).fit(X_tr, y_tr)
                scalar_preds = np.array([sni.predict_one(x)[0] for x in X_te])
                batch_preds = sni.predict_batch(X_te)
                assert np.array_equal(scalar_preds, batch_preds)

            knni = OriginalKNNI(k=10, task="classification", distance_metric=metric).fit(
                X_tr, y_tr
            )
            scalar_k = np.array([knni.predict_one(x) for x in X_te])
            batch_k = knni.predict_batch(X_te)
            assert np.array_equal(scalar_k, batch_k)


def test_batch_regression_matches_scalar():
    """验证回归模式下 predict_batch 与 predict_one 数值完全一致。"""
    rng = np.random.default_rng(7)
    X_tr = rng.uniform(0, 1, size=(60, 5))
    y_tr = X_tr[:, 0] * 3.0 - X_tr[:, 1] * 2.0 + rng.normal(0, 0.05, size=60)
    X_te = rng.uniform(0, 1, size=(20, 5))

    for dedup in (False, True):
        sni = OriginalSNI(s=8, task="regression", deduplicate=dedup).fit(X_tr, y_tr)
        scalar_preds = np.array([sni.predict_one(x)[0] for x in X_te])
        batch_preds = sni.predict_batch(X_te)
        assert np.allclose(scalar_preds, batch_preds, atol=1e-12)