import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sni.mixed_distance import MixedSNIScaler, compute_mixed_distance_matrix
from sni.mixed_sni import MixedOriginalKNNI, MixedOriginalSNI, select_s_mixed_loocv
from sni.shell_neighbor import OriginalSNI


def test_mixed_sni_pure_continuous_matches_original_sni():
    """纯连续特征下，MixedOriginalSNI 必须与 OriginalSNI 数值 100% 一致。"""
    rng = np.random.default_rng(123)
    X_tr = rng.uniform(0, 1, size=(80, 6))
    y_tr = 2.0 * X_tr[:, 0] - 1.5 * X_tr[:, 2] + rng.normal(0, 0.1, size=80)
    X_te = rng.uniform(0, 1, size=(25, 6))

    for metric in ("euclidean", "centered_euclidean"):
        for dedup in (False, True):
            orig = OriginalSNI(
                s=8, task="regression", distance_metric=metric, deduplicate=dedup
            ).fit(X_tr, y_tr)
            mixed = MixedOriginalSNI(
                s=8,
                cont_cols=list(range(6)),
                cont_metric=metric,
                deduplicate=dedup,
            ).fit(X_tr, y_tr)
            assert np.allclose(orig.predict_batch(X_te), mixed.predict_batch(X_te), atol=1e-12)


def test_section42_binary_and_categorical_distances():
    """验证 Section 4.2.2 对称/非对称二元距离与 Section 4.2.3 多分类距离手算结果。"""
    X_q = np.array([[1.0, 0.0, 2.0, 1.0]])
    X_r = np.array([
        [1.0, 0.0, 2.0, 1.0],  # 完全一致
        [1.0, 1.0, 2.0, 0.0],  # 二元: q=1, s=1 -> sym=1/2, asym=1/2; 分类: 1/2 mismatch
        [0.0, 0.0, 0.0, 0.0],  # 二元: q=0, r=1, t=1 -> sym=1/2, asym=1/1=1.0; 分类: 2/2 mismatch
    ])
    d_sym = compute_mixed_distance_matrix(X_q, X_r, cont_cols=[], bin_cols=[0, 1], bin_symmetric=True)
    assert np.allclose(d_sym[0], [0.0, 0.5, 0.5])

    d_asym = compute_mixed_distance_matrix(X_q, X_r, cont_cols=[], bin_cols=[0, 1], bin_symmetric=False)
    assert np.allclose(d_asym[0], [0.0, 0.5, 1.0])

    d_cat = compute_mixed_distance_matrix(X_q, X_r, cont_cols=[], cat_cols=[2, 3])
    assert np.allclose(d_cat[0], [0.0, 0.5, 1.0])


def test_mixed_shell_discrete_proximity_and_scaler():
    """验证离散列不被缩放，且 Section 4.4 值相等邻近规则在回归中正常预测。"""
    X_tr = np.array([
        [0.0, 10.0, 100.0],
        [0.0, 12.0, 110.0],
        [1.0, 11.0, 105.0],
        [1.0, 20.0, 200.0],
    ])
    y_tr = np.array([10.0, 12.0, 50.0, 60.0])
    X_te = np.array([[0.0, 11.0, 105.0]])

    scaler = MixedSNIScaler(cont_cols=[1, 2], mode="minmax_01")
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    # 离散列 0 保持原编码不变
    assert np.array_equal(X_tr_s[:, 0], X_tr[:, 0])

    s_opt = select_s_mixed_loocv(
        X_tr_s, y_tr, [1, 2, 3], cont_cols=[1, 2], bin_cols=[0], cont_metric="euclidean"
    )
    assert s_opt in (1, 2, 3)

    sni = MixedOriginalSNI(
        s=3, cont_cols=[1, 2], bin_cols=[0], cont_metric="euclidean"
    ).fit(X_tr_s, y_tr)
    knni = MixedOriginalKNNI(
        k=3, cont_cols=[1, 2], bin_cols=[0], cont_metric="euclidean"
    ).fit(X_tr_s, y_tr)

    pred_s = sni.predict_batch(X_te_s)[0]
    pred_k = knni.predict_batch(X_te_s)[0]
    assert np.isfinite(pred_s) and np.isfinite(pred_k)