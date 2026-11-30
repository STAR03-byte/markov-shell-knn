"""
Zhang (2011) Section 4.1 混合属性预处理与 Section 4.2 混合属性距离度量。
支持：
- 4.2.1 连续属性: centered_euclidean / euclidean
- 4.2.2 二元属性: 对称 (r+s)/(q+r+s+t) 与非对称 (r+s)/(q+r+s)
- 4.2.3 多分类属性: (p-m)/p
- 4.2.5 组合距离: per_attribute (默认，按属性数加权) / paper_type_avg (按类型均权)
"""

from typing import Sequence
import numpy as np
from scipy.spatial.distance import cdist

from sni.preprocessing import SNIScaler
from sni.shell_neighbor import transform_for_distance


class MixedSNIScaler:
    """仅对连续属性列执行 SNIScaler（仅在训练集 fit，防数据泄漏），离散列保持原编码。"""

    def __init__(self, cont_cols: Sequence[int], mode: str = "minmax_01"):
        self.cont_cols = list(cont_cols)
        self.mode = mode
        self.scaler_ = SNIScaler(mode=mode) if len(self.cont_cols) > 0 else None

    def fit(self, X: np.ndarray) -> "MixedSNIScaler":
        X = np.asarray(X, dtype=float)
        if self.scaler_ is not None:
            self.scaler_.fit(X[:, self.cont_cols])
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_out = np.asarray(X, dtype=float).copy()
        if self.scaler_ is not None:
            X_out[:, self.cont_cols] = self.scaler_.transform(X_out[:, self.cont_cols])
        return X_out

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def compute_mixed_distance_matrix(
    X_query: np.ndarray,
    X_ref: np.ndarray,
    cont_cols: Sequence[int],
    bin_cols: Sequence[int] = (),
    cat_cols: Sequence[int] = (),
    cont_metric: str = "centered_euclidean",
    bin_symmetric: bool = True,
    combine_mode: str = "per_attribute",
) -> np.ndarray:
    """
    批量计算 X_query (n_q, d) 到 X_ref (n_r, d) 的混合属性距离矩阵，形状 (n_q, n_r)。
    """
    X_query = np.asarray(X_query, dtype=float)
    X_ref = np.asarray(X_ref, dtype=float)
    n_q, n_r = X_query.shape[0], X_ref.shape[0]

    cont_cols = list(cont_cols)
    bin_cols = list(bin_cols)
    cat_cols = list(cat_cols)

    n_c = len(cont_cols)
    n_b = len(bin_cols)
    n_cat = len(cat_cols)
    n_total = n_c + n_b + n_cat
    if n_total == 0:
        raise ValueError("At least one conditional attribute column is required.")

    # 1. Section 4.2.1 连续属性距离
    d_cont = None
    if n_c > 0:
        Q_c = X_query[:, cont_cols]
        R_c = X_ref[:, cont_cols]
        # 仅 1 个连续特征时减均值会恒为 0，自动回退普通欧氏差
        eff_metric = cont_metric if n_c > 1 else "euclidean"
        Q_d = transform_for_distance(Q_c, metric=eff_metric)
        R_d = transform_for_distance(R_c, metric=eff_metric)
        d_cont = cdist(Q_d, R_d, metric="euclidean")

    # 若为纯连续属性数据集，直接返回原生连续距离（与 Step 1/2A/2B-1 完全等价）
    if n_b == 0 and n_cat == 0:
        return d_cont

    # 2. Section 4.2.2 二元属性距离
    d_bin = None
    if n_b > 0:
        Q_b = (X_query[:, bin_cols] != 0).astype(np.int8)
        R_b = (X_ref[:, bin_cols] != 0).astype(np.int8)
        mismatch = (Q_b[:, None, :] != R_b[None, :, :]).sum(axis=2).astype(float)
        if bin_symmetric:
            d_bin = mismatch / float(n_b)
        else:
            q_both_one = (
                (Q_b[:, None, :] == 1) & (R_b[None, :, :] == 1)
            ).sum(axis=2).astype(float)
            denom = q_both_one + mismatch
            d_bin = np.where(denom > 0.0, mismatch / np.where(denom > 0.0, denom, 1.0), 0.0)

    # 3. Section 4.2.3 多分类属性距离 (p - m) / p
    d_cat = None
    if n_cat > 0:
        Q_cat = X_query[:, cat_cols]
        R_cat = X_ref[:, cat_cols]
        mismatch_cat = (Q_cat[:, None, :] != R_cat[None, :, :]).sum(axis=2).astype(float)
        d_cat = mismatch_cat / float(n_cat)

    # 4. Section 4.2.5 组合距离
    if combine_mode == "per_attribute":
        total = np.zeros((n_q, n_r), dtype=float)
        if d_cont is not None:
            # 将连续欧氏距离按 sqrt(n_c) 归一化到单维均方尺度后再乘属性数 n_c
            total += np.sqrt(float(n_c)) * d_cont
        if d_bin is not None:
            total += float(n_b) * d_bin
        if d_cat is not None:
            total += float(n_cat) * d_cat
        return total / float(n_total)
    elif combine_mode == "paper_type_avg":
        parts = [d for d in (d_cont, d_bin, d_cat) if d is not None]
        return np.sum(parts, axis=0) / float(len(parts))
    else:
        raise ValueError(f"Unsupported combine_mode: {combine_mode}")