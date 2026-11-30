"""
特征归一化预处理模块（对应 Zhang 2011 Section 4.1）。
严格遵循只在训练集(完整数据 D_r)上 fit、再 transform 测试集的防泄漏原则。
"""

import numpy as np


class SNIScaler:
    def __init__(self, mode: str = "minmax_01"):
        """
        mode 可选:
        - "minmax_01": 线性缩放到 [0, 1]（对应 Section 4.1 文字描述）
        - "paper_zscore_range": 先 Z-score 再乘 max_range / range_j（严格对应 Section 4.1 公式）
        - "zscore": 标准 Z-score 标准化
        - "none": 不做缩放（用于对照原始尺度）
        """
        if mode not in ("minmax_01", "paper_zscore_range", "zscore", "none"):
            raise ValueError(f"Unsupported norm mode: {mode}")
        self.mode = mode

    def fit(self, X: np.ndarray) -> "SNIScaler":
        X = np.asarray(X, dtype=float)
        if self.mode == "none":
            return self

        self.mean_ = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        self.std_ = np.where(std > 0.0, std, 1.0)

        if self.mode == "minmax_01":
            self.min_ = np.min(X, axis=0)
            span = np.max(X, axis=0) - self.min_
            self.span_ = np.where(span > 0.0, span, 1.0)
        elif self.mode == "paper_zscore_range":
            temp = (X - self.mean_) / self.std_
            ranges = np.ptp(temp, axis=0)
            max_range = float(np.max(ranges)) if ranges.size > 0 else 1.0
            self.range_scale_ = np.where(ranges > 0.0, max_range / ranges, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self.mode == "none":
            return X.copy()
        if self.mode == "minmax_01":
            return (X - self.min_) / self.span_
        temp = (X - self.mean_) / self.std_
        if self.mode == "zscore":
            return temp
        # paper_zscore_range
        return temp * self.range_scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)