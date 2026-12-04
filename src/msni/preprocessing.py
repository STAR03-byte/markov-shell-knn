"""
Phase 2 Step 2.1: 严格折内零泄漏预处理管线。
执行顺序（全部参数严格仅在当前折 X_train 上拟合）:
1. 训练折中位数缺失值填补（针对 Pima 等含 NaN 的列，同步应用于 X_train 与 X_test）；
2. 训练折零方差特征检测与剔除（选项 A：记录 d_orig, d_eff, dropped_cols，同步删除 X_train 与 X_test 对应列）；
3. 连续特征归一化：
   - Track B: minmax_01
   - Track A: paper_zscore_range (Zhang 2011 Section 4.1 两步原文公式)
"""

from typing import Dict, List, Tuple
import numpy as np


class FoldPreprocessor:
    def __init__(
        self,
        norm_mode: str = "minmax_01",
        drop_zero_variance: bool = True,
        zero_var_tol: float = 0.0,
    ):
        if norm_mode not in ("minmax_01", "paper_zscore_range"):
            raise ValueError(f"Unsupported norm_mode: {norm_mode}")
        self.norm_mode = norm_mode
        self.drop_zero_variance = drop_zero_variance
        self.zero_var_tol = float(zero_var_tol)

    def fit(self, X_train: np.ndarray) -> "FoldPreprocessor":
        X_tr = np.asarray(X_train, dtype=np.float64)
        if X_tr.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {X_tr.shape}")

        self.original_dim_ = int(X_tr.shape[1])

        # Step 1: 严格在训练折计算各列中位数（用于填补 NaN）
        self.medians_ = np.nanmedian(X_tr, axis=0)
        if np.any(np.isnan(self.medians_)):
            # 若极端情况下整列全 NaN，则安全置 0.0（随后会被零方差检测剔除）
            self.medians_ = np.where(np.isnan(self.medians_), 0.0, self.medians_)
        X_imp = self._apply_imputation(X_tr)

        # Step 2: 仅依据填补后的训练折检测零方差列（选项 A）
        col_ptp = np.max(X_imp, axis=0) - np.min(X_imp, axis=0)
        if self.drop_zero_variance:
            keep_mask = col_ptp > self.zero_var_tol
            self.kept_cols_: List[int] = [int(i) for i in np.where(keep_mask)[0]]
            self.dropped_cols_: List[int] = [int(i) for i in np.where(~keep_mask)[0]]
        else:
            self.kept_cols_ = list(range(self.original_dim_))
            self.dropped_cols_ = []

        self.effective_dim_ = int(len(self.kept_cols_))
        if self.effective_dim_ == 0:
            raise RuntimeError("All features were dropped as zero-variance in this training fold.")

        X_kept = X_imp[:, self.kept_cols_]

        # Step 3: 严格在保留后的训练折特征上拟合归一化参数
        if self.norm_mode == "minmax_01":
            self.min_ = np.min(X_kept, axis=0)
            self.max_ = np.max(X_kept, axis=0)
            self.range_ = self.max_ - self.min_
        elif self.norm_mode == "paper_zscore_range":
            # Zhang (2011) Section 4.1:
            # 1) z_ij = (a_ij - mean_j) / std_j
            # 2) v_ij = z_ij * (max_k range(z_k) / range(z_j))
            self.mean_ = np.mean(X_kept, axis=0)
            self.std_ = np.std(X_kept, axis=0, ddof=0)
            safe_std = np.where(self.std_ > 0.0, self.std_, 1.0)
            Z = np.where(self.std_ > 0.0, (X_kept - self.mean_) / safe_std, 0.0)
            self.z_range_ = np.max(Z, axis=0) - np.min(Z, axis=0)
            self.max_z_range_ = float(np.max(self.z_range_)) if self.z_range_.size > 0 else 0.0
            self.z_scale_ = np.where(
                self.z_range_ > 0.0,
                self.max_z_range_ / np.where(self.z_range_ > 0.0, self.z_range_, 1.0),
                0.0,
            )

        return self

    def _apply_imputation(self, X: np.ndarray) -> np.ndarray:
        X_out = np.asarray(X, dtype=np.float64).copy()
        nan_mask = np.isnan(X_out)
        if np.any(nan_mask):
            _, col_ids = np.where(nan_mask)
            X_out[nan_mask] = self.medians_[col_ids]
        if np.any(np.isnan(X_out)):
            raise RuntimeError("NaN values remained after fold-internal imputation.")
        return X_out

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.shape[1] != self.original_dim_:
            raise ValueError(
                f"Expected {self.original_dim_} raw columns, got {X_arr.shape[1]}"
            )

        X_imp = self._apply_imputation(X_arr)
        X_kept = X_imp[:, self.kept_cols_]

        if self.norm_mode == "minmax_01":
            safe_range = np.where(self.range_ > 0.0, self.range_, 1.0)
            return np.where(self.range_ > 0.0, (X_kept - self.min_) / safe_range, 0.0)

        # paper_zscore_range
        safe_std = np.where(self.std_ > 0.0, self.std_, 1.0)
        Z = np.where(self.std_ > 0.0, (X_kept - self.mean_) / safe_std, 0.0)
        return Z * self.z_scale_

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        return self.fit(X_train).transform(X_train)

    def get_fold_feature_log(self) -> Dict[str, object]:
        return {
            "d_orig": self.original_dim_,
            "d_eff": self.effective_dim_,
            "dropped_cols": list(self.dropped_cols_),
        }


def preprocess_fold(
    X_train: np.ndarray,
    X_test: np.ndarray,
    norm_mode: str = "minmax_01",
    drop_zero_variance: bool = True,
) -> Tuple[np.ndarray, np.ndarray, FoldPreprocessor]:
    prep = FoldPreprocessor(norm_mode=norm_mode, drop_zero_variance=drop_zero_variance)
    X_tr_proc = prep.fit_transform(X_train)
    X_te_proc = prep.transform(X_test)
    return X_tr_proc, X_te_proc, prep