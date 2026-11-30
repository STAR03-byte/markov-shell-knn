"""
传统 kNNI 对比基线与 Section 3.1 候选集大小 s 的交叉验证选择。
"""

from collections import Counter
from typing import Iterable, Tuple
import numpy as np
from scipy.spatial.distance import cdist

from sni.shell_neighbor import compute_continuous_distance


def select_s_by_loocv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    s_candidates: Iterable[int],
    task: str = "classification",
    distance_metric: str = "euclidean",
) -> int:
    """
    对应原论文 Section 3.1: 在完整训练集 D_r 上用留一交叉验证选择最优 s。
    - regression: 最小化 CV(s) = sum (Y_i - Y'_i)^2
    - classification: 最小化 0-1 分类错误率（离散目标的直接对应）
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    n_samples = X_train.shape[0]

    valid_s = sorted({s for s in s_candidates if 1 <= s < n_samples})
    if not valid_s:
        return max(1, min(5, n_samples - 1))

    if distance_metric == "centered_euclidean":
        X_use = X_train - np.mean(X_train, axis=1, keepdims=True)
    else:
        X_use = X_train

    D = cdist(X_use, X_use, metric="euclidean")
    np.fill_diagonal(D, np.inf)
    order = np.argsort(D, axis=1, kind="mergesort")
    max_s = valid_s[-1]

    if task == "regression":
        y_f = y_train.astype(float)
        nbr_y = y_f[order[:, :max_s]]
        cumsum_y = np.cumsum(nbr_y, axis=1)
        best_s = valid_s[0]
        best_err = np.inf
        for s in valid_s:
            preds = cumsum_y[:, s - 1] / s
            err = float(np.sum((y_f - preds) ** 2))
            if err < best_err:
                best_err = err
                best_s = s
        return best_s

    # classification: 增量累计各类票数，按全局频次做极小偏置打破平票
    classes, y_enc = np.unique(y_train, return_inverse=True)
    n_classes = len(classes)
    global_counts = np.bincount(y_enc, minlength=n_classes).astype(float)
    tie_bias = (global_counts / (n_samples + 1.0)) * 1e-4

    votes = np.zeros((n_samples, n_classes), dtype=float)
    rows = np.arange(n_samples)
    valid_set = set(valid_s)

    best_s = valid_s[0]
    best_err = np.inf
    for s in range(1, max_s + 1):
        votes[rows, y_enc[order[:, s - 1]]] += 1.0
        if s in valid_set:
            preds = np.argmax(votes + tie_bias, axis=1)
            err = float(np.mean(preds != y_enc))
            if err < best_err:
                best_err = err
                best_s = s
    return best_s


class OriginalKNNI:
    """传统 kNNI 基线（分类采用多数投票 + 与 SNI 一致的两级平票打破；回归取均值）。"""

    def __init__(
        self,
        k: int = 5,
        task: str = "classification",
        distance_metric: str = "euclidean",
    ):
        if k < 1:
            raise ValueError("k must be >= 1.")
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'.")
        self.k = k
        self.task = task
        self.distance_metric = distance_metric

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OriginalKNNI":
        self.X_train_ = np.asarray(X, dtype=float)
        self.y_train_ = np.asarray(y)
        if self.task == "classification":
            self.global_class_counts_ = Counter(self.y_train_)
        return self

    def predict_one(self, x_query: np.ndarray):
        x_query = np.asarray(x_query, dtype=float)
        dists = compute_continuous_distance(
            self.X_train_, x_query, metric=self.distance_metric
        )
        k_eff = min(self.k, self.X_train_.shape[0])
        nbr_idx = np.argsort(dists, kind="mergesort")[:k_eff]

        if self.task == "regression":
            return float(np.mean(self.y_train_[nbr_idx].astype(float)))

        votes = Counter(self.y_train_[nbr_idx])
        max_vote = max(votes.values())
        tied = [cls for cls, cnt in votes.items() if cnt == max_vote]
        if len(tied) == 1:
            return tied[0]

        max_global = max(self.global_class_counts_[cls] for cls in tied)
        tied_step2 = [cls for cls in tied if self.global_class_counts_[cls] == max_global]
        if len(tied_step2) == 1:
            return tied_step2[0]

        return min(
            tied_step2,
            key=lambda cls: min(
                dists[idx] for idx in nbr_idx if self.y_train_[idx] == cls
            ),
        )

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        X_test = np.asarray(X_test, dtype=float)
        return np.array([self.predict_one(x) for x in X_test])