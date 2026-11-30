"""
传统 kNNI 对比基线与 Section 3.1 候选集大小 s 的交叉验证选择。
针对 Letter 等大数据集，严格遵循 Section 3.1 说明（在训练子样本上寻优 s）并采用多核 KD-Tree 加速。
"""

from collections import Counter
from typing import Iterable, Optional, Tuple
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors

from sni.shell_neighbor import (
    compute_continuous_distance,
    find_k_neighbors_batch,
    transform_for_distance,
)


def select_s_by_loocv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    s_candidates: Iterable[int],
    task: str = "classification",
    distance_metric: str = "euclidean",
    max_eval_samples: Optional[int] = None,
    seed: int = 42,
    n_jobs: int = -1,
) -> int:
    """
    对应原论文 Section 3.1: 在完整训练集 D_r 上用留一交叉验证选择最优 s。
    当 n_samples > max_eval_samples 时，从 D_r 中无放回抽样 max_eval_samples 个点
    在全 D_r 上做严格去自身留一查询（保留真实全量密度且避免 O(N^2) 内存爆炸）。
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    n_samples = X_train.shape[0]

    valid_s = sorted({s for s in s_candidates if 1 <= s < n_samples})
    if not valid_s:
        return max(1, min(5, n_samples - 1))

    max_s = valid_s[-1]
    X_use = transform_for_distance(X_train, metric=distance_metric)

    use_subsample = (max_eval_samples is not None) and (n_samples > max_eval_samples)
    if (not use_subsample) and (n_samples <= 2500):
        D = cdist(X_use, X_use, metric="euclidean")
        np.fill_diagonal(D, np.inf)
        nbr_idx = np.argsort(D, axis=1, kind="mergesort")[:, :max_s]
        eval_y = y_train
    else:
        if use_subsample:
            rng = np.random.default_rng(seed)
            eval_idx = rng.choice(n_samples, size=max_eval_samples, replace=False)
        else:
            eval_idx = np.arange(n_samples)

        k_query = min(max_s + 1, n_samples)
        nn = NearestNeighbors(
            n_neighbors=k_query,
            algorithm="kd_tree",
            metric="euclidean",
            n_jobs=n_jobs,
        ).fit(X_use)
        dists, raw_idx = nn.kneighbors(X_use[eval_idx])
        order = np.lexsort((raw_idx, dists), axis=1)
        rows = np.arange(len(eval_idx))[:, None]
        raw_idx = raw_idx[rows, order]

        # 严格排除样本自身（兼容存在完全重复特征向量的情况，如 Letter）
        nbr_idx = np.empty((len(eval_idx), max_s), dtype=raw_idx.dtype)
        for r, orig_i in enumerate(eval_idx):
            row = raw_idx[r]
            matches = np.where(row == orig_i)[0]
            if matches.size > 0:
                pos = int(matches[0])
                nbr_idx[r, :pos] = row[:pos]
                nbr_idx[r, pos:] = row[pos + 1 : max_s + 1]
            else:
                nbr_idx[r] = row[:max_s]
        eval_y = y_train[eval_idx]

    n_eval = len(eval_y)
    if task == "regression":
        y_f = y_train.astype(float)
        eval_y_f = eval_y.astype(float)
        cumsum_y = np.cumsum(y_f[nbr_idx], axis=1)
        best_s = valid_s[0]
        best_err = np.inf
        for s in valid_s:
            preds = cumsum_y[:, s - 1] / s
            err = float(np.sum((eval_y_f - preds) ** 2))
            if err < best_err:
                best_err = err
                best_s = s
        return best_s

    classes, y_enc = np.unique(y_train, return_inverse=True)
    eval_y_enc = np.searchsorted(classes, eval_y)
    n_classes = len(classes)
    global_counts = np.bincount(y_enc, minlength=n_classes).astype(float)
    tie_bias = (global_counts / (n_samples + 1.0)) * 1e-4

    votes = np.zeros((n_eval, n_classes), dtype=float)
    rows = np.arange(n_eval)
    valid_set = set(valid_s)

    best_s = valid_s[0]
    best_err = np.inf
    for s in range(1, max_s + 1):
        votes[rows, y_enc[nbr_idx[:, s - 1]]] += 1.0
        if s in valid_set:
            preds = np.argmax(votes + tie_bias, axis=1)
            err = float(np.mean(preds != eval_y_enc))
            if err < best_err:
                best_err = err
                best_s = s
    return best_s


class OriginalKNNI:
    """传统 kNNI 基线（分类采用多数投票 + 两级平票打破；回归取均值）。"""

    def __init__(
        self,
        k: int = 5,
        task: str = "classification",
        distance_metric: str = "euclidean",
        n_jobs: int = -1,
    ):
        if k < 1:
            raise ValueError("k must be >= 1.")
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'.")
        self.k = k
        self.task = task
        self.distance_metric = distance_metric
        self.n_jobs = n_jobs

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OriginalKNNI":
        self.X_train_ = np.asarray(X, dtype=float)
        self.y_train_ = np.asarray(y)
        if self.task == "classification":
            self.classes_, self.y_train_enc_ = np.unique(
                self.y_train_, return_inverse=True
            )
            self.global_counts_arr_ = np.bincount(
                self.y_train_enc_, minlength=len(self.classes_)
            )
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
        tied_step2 = [
            cls for cls in tied if self.global_class_counts_[cls] == max_global
        ]
        if len(tied_step2) == 1:
            return tied_step2[0]

        return min(
            tied_step2,
            key=lambda cls: (
                min(dists[idx] for idx in nbr_idx if self.y_train_[idx] == cls),
                cls,
            ),
        )

    def predict_batch(
        self,
        X_test: np.ndarray,
        precomputed_neighbors: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> np.ndarray:
        X_test = np.asarray(X_test, dtype=float)
        k_eff = min(self.k, self.X_train_.shape[0])
        if precomputed_neighbors is None:
            cand_idx, cand_dists = find_k_neighbors_batch(
                self.X_train_,
                X_test,
                k=k_eff,
                metric=self.distance_metric,
                n_jobs=self.n_jobs,
            )
        else:
            cand_idx = precomputed_neighbors[0][:, :k_eff]
            cand_dists = precomputed_neighbors[1][:, :k_eff]

        if self.task == "regression":
            return np.mean(self.y_train_[cand_idx].astype(float), axis=1)

        n_test = X_test.shape[0]
        n_classes = len(self.classes_)
        cand_y_enc = self.y_train_enc_[cand_idx]
        row_ids = np.arange(n_test)
        flat_bins = (row_ids[:, None] * n_classes + cand_y_enc).ravel()
        votes = np.bincount(flat_bins, minlength=n_test * n_classes).reshape(
            n_test, n_classes
        )

        max_votes = votes.max(axis=1, keepdims=True)
        is_max = votes == max_votes
        n_tied = is_max.sum(axis=1)
        pred_enc = np.argmax(votes, axis=1)

        for r in np.where(n_tied > 1)[0]:
            tied_cls = np.where(is_max[r])[0]
            g_cnts = self.global_counts_arr_[tied_cls]
            step2_cls = tied_cls[g_cnts == g_cnts.max()]
            if step2_cls.size == 1:
                pred_enc[r] = step2_cls[0]
                continue
            y_r = cand_y_enc[r]
            d_r = cand_dists[r]
            pred_enc[r] = min(
                step2_cls,
                key=lambda c: (float(np.min(d_r[y_r == c])), int(c)),
            )

        return self.classes_[pred_enc]

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        return self.predict_batch(X_test)