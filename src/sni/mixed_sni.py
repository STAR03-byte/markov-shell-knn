"""
Zhang (2011) Section 4.4 扩展版混合属性 SNI 与 kNNI（面向 Fig. 4 连续目标插补与混合属性数据集）。
- 连续条件属性：严格按 Section 3.2 Definition 1 寻找左/右近邻；
- 离散条件属性：严格按 Section 4.4 采用值相等 (x_ji == x_ki) 判定邻近性；
- 回归估计：严格按 Section 3.2 Eq. (4)–(5) 计算距离权重。
"""

from typing import Iterable, Optional, Sequence, Tuple
import numpy as np

from sni.mixed_distance import compute_mixed_distance_matrix


def find_mixed_k_neighbors_batch(
    X_train: np.ndarray,
    X_query: np.ndarray,
    k: int,
    cont_cols: Sequence[int],
    bin_cols: Sequence[int] = (),
    cat_cols: Sequence[int] = (),
    cont_metric: str = "centered_euclidean",
    bin_symmetric: bool = True,
    combine_mode: str = "per_attribute",
    batch_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """分批计算混合属性精确距离矩阵并检索前 k 近邻（兼顾大样本低内存与 100% 确定性）。"""
    X_train = np.asarray(X_train, dtype=float)
    X_query = np.asarray(X_query, dtype=float)
    n_train = X_train.shape[0]
    n_query = X_query.shape[0]
    k_eff = min(k, n_train)

    idx_out = np.empty((n_query, k_eff), dtype=np.int64)
    dist_out = np.empty((n_query, k_eff), dtype=float)

    for start in range(0, n_query, batch_size):
        end = min(start + batch_size, n_query)
        D = compute_mixed_distance_matrix(
            X_query[start:end],
            X_train,
            cont_cols=cont_cols,
            bin_cols=bin_cols,
            cat_cols=cat_cols,
            cont_metric=cont_metric,
            bin_symmetric=bin_symmetric,
            combine_mode=combine_mode,
        )
        # mergesort 保证相同距离按训练索引升序稳定打破平局
        order = np.argsort(D, axis=1, kind="mergesort")[:, :k_eff]
        rows = np.arange(end - start)[:, None]
        idx_out[start:end] = order
        dist_out[start:end] = D[rows, order]

    return idx_out, dist_out


def select_s_mixed_loocv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    s_candidates: Iterable[int],
    cont_cols: Sequence[int],
    bin_cols: Sequence[int] = (),
    cat_cols: Sequence[int] = (),
    cont_metric: str = "centered_euclidean",
    bin_symmetric: bool = True,
    combine_mode: str = "per_attribute",
    max_eval_samples: Optional[int] = 1500,
    seed: int = 42,
    batch_size: int = 512,
) -> int:
    """
    Section 3.1 回归任务留一交叉验证选 s：最小化 CV(s) = sum (Y_i - Y'_i)^2。
    大样本时按 Section 3.1 说明在训练子样本上执行去自身评估。
    """
    X_train = np.asarray(X_train, dtype=float)
    y_f = np.asarray(y_train, dtype=float)
    n_samples = X_train.shape[0]

    valid_s = sorted({s for s in s_candidates if 1 <= s < n_samples})
    if not valid_s:
        return max(1, min(5, n_samples - 1))
    max_s = valid_s[-1]

    if (max_eval_samples is not None) and (n_samples > max_eval_samples):
        rng = np.random.default_rng(seed)
        eval_idx = rng.choice(n_samples, size=max_eval_samples, replace=False)
    else:
        eval_idx = np.arange(n_samples)

    n_eval = len(eval_idx)
    nbr_idx = np.empty((n_eval, max_s), dtype=np.int64)

    for start in range(0, n_eval, batch_size):
        end = min(start + batch_size, n_eval)
        sub_eval = eval_idx[start:end]
        D = compute_mixed_distance_matrix(
            X_train[sub_eval],
            X_train,
            cont_cols=cont_cols,
            bin_cols=bin_cols,
            cat_cols=cat_cols,
            cont_metric=cont_metric,
            bin_symmetric=bin_symmetric,
            combine_mode=combine_mode,
        )
        # 严格屏蔽自身距离为 +inf
        D[np.arange(end - start), sub_eval] = np.inf
        nbr_idx[start:end] = np.argsort(D, axis=1, kind="mergesort")[:, :max_s]

    eval_y = y_f[eval_idx]
    cumsum_y = np.cumsum(y_f[nbr_idx], axis=1)

    best_s = valid_s[0]
    best_err = np.inf
    for s in valid_s:
        preds = cumsum_y[:, s - 1] / float(s)
        err = float(np.sum((eval_y - preds) ** 2))
        if err < best_err:
            best_err = err
            best_s = s
    return best_s


class MixedOriginalKNNI:
    """支持混合属性距离的传统 kNNI 回归插补基线（取 k 近邻均值）。"""

    def __init__(
        self,
        k: int = 5,
        cont_cols: Sequence[int] = (),
        bin_cols: Sequence[int] = (),
        cat_cols: Sequence[int] = (),
        cont_metric: str = "centered_euclidean",
        bin_symmetric: bool = True,
        combine_mode: str = "per_attribute",
    ):
        self.k = k
        self.cont_cols = list(cont_cols)
        self.bin_cols = list(bin_cols)
        self.cat_cols = list(cat_cols)
        self.cont_metric = cont_metric
        self.bin_symmetric = bin_symmetric
        self.combine_mode = combine_mode

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MixedOriginalKNNI":
        self.X_train_ = np.asarray(X, dtype=float)
        self.y_train_ = np.asarray(y, dtype=float)
        return self

    def predict_batch(
        self,
        X_test: np.ndarray,
        precomputed_neighbors: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> np.ndarray:
        k_eff = min(self.k, self.X_train_.shape[0])
        if precomputed_neighbors is None:
            cand_idx, _ = find_mixed_k_neighbors_batch(
                self.X_train_,
                X_test,
                k=k_eff,
                cont_cols=self.cont_cols,
                bin_cols=self.bin_cols,
                cat_cols=self.cat_cols,
                cont_metric=self.cont_metric,
                bin_symmetric=self.bin_symmetric,
                combine_mode=self.combine_mode,
            )
        else:
            cand_idx = precomputed_neighbors[0][:, :k_eff]
        return np.mean(self.y_train_[cand_idx], axis=1)


class MixedOriginalSNI:
    """
    支持混合属性（连续 + 二元 + 多分类）的原始 SNI 回归插补算法。
    """

    def __init__(
        self,
        s: int = 5,
        cont_cols: Sequence[int] = (),
        bin_cols: Sequence[int] = (),
        cat_cols: Sequence[int] = (),
        cont_metric: str = "centered_euclidean",
        bin_symmetric: bool = True,
        combine_mode: str = "per_attribute",
        discrete_shell_mode: str = "nearest_match",
        deduplicate: bool = False,
        normalize_reg_weights: bool = True,
    ):
        if discrete_shell_mode not in ("nearest_match", "all_matches"):
            raise ValueError(f"Unsupported discrete_shell_mode: {discrete_shell_mode}")
        self.s = s
        self.cont_cols = list(cont_cols)
        self.bin_cols = list(bin_cols)
        self.cat_cols = list(cat_cols)
        self.disc_cols = self.bin_cols + self.cat_cols
        self.cont_metric = cont_metric
        self.bin_symmetric = bin_symmetric
        self.combine_mode = combine_mode
        self.discrete_shell_mode = discrete_shell_mode
        self.deduplicate = deduplicate
        self.normalize_reg_weights = normalize_reg_weights

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MixedOriginalSNI":
        self.X_train_ = np.asarray(X, dtype=float)
        self.y_train_ = np.asarray(y, dtype=float)
        return self

    def predict_batch(
        self,
        X_test: np.ndarray,
        precomputed_neighbors: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        batch_size: int = 1024,
    ) -> np.ndarray:
        X_test = np.asarray(X_test, dtype=float)
        n_test = X_test.shape[0]
        k_eff = min(self.s, self.X_train_.shape[0])

        if precomputed_neighbors is None:
            cand_idx_all, cand_dists_all = find_mixed_k_neighbors_batch(
                self.X_train_,
                X_test,
                k=k_eff,
                cont_cols=self.cont_cols,
                bin_cols=self.bin_cols,
                cat_cols=self.cat_cols,
                cont_metric=self.cont_metric,
                bin_symmetric=self.bin_symmetric,
                combine_mode=self.combine_mode,
            )
        else:
            cand_idx_all = precomputed_neighbors[0][:, :k_eff]
            cand_dists_all = precomputed_neighbors[1][:, :k_eff]

        preds_out = np.empty(n_test, dtype=float)

        for start in range(0, n_test, batch_size):
            end = min(start + batch_size, n_test)
            X_q = X_test[start:end]
            cand_idx = cand_idx_all[start:end]
            cand_dists = cand_dists_all[start:end]
            B = end - start
            row_ids = np.arange(B)

            cand_X = self.X_train_[cand_idx]  # (B, k_eff, d_all)
            slot_counts = np.zeros((B, k_eff), dtype=np.int32)

            # 1. 连续属性维度: Definition 1 左右近邻
            if len(self.cont_cols) > 0:
                diffs = cand_X[:, :, self.cont_cols] - X_q[:, None, self.cont_cols]
                has_left = np.any(diffs <= 0.0, axis=1)
                left_pos = np.argmin(np.where(diffs <= 0.0, -diffs, np.inf), axis=1)

                has_right = np.any(diffs >= 0.0, axis=1)
                right_pos = np.argmin(np.where(diffs >= 0.0, diffs, np.inf), axis=1)

                for j in range(len(self.cont_cols)):
                    ml = has_left[:, j]
                    if np.any(ml):
                        slot_counts[row_ids[ml], left_pos[ml, j]] += 1
                    mr = has_right[:, j]
                    if np.any(mr):
                        slot_counts[row_ids[mr], right_pos[mr, j]] += 1

            # 2. 离散属性维度: Section 4.4 值相等邻近判定 (x_ji == x_ki)
            for col in self.disc_cols:
                matches = cand_X[:, :, col] == X_q[:, None, col]  # (B, k_eff)
                if self.discrete_shell_mode == "nearest_match":
                    has_match = np.any(matches, axis=1)
                    # cand_idx 已按综合距离升序排列，argmax 首个 True 即综合距离最近的匹配点
                    first_match = np.argmax(matches, axis=1)
                    if np.any(has_match):
                        slot_counts[row_ids[has_match], first_match[has_match]] += 1
                else:
                    slot_counts += matches.astype(np.int32)

            weights_int = (slot_counts > 0).astype(np.int32) if self.deduplicate else slot_counts
            cand_y = self.y_train_[cand_idx]
            m_arr = weights_int.sum(axis=1)
            total_d = (weights_int * cand_dists).sum(axis=1)

            for r in range(B):
                m = int(m_arr[r])
                if m == 0:
                    preds_out[start + r] = cand_y[r, 0]
                elif m == 1:
                    pos = int(np.argmax(weights_int[r]))
                    preds_out[start + r] = cand_y[r, pos]
                elif total_d[r] == 0.0:
                    preds_out[start + r] = float(np.sum(weights_int[r] * cand_y[r]) / m)
                else:
                    w = weights_int[r] * (1.0 - cand_dists[r] / total_d[r])
                    if self.normalize_reg_weights:
                        w = w / np.sum(w)
                    preds_out[start + r] = float(np.sum(w * cand_y[r]))

        return preds_out