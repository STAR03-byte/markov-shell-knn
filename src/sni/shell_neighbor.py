"""
纯净复现 Zhang (2011) 原始 Shell-Neighbor Imputation (SNI) 核心算法。
严格对应原论文 Section 3.1, 3.2 (Definition 1) 与 Section 4.3。
新增批量 NumPy 向量化预测与大样本多核 KD-Tree 加速（不改动任何算法数学定义）。
"""

from collections import Counter
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors


def transform_for_distance(X: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    """将特征矩阵映射至对应距离空间，使 centered_euclidean 可直接复用高效欧氏检索。"""
    X = np.asarray(X, dtype=float)
    if metric == "euclidean":
        return X
    elif metric == "centered_euclidean":
        if X.ndim == 1:
            return X - np.mean(X)
        return X - np.mean(X, axis=1, keepdims=True)
    else:
        raise ValueError(f"Unsupported distance metric: {metric}")


def compute_continuous_distance(
    X_ref: np.ndarray,
    x_query: np.ndarray,
    metric: str = "euclidean",
) -> np.ndarray:
    """单点距离计算（保留供单样本解剖与测试使用）。"""
    X_ref_d = transform_for_distance(X_ref, metric=metric)
    x_q_d = transform_for_distance(x_query, metric=metric)
    return np.linalg.norm(X_ref_d - x_q_d, axis=1)


def find_k_neighbors_batch(
    X_train: np.ndarray,
    X_query: np.ndarray,
    k: int,
    metric: str = "euclidean",
    n_jobs: int = -1,
    exact_threshold: int = 2500,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    批量检索每个待测样本最近的 k 个训练样本索引与距离。
    - 小样本 (n_train <= exact_threshold): 精确 cdist + mergesort 保证完全确定性；
    - 大样本 (如 Letter 20000): 多核 KD-Tree 检索 + 按 (dist, idx) 确定性重排。
    """
    X_tr_d = transform_for_distance(X_train, metric=metric)
    X_q_d = transform_for_distance(X_query, metric=metric)
    n_train = X_tr_d.shape[0]
    k_eff = min(k, n_train)

    if n_train <= exact_threshold:
        D = cdist(X_q_d, X_tr_d, metric="euclidean")
        order = np.argsort(D, axis=1, kind="mergesort")[:, :k_eff]
        rows = np.arange(X_q_d.shape[0])[:, None]
        dists = D[rows, order]
        return order, dists

    nn = NearestNeighbors(
        n_neighbors=k_eff,
        algorithm="kd_tree",
        metric="euclidean",
        n_jobs=n_jobs,
    ).fit(X_tr_d)
    dists, idx = nn.kneighbors(X_q_d)
    # 对可能存在相等距离的近邻按 (dist, idx) 确定性排序
    order = np.lexsort((idx, dists), axis=1)
    rows = np.arange(X_q_d.shape[0])[:, None]
    return idx[rows, order], dists[rows, order]


class OriginalSNI:
    """
    原始 SNI 算法（同时支持离散分类 Section 4.3 与连续插补 Section 3.2）。
    """

    def __init__(
        self,
        s: int = 5,
        task: str = "classification",
        distance_metric: str = "euclidean",
        deduplicate: bool = False,
        normalize_reg_weights: bool = True,
        n_jobs: int = -1,
    ):
        if s < 1:
            raise ValueError("Candidate size s must be >= 1.")
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'.")
        self.s = s
        self.task = task
        self.distance_metric = distance_metric
        self.deduplicate = deduplicate
        self.normalize_reg_weights = normalize_reg_weights
        self.n_jobs = n_jobs

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OriginalSNI":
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

    def find_shell(self, x_query: np.ndarray) -> Dict:
        """单样本完整两阶段成壳（保留全部中间诊断字段，供 2D 验证与单样本解剖）。"""
        x_query = np.asarray(x_query, dtype=float)
        n_samples, n_features = self.X_train_.shape
        k_eff = min(self.s, n_samples)

        dists = compute_continuous_distance(
            self.X_train_, x_query, metric=self.distance_metric
        )
        cand_indices = np.argsort(dists, kind="mergesort")[:k_eff]
        cand_X = self.X_train_[cand_indices]
        cand_dists = dists[cand_indices]

        selected_slots: List[int] = []
        per_dim_shell: List[Tuple[Optional[int], Optional[int]]] = []
        missing_sides = 0

        for d in range(n_features):
            diffs = cand_X[:, d] - x_query[d]

            left_local_ids = np.where(diffs <= 0.0)[0]
            if left_local_ids.size > 0:
                best_left_local = min(
                    left_local_ids,
                    key=lambda idx: (abs(diffs[idx]), cand_dists[idx], cand_indices[idx]),
                )
                left_idx = int(cand_indices[best_left_local])
                selected_slots.append(left_idx)
            else:
                left_idx = None
                missing_sides += 1

            right_local_ids = np.where(diffs >= 0.0)[0]
            if right_local_ids.size > 0:
                best_right_local = min(
                    right_local_ids,
                    key=lambda idx: (abs(diffs[idx]), cand_dists[idx], cand_indices[idx]),
                )
                right_idx = int(cand_indices[best_right_local])
                selected_slots.append(right_idx)
            else:
                right_idx = None
                missing_sides += 1

            per_dim_shell.append((left_idx, right_idx))

        repeat_counts = Counter(selected_slots)
        unique_shell_indices = list(repeat_counts.keys())

        return {
            "cand_indices": cand_indices.tolist(),
            "cand_dists": cand_dists.tolist(),
            "per_dim_shell": per_dim_shell,
            "selected_slots": selected_slots,
            "repeat_counts": dict(repeat_counts),
            "unique_shell_indices": unique_shell_indices,
            "missing_sides": missing_sides,
            "total_sides": 2 * n_features,
            "all_dists": dists,
        }

    def predict_one(self, x_query: np.ndarray) -> Tuple:
        """单样本预测并返回详细成壳字典。"""
        info = self.find_shell(x_query)
        dists = info["all_dists"]
        active_indices = (
            info["unique_shell_indices"] if self.deduplicate else info["selected_slots"]
        )

        if len(active_indices) == 0:
            fallback_idx = info["cand_indices"][0]
            info["used_fallback"] = True
            return self.y_train_[fallback_idx], info

        info["used_fallback"] = False
        if self.task == "classification":
            return (
                self._predict_discrete(active_indices, info["unique_shell_indices"], dists),
                info,
            )
        return self._predict_continuous(active_indices, dists), info

    def _predict_discrete(
        self,
        voting_indices: List[int],
        unique_shell_indices: List[int],
        dists: np.ndarray,
    ):
        votes = Counter(self.y_train_[voting_indices])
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
                min(dists[idx] for idx in unique_shell_indices if self.y_train_[idx] == cls),
                cls,
            ),
        )

    def _predict_continuous(self, shell_indices: List[int], dists: np.ndarray) -> float:
        shell_y = self.y_train_[shell_indices].astype(float)
        shell_d = dists[shell_indices]
        m = len(shell_indices)
        if m == 1:
            return float(shell_y[0])
        total_d = float(np.sum(shell_d))
        if total_d == 0.0:
            return float(np.mean(shell_y))
        weights = 1.0 - (shell_d / total_d)
        if self.normalize_reg_weights:
            weights = weights / np.sum(weights)
        return float(np.sum(weights * shell_y))

    def predict_batch(
        self,
        X_test: np.ndarray,
        precomputed_neighbors: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        return_diagnostics: bool = False,
        batch_size: int = 2000,
    ):
        """
        矩阵向量化批量预测（数学上与 predict_one 严格等价）。
        支持传入外部预检索的 (cand_indices, cand_dists) 以避免与 kNNI 重复搜近邻。
        """
        X_test = np.asarray(X_test, dtype=float)
        n_test, n_features = X_test.shape
        k_eff = min(self.s, self.X_train_.shape[0])

        if precomputed_neighbors is None:
            cand_idx_all, cand_dists_all = find_k_neighbors_batch(
                self.X_train_,
                X_test,
                k=k_eff,
                metric=self.distance_metric,
                n_jobs=self.n_jobs,
            )
        else:
            cand_idx_all = precomputed_neighbors[0][:, :k_eff]
            cand_dists_all = precomputed_neighbors[1][:, :k_eff]

        preds_chunks = []
        diag_shell_sizes = []
        diag_miss_ratios = []
        diag_rep_ratios = []
        diag_max_reps = []

        for start in range(0, n_test, batch_size):
            end = min(start + batch_size, n_test)
            X_q = X_test[start:end]
            cand_idx = cand_idx_all[start:end]
            cand_dists = cand_dists_all[start:end]
            B = end - start
            row_ids = np.arange(B)

            # 在原始归一化坐标轴上逐维求左右近邻 (Definition 1)
            cand_X = self.X_train_[cand_idx]  # (B, k_eff, d)
            diffs = cand_X - X_q[:, None, :]  # (B, k_eff, d)

            # cand_idx 已按 (dist, train_idx) 升序排好，argmin 自动打破单维坐标平局
            has_left = np.any(diffs <= 0.0, axis=1)
            left_score = np.where(diffs <= 0.0, -diffs, np.inf)
            left_pos = np.argmin(left_score, axis=1)  # (B, d)

            has_right = np.any(diffs >= 0.0, axis=1)
            right_score = np.where(diffs >= 0.0, diffs, np.inf)
            right_pos = np.argmin(right_score, axis=1)  # (B, d)

            slot_counts = np.zeros((B, k_eff), dtype=np.int32)
            for dim in range(n_features):
                ml = has_left[:, dim]
                if np.any(ml):
                    slot_counts[row_ids[ml], left_pos[ml, dim]] += 1
                mr = has_right[:, dim]
                if np.any(mr):
                    slot_counts[row_ids[mr], right_pos[mr, dim]] += 1

            in_shell = slot_counts > 0
            weights_int = in_shell.astype(np.int32) if self.deduplicate else slot_counts

            if return_diagnostics:
                u_sizes = in_shell.sum(axis=1)
                miss_sides = (2 * n_features) - (has_left.sum(axis=1) + has_right.sum(axis=1))
                diag_shell_sizes.append(u_sizes.astype(float))
                diag_miss_ratios.append(miss_sides / (2.0 * n_features))
                valid_u = u_sizes > 0
                rep_pts = (slot_counts > 1).sum(axis=1)
                diag_rep_ratios.append(rep_pts[valid_u] / u_sizes[valid_u])
                diag_max_reps.append(slot_counts.max(axis=1)[valid_u].astype(float))

            if self.task == "classification":
                n_classes = len(self.classes_)
                cand_y_enc = self.y_train_enc_[cand_idx]  # (B, k_eff)
                flat_bins = (row_ids[:, None] * n_classes + cand_y_enc).ravel()
                votes = np.rint(
                    np.bincount(
                        flat_bins,
                        weights=weights_int.ravel(),
                        minlength=B * n_classes,
                    )
                ).astype(np.int32).reshape(B, n_classes)

                max_votes = votes.max(axis=1, keepdims=True)
                is_max = votes == max_votes
                n_tied = is_max.sum(axis=1)
                pred_enc = np.argmax(votes, axis=1)

                # 空壳兜底保护
                empty_rows = weights_int.sum(axis=1) == 0
                if np.any(empty_rows):
                    pred_enc[empty_rows] = cand_y_enc[empty_rows, 0]

                # 仅对平票行执行 Section 4.3 两级精确平票打破
                tied_rows = np.where((n_tied > 1) & (~empty_rows))[0]
                for r in tied_rows:
                    tied_cls = np.where(is_max[r])[0]
                    # 规则 1: 全局频次
                    g_cnts = self.global_counts_arr_[tied_cls]
                    step2_cls = tied_cls[g_cnts == g_cnts.max()]
                    if step2_cls.size == 1:
                        pred_enc[r] = step2_cls[0]
                        continue
                    # 规则 2: 壳内到待测点最近距离
                    shell_mask = in_shell[r]
                    shell_y_r = cand_y_enc[r, shell_mask]
                    shell_d_r = cand_dists[r, shell_mask]
                    best_c = min(
                        step2_cls,
                        key=lambda c: (float(np.min(shell_d_r[shell_y_r == c])), int(c)),
                    )
                    pred_enc[r] = best_c

                preds_chunks.append(self.classes_[pred_enc])
            else:
                # 连续目标回归 Eq. (4)–(5)
                cand_y_f = self.y_train_[cand_idx].astype(float)
                m_arr = weights_int.sum(axis=1)
                total_d = (weights_int * cand_dists).sum(axis=1)
                preds_r = np.empty(B, dtype=float)
                for r in range(B):
                    m = int(m_arr[r])
                    if m == 0:
                        preds_r[r] = cand_y_f[r, 0]
                    elif m == 1:
                        pos = int(np.argmax(weights_int[r]))
                        preds_r[r] = cand_y_f[r, pos]
                    elif total_d[r] == 0.0:
                        preds_r[r] = float(
                            np.sum(weights_int[r] * cand_y_f[r]) / m
                        )
                    else:
                        w = weights_int[r] * (1.0 - cand_dists[r] / total_d[r])
                        if self.normalize_reg_weights:
                            w = w / np.sum(w)
                        preds_r[r] = float(np.sum(w * cand_y_f[r]))
                preds_chunks.append(preds_r)

        preds = np.concatenate(preds_chunks)
        if not return_diagnostics:
            return preds

        diagnostics = {
            "avg_shell_size": float(np.mean(np.concatenate(diag_shell_sizes))),
            "missing_side_ratio": float(np.mean(np.concatenate(diag_miss_ratios))),
            "repeat_point_ratio": float(np.mean(np.concatenate(diag_rep_ratios))),
            "avg_max_repeat": float(np.mean(np.concatenate(diag_max_reps))),
        }
        return preds, diagnostics

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        return self.predict_batch(X_test, return_diagnostics=False)