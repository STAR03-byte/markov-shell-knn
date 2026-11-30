"""
纯净复现 Zhang (2011) 原始 Shell-Neighbor Imputation (SNI) 核心算法。
严格对应原论文 Section 3.1, 3.2 (Definition 1) 与 Section 4.3。
第一阶段严禁加入任何马尔科夫改进、自定义加权或单侧补壳逻辑。
"""

from collections import Counter
from typing import Dict, List, Optional, Tuple
import numpy as np


def compute_continuous_distance(
    X_ref: np.ndarray,
    x_query: np.ndarray,
    metric: str = "euclidean",
) -> np.ndarray:
    """
    计算待测样本 x_query 到参考集 X_ref 的连续属性距离。
    - "euclidean": Section 3.1 标准欧氏距离
    - "centered_euclidean": Section 4.2.1 减实例均值后的修正距离
    """
    if metric == "euclidean":
        return np.linalg.norm(X_ref - x_query, axis=1)
    elif metric == "centered_euclidean":
        X_ref_centered = X_ref - np.mean(X_ref, axis=1, keepdims=True)
        x_q_centered = x_query - np.mean(x_query)
        return np.linalg.norm(X_ref_centered - x_q_centered, axis=1)
    else:
        raise ValueError(f"Unsupported distance metric: {metric}")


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
    ):
        """
        参数说明（显式记录所有实现约定）:
        - s: 候选近邻集合 N_T 的大小（原论文 Section 3.1 记为 s，导师表述为 K）
        - task: "classification" (Section 4.3) 或 "regression" (Section 3.2)
        - distance_metric: "euclidean" 或 "centered_euclidean"
        - deduplicate:
            False (默认): 保留多维重复选中的槽位（忠于原文 Eq.3/Eq.5 及 Case 2 描述）
            True: 对壳集合去重后再投票/估计（仅用于对照观察）
        - normalize_reg_weights:
            仅回归有效。原文 Eq.(4) 的权重和为 m-1，True 时显式除以 sum(w) 防止数值放大。
        """
        if s < 1:
            raise ValueError("Candidate size s must be >= 1.")
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'.")
        self.s = s
        self.task = task
        self.distance_metric = distance_metric
        self.deduplicate = deduplicate
        self.normalize_reg_weights = normalize_reg_weights

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OriginalSNI":
        self.X_train_ = np.asarray(X, dtype=float)
        self.y_train_ = np.asarray(y)
        if self.task == "classification":
            self.global_class_counts_ = Counter(self.y_train_)
        return self

    def find_shell(self, x_query: np.ndarray) -> Dict:
        """
        对单个待测样本严格执行两阶段成壳（Section 3.1 & Section 3.2 Definition 1）。
        """
        x_query = np.asarray(x_query, dtype=float)
        n_samples, n_features = self.X_train_.shape
        k_eff = min(self.s, n_samples)

        # === Step 1 (Section 3.1): 初筛距离最近的 s 个完整样本形成候选集 N_T ===
        dists = compute_continuous_distance(
            self.X_train_, x_query, metric=self.distance_metric
        )
        # argsort(kind="mergesort") 保证距离完全相同时索引顺序确定可复现
        cand_indices = np.argsort(dists, kind="mergesort")[:k_eff]
        cand_X = self.X_train_[cand_indices]
        cand_dists = dists[cand_indices]

        # === Step 2 (Section 3.2 Definition 1): 在 N_T 内逐维寻找左近邻 T_i^- 和右近邻 T_i^+ ===
        selected_slots: List[int] = []
        per_dim_shell: List[Tuple[Optional[int], Optional[int]]] = []
        missing_sides = 0

        for d in range(n_features):
            diffs = cand_X[:, d] - x_query[d]

            # 左近邻: X_{jd} <= X_{ld} 中取 X_{jd} 最大（即 diff <= 0 且 |diff| 最小）
            left_local_ids = np.where(diffs <= 0.0)[0]
            if left_local_ids.size > 0:
                # 约定：若单维坐标完全相同，以全局距离更近、索引更小者打破平局
                best_left_local = min(
                    left_local_ids,
                    key=lambda idx: (abs(diffs[idx]), cand_dists[idx], cand_indices[idx]),
                )
                left_idx = int(cand_indices[best_left_local])
                selected_slots.append(left_idx)
            else:
                # Case 1: 左侧无候选点，原论文直接放弃 (simply give up)
                left_idx = None
                missing_sides += 1

            # 右近邻: X_{jd} >= X_{ld} 中取 X_{jd} 最小（即 diff >= 0 且 |diff| 最小）
            right_local_ids = np.where(diffs >= 0.0)[0]
            if right_local_ids.size > 0:
                best_right_local = min(
                    right_local_ids,
                    key=lambda idx: (abs(diffs[idx]), cand_dists[idx], cand_indices[idx]),
                )
                right_idx = int(cand_indices[best_right_local])
                selected_slots.append(right_idx)
            else:
                # Case 1: 右侧无候选点，原论文直接放弃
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
        """预测单个样本并返回详细成壳诊断信息。"""
        info = self.find_shell(x_query)
        dists = info["all_dists"]

        active_indices = (
            info["unique_shell_indices"] if self.deduplicate else info["selected_slots"]
        )

        # 空壳兜底约定（理论上只要 s >= 1 且属性非 NaN，每维至少存在一侧，不会为空；仍做防御保护）
        if len(active_indices) == 0:
            fallback_idx = info["cand_indices"][0]
            info["used_fallback"] = True
            return self.y_train_[fallback_idx], info

        info["used_fallback"] = False

        if self.task == "classification":
            return self._predict_discrete(active_indices, info["unique_shell_indices"], dists), info
        else:
            return self._predict_continuous(active_indices, dists), info

    def _predict_discrete(
        self,
        voting_indices: List[int],
        unique_shell_indices: List[int],
        dists: np.ndarray,
    ):
        """
        Section 4.3 离散类别预测：
        1. 对选出的壳近邻按类别计数，取多数类（major class）；
        2. 平票规则 1：比较平票类别在整个训练集 D 中的总频次；
        3. 平票规则 2：若仍平票，比较平票类别在壳内距离待测样本 T 最近的样本距离。
        """
        votes = Counter(self.y_train_[voting_indices])
        max_vote = max(votes.values())
        tied = [cls for cls, cnt in votes.items() if cnt == max_vote]

        if len(tied) == 1:
            return tied[0]

        # 平票规则 1: 全局频次
        max_global = max(self.global_class_counts_[cls] for cls in tied)
        tied_step2 = [cls for cls in tied if self.global_class_counts_[cls] == max_global]
        if len(tied_step2) == 1:
            return tied_step2[0]

        # 平票规则 2: 壳内到 T 距离最近者
        return min(
            tied_step2,
            key=lambda cls: min(
                dists[idx] for idx in unique_shell_indices if self.y_train_[idx] == cls
            ),
        )

    def _predict_continuous(self, shell_indices: List[int], dists: np.ndarray) -> float:
        """
        Section 3.2 Eq.(4) & Eq.(5) 连续目标估计。
        """
        shell_y = self.y_train_[shell_indices].astype(float)
        shell_d = dists[shell_indices]
        m = len(shell_indices)

        if m == 1:
            return float(shell_y[0])

        total_d = float(np.sum(shell_d))
        if total_d == 0.0:
            return float(np.mean(shell_y))

        # 原论文 Eq. (4)
        weights = 1.0 - (shell_d / total_d)
        if self.normalize_reg_weights:
            weights = weights / np.sum(weights)
        return float(np.sum(weights * shell_y))

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        X_test = np.asarray(X_test, dtype=float)
        return np.array([self.predict_one(x)[0] for x in X_test])