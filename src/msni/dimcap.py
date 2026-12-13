"""
Step 2.2A-1: Dimension-Capped Multiplicity (SNI-DimCap) 独立计票机制与槽位诊断模块。

理论定位（v1.4 规范）：
- SNI-DimCap 作为一种独立的替代计票机制（alternative counting multiplicity scheme），
  在不改变候选集初筛与左右成壳规则的前提下，考察同维度左、右槽位选中同一训练样本时，
  将该样本在该维度的计票贡献由 2 调整为 1 的性能与机制影响。
- 本模块显式不提供距离衰减参数，不与任何其他权重机制组合。
- 严格隔离阶段一 src/sni/，仅只读复用 Step 2.1 baselines.py 的近邻检索与确定性预测函数。
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from msni.baselines import _predict_from_weights, find_exact_k_neighbors

# 经只读核查 src/msni/baselines.py::compute_shell_slots_by_index 锁定为 tol_base = 0.0
DEFAULT_SHELL_TOL: float = 0.0


@dataclass(frozen=True)
class ShellExtractionResult:
    cand_indices: np.ndarray      # (n_test, K) int64，训练折样本索引
    cand_dists: np.ndarray        # (n_test, K) float64，升序距离
    left_idx: np.ndarray          # (n_test, d_eff) int64，左壳训练样本索引，缺失为 -1
    right_idx: np.ndarray         # (n_test, d_eff) int64，右壳训练样本索引，缺失为 -1
    zero_diff_mask: np.ndarray    # (n_test, K, d_eff) bool，|x_ja - y_a| <= tol
    double_slot_mask: np.ndarray  # (n_test, d_eff) bool，left_idx == right_idx >= 0
    multi_counts: np.ndarray      # (n_test, K) int64，与 cand_indices 对齐的 c_j^multi
    dimcap_counts: np.ndarray     # (n_test, K) int64，与 cand_indices 对齐的 c_j^dimcap
    tol: float                    # 本次抽取使用的统一容差


def extract_shell_slots(
    X_train: np.ndarray,
    X_test: np.ndarray,
    k: int,
    distance_metric: str = "euclidean",
    tol: float = DEFAULT_SHELL_TOL,
    precomputed_neighbors: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> ShellExtractionResult:
    """
    严格按 v1.4 第 2.1 节统一容差感知规则划分左/零/右候选并抽取左右槽位：
    - diff < -tol: 严格左侧候选
    - |diff| <= tol: 零差值候选（同时归属左、右两侧候选，有效单维差值统一归零）
    - diff > tol: 严格右侧候选
    左、右槽位均按词典序 (有效单维差值, 全局距离, 训练样本索引) 选取。
    """
    if tol < 0.0 or not np.isfinite(tol):
        raise ValueError(f"tol must be a finite non-negative float, got {tol}.")
    if int(k) < 1:
        raise ValueError(f"k must be >= 1, got {k}.")

    X_train = np.asarray(X_train, dtype=np.float64)
    X_test = np.asarray(X_test, dtype=np.float64)
    if X_train.ndim != 2 or X_test.ndim != 2:
        raise ValueError("X_train and X_test must be 2D arrays.")
    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError("X_train and X_test must have the same number of features.")

    n_train, d_eff = X_train.shape
    n_test = X_test.shape[0]
    k_eff = min(int(k), n_train)

    if precomputed_neighbors is None:
        cand_indices, cand_dists = find_exact_k_neighbors(
            X_train, X_test, k=k_eff, metric=distance_metric
        )
    else:
        cand_indices = np.asarray(precomputed_neighbors[0][:, :k_eff], dtype=np.int64)
        cand_dists = np.asarray(precomputed_neighbors[1][:, :k_eff], dtype=np.float64)

    cand_indices = np.asarray(cand_indices, dtype=np.int64)
    cand_dists = np.asarray(cand_dists, dtype=np.float64)

    left_idx = np.full((n_test, d_eff), -1, dtype=np.int64)
    right_idx = np.full((n_test, d_eff), -1, dtype=np.int64)
    multi_counts = np.zeros((n_test, k_eff), dtype=np.int64)
    dimcap_counts = np.zeros((n_test, k_eff), dtype=np.int64)

    if n_test == 0 or k_eff == 0 or d_eff == 0:
        zero_diff_mask = np.zeros((n_test, k_eff, d_eff), dtype=bool)
        double_slot_mask = np.zeros((n_test, d_eff), dtype=bool)
        return ShellExtractionResult(
            cand_indices=cand_indices,
            cand_dists=cand_dists,
            left_idx=left_idx,
            right_idx=right_idx,
            zero_diff_mask=zero_diff_mask,
            double_slot_mask=double_slot_mask,
            multi_counts=multi_counts,
            dimcap_counts=dimcap_counts,
            tol=float(tol),
        )

    cand_X = X_train[cand_indices]  # (n_test, k_eff, d_eff)
    diffs = cand_X - X_test[:, None, :]  # (n_test, k_eff, d_eff)
    if not np.all(np.isfinite(diffs)):
        raise ValueError("Non-finite values encountered in candidate differences.")

    abs_diffs = np.abs(diffs)
    zero_diff_mask = abs_diffs <= tol
    left_mask = diffs <= tol
    right_mask = diffs >= -tol

    # 容差带内的有效单维差值统一归零，确保零差值候选严格按 (0, 全局距离, 训练索引) 打破平局
    eff_abs = np.where(zero_diff_mask, 0.0, abs_diffs)

    has_left = np.any(left_mask, axis=1)    # (n_test, d_eff)
    has_right = np.any(right_mask, axis=1)  # (n_test, d_eff)

    # cand_indices 已按 (全局距离升序, 训练索引升序) 稳定排序，np.argmin 自动按词典序打破平局
    left_pos = np.argmin(np.where(left_mask, eff_abs, np.inf), axis=1)
    right_pos = np.argmin(np.where(right_mask, eff_abs, np.inf), axis=1)

    row_ids = np.arange(n_test, dtype=np.int64)
    for a in range(d_eff):
        ml = has_left[:, a]
        mr = has_right[:, a]
        lp = left_pos[:, a]
        rp = right_pos[:, a]

        if np.any(ml):
            rows_l = row_ids[ml]
            pos_l = lp[ml]
            left_idx[rows_l, a] = cand_indices[rows_l, pos_l]
            multi_counts[rows_l, pos_l] += 1
            dimcap_counts[rows_l, pos_l] += 1

        if np.any(mr):
            rows_r = row_ids[mr]
            pos_r = rp[mr]
            right_idx[rows_r, a] = cand_indices[rows_r, pos_r]
            multi_counts[rows_r, pos_r] += 1

            # 同维度仅在右槽与左槽指向不同候选位置时，dimcap 才追加第 2 票
            mr_distinct = mr & (~(ml & (lp == rp)))
            if np.any(mr_distinct):
                rows_rd = row_ids[mr_distinct]
                dimcap_counts[rows_rd, rp[mr_distinct]] += 1

    double_slot_mask = (left_idx >= 0) & (left_idx == right_idx)

    # 内部数学恒等式自检（v1.4 第 2.1 & 2.2 节）
    has_zero_cand = np.any(zero_diff_mask, axis=1)
    if not np.array_equal(double_slot_mask, has_zero_cand):
        raise AssertionError(
            "Double-slot equivalence identity failed: (left_idx == right_idx >= 0) != exists(zero_diff)."
        )
    s_slots_multi = np.sum(multi_counts, axis=1)
    s_votes_dimcap = np.sum(dimcap_counts, axis=1)
    dbl_dims = np.sum(double_slot_mask, axis=1)
    if not np.array_equal(s_slots_multi - s_votes_dimcap, dbl_dims):
        raise AssertionError("Count difference identity failed: Z^multi - Z^dimcap != |D_dbl|.")

    return ShellExtractionResult(
        cand_indices=cand_indices,
        cand_dists=cand_dists,
        left_idx=left_idx,
        right_idx=right_idx,
        zero_diff_mask=zero_diff_mask,
        double_slot_mask=double_slot_mask,
        multi_counts=multi_counts,
        dimcap_counts=dimcap_counts,
        tol=float(tol),
    )


def compute_sample_diag_from_shell(
    shell_res: ShellExtractionResult,
    y_train: np.ndarray,
    n_classes: int,
) -> Dict[str, np.ndarray]:
    """
    基于 ShellExtractionResult 逐测试样本计算机制诊断向量。
    严格遵守 v1.4 第 2.3 节口径：
    - 必须逐测试样本先计算票权比例，再由下游汇总；
    - 空壳样本（Z == 0）的 max_vote_share_*、top_voter_is_1nn_*、shell_n_classes 严格记 NaN。
    """
    y_train = np.asarray(y_train, dtype=np.int64)
    n_test, k_eff = shell_res.cand_indices.shape
    d_eff = shell_res.left_idx.shape[1]

    s_slots_multi = np.sum(shell_res.multi_counts, axis=1).astype(np.int64)
    s_votes_dimcap = np.sum(shell_res.dimcap_counts, axis=1).astype(np.int64)
    unique_mask = shell_res.dimcap_counts > 0
    s_uniq = np.sum(unique_mask, axis=1).astype(np.int64)
    double_slot_dims = np.sum(shell_res.double_slot_mask, axis=1).astype(np.int64)
    miss_sides = (2 * d_eff - s_slots_multi).astype(np.int64)
    empty_shell = s_votes_dimcap == 0

    max_vote_share_multi = np.full(n_test, np.nan, dtype=np.float64)
    max_vote_share_dimcap = np.full(n_test, np.nan, dtype=np.float64)
    max_vote_share_set = np.full(n_test, np.nan, dtype=np.float64)
    top_voter_is_1nn_multi = np.full(n_test, np.nan, dtype=np.float64)
    top_voter_is_1nn_dimcap = np.full(n_test, np.nan, dtype=np.float64)
    shell_n_classes = np.full(n_test, np.nan, dtype=np.float64)

    if k_eff > 0:
        shell_to_k_ratio = s_uniq.astype(np.float64) / float(k_eff)
        cand_y = y_train[shell_res.cand_indices]  # (n_test, k_eff)
        non_empty = ~empty_shell

        if np.any(non_empty):
            max_m = np.max(shell_res.multi_counts[non_empty], axis=1).astype(np.float64)
            max_dc = np.max(shell_res.dimcap_counts[non_empty], axis=1).astype(np.float64)

            max_vote_share_multi[non_empty] = max_m / s_slots_multi[non_empty].astype(np.float64)
            max_vote_share_dimcap[non_empty] = max_dc / s_votes_dimcap[non_empty].astype(np.float64)
            max_vote_share_set[non_empty] = 1.0 / s_uniq[non_empty].astype(np.float64)

            # cand_indices[:, 0] 即训练折内 1-NN（按全局距离与索引稳定排序首位）
            top_voter_is_1nn_multi[non_empty] = (
                shell_res.multi_counts[non_empty, 0].astype(np.float64) == max_m
            ).astype(np.float64)
            top_voter_is_1nn_dimcap[non_empty] = (
                shell_res.dimcap_counts[non_empty, 0].astype(np.float64) == max_dc
            ).astype(np.float64)

            for i in np.where(non_empty)[0]:
                shell_n_classes[i] = float(np.unique(cand_y[i, unique_mask[i]]).size)
    else:
        shell_to_k_ratio = np.full(n_test, np.nan, dtype=np.float64)

    return {
        "s_uniq": s_uniq,
        "s_slots_multi": s_slots_multi,
        "s_votes_dimcap": s_votes_dimcap,
        "double_slot_dims": double_slot_dims,
        "miss_sides": miss_sides,
        "empty_shell": empty_shell,
        "max_vote_share_multi": max_vote_share_multi,
        "max_vote_share_dimcap": max_vote_share_dimcap,
        "max_vote_share_set": max_vote_share_set,
        "top_voter_is_1nn_multi": top_voter_is_1nn_multi,
        "top_voter_is_1nn_dimcap": top_voter_is_1nn_dimcap,
        "shell_n_classes": shell_n_classes,
        "shell_to_k_ratio": shell_to_k_ratio,
    }


class SNIDimCapClassifier:
    """Dimension-Capped Multiplicity（维度封顶计数机制）独立分类器，显式不提供距离衰减参数。"""

    def __init__(
        self,
        k: int = 10,
        distance_metric: str = "euclidean",
        tol: float = DEFAULT_SHELL_TOL,
    ) -> None:
        if int(k) < 1:
            raise ValueError(f"k must be >= 1, got {k}.")
        if tol < 0.0 or not np.isfinite(tol):
            raise ValueError(f"tol must be finite and >= 0.0, got {tol}.")
        self.k = int(k)
        self.distance_metric = distance_metric
        self.tol = float(tol)
        self._is_fitted = False

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        n_classes: int,
    ) -> "SNIDimCapClassifier":
        self.X_train_ = np.asarray(X_train, dtype=np.float64)
        self.y_train_ = np.asarray(y_train, dtype=np.int64)
        self.n_classes_ = int(n_classes)
        if self.X_train_.shape[0] != self.y_train_.shape[0]:
            raise ValueError("X_train and y_train must have the same number of samples.")
        self.global_class_counts_ = np.bincount(
            self.y_train_, minlength=self.n_classes_
        ).astype(np.int64)
        self._is_fitted = True
        return self

    def predict_proba_and_diag(
        self,
        X_test: np.ndarray,
        precomputed_neighbors: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """
        复用 baselines._predict_from_weights 保证平票打破与空壳 1-NN 回退与 Step 2.1 完全一致。
        返回: (proba, preds, sample_diag)
        """
        if not self._is_fitted:
            raise RuntimeError("SNIDimCapClassifier must be fitted before calling predict_proba_and_diag.")

        X_test = np.asarray(X_test, dtype=np.float64)
        shell_res = extract_shell_slots(
            self.X_train_,
            X_test,
            k=self.k,
            distance_metric=self.distance_metric,
            tol=self.tol,
            precomputed_neighbors=precomputed_neighbors,
        )

        cand_y = self.y_train_[shell_res.cand_indices]
        weights = shell_res.dimcap_counts.astype(np.float64)
        active_mask = shell_res.dimcap_counts > 0

        preds, proba = _predict_from_weights(
            weights=weights,
            active_mask=active_mask,
            cand_y=cand_y,
            cand_dists=shell_res.cand_dists,
            n_classes=self.n_classes_,
            global_class_counts=self.global_class_counts_,
        )
        sample_diag = compute_sample_diag_from_shell(
            shell_res=shell_res,
            y_train=self.y_train_,
            n_classes=self.n_classes_,
        )
        return proba, preds, sample_diag


def summarize_vote_share_vector(shares: np.ndarray) -> Dict[str, float]:
    """
    严格基于逐测试样本票权比例向量汇总（自动剔除 NaN 空壳，严禁使用均值之比）：
    返回 {'n_valid', 'mean', 'median', 'p90', 'pct_gt_50', 'pct_gt_75'}。
    其中 pct_gt_50 与 pct_gt_75 为 [0.0, 1.0] 比例值。
    """
    arr = np.asarray(shares, dtype=np.float64).ravel()
    valid = arr[~np.isnan(arr)]
    n_valid = int(valid.size)
    if n_valid == 0:
        return {
            "n_valid": 0,
            "mean": float("nan"),
            "median": float("nan"),
            "p90": float("nan"),
            "pct_gt_50": float("nan"),
            "pct_gt_75": float("nan"),
        }

    return {
        "n_valid": n_valid,
        "mean": float(np.mean(valid)),
        "median": float(np.median(valid)),
        "p90": float(np.percentile(valid, 90)),
        "pct_gt_50": float(np.mean(valid > 0.50)),
        "pct_gt_75": float(np.mean(valid > 0.75)),
    }