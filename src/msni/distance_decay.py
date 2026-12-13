"""
Step 2.2A-2: 样本级逆距离衰减 (*-Dist) 独立消融模块。

严格遵守规范 v1.3：
- 仅在已抽取的壳近邻基础上施加零超参的样本级逆距离衰减核 1/d(y, x_r)；
- 支持三种独立原子变体：
  * multi_dist  (SNI-Multi-Dist):  基础重数 m_r = c_r^multi (主要研究对象)
  * set_dist    (SNI-Set-Dist):    基础重数 m_r = I[c_r^multi > 0] (主要研究对象)
  * dimcap_dist (SNI-DimCap-Dist): 基础重数 m_r = c_r^dimcap (交互观察对象)
- 三分支精确零距离处理规则（仅实际进入活跃壳的零距离样本参与分支 B）；
- 完整输出加权前后 Kish ESS (ESS_0 -> ESS_1) 与平均壳距离 (d_bar_w0 -> d_bar_w1) 诊断；
- 不引入任何特征依赖权重，不修改 src/sni/ 与 Step 2.1 既有核心模块。
"""

from typing import Dict, Optional, Tuple

import numpy as np

from msni.baselines import _predict_from_weights
from msni.dimcap import DEFAULT_SHELL_TOL, ShellExtractionResult, extract_shell_slots

VALID_DECAY_MODES = ("multi_dist", "set_dist", "dimcap_dist")


def compute_distance_decay_weights_and_diag(
    shell_res: ShellExtractionResult,
    mode: str = "multi_dist",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """
    基于 ShellExtractionResult 计算样本级逆距离衰减权重与加权前后机制诊断。

    返回:
        weights: (n_test, k_eff) float64，样本级最终投票权重 w_r^(1)
        active_mask: (n_test, k_eff) bool，实际参与投票的活跃样本掩码 (weights > 0)
        sample_diag: 逐测试样本机制诊断字典（空壳比例/ESS/平均壳距离严格记 NaN）
    """
    if mode not in VALID_DECAY_MODES:
        raise ValueError(f"Unsupported mode '{mode}'. Expected one of {VALID_DECAY_MODES}.")

    n_test, k_eff = shell_res.cand_indices.shape
    if mode == "multi_dist":
        base_m = shell_res.multi_counts.astype(np.float64)
    elif mode == "set_dist":
        base_m = (shell_res.multi_counts > 0).astype(np.float64)
    else:
        base_m = shell_res.dimcap_counts.astype(np.float64)

    shell_active = base_m > 0.0
    s_uniq = np.sum(shell_active, axis=1).astype(np.int64)
    empty_shell = s_uniq == 0

    weights = np.zeros((n_test, k_eff), dtype=np.float64)
    zero_dist_active_count = np.zeros(n_test, dtype=np.int64)

    ess_before = np.full(n_test, np.nan, dtype=np.float64)
    ess_after = np.full(n_test, np.nan, dtype=np.float64)
    ess_delta = np.full(n_test, np.nan, dtype=np.float64)
    ess_ratio = np.full(n_test, np.nan, dtype=np.float64)

    mean_shell_dist_before = np.full(n_test, np.nan, dtype=np.float64)
    mean_shell_dist_after = np.full(n_test, np.nan, dtype=np.float64)
    mean_shell_dist_ratio = np.full(n_test, np.nan, dtype=np.float64)

    max_vote_share_before = np.full(n_test, np.nan, dtype=np.float64)
    max_vote_share_after = np.full(n_test, np.nan, dtype=np.float64)
    top_voter_is_1nn_before = np.full(n_test, np.nan, dtype=np.float64)
    top_voter_is_1nn_after = np.full(n_test, np.nan, dtype=np.float64)

    shell_to_k_ratio = (
        s_uniq.astype(np.float64) / float(k_eff)
        if k_eff > 0
        else np.full(n_test, np.nan, dtype=np.float64)
    )

    if k_eff > 0 and np.any(~empty_shell):
        for i in np.where(~empty_shell)[0]:
            act = shell_active[i]
            m_act = base_m[i, act]
            d_act = shell_res.cand_dists[i, act]
            if np.any(d_act < 0.0) or not np.all(np.isfinite(d_act)):
                raise ValueError(f"Invalid candidate distances encountered for sample {i}.")

            # 加权前基准统计 (w_r^(0) = m_r)
            sum_m = float(np.sum(m_act))
            sum_m2 = float(np.sum(m_act ** 2))
            ess0 = (sum_m ** 2) / sum_m2
            d_bar0 = float(np.sum(m_act * d_act)) / sum_m
            max_m = float(np.max(m_act))
            share0 = max_m / sum_m
            top1_0 = 1.0 if np.isclose(base_m[i, 0], max_m, rtol=0.0, atol=1e-12) else 0.0

            # 检查实际进入活跃壳的零距离样本集合 Z_0^shell(y_i)
            zero_act = act & (shell_res.cand_dists[i] == 0.0)
            n_z0 = int(np.sum(zero_act))
            zero_dist_active_count[i] = n_z0

            if n_z0 > 0:
                # 分支 B: 零距离活跃壳（仅实际进入活跃壳的零距离样本参与投票）
                weights[i, zero_act] = base_m[i, zero_act]
            else:
                # 分支 A: 正距离活跃壳 (w_r^(1) = m_r / d_r)
                weights[i, act] = m_act / d_act

            # 加权后统计 (基于实际非零权重 w_r^(1))
            w_act = weights[i, act]
            sum_w = float(np.sum(w_act))
            sum_w2 = float(np.sum(w_act ** 2))
            ess1 = (sum_w ** 2) / sum_w2
            d_bar1 = float(np.sum(w_act * d_act)) / sum_w
            max_w = float(np.max(w_act))
            share1 = max_w / sum_w
            top1_1 = 1.0 if np.isclose(weights[i, 0], max_w, rtol=0.0, atol=1e-12) else 0.0

            ess_before[i] = ess0
            ess_after[i] = ess1
            ess_delta[i] = ess1 - ess0
            ess_ratio[i] = ess1 / ess0

            mean_shell_dist_before[i] = d_bar0
            mean_shell_dist_after[i] = d_bar1
            mean_shell_dist_ratio[i] = (d_bar1 / d_bar0) if d_bar0 > 0.0 else 1.0

            max_vote_share_before[i] = share0
            max_vote_share_after[i] = share1
            top_voter_is_1nn_before[i] = top1_0
            top_voter_is_1nn_after[i] = top1_1

    active_mask = weights > 0.0
    sample_diag = {
        "s_uniq": s_uniq,
        "empty_shell": empty_shell,
        "zero_dist_active_count": zero_dist_active_count,
        "shell_to_k_ratio": shell_to_k_ratio,
        "ess_before": ess_before,
        "ess_after": ess_after,
        "ess_delta": ess_delta,
        "ess_ratio": ess_ratio,
        "mean_shell_dist_before": mean_shell_dist_before,
        "mean_shell_dist_after": mean_shell_dist_after,
        "mean_shell_dist_ratio": mean_shell_dist_ratio,
        "max_vote_share_before": max_vote_share_before,
        "max_vote_share_after": max_vote_share_after,
        "top_voter_is_1nn_before": top_voter_is_1nn_before,
        "top_voter_is_1nn_after": top_voter_is_1nn_after,
    }
    return weights, active_mask, sample_diag


class DistanceDecayShellClassifier:
    """样本级逆距离衰减 (*-Dist) 独立分类器，零超参，显式隔离特征依赖权重。"""

    def __init__(
        self,
        k: int = 10,
        mode: str = "multi_dist",
        distance_metric: str = "euclidean",
        tol: float = DEFAULT_SHELL_TOL,
    ) -> None:
        if int(k) < 1:
            raise ValueError(f"k must be >= 1, got {k}.")
        if mode not in VALID_DECAY_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Expected one of {VALID_DECAY_MODES}.")
        if tol < 0.0 or not np.isfinite(tol):
            raise ValueError(f"tol must be finite and >= 0.0, got {tol}.")
        self.k = int(k)
        self.mode = mode
        self.distance_metric = distance_metric
        self.tol = float(tol)
        self._is_fitted = False

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        n_classes: int,
    ) -> "DistanceDecayShellClassifier":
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
        precomputed_shell: Optional[ShellExtractionResult] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """
        复用 baselines._predict_from_weights 保证确定性平票打破与空壳 1-NN 回退与 Step 2.1 一致。
        支持传入 precomputed_shell 以便在同一折内高效并行评估三种 *-Dist 变体。
        """
        if not self._is_fitted:
            raise RuntimeError("DistanceDecayShellClassifier must be fitted before prediction.")

        X_test = np.asarray(X_test, dtype=np.float64)
        if precomputed_shell is None:
            shell_res = extract_shell_slots(
                self.X_train_,
                X_test,
                k=self.k,
                distance_metric=self.distance_metric,
                tol=self.tol,
                precomputed_neighbors=precomputed_neighbors,
            )
        else:
            shell_res = precomputed_shell

        weights, active_mask, sample_diag = compute_distance_decay_weights_and_diag(
            shell_res, mode=self.mode
        )
        cand_y = self.y_train_[shell_res.cand_indices]
        preds, proba = _predict_from_weights(
            weights=weights,
            active_mask=active_mask,
            cand_y=cand_y,
            cand_dists=shell_res.cand_dists,
            n_classes=self.n_classes_,
            global_class_counts=self.global_class_counts_,
        )
        return proba, preds, sample_diag