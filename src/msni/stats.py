"""
Phase 2 Step 2.1: 合规统计比较工具模块（供 Step 2.1 单元测试与 Step 2.2+ 消融对比使用）。
- 单数据集内比较: Nadeau & Bengio (2003) 校正重采样 t 检验（50 折配对差值，校正系数 1/50 + 1/4 = 0.27，df = 49）。
  明确声明其为近似校正方法，不将 50 折视为独立观测。
- 多数据集总体比较: 以数据集为比较单位的 Win/Tie/Loss、Average Rank 与 Friedman 检验。
"""

from typing import Dict, List, Sequence
import numpy as np
from scipy import stats


def nadeau_bengio_corrected_t_test(
    fold_scores_a: Sequence[float],
    fold_scores_b: Sequence[float],
    n_splits: int = 5,
) -> Dict[str, object]:
    """
    Nadeau & Bengio (2003) 重复交叉验证校正重采样 t 检验（近似校正方法）。
    对于 5 折 × 10 次重复 CV:
      - n_folds = 50, df = 49
      - n_test / n_train = 1 / (5 - 1) = 1/4 = 0.25
      - correction_factor = 1/50 + 1/4 = 0.27
    """
    a = np.asarray(fold_scores_a, dtype=np.float64)
    b = np.asarray(fold_scores_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size < 2:
        raise ValueError("fold_scores_a and fold_scores_b must be 1D arrays of equal length >= 2.")
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2.")

    n_folds = int(a.size)
    df = n_folds - 1
    diff = a - b
    mean_diff = float(np.mean(diff))
    var_diff = float(np.var(diff, ddof=1))

    test_train_ratio = 1.0 / float(n_splits - 1)
    correction_factor = (1.0 / float(n_folds)) + test_train_ratio
    var_corrected = correction_factor * var_diff

    if var_corrected == 0.0:
        if np.isclose(mean_diff, 0.0, atol=1e-15):
            t_stat = 0.0
            p_value = 1.0
        else:
            t_stat = float(np.sign(mean_diff) * np.inf)
            p_value = 0.0
    else:
        t_stat = float(mean_diff / np.sqrt(var_corrected))
        p_value = float(2.0 * stats.t.sf(abs(t_stat), df=df))

    return {
        "n_folds": n_folds,
        "df": df,
        "correction_factor": float(correction_factor),
        "mean_diff": mean_diff,
        "std_diff": float(np.sqrt(var_diff)),
        "t_stat": t_stat,
        "p_value": p_value,
        "method_note": (
            "Approximate Nadeau & Bengio (2003) corrected resampled t-test; "
            "repeated CV folds are NOT treated as independent observations."
        ),
    }


def compute_win_tie_loss(
    dataset_scores_a: Sequence[float],
    dataset_scores_b: Sequence[float],
    higher_is_better: bool = True,
    tol: float = 1e-9,
) -> Dict[str, int]:
    """以数据集为单位统计算法 A 相对算法 B 的 Win / Tie / Loss。"""
    a = np.asarray(dataset_scores_a, dtype=np.float64)
    b = np.asarray(dataset_scores_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("Input dataset score vectors must have identical 1D shape.")

    diff = (a - b) if higher_is_better else (b - a)
    wins = int(np.sum(diff > tol))
    losses = int(np.sum(diff < -tol))
    ties = int(a.size - wins - losses)
    return {"win": wins, "tie": ties, "loss": losses}


def compute_average_ranks(
    score_matrix: np.ndarray,
    algo_names: Sequence[str],
    higher_is_better: bool = True,
) -> Dict[str, float]:
    """
    score_matrix 形状 (n_datasets, n_algorithms)，排名 1 为最优。
    """
    mat = np.asarray(score_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] != len(algo_names):
        raise ValueError("score_matrix shape must match (n_datasets, len(algo_names)).")

    ranks = np.empty_like(mat, dtype=np.float64)
    for i in range(mat.shape[0]):
        vals = -mat[i] if higher_is_better else mat[i]
        ranks[i] = stats.rankdata(vals, method="average")

    avg_ranks = np.mean(ranks, axis=0)
    return {name: float(avg_ranks[j]) for j, name in enumerate(algo_names)}


def friedman_test_across_datasets(
    score_matrix: np.ndarray,
    algo_names: Sequence[str],
    higher_is_better: bool = True,
) -> Dict[str, object]:
    """以数据集为独立比较单位执行 Friedman 非参数检验与平均排名计算。"""
    mat = np.asarray(score_matrix, dtype=np.float64)
    n_datasets, n_algos = mat.shape
    if n_algos < 3:
        raise ValueError("Friedman test requires at least 3 algorithms.")
    if n_datasets < 2:
        raise ValueError("Friedman test requires at least 2 datasets.")

    avg_ranks = compute_average_ranks(mat, algo_names, higher_is_better=higher_is_better)
    stat, p_val = stats.friedmanchisquare(*[mat[:, j] for j in range(n_algos)])
    return {
        "n_datasets": int(n_datasets),
        "n_algorithms": int(n_algos),
        "friedman_stat": float(stat),
        "p_value": float(p_val),
        "average_ranks": avg_ranks,
    }