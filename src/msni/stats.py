"""
Phase 2 Step 2.1: 合规统计比较工具模块（供 Step 2.1 单元测试与 Step 2.2+ 消融对比使用）。
- 单数据集内比较: Nadeau & Bengio (2003) 校正重采样 t 检验（50 折配对差值，校正系数 1/50 + 1/4 = 0.27，df = 49）。
  明确声明其为近似校正方法，不将 50 折视为独立观测。
- 多数据集总体比较: 以数据集为比较单位的 Win/Tie/Loss、Average Rank 与 Friedman 检验。
"""

from typing import Dict, List, Sequence, Any, Dict, Tuple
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


def nadeau_bengio_corrected_ci(
    fold_scores_a: Sequence[float],
    fold_scores_b: Sequence[float],
    n_splits: int = 5,
    confidence: float = 0.95,
) -> Tuple[float, float]:
    """
    计算 Nadeau & Bengio (2003) 校正重采样配对差值 (a - b) 的双侧置信区间 (ci_low, ci_high)。
    校正方差因子为 1/N_folds + 1/(n_splits - 1)，自由度 df = N_folds - 1。
    """
    from scipy import stats as _scipy_stats

    a = np.asarray(fold_scores_a, dtype=np.float64)
    b = np.asarray(fold_scores_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("fold_scores_a and fold_scores_b must be 1D sequences of equal length.")
    n_folds = int(a.size)
    if n_folds < 2 or n_splits < 2:
        raise ValueError("n_folds and n_splits must be >= 2.")

    diffs = a - b
    mean_d = float(np.mean(diffs))
    var_d = float(np.var(diffs, ddof=1))
    corr_factor = (1.0 / n_folds) + (1.0 / float(n_splits - 1))
    se = float(np.sqrt(corr_factor * var_d))

    if se == 0.0:
        return (mean_d, mean_d)

    t_crit = float(_scipy_stats.t.ppf(0.5 + float(confidence) / 2.0, df=n_folds - 1))
    return (mean_d - t_crit * se, mean_d + t_crit * se)


def holm_bonferroni_adjust(p_values: Sequence[float]) -> np.ndarray:
    """
    Holm-Bonferroni 步降校正（控制 FWER）。
    保持输入顺序不变；NaN 原位透传，有效族大小 m 按非 NaN 项数计算。
    """
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError("p_values must be a 1D sequence.")

    out = np.full(p.shape, np.nan, dtype=np.float64)
    valid_idx = np.where(~np.isnan(p))[0]
    m = int(valid_idx.size)
    if m == 0:
        return out

    valid_p = p[valid_idx]
    order = np.argsort(valid_p, kind="mergesort")
    sorted_p = valid_p[order]

    multipliers = np.arange(m, 0, -1, dtype=np.float64)
    scaled = sorted_p * multipliers
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(scaled))

    adj_valid = np.empty(m, dtype=np.float64)
    adj_valid[order] = adj_sorted
    out[valid_idx] = adj_valid
    return out


def benjamini_hochberg_adjust(p_values: Sequence[float]) -> np.ndarray:
    """
    Benjamini-Hochberg (BH) FDR 校正。
    保持输入顺序不变；NaN 原位透传，有效族大小 m 按非 NaN 项数计算。
    """
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError("p_values must be a 1D sequence.")

    out = np.full(p.shape, np.nan, dtype=np.float64)
    valid_idx = np.where(~np.isnan(p))[0]
    m = int(valid_idx.size)
    if m == 0:
        return out

    valid_p = p[valid_idx]
    order = np.argsort(valid_p, kind="mergesort")
    sorted_p = valid_p[order]

    ranks = np.arange(1, m + 1, dtype=np.float64)
    scaled = sorted_p * (float(m) / ranks)
    adj_sorted = np.minimum(1.0, np.minimum.accumulate(scaled[::-1])[::-1])

    adj_valid = np.empty(m, dtype=np.float64)
    adj_valid[order] = adj_sorted
    out[valid_idx] = adj_valid
    return out


def friedman_holm_posthoc(
    score_matrix: np.ndarray,
    algo_names: Sequence[str],
    control_algo: str,
    higher_is_better: bool = True,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    执行 Friedman + Iman-Davenport 总体检验，以及基于正态近似的 Bonferroni-Dunn 型控制算法比较
    （配合 Holm 步降校正）。
    注：当数据集数量较少（如 N_ds = 8）时统计功效有限，仅作为跨数据集结构辅助分析，
    不替代 F2-Primary 主裁决。
    """
    from scipy import stats as _scipy_stats

    scores = np.asarray(score_matrix, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError("score_matrix must be a 2D array of shape (n_datasets, n_algos).")
    n_ds, k_alg = scores.shape
    names = list(algo_names)
    if len(names) != k_alg:
        raise ValueError("len(algo_names) must match score_matrix.shape[1].")
    if control_algo not in names:
        raise ValueError(f"control_algo '{control_algo}' not found in algo_names: {names}.")
    if k_alg < 2 or n_ds < 2:
        raise ValueError("Require at least 2 datasets and 2 algorithms.")

    # 逐数据集排秩（最优为 1，相等取平均秩）
    rank_mat = np.empty_like(scores, dtype=np.float64)
    for i in range(n_ds):
        row = -scores[i] if higher_is_better else scores[i]
        rank_mat[i] = _scipy_stats.rankdata(row, method="average")
    avg_rank_arr = np.mean(rank_mat, axis=0)
    average_ranks = {names[j]: float(avg_rank_arr[j]) for j in range(k_alg)}

    # Friedman 总体检验 + Iman-Davenport 修正 F 检验
    if k_alg >= 3:
        if np.all(np.ptp(rank_mat, axis=1) == 0.0):
            f_stat, f_p = 0.0, 1.0
        else:
            f_stat, f_p = _scipy_stats.friedmanchisquare(*[scores[:, j] for j in range(k_alg)])
        friedman_stat = 0.0 if np.isnan(f_stat) else float(f_stat)
        friedman_p = 1.0 if np.isnan(f_p) else float(f_p)
    else:
        # 退化到 2 算法时按卡方定义计算
        diff_r = avg_rank_arr[0] - avg_rank_arr[1]
        friedman_stat = float(n_ds * (diff_r ** 2))
        friedman_p = float(_scipy_stats.chi2.sf(friedman_stat, df=1))

    denom = float(n_ds * (k_alg - 1)) - friedman_stat
    df1 = k_alg - 1
    df2 = (k_alg - 1) * (n_ds - 1)
    if friedman_stat <= 0.0:
        iman_f = 0.0
        iman_p = 1.0
    elif denom <= 0.0:
        iman_f = float("inf")
        iman_p = 0.0
    else:
        iman_f = float((n_ds - 1) * friedman_stat / denom)
        iman_p = float(_scipy_stats.f.sf(iman_f, df1, df2))

    omnibus_rejected = bool(np.isfinite(iman_p) and (iman_p < alpha))

    # 基于正态近似的 Bonferroni-Dunn 型控制算法比较 + Holm 步降校正
    se = float(np.sqrt(float(k_alg * (k_alg + 1)) / float(6 * n_ds)))
    ctrl_idx = names.index(control_algo)
    ctrl_rank = float(avg_rank_arr[ctrl_idx])

    comp_indices = [j for j in range(k_alg) if j != ctrl_idx]
    z_list = []
    p_raw_list = []
    for j in comp_indices:
        z_val = (ctrl_rank - float(avg_rank_arr[j])) / se
        p_val = float(2.0 * _scipy_stats.norm.sf(abs(z_val)))
        z_list.append(float(z_val))
        p_raw_list.append(p_val)

    p_holm_arr = holm_bonferroni_adjust(p_raw_list)
    pairwise = []
    for pos, j in enumerate(comp_indices):
        p_h = float(p_holm_arr[pos])
        pairwise.append(
            {
                "control_algo": control_algo,
                "other_algo": names[j],
                "control_avg_rank": ctrl_rank,
                "other_avg_rank": float(avg_rank_arr[j]),
                "rank_diff": ctrl_rank - float(avg_rank_arr[j]),
                "z_stat": z_list[pos],
                "p_raw": p_raw_list[pos],
                "p_holm": p_h,
                "rejected": bool(omnibus_rejected and (p_h < alpha)),
                "control_better_rank": bool(ctrl_rank < float(avg_rank_arr[j])),
            }
        )

    return {
        "method": "normal_approx_bonferroni_dunn_control_vs_all_holm",
        "power_note": f"auxiliary_low_power_n_datasets_{n_ds}",
        "n_datasets": n_ds,
        "n_algos": k_alg,
        "control_algo": control_algo,
        "alpha": float(alpha),
        "friedman_stat": friedman_stat,
        "friedman_p": friedman_p,
        "iman_davenport_f": iman_f,
        "iman_davenport_p": iman_p,
        "omnibus_rejected": omnibus_rejected,
        "se": se,
        "average_ranks": average_ranks,
        "pairwise": pairwise,
    }