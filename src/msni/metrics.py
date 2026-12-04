"""
Phase 2 Step 2.1: 分类指标、多分类概率校准指标与逐样本壳结构诊断汇总。
- Accuracy (%) 与 Macro-F1 (%, zero_division=0)
- 多分类 Brier Score (Brier 1950 总和定义 in [0, 2]，基于未截断原始概率)
- 多分类 Log-Loss (统一截断至 [eps, 1-eps] 再按行重归一化，默认 eps=1e-6)
- 逐样本壳恒等式强断言: |S_slots(y)| + MissSides(y) == 2 * d_eff(y)
"""

from typing import Dict
import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def compute_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(accuracy_score(y_true, y_pred) * 100.0)


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0)


def validate_probabilities(proba: np.ndarray, n_samples: int, n_classes: int) -> np.ndarray:
    p = np.asarray(proba, dtype=np.float64)
    if p.shape != (n_samples, n_classes):
        raise ValueError(f"Expected proba shape {(n_samples, n_classes)}, got {p.shape}")
    if np.any(np.isnan(p)) or np.any(np.isinf(p)):
        raise ValueError("Probabilities contain NaN or Inf.")
    if np.any(p < -1e-12):
        raise ValueError(f"Negative probability detected: min={np.min(p)}")
    row_sums = np.sum(p, axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-9):
        raise ValueError(
            f"Probability rows do not sum to 1.0: min={row_sums.min()}, max={row_sums.max()}"
        )
    return p


def compute_multiclass_brier(y_true: np.ndarray, proba: np.ndarray) -> float:
    """
    原始 Brier (1950) 多分类总和定义，基于未截断原始概率:
        Brier = (1 / M) * sum_i sum_c (p_{i,c} - o_{i,c})^2 in [0, 2]
    注: 仅适合在同一数据集内横向比较算法，不宜跨不同类别数数据集比绝对值。
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    n_samples, n_classes = proba.shape
    p = validate_probabilities(proba, n_samples, n_classes)

    one_hot = np.zeros((n_samples, n_classes), dtype=np.float64)
    one_hot[np.arange(n_samples), y_true] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def compute_clipped_log_loss(
    y_true: np.ndarray,
    proba: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """
    所有算法统一的数值稳定 Log-Loss 管道:
        1) p_tilde = clip(p, eps, 1 - eps)
        2) p_bar   = p_tilde / sum_k p_tilde
        3) LogLoss = -mean(log(p_bar[i, y_i]))
    """
    if not (0.0 < eps < 0.5):
        raise ValueError(f"eps must be in (0, 0.5), got {eps}")
    y_true = np.asarray(y_true, dtype=np.int64)
    n_samples, n_classes = proba.shape
    p = validate_probabilities(proba, n_samples, n_classes)

    p_clip = np.clip(p, eps, 1.0 - eps)
    p_norm = p_clip / np.sum(p_clip, axis=1, keepdims=True)
    true_probs = p_norm[np.arange(n_samples), y_true]
    return float(-np.mean(np.log(true_probs)))


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray,
    log_loss_eps: float = 1e-6,
) -> Dict[str, float]:
    return {
        "accuracy": compute_accuracy(y_true, y_pred),
        "macro_f1": compute_macro_f1(y_true, y_pred),
        "brier": compute_multiclass_brier(y_true, proba),
        "log_loss": compute_clipped_log_loss(y_true, proba, eps=log_loss_eps),
    }


def aggregate_shell_diagnostics(per_sample: Dict[str, np.ndarray]) -> Dict[str, float]:
    """
    基于逐测试样本壳结构记录进行跨折/跨重复汇总，兼容不同折 d_eff 可能不同的情形。
    强制验证逐样本恒等式: |S_slots(y)| + MissSides(y) == 2 * d_eff(y)。
    """
    s_uniq = np.asarray(per_sample["s_uniq"], dtype=np.int64)
    s_slots = np.asarray(per_sample["s_slots"], dtype=np.int64)
    miss_sides = np.asarray(per_sample["miss_sides"], dtype=np.int64)
    d_eff = np.asarray(per_sample["d_eff"], dtype=np.int64)
    repeat_pts = np.asarray(per_sample["repeat_pts"], dtype=np.int64)
    max_rep = np.asarray(per_sample["max_rep"], dtype=np.int64)
    empty_shell = np.asarray(per_sample["empty_shell"], dtype=bool)

    if np.any(d_eff <= 0):
        raise ValueError("d_eff must be strictly positive for every sample.")
    if not np.array_equal(s_slots + miss_sides, 2 * d_eff):
        raise AssertionError(
            "Per-sample shell identity violated: |S_slots(y)| + MissSides(y) != 2 * d_eff(y)"
        )

    avg_s_uniq = float(np.mean(s_uniq))
    avg_s_slots = float(np.mean(s_slots))
    avg_miss_sides = float(np.mean(miss_sides))
    # 逐样本比例取均值（兼容跨折 d_eff 变化）
    miss_side_pct = float(np.mean(miss_sides / (2.0 * d_eff)) * 100.0)
    avg_dup_factor = float(avg_s_slots / avg_s_uniq) if avg_s_uniq > 0.0 else 0.0

    valid = s_uniq > 0
    repeat_pts_pct = (
        float(np.mean(repeat_pts[valid] / s_uniq[valid]) * 100.0)
        if np.any(valid)
        else 0.0
    )
    avg_max_rep = float(np.mean(max_rep[valid])) if np.any(valid) else 0.0
    empty_shell_pct = float(np.mean(empty_shell) * 100.0)

    return {
        "avg_s_uniq": avg_s_uniq,
        "avg_s_slots": avg_s_slots,
        "avg_miss_sides": avg_miss_sides,
        "miss_side_pct": miss_side_pct,
        "avg_dup_factor": avg_dup_factor,
        "repeat_pts_pct": repeat_pts_pct,
        "avg_max_rep": avg_max_rep,
        "empty_shell_pct": empty_shell_pct,
        "d_eff_min": float(np.min(d_eff)),
        "d_eff_max": float(np.max(d_eff)),
        "d_eff_mean": float(np.mean(d_eff)),
    }