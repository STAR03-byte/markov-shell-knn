"""
Phase 2 Step 2.1: 四个纯净基准算法实现（严格不修改 src/sni/，不加入任何新改进机制）。
- kNN: 等权 K 近邻分类与类别比例概率
- DW-kNN: 逆距离加权 K 近邻（零距集合 Z_0 非空时仅在 Z_0 上等权）
- SNI-Multi (deduplicate=False): 保留重复槽位，按训练样本索引 j 计数 c_j(y)
- SNI-Set (deduplicate=True): 按训练样本索引 j 去重后的唯一壳近邻等权投票
所有算法共享同一次确定性近邻检索与统一两级确定性平票打破规则。
"""

from typing import Dict, Optional, Tuple
import numpy as np
from scipy.spatial.distance import cdist


def transform_for_distance(X: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if metric == "euclidean":
        return X
    if metric == "centered_euclidean":
        return X - np.mean(X, axis=1, keepdims=True)
    raise ValueError(f"Unsupported distance metric: {metric}")


def find_exact_k_neighbors(
    X_train: np.ndarray,
    X_query: np.ndarray,
    k: int,
    metric: str = "euclidean",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    精确计算距离矩阵并用稳定 mergesort 排序，确保相等距离严格按训练样本索引 j 升序排列。
    """
    X_tr_d = transform_for_distance(X_train, metric=metric)
    X_q_d = transform_for_distance(X_query, metric=metric)
    n_train = X_tr_d.shape[0]
    k_eff = min(int(k), n_train)

    D = cdist(X_q_d, X_tr_d, metric="euclidean")
    order = np.argsort(D, axis=1, kind="mergesort")[:, :k_eff]
    rows = np.arange(X_q_d.shape[0])[:, None]
    dists = D[rows, order]
    return order, dists


def compute_shell_slots_by_index(
    X_train: np.ndarray,
    X_query: np.ndarray,
    cand_idx: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    按训练样本索引 j 计算每个待测样本 y 的壳槽位计数 c_j(y) 与逐样本壳结构诊断。
    cand_idx 形状 (n_query, k_eff)，已按 (全局距离升序, 训练索引 j 升序) 稳定排序。
    在有效归一化坐标轴上逐维寻找左 (<=) / 右 (>=) 最近邻，同维坐标平局由 argmin 自动按 cand_idx 顺序打破。
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_query = np.asarray(X_query, dtype=np.float64)
    n_query, d_eff = X_query.shape
    k_eff = cand_idx.shape[1]

    cand_X = X_train[cand_idx]  # (n_query, k_eff, d_eff)
    diffs = cand_X - X_query[:, None, :]  # (n_query, k_eff, d_eff)

    has_left = np.any(diffs <= 0.0, axis=1)  # (n_query, d_eff)
    left_pos = np.argmin(np.where(diffs <= 0.0, -diffs, np.inf), axis=1)

    has_right = np.any(diffs >= 0.0, axis=1)  # (n_query, d_eff)
    right_pos = np.argmin(np.where(diffs >= 0.0, diffs, np.inf), axis=1)

    # slot_counts[i, pos] 即训练样本 j = cand_idx[i, pos] 的被选中次数 c_j(y_i)
    slot_counts = np.zeros((n_query, k_eff), dtype=np.int64)
    row_ids = np.arange(n_query)
    for a in range(d_eff):
        ml = has_left[:, a]
        if np.any(ml):
            slot_counts[row_ids[ml], left_pos[ml, a]] += 1
        mr = has_right[:, a]
        if np.any(mr):
            slot_counts[row_ids[mr], right_pos[mr, a]] += 1

    s_slots = np.sum(slot_counts, axis=1)
    miss_sides = (2 * d_eff) - s_slots
    s_uniq = np.sum(slot_counts > 0, axis=1)
    repeat_pts = np.sum(slot_counts >= 2, axis=1)
    max_rep = np.max(slot_counts, axis=1) if k_eff > 0 else np.zeros(n_query, dtype=np.int64)
    empty_shell = s_slots == 0
    d_eff_arr = np.full(n_query, d_eff, dtype=np.int64)

    # 强制逐样本验证恒等式: |S_slots(y)| + MissSides(y) == 2 * d_eff(y)
    if not np.array_equal(s_slots + miss_sides, 2 * d_eff_arr):
        raise AssertionError("Per-sample shell identity failed inside compute_shell_slots_by_index.")

    per_sample_diag = {
        "s_uniq": s_uniq,
        "s_slots": s_slots,
        "miss_sides": miss_sides,
        "d_eff": d_eff_arr,
        "repeat_pts": repeat_pts,
        "max_rep": max_rep,
        "empty_shell": empty_shell,
    }
    return slot_counts, per_sample_diag


def _predict_from_weights(
    weights: np.ndarray,
    active_mask: np.ndarray,
    cand_y: np.ndarray,
    cand_dists: np.ndarray,
    n_classes: int,
    global_class_counts: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    统一从候选权重矩阵计算:
    1) 精确归一化类别概率矩阵 proba (n_query, n_classes)
    2) 硬分类预测 y_pred，按 v2.1 约定执行确定性平票打破:
       最大概率/权重 -> 当前训练折类别频次降序 -> 活跃近邻内最近单点距离升序 -> 类别索引升序
    """
    n_query, _ = weights.shape
    proba = np.zeros((n_query, n_classes), dtype=np.float64)
    y_pred = np.empty(n_query, dtype=np.int64)

    for i in range(n_query):
        w_i = weights[i]
        total_w = float(np.sum(w_i))
        if total_w <= 0.0:
            # 极端空壳保护：回退至 1-NN
            cls_1nn = int(cand_y[i, 0])
            proba[i, cls_1nn] = 1.0
            y_pred[i] = cls_1nn
            continue

        scores = np.bincount(cand_y[i], weights=w_i, minlength=n_classes).astype(np.float64)
        p_i = scores / total_w
        proba[i] = p_i

        max_p = float(np.max(p_i))
        tied = np.where(np.isclose(p_i, max_p, rtol=0.0, atol=1e-12))[0]
        if tied.size == 1:
            y_pred[i] = int(tied[0])
            continue

        # 平票规则 1: 当前训练折全局类别频次更高者
        g_cnts = global_class_counts[tied]
        step2 = tied[g_cnts == np.max(g_cnts)]
        if step2.size == 1:
            y_pred[i] = int(step2[0])
            continue

        # 平票规则 2: 活跃近邻集合内到待测样本最近单点距离更小者（同距按类别索引升序）
        act = active_mask[i]
        act_y = cand_y[i, act]
        act_d = cand_dists[i, act]
        best_c = min(
            step2.tolist(),
            key=lambda c: (float(np.min(act_d[act_y == c])), int(c)),
        )
        y_pred[i] = int(best_c)

    return y_pred, proba


def evaluate_baselines_on_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    n_classes: int,
    k: int,
    distance_metric: str = "euclidean",
    include_dw_knn: bool = True,
    precomputed_neighbors: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], Dict[str, np.ndarray]]:
    """
    在单个已完成折内预处理的折上，用完全一致的近邻检索同时评估全部基准算法。
    返回:
      - predictions: {algo_name: (y_pred, proba)}
      - shell_diag:  逐测试样本壳结构诊断字典
    """
    y_train = np.asarray(y_train, dtype=np.int64)
    k_eff = min(int(k), X_train.shape[0])
    global_counts = np.bincount(y_train, minlength=n_classes)

    if precomputed_neighbors is None:
        cand_idx, cand_dists = find_exact_k_neighbors(
            X_train, X_test, k=k_eff, metric=distance_metric
        )
    else:
        cand_idx = precomputed_neighbors[0][:, :k_eff]
        cand_dists = precomputed_neighbors[1][:, :k_eff]

    cand_y = y_train[cand_idx]
    n_test = X_test.shape[0]
    all_active = np.ones((n_test, k_eff), dtype=bool)

    results: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    # 1. kNN (等权)
    w_knn = np.ones((n_test, k_eff), dtype=np.float64)
    results["kNN"] = _predict_from_weights(
        w_knn, all_active, cand_y, cand_dists, n_classes, global_counts
    )

    # 2. DW-kNN (逆距离加权，仅 Track B 启用)
    if include_dw_knn:
        zero_mask = cand_dists == 0.0
        has_zero = np.any(zero_mask, axis=1)
        w_dw = np.zeros((n_test, k_eff), dtype=np.float64)
        act_dw = all_active.copy()
        if np.any(has_zero):
            w_dw[has_zero] = zero_mask[has_zero].astype(np.float64)
            act_dw[has_zero] = zero_mask[has_zero]
        if np.any(~has_zero):
            w_dw[~has_zero] = 1.0 / cand_dists[~has_zero]
        results["DW-kNN"] = _predict_from_weights(
            w_dw, act_dw, cand_y, cand_dists, n_classes, global_counts
        )

    # 3 & 4. SNI-Multi (deduplicate=False) 与 SNI-Set (deduplicate=True)
    slot_counts, shell_diag = compute_shell_slots_by_index(X_train, X_test, cand_idx)
    in_shell = slot_counts > 0

    results["SNI-Multi"] = _predict_from_weights(
        slot_counts.astype(np.float64), in_shell, cand_y, cand_dists, n_classes, global_counts
    )
    results["SNI-Set"] = _predict_from_weights(
        in_shell.astype(np.float64), in_shell, cand_y, cand_dists, n_classes, global_counts
    )

    return results, shell_diag