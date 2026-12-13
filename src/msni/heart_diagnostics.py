"""
Step 2.2A-0 & Step 2.2A-1 Heart (Statlog) 细粒度诊断引擎。

执行模式（v1.4 规范）：
- include_dimcap=False (Step 2.2A-0): 严格基于 Step 2.1 冻结基线模型
  {1-NN, kNN, DW-kNN, SNI-Multi, SNI-Set} 生成客观问题基线画像。
- include_dimcap=True  (Step 2.2A-1): 在独立实现 SNI-DimCap 后补充对照行。

统计口径红线：
- 主结果：10 次完整重复 OOF 的 Mean ± Std；
- 2700 条池化记录仅提供描述性池化统计，严禁作为 2700 个独立样本执行显著性检验；
- 空壳最大票权占比严格记 NaN，单列报告 EmptyShell%，严禁以均值之比替代逐样本票权比例。
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from msni.baselines import evaluate_baselines_on_fold, find_exact_k_neighbors
from msni.datasets import load_verified_dataset
from msni.dimcap import (
    DEFAULT_SHELL_TOL,
    SNIDimCapClassifier,
    ShellExtractionResult,
    compute_sample_diag_from_shell,
    extract_shell_slots,
    summarize_vote_share_vector,
)
from msni.preprocessing import FoldPreprocessor
from msni.splits import iter_folds, load_verified_splits

POOLED_STAT_NOTE = "descriptive_pooled_only_not_for_significance_test"


def _mean_std(values: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return float("nan"), float("nan")
    mean_val = float(np.mean(valid))
    std_val = float(np.std(valid, ddof=1)) if valid.size > 1 else 0.0
    return mean_val, std_val


def load_heart_feature_groups(
    manifest_path: Path,
    kept_cols: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """
    读取 data/phase2/manifest.json 中 Heart 的 feature_types
    （按前缀兼容 continuous / binary / nominal* / ordinal*），
    按当前折保留列 kept_cols 重映射列索引，并断言 continuous 与 discrete 互斥完备。
    """
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    ds_map = raw.get("datasets", raw)
    if "heart" not in ds_map:
        raise KeyError(f"'heart' entry not found in manifest: {manifest_path}")
    entry = ds_map["heart"]

    all_names = list(entry.get("feature_names") or entry["raw_feature_names"])
    feature_types: Dict[str, str] = dict(entry["feature_types"])
    n_orig = len(all_names)

    if kept_cols is None:
        kept = list(range(n_orig))
    else:
        kept = [int(c) for c in kept_cols]
        if any(c < 0 or c >= n_orig for c in kept):
            raise ValueError(f"kept_cols out of bounds for {n_orig} features: {kept}")

    kept_names: List[str] = []
    kept_raw_types: List[str] = []
    continuous: List[int] = []
    discrete: List[int] = []
    binary: List[int] = []
    nominal: List[int] = []
    ordinal: List[int] = []

    for new_idx, orig_idx in enumerate(kept):
        fname = all_names[orig_idx]
        if fname not in feature_types:
            raise KeyError(f"Feature '{fname}' missing from heart feature_types.")
        ftype = str(feature_types[fname]).strip().lower()
        kept_names.append(fname)
        kept_raw_types.append(ftype)

        if ftype == "continuous" or ftype.startswith("continuous"):
            continuous.append(new_idx)
        elif ftype == "binary" or ftype.startswith("binary"):
            binary.append(new_idx)
            discrete.append(new_idx)
        elif ftype.startswith("nominal"):
            nominal.append(new_idx)
            discrete.append(new_idx)
        elif ftype.startswith("ordinal"):
            ordinal.append(new_idx)
            discrete.append(new_idx)
        else:
            raise ValueError(f"Unrecognized feature_type '{ftype}' for feature '{fname}'.")

    # 互斥完备断言
    set_cont = set(continuous)
    set_disc = set(discrete)
    expected = set(range(len(kept)))
    if not set_cont.isdisjoint(set_disc):
        raise AssertionError("continuous and discrete feature groups must be disjoint.")
    if (set_cont | set_disc) != expected:
        raise AssertionError("continuous union discrete must cover all kept columns.")
    if set(binary) | set(nominal) | set(ordinal) != set_disc:
        raise AssertionError("binary/nominal/ordinal must partition discrete group.")

    return {
        "feature_names": kept_names,
        "feature_raw_types": kept_raw_types,
        "orig_indices": kept,
        "continuous": continuous,
        "discrete": discrete,
        "binary": binary,
        "nominal": nominal,
        "ordinal": ordinal,
        "all": list(range(len(kept))),
    }


def compute_agreement_and_error_overlap(
    y_true: np.ndarray,
    y_pred_ref: np.ndarray,
    y_pred_target: np.ndarray,
) -> Dict[str, float]:
    """
    计算预测一致率、Jaccard 错误重合率、双向条件错误重合率及四格错误计数。
    分母为 0 时对应重合率记为 NaN。
    """
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    pr = np.asarray(y_pred_ref, dtype=np.int64).ravel()
    pt = np.asarray(y_pred_target, dtype=np.int64).ravel()
    if not (yt.shape == pr.shape == pt.shape):
        raise ValueError("y_true, y_pred_ref, y_pred_target must have the same 1D shape.")

    n = int(yt.size)
    if n == 0:
        return {
            "n_samples": 0,
            "pred_agreement": float("nan"),
            "err_jaccard": float("nan"),
            "err_cov_target_by_ref": float("nan"),
            "err_cov_ref_by_target": float("nan"),
            "n_both_correct": 0,
            "n_both_wrong": 0,
            "n_ref_only_wrong": 0,
            "n_target_only_wrong": 0,
            "n_err_ref": 0,
            "n_err_target": 0,
            "n_err_union": 0,
        }

    pred_agreement = float(np.mean(pr == pt))
    err_ref = pr != yt
    err_target = pt != yt

    n_both_correct = int(np.sum((~err_ref) & (~err_target)))
    n_both_wrong = int(np.sum(err_ref & err_target))
    n_ref_only_wrong = int(np.sum(err_ref & (~err_target)))
    n_target_only_wrong = int(np.sum((~err_ref) & err_target))
    n_err_ref = int(np.sum(err_ref))
    n_err_target = int(np.sum(err_target))
    n_err_union = int(np.sum(err_ref | err_target))

    err_jaccard = float(n_both_wrong / n_err_union) if n_err_union > 0 else float("nan")
    err_cov_target_by_ref = (
        float(n_both_wrong / n_err_target) if n_err_target > 0 else float("nan")
    )
    err_cov_ref_by_target = (
        float(n_both_wrong / n_err_ref) if n_err_ref > 0 else float("nan")
    )

    return {
        "n_samples": n,
        "pred_agreement": pred_agreement,
        "err_jaccard": err_jaccard,
        "err_cov_target_by_ref": err_cov_target_by_ref,
        "err_cov_ref_by_target": err_cov_ref_by_target,
        "n_both_correct": n_both_correct,
        "n_both_wrong": n_both_wrong,
        "n_ref_only_wrong": n_ref_only_wrong,
        "n_target_only_wrong": n_target_only_wrong,
        "n_err_ref": n_err_ref,
        "n_err_target": n_err_target,
        "n_err_union": n_err_union,
    }


def compute_group_zero_diff_and_double_slot(
    shell_res: ShellExtractionResult,
    feature_groups: Dict[str, Sequence[int]],
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    基于 shell_res.zero_diff_mask (n_test, K, d_eff) 与 double_slot_mask (n_test, d_eff)，
    按特征组逐测试样本计算零差值候选比例、零差值维触发率与实际双槽命中率向量。
    """
    n_test = shell_res.cand_indices.shape[0]
    out: Dict[str, Dict[str, np.ndarray]] = {}

    for gname, cols in feature_groups.items():
        col_list = [int(c) for c in cols]
        if len(col_list) == 0 or shell_res.cand_indices.shape[1] == 0:
            nan_vec = np.full(n_test, np.nan, dtype=np.float64)
            out[gname] = {
                "cand_zero_diff_rate": nan_vec.copy(),
                "dim_has_zero_diff_rate": nan_vec.copy(),
                "double_slot_hit_rate": nan_vec.copy(),
            }
            continue

        z_sub = shell_res.zero_diff_mask[:, :, col_list]  # (n_test, K, |G|)
        d_sub = shell_res.double_slot_mask[:, col_list]   # (n_test, |G|)

        cand_zero = np.mean(z_sub, axis=(1, 2), dtype=np.float64)
        dim_has_zero = np.mean(np.any(z_sub, axis=1), axis=1, dtype=np.float64)
        dbl_hit = np.mean(d_sub, axis=1, dtype=np.float64)

        out[gname] = {
            "cand_zero_diff_rate": cand_zero,
            "dim_has_zero_diff_rate": dim_has_zero,
            "double_slot_hit_rate": dbl_hit,
        }
    return out


def compute_shell_composition_per_sample(
    shell_res: ShellExtractionResult,
    y_train: np.ndarray,
    n_classes: int,
) -> Dict[str, np.ndarray]:
    """
    逐测试样本计算壳内类别数量、纯壳/混壳标志、唯一壳类别分布、主导类占比、熵及 |S_uniq|/K。
    空壳样本相关组成量严格记为 NaN。
    """
    y_train = np.asarray(y_train, dtype=np.int64)
    n_test, k_eff = shell_res.cand_indices.shape
    unique_mask = shell_res.dimcap_counts > 0
    s_uniq = np.sum(unique_mask, axis=1).astype(np.int64)
    empty_shell = s_uniq == 0

    shell_n_classes = np.full(n_test, np.nan, dtype=np.float64)
    is_pure_shell = np.full(n_test, np.nan, dtype=np.float64)
    is_mixed_shell = np.full(n_test, np.nan, dtype=np.float64)
    uniq_class_props = np.full((n_test, n_classes), np.nan, dtype=np.float64)
    dominant_class_prop = np.full(n_test, np.nan, dtype=np.float64)
    shell_entropy = np.full(n_test, np.nan, dtype=np.float64)
    shell_to_k_ratio = (
        s_uniq.astype(np.float64) / float(k_eff)
        if k_eff > 0
        else np.full(n_test, np.nan, dtype=np.float64)
    )

    if k_eff > 0 and np.any(~empty_shell):
        cand_y = y_train[shell_res.cand_indices]
        for i in np.where(~empty_shell)[0]:
            cls_in_shell = cand_y[i, unique_mask[i]]
            counts = np.bincount(cls_in_shell, minlength=n_classes).astype(np.float64)
            props = counts / float(s_uniq[i])
            n_cls = int(np.sum(counts > 0))

            shell_n_classes[i] = float(n_cls)
            is_pure_shell[i] = 1.0 if n_cls == 1 else 0.0
            is_mixed_shell[i] = 1.0 if n_cls >= 2 else 0.0
            uniq_class_props[i] = props
            dominant_class_prop[i] = float(np.max(props))
            pos = props[props > 0.0]
            shell_entropy[i] = float(-np.sum(pos * np.log(pos)))

    return {
        "s_uniq": s_uniq,
        "empty_shell": empty_shell,
        "shell_n_classes": shell_n_classes,
        "is_pure_shell": is_pure_shell,
        "is_mixed_shell": is_mixed_shell,
        "uniq_class_props": uniq_class_props,
        "dominant_class_prop": dominant_class_prop,
        "shell_entropy": shell_entropy,
        "shell_to_k_ratio": shell_to_k_ratio,
    }


def compute_per_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
) -> Dict[str, Any]:
    """
    返回混淆矩阵、行归一化混淆矩阵、预测类别分布与逐类 Precision/Recall/F1（zero_division=0）。
    """
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(y_pred, dtype=np.int64).ravel()
    if yt.shape != yp.shape:
        raise ValueError("y_true and y_pred must have the same 1D shape.")

    n = int(yt.size)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t_val, p_val in zip(yt, yp):
        cm[int(t_val), int(p_val)] += 1

    row_sums = np.sum(cm, axis=1, keepdims=True)
    row_norm_cm = np.where(row_sums > 0, cm / np.maximum(row_sums, 1), 0.0).astype(np.float64)

    pred_counts = np.bincount(yp, minlength=n_classes).astype(np.int64)
    true_counts = np.bincount(yt, minlength=n_classes).astype(np.int64)
    pred_ratios = (
        pred_counts.astype(np.float64) / float(n)
        if n > 0
        else np.full(n_classes, np.nan, dtype=np.float64)
    )
    true_ratios = (
        true_counts.astype(np.float64) / float(n)
        if n > 0
        else np.full(n_classes, np.nan, dtype=np.float64)
    )

    precision = np.zeros(n_classes, dtype=np.float64)
    recall = np.zeros(n_classes, dtype=np.float64)
    f1 = np.zeros(n_classes, dtype=np.float64)
    for c in range(n_classes):
        tp = float(cm[c, c])
        fp = float(np.sum(cm[:, c]) - cm[c, c])
        fn = float(np.sum(cm[c, :]) - cm[c, c])
        precision[c] = tp / (tp + fp) if (tp + fp) > 0.0 else 0.0
        recall[c] = tp / (tp + fn) if (tp + fn) > 0.0 else 0.0
        denom = precision[c] + recall[c]
        f1[c] = (2.0 * precision[c] * recall[c] / denom) if denom > 0.0 else 0.0

    accuracy = float(np.mean(yt == yp)) if n > 0 else float("nan")
    macro_f1 = float(np.mean(f1))

    return {
        "confusion_matrix": cm,
        "row_norm_cm": row_norm_cm,
        "pred_class_counts": pred_counts,
        "pred_class_ratios": pred_ratios,
        "true_class_counts": true_counts,
        "true_class_ratios": true_ratios,
        "per_class_precision": precision,
        "per_class_recall": recall,
        "per_class_f1": f1,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
    }


def run_heart_diagnostics(
    phase2_data_dir: Path,
    k_values: Sequence[int] = (5, 10, 20, 30),
    repeats_limit: Optional[int] = None,
    tol: float = DEFAULT_SHELL_TOL,
    include_dimcap: bool = False,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    在冻结 Heart (Statlog) 5×10 折上运行全部 5 大细粒度诊断模块，返回 6 张结构化结果表：
    - agreement_error_overlap
    - feature_group_zero_diff
    - per_feature_zero_diff
    - vote_share_and_shell_comp
    - per_class_metrics
    - confusion_matrices
    """
    data_dir = Path(phase2_data_dir)
    manifest_path = data_dir / "manifest.json"
    ds = load_verified_dataset("heart", data_dir)
    splits, _ = load_verified_splits("heart", data_dir)
    full_groups = load_heart_feature_groups(manifest_path, kept_cols=None)

    n_samples = int(ds.X.shape[0])
    n_orig_features = int(ds.X.shape[1])
    n_classes = int(len(ds.class_names))
    k_list = [int(k) for k in k_values]
    k_max = max(k_list)
    n_repeats_total = splits.shape[0]
    n_repeats = n_repeats_total if repeats_limit is None else min(int(repeats_limit), n_repeats_total)

    stage_tag = "with_dimcap" if include_dimcap else "baseline"
    model_names = ["1-NN", "kNN", "DW-kNN", "SNI-Multi", "SNI-Set"]
    if include_dimcap:
        model_names.append("SNI-DimCap")

    shell_algos = ["SNI-Multi", "SNI-Set"]
    if include_dimcap:
        shell_algos.append("SNI-DimCap")

    agreement_pairs = [
        ("1-NN", "SNI-Multi"),
        ("1-NN", "SNI-Set"),
        ("SNI-Multi", "SNI-Set"),
    ]
    if include_dimcap:
        agreement_pairs.extend(
            [
                ("1-NN", "SNI-DimCap"),
                ("SNI-Multi", "SNI-DimCap"),
                ("SNI-Set", "SNI-DimCap"),
            ]
        )

    group_order = ["continuous", "discrete", "binary", "nominal", "ordinal", "all"]

    # 按 K -> repeat 存放全量 OOF 结果（严格保序，便于逐 repeat 汇总与描述性 2700 池化）
    oof_preds: Dict[int, Dict[str, np.ndarray]] = {
        k: {m: np.empty((n_repeats, n_samples), dtype=np.int64) for m in model_names}
        for k in k_list
    }
    oof_proba: Dict[int, Dict[str, np.ndarray]] = {
        k: {m: np.empty((n_repeats, n_samples, n_classes), dtype=np.float64) for m in shell_algos}
        for k in k_list
    }
    oof_group_stats: Dict[int, Dict[str, Dict[str, np.ndarray]]] = {
        k: {
            g: {
                "cand_zero_diff_rate": np.full((n_repeats, n_samples), np.nan, dtype=np.float64),
                "dim_has_zero_diff_rate": np.full((n_repeats, n_samples), np.nan, dtype=np.float64),
                "double_slot_hit_rate": np.full((n_repeats, n_samples), np.nan, dtype=np.float64),
            }
            for g in group_order
        }
        for k in k_list
    }
    oof_feat_cand0: Dict[int, np.ndarray] = {
        k: np.full((n_repeats, n_samples, n_orig_features), np.nan, dtype=np.float64)
        for k in k_list
    }
    oof_feat_has0: Dict[int, np.ndarray] = {
        k: np.full((n_repeats, n_samples, n_orig_features), np.nan, dtype=np.float64)
        for k in k_list
    }
    oof_feat_dbl: Dict[int, np.ndarray] = {
        k: np.full((n_repeats, n_samples, n_orig_features), np.nan, dtype=np.float64)
        for k in k_list
    }

    diag_scalar_keys = [
        "s_uniq",
        "s_slots_multi",
        "s_votes_dimcap",
        "double_slot_dims",
        "empty_shell",
        "max_vote_share_multi",
        "max_vote_share_dimcap",
        "max_vote_share_set",
        "top_voter_is_1nn_multi",
        "top_voter_is_1nn_dimcap",
        "shell_n_classes",
        "is_pure_shell",
        "is_mixed_shell",
        "dominant_class_prop",
        "shell_entropy",
        "shell_to_k_ratio",
    ]
    oof_diag: Dict[int, Dict[str, np.ndarray]] = {
        k: {
            dk: np.full((n_repeats, n_samples), np.nan, dtype=np.float64)
            for dk in diag_scalar_keys
        }
        for k in k_list
    }
    oof_uniq_cls_props: Dict[int, np.ndarray] = {
        k: np.full((n_repeats, n_samples, n_classes), np.nan, dtype=np.float64)
        for k in k_list
    }

    # 主折循环（零数据泄漏折内预处理）
    for _gid, rep_idx, _fold_idx, tr_idx, te_idx in iter_folds(splits, repeats_limit=n_repeats):
        prep = FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
        X_tr = prep.fit_transform(ds.X[tr_idx])
        X_te = prep.transform(ds.X[te_idx])
        y_tr = ds.y[tr_idx]

        fold_log = prep.get_fold_feature_log()
        dropped_set = set(fold_log["dropped_cols"])
        kept_cols = [c for c in range(n_orig_features) if c not in dropped_set]
        fold_groups = load_heart_feature_groups(manifest_path, kept_cols=kept_cols)

        cand_idx_max, cand_dists_max = find_exact_k_neighbors(
            X_tr, X_te, k=k_max, metric="euclidean"
        )
        pred_1nn = y_tr[cand_idx_max[:, 0]]

        for k in k_list:
            precomp = (cand_idx_max, cand_dists_max)
            base_preds, _ = evaluate_baselines_on_fold(
                X_tr,
                y_tr,
                X_te,
                n_classes=n_classes,
                k=k,
                distance_metric="euclidean",
                include_dw_knn=True,
                precomputed_neighbors=precomp,
            )

            oof_preds[k]["1-NN"][rep_idx, te_idx] = pred_1nn
            for bname in ("kNN", "DW-kNN", "SNI-Multi", "SNI-Set"):
                oof_preds[k][bname][rep_idx, te_idx] = base_preds[bname][0]
            oof_proba[k]["SNI-Multi"][rep_idx, te_idx] = base_preds["SNI-Multi"][1]
            oof_proba[k]["SNI-Set"][rep_idx, te_idx] = base_preds["SNI-Set"][1]

            shell_res = extract_shell_slots(
                X_tr,
                X_te,
                k=k,
                distance_metric="euclidean",
                tol=tol,
                precomputed_neighbors=precomp,
            )
            s_diag = compute_sample_diag_from_shell(shell_res, y_tr, n_classes)
            s_comp = compute_shell_composition_per_sample(shell_res, y_tr, n_classes)

            if include_dimcap:
                clf_dc = SNIDimCapClassifier(k=k, distance_metric="euclidean", tol=tol)
                clf_dc.fit(X_tr, y_tr, n_classes=n_classes)
                proba_dc, pred_dc, _ = clf_dc.predict_proba_and_diag(
                    X_te, precomputed_neighbors=precomp
                )
                oof_preds[k]["SNI-DimCap"][rep_idx, te_idx] = pred_dc
                oof_proba[k]["SNI-DimCap"][rep_idx, te_idx] = proba_dc

            # 特征组零差值与双槽统计
            grp_dict = compute_group_zero_diff_and_double_slot(
                shell_res, {g: fold_groups[g] for g in group_order}
            )
            for g in group_order:
                for stat_name in ("cand_zero_diff_rate", "dim_has_zero_diff_rate", "double_slot_hit_rate"):
                    oof_group_stats[k][g][stat_name][rep_idx, te_idx] = grp_dict[g][stat_name]

            # 逐特征明细（映射回原始 13 列索引）
            feat_cand0 = np.mean(shell_res.zero_diff_mask, axis=1, dtype=np.float64)
            feat_has0 = np.any(shell_res.zero_diff_mask, axis=1).astype(np.float64)
            feat_dbl = shell_res.double_slot_mask.astype(np.float64)
            for new_c, orig_c in enumerate(kept_cols):
                oof_feat_cand0[k][rep_idx, te_idx, orig_c] = feat_cand0[:, new_c]
                oof_feat_has0[k][rep_idx, te_idx, orig_c] = feat_has0[:, new_c]
                oof_feat_dbl[k][rep_idx, te_idx, orig_c] = feat_dbl[:, new_c]

            # 逐样本机制诊断与壳组成
            for dk in (
                "s_uniq",
                "s_slots_multi",
                "s_votes_dimcap",
                "double_slot_dims",
                "empty_shell",
                "max_vote_share_multi",
                "max_vote_share_dimcap",
                "max_vote_share_set",
                "top_voter_is_1nn_multi",
                "top_voter_is_1nn_dimcap",
                "shell_n_classes",
                "shell_to_k_ratio",
            ):
                oof_diag[k][dk][rep_idx, te_idx] = s_diag[dk].astype(np.float64)
            for dk in ("is_pure_shell", "is_mixed_shell", "dominant_class_prop", "shell_entropy"):
                oof_diag[k][dk][rep_idx, te_idx] = s_comp[dk].astype(np.float64)
            oof_uniq_cls_props[k][rep_idx, te_idx] = s_comp["uniq_class_props"]

    # 汇总生成 6 张表
    y_true_all = ds.y.astype(np.int64)
    y_true_pooled = np.tile(y_true_all, n_repeats)
    pooled_n_oof = int(n_repeats * n_samples)

    tbl_agreement: List[Dict[str, Any]] = []
    tbl_group_zero: List[Dict[str, Any]] = []
    tbl_feat_zero: List[Dict[str, Any]] = []
    tbl_vote_comp: List[Dict[str, Any]] = []
    tbl_per_class: List[Dict[str, Any]] = []
    tbl_confusion: List[Dict[str, Any]] = []

    for k in k_list:
        # 1. 预测一致率与错误重合率
        for ref_m, tgt_m in agreement_pairs:
            rep_metrics = [
                compute_agreement_and_error_overlap(
                    y_true_all, oof_preds[k][ref_m][r], oof_preds[k][tgt_m][r]
                )
                for r in range(n_repeats)
            ]
            pooled_m = compute_agreement_and_error_overlap(
                y_true_pooled,
                oof_preds[k][ref_m].ravel(),
                oof_preds[k][tgt_m].ravel(),
            )
            row: Dict[str, Any] = {
                "stage": stage_tag,
                "K": k,
                "ref_model": ref_m,
                "target_model": tgt_m,
                "n_repeats": n_repeats,
            }
            for metric_key in (
                "pred_agreement",
                "err_jaccard",
                "err_cov_target_by_ref",
                "err_cov_ref_by_target",
            ):
                m_val, s_val = _mean_std([rm[metric_key] for rm in rep_metrics])
                row[f"{metric_key}_mean"] = m_val
                row[f"{metric_key}_std"] = s_val
                row[f"pooled_{metric_key}"] = pooled_m[metric_key]

            row["pooled_n_oof"] = pooled_n_oof
            row["pooled_both_correct"] = pooled_m["n_both_correct"]
            row["pooled_both_wrong"] = pooled_m["n_both_wrong"]
            row["pooled_ref_only_wrong"] = pooled_m["n_ref_only_wrong"]
            row["pooled_target_only_wrong"] = pooled_m["n_target_only_wrong"]
            row["pooled_stat_note"] = POOLED_STAT_NOTE
            tbl_agreement.append(row)

        # 2. 连续与离散特征组零差值与双槽命中率
        for g in group_order:
            n_cols_g = len(full_groups[g])
            row = {
                "stage": stage_tag,
                "K": k,
                "feature_group": g,
                "n_features": n_cols_g,
                "n_repeats": n_repeats,
            }
            for stat_name in ("cand_zero_diff_rate", "dim_has_zero_diff_rate", "double_slot_hit_rate"):
                mat = oof_group_stats[k][g][stat_name]  # (n_repeats, n_samples)
                rep_means = [float(np.nanmean(mat[r])) for r in range(n_repeats)]
                m_val, s_val = _mean_std(rep_means)
                row[f"{stat_name}_mean"] = m_val
                row[f"{stat_name}_std"] = s_val
                row[f"pooled_{stat_name}"] = float(np.nanmean(mat))
            row["pooled_n_oof"] = pooled_n_oof
            row["pooled_stat_note"] = POOLED_STAT_NOTE
            tbl_group_zero.append(row)

        # 3. 逐列 13 个特征明细
        for f_idx in range(n_orig_features):
            fname = full_groups["feature_names"][f_idx]
            raw_type = full_groups["feature_raw_types"][f_idx]
            coarse = "continuous" if f_idx in full_groups["continuous"] else "discrete"
            if f_idx in full_groups["continuous"]:
                fine = "continuous"
            elif f_idx in full_groups["binary"]:
                fine = "binary"
            elif f_idx in full_groups["nominal"]:
                fine = "nominal"
            else:
                fine = "ordinal"

            c0_mat = oof_feat_cand0[k][:, :, f_idx]
            h0_mat = oof_feat_has0[k][:, :, f_idx]
            db_mat = oof_feat_dbl[k][:, :, f_idx]

            c0_m, c0_s = _mean_std([float(np.nanmean(c0_mat[r])) for r in range(n_repeats)])
            h0_m, h0_s = _mean_std([float(np.nanmean(h0_mat[r])) for r in range(n_repeats)])
            db_m, db_s = _mean_std([float(np.nanmean(db_mat[r])) for r in range(n_repeats)])

            tbl_feat_zero.append(
                {
                    "stage": stage_tag,
                    "K": k,
                    "feature_idx": f_idx,
                    "feature_name": fname,
                    "feature_raw_type": raw_type,
                    "coarse_group": coarse,
                    "fine_group": fine,
                    "n_repeats": n_repeats,
                    "cand_zero_diff_rate_mean": c0_m,
                    "cand_zero_diff_rate_std": c0_s,
                    "pooled_cand_zero_diff_rate": float(np.nanmean(c0_mat)),
                    "dim_has_zero_diff_rate_mean": h0_m,
                    "dim_has_zero_diff_rate_std": h0_s,
                    "pooled_dim_has_zero_diff_rate": float(np.nanmean(h0_mat)),
                    "double_slot_hit_rate_mean": db_m,
                    "double_slot_hit_rate_std": db_s,
                    "pooled_double_slot_hit_rate": float(np.nanmean(db_mat)),
                    "pooled_n_oof": pooled_n_oof,
                    "pooled_stat_note": POOLED_STAT_NOTE,
                }
            )

        # 4. 逐样本最大票权占比分布 + 壳组成 + 壳规模/K
        for algo in shell_algos:
            if algo == "SNI-Multi":
                share_mat = oof_diag[k]["max_vote_share_multi"]
                top1_mat = oof_diag[k]["top_voter_is_1nn_multi"]
            elif algo == "SNI-DimCap":
                share_mat = oof_diag[k]["max_vote_share_dimcap"]
                top1_mat = oof_diag[k]["top_voter_is_1nn_dimcap"]
            else:
                share_mat = oof_diag[k]["max_vote_share_set"]
                top1_mat = None

            empty_mat = oof_diag[k]["empty_shell"]
            rep_empty_pct = [100.0 * float(np.mean(empty_mat[r])) for r in range(n_repeats)]
            empty_m, empty_s = _mean_std(rep_empty_pct)

            rep_share_summaries = [summarize_vote_share_vector(share_mat[r]) for r in range(n_repeats)]
            pooled_share_summary = summarize_vote_share_vector(share_mat.ravel())

            row = {
                "stage": stage_tag,
                "K": k,
                "algo": algo,
                "n_repeats": n_repeats,
                "empty_shell_pct_mean": empty_m,
                "empty_shell_pct_std": empty_s,
                "pooled_empty_shell_pct": 100.0 * float(np.mean(empty_mat)),
                "pooled_n_valid_non_empty": int(pooled_share_summary["n_valid"]),
                "pooled_n_oof": pooled_n_oof,
            }

            for skey in ("mean", "median", "p90", "pct_gt_50", "pct_gt_75"):
                m_val, s_val = _mean_std([rs[skey] for rs in rep_share_summaries])
                row[f"max_vote_share_{skey}_mean"] = m_val
                row[f"max_vote_share_{skey}_std"] = s_val
                row[f"pooled_max_vote_share_{skey}"] = pooled_share_summary[skey]

            if top1_mat is not None:
                rep_top1 = [
                    100.0 * float(np.nanmean(top1_mat[r])) if np.any(~np.isnan(top1_mat[r])) else float("nan")
                    for r in range(n_repeats)
                ]
                t1_m, t1_s = _mean_std(rep_top1)
                pooled_t1 = (
                    100.0 * float(np.nanmean(top1_mat)) if np.any(~np.isnan(top1_mat)) else float("nan")
                )
            else:
                t1_m, t1_s, pooled_t1 = float("nan"), float("nan"), float("nan")

            row["top_voter_is_1nn_pct_mean"] = t1_m
            row["top_voter_is_1nn_pct_std"] = t1_s
            row["pooled_top_voter_is_1nn_pct"] = pooled_t1

            # 壳结构与壳内类别组成
            for dkey, out_prefix in (
                ("s_uniq", "avg_s_uniq"),
                ("s_slots_multi", "avg_s_slots_multi"),
                ("s_votes_dimcap", "avg_s_votes_dimcap"),
                ("double_slot_dims", "avg_double_slot_dims"),
                ("shell_n_classes", "shell_n_classes"),
                ("is_pure_shell", "pure_shell_ratio"),
                ("is_mixed_shell", "mixed_shell_ratio"),
                ("dominant_class_prop", "dominant_class_prop"),
                ("shell_entropy", "shell_entropy"),
                ("shell_to_k_ratio", "shell_to_k_ratio"),
            ):
                mat = oof_diag[k][dkey]
                rep_vals = [
                    float(np.nanmean(mat[r])) if np.any(~np.isnan(mat[r])) else float("nan")
                    for r in range(n_repeats)
                ]
                m_val, s_val = _mean_std(rep_vals)
                row[f"{out_prefix}_mean"] = m_val
                row[f"{out_prefix}_std"] = s_val

            ratio_valid = oof_diag[k]["shell_to_k_ratio"].ravel()
            ratio_valid = ratio_valid[~np.isnan(ratio_valid)]
            row["pooled_shell_to_k_median"] = float(np.median(ratio_valid)) if ratio_valid.size else float("nan")
            row["pooled_shell_to_k_p10"] = float(np.percentile(ratio_valid, 10)) if ratio_valid.size else float("nan")
            row["pooled_shell_to_k_p90"] = float(np.percentile(ratio_valid, 90)) if ratio_valid.size else float("nan")

            # 唯一壳等权类别占比 & 算法后验类别占比（全体与按真实类分层）
            uprops = oof_uniq_cls_props[k]  # (n_repeats, n_samples, n_classes)
            p_algo = oof_proba[k][algo]     # (n_repeats, n_samples, n_classes)
            for c in range(n_classes):
                u_m, _ = _mean_std([float(np.nanmean(uprops[r, :, c])) for r in range(n_repeats)])
                p_m, _ = _mean_std([float(np.mean(p_algo[r, :, c])) for r in range(n_repeats)])
                y_mask = y_true_all == c
                pc_m, _ = _mean_std([float(np.mean(p_algo[r, y_mask, c])) for r in range(n_repeats)])
                row[f"shell_uniq_cls{c}_prop_mean"] = u_m
                row[f"post_cls{c}_prop_mean"] = p_m
                row[f"post_cls{c}_given_y{c}_mean"] = pc_m

            row["pooled_stat_note"] = POOLED_STAT_NOTE
            tbl_vote_comp.append(row)

        # 5 & 6. 预测类别分布、逐类 Precision/Recall/F1 与 2×2 混淆矩阵
        for mname in model_names:
            rep_cls = [
                compute_per_class_metrics(y_true_all, oof_preds[k][mname][r], n_classes=n_classes)
                for r in range(n_repeats)
            ]
            pooled_cls = compute_per_class_metrics(
                y_true_pooled, oof_preds[k][mname].ravel(), n_classes=n_classes
            )

            acc_m, acc_s = _mean_std([100.0 * rc["accuracy"] for rc in rep_cls])
            mf1_m, mf1_s = _mean_std([100.0 * rc["macro_f1"] for rc in rep_cls])
            pc_row: Dict[str, Any] = {
                "stage": stage_tag,
                "K": k,
                "algo": mname,
                "n_repeats": n_repeats,
                "acc_pct_mean": acc_m,
                "acc_pct_std": acc_s,
                "macro_f1_pct_mean": mf1_m,
                "macro_f1_pct_std": mf1_s,
            }
            for c in range(n_classes):
                pr_m, pr_s = _mean_std([float(rc["pred_class_ratios"][c]) for rc in rep_cls])
                p_m, p_s = _mean_std([float(rc["per_class_precision"][c]) for rc in rep_cls])
                r_m, r_s = _mean_std([float(rc["per_class_recall"][c]) for rc in rep_cls])
                f_m, f_s = _mean_std([float(rc["per_class_f1"][c]) for rc in rep_cls])
                pc_row[f"pred_cls{c}_ratio_mean"] = pr_m
                pc_row[f"pred_cls{c}_ratio_std"] = pr_s
                pc_row[f"cls{c}_precision_mean"] = p_m
                pc_row[f"cls{c}_precision_std"] = p_s
                pc_row[f"cls{c}_recall_mean"] = r_m
                pc_row[f"cls{c}_recall_std"] = r_s
                pc_row[f"cls{c}_f1_mean"] = f_m
                pc_row[f"cls{c}_f1_std"] = f_s
            tbl_per_class.append(pc_row)

            # 混淆矩阵（Heart 为二分类 2×2）
            cm_pooled = pooled_cls["confusion_matrix"]
            tn_r_m, tn_r_s = _mean_std([float(rc["row_norm_cm"][0, 0]) for rc in rep_cls])
            fp_r_m, fp_r_s = _mean_std([float(rc["row_norm_cm"][0, 1]) for rc in rep_cls])
            fn_r_m, fn_r_s = _mean_std([float(rc["row_norm_cm"][1, 0]) for rc in rep_cls])
            tp_r_m, tp_r_s = _mean_std([float(rc["row_norm_cm"][1, 1]) for rc in rep_cls])

            tbl_confusion.append(
                {
                    "stage": stage_tag,
                    "K": k,
                    "algo": mname,
                    "n_repeats": n_repeats,
                    "tn_rate_mean": tn_r_m,
                    "tn_rate_std": tn_r_s,
                    "fp_rate_mean": fp_r_m,
                    "fp_rate_std": fp_r_s,
                    "fn_rate_mean": fn_r_m,
                    "fn_rate_std": fn_r_s,
                    "tp_rate_mean": tp_r_m,
                    "tp_rate_std": tp_r_s,
                    "pooled_tn": int(cm_pooled[0, 0]),
                    "pooled_fp": int(cm_pooled[0, 1]),
                    "pooled_fn": int(cm_pooled[1, 0]),
                    "pooled_tp": int(cm_pooled[1, 1]),
                    "pooled_n_oof": pooled_n_oof,
                    "pooled_stat_note": POOLED_STAT_NOTE,
                }
            )

    return {
        "agreement_error_overlap": tbl_agreement,
        "feature_group_zero_diff": tbl_group_zero,
        "per_feature_zero_diff": tbl_feat_zero,
        "vote_share_and_shell_comp": tbl_vote_comp,
        "per_class_metrics": tbl_per_class,
        "confusion_matrices": tbl_confusion,
    }