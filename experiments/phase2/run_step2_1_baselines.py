"""
Phase 2 Step 2.1: 双轨基准评测脚本（严格仅运行 4 个基线，不加入任何改进机制）。
- Track A (paper_configured): 原论文参数设定对照线 (paper_zscore_range + centered_euclidean; kNN, SNI-Multi, SNI-Set)
  注：仅作为原论文参数设定下的分类对照实验，不等同于重新复现 Zhang (2011) 缺失值插值实验。
- Track B (modern_classification): 现代公平分类评测主线 (minmax_01 + euclidean; kNN, DW-kNN, SNI-Multi, SNI-Set)
支持小规模冒烟测试（--datasets / --repeats-limit）与完整 5×10 折基准实验，输出汇总表、重复级与 50 折级 CSV 及可选 --log。
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from msni.baselines import evaluate_baselines_on_fold, find_exact_k_neighbors
from msni.datasets import DAILY_DATASET_KEYS, load_verified_dataset
from msni.metrics import aggregate_shell_diagnostics, evaluate_predictions
from msni.preprocessing import preprocess_fold
from msni.splits import iter_folds, load_verified_splits
from sni.experiment_logger import log_experiment_run

TRACK_CONFIGS = {
    "track_a": {
        "dir_name": "track_a_paper_configured",
        "label": "Track A: 原论文参数设定对照线 (Paper-configured Track)",
        "norm_mode": "paper_zscore_range",
        "distance_metric": "centered_euclidean",
        "include_dw_knn": False,
        "algos": ["kNN", "SNI-Multi", "SNI-Set"],
    },
    "track_b": {
        "dir_name": "track_b_modern_classification",
        "label": "Track B: 现代公平分类评测主线 (Modern Classification Track)",
        "norm_mode": "minmax_01",
        "distance_metric": "euclidean",
        "include_dw_knn": True,
        "algos": ["kNN", "DW-kNN", "SNI-Multi", "SNI-Set"],
    },
}


def run_single_track(
    track_key: str,
    dataset_keys: List[str],
    k_list: List[int],
    repeats_limit: int,
    log_loss_eps: float,
    phase2_data_dir: Path,
    results_root: Path,
) -> Dict[str, Any]:
    cfg = TRACK_CONFIGS[track_key]
    out_dir = results_root / cfg["dir_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    max_k = max(k_list)

    print(f"\n==================== {cfg['label']} ====================")
    print(
        f"配置: norm={cfg['norm_mode']} | metric={cfg['distance_metric']} | "
        f"drop_zero_var=True | K={k_list} | repeats={'all(10)' if repeats_limit is None else repeats_limit}"
    )

    summary_rows: List[Dict[str, Any]] = []
    repeat_rows: List[Dict[str, Any]] = []
    fold_rows: List[Dict[str, Any]] = []
    shell_rows: List[Dict[str, Any]] = []
    md_tables: List[Dict[str, Any]] = []

    t_track_start = time.perf_counter()

    for ds_key in dataset_keys:
        t_ds = time.perf_counter()
        ds = load_verified_dataset(ds_key, phase2_data_dir)
        fold_assignment, split_meta = load_verified_splits(ds_key, phase2_data_dir)
        n_samples = ds.X.shape[0]
        n_classes = len(ds.class_names)
        n_repeats_run = (
            fold_assignment.shape[0]
            if repeats_limit is None
            else min(repeats_limit, fold_assignment.shape[0])
        )

        # 为每个 (algo, K) 准备 OOF 缓存: repeat -> pred/proba
        oof_preds = {
            (algo, k): np.empty((n_repeats_run, n_samples), dtype=np.int64)
            for algo in cfg["algos"]
            for k in k_list
        }
        oof_probas = {
            (algo, k): np.empty((n_repeats_run, n_samples, n_classes), dtype=np.float64)
            for algo in cfg["algos"]
            for k in k_list
        }
        shell_chunks: Dict[int, Dict[str, List[np.ndarray]]] = {
            k: {
                "s_uniq": [],
                "s_slots": [],
                "miss_sides": [],
                "d_eff": [],
                "repeat_pts": [],
                "max_rep": [],
                "empty_shell": [],
            }
            for k in k_list
        }
        fold_d_eff_list: List[int] = []
        fold_dropped_set = set()

        for g_fold, rep_idx, fold_idx, tr_idx, te_idx in iter_folds(
            fold_assignment, repeats_limit=repeats_limit
        ):
            X_tr, X_te, prep = preprocess_fold(
                ds.X[tr_idx],
                ds.X[te_idx],
                norm_mode=cfg["norm_mode"],
                drop_zero_variance=True,
            )
            y_tr, y_te = ds.y[tr_idx], ds.y[te_idx]
            flog = prep.get_fold_feature_log()
            fold_d_eff_list.append(int(flog["d_eff"]))
            fold_dropped_set.add(tuple(flog["dropped_cols"]))

            # 一次检索 max_k 近邻，复用于全部 K 值与全部基线
            nbrs_max = find_exact_k_neighbors(
                X_tr, X_te, k=max_k, metric=cfg["distance_metric"]
            )

            for k in k_list:
                preds_dict, sdiag = evaluate_baselines_on_fold(
                    X_tr,
                    y_tr,
                    X_te,
                    n_classes=n_classes,
                    k=k,
                    distance_metric=cfg["distance_metric"],
                    include_dw_knn=cfg["include_dw_knn"],
                    precomputed_neighbors=nbrs_max,
                )
                for sk, sv in sdiag.items():
                    shell_chunks[k][sk].append(sv)

                for algo in cfg["algos"]:
                    y_pred_f, proba_f = preds_dict[algo]
                    oof_preds[(algo, k)][rep_idx, te_idx] = y_pred_f
                    oof_probas[(algo, k)][rep_idx, te_idx] = proba_f

                    fm = evaluate_predictions(y_te, y_pred_f, proba_f, log_loss_eps=log_loss_eps)
                    fold_rows.append(
                        {
                            "track": track_key,
                            "dataset": ds_key,
                            "attribute_group": ds.attribute_group,
                            "algo": algo,
                            "K": k,
                            "global_fold": g_fold,
                            "repeat": rep_idx,
                            "fold": fold_idx,
                            "d_orig": flog["d_orig"],
                            "d_eff": flog["d_eff"],
                            "dropped_cols": str(flog["dropped_cols"]),
                            **fm,
                        }
                    )

        # 按重复聚合 OOF 指标 + 汇总壳诊断
        ds_md_rows: List[List[str]] = []
        for k in k_list:
            concat_shell = {
                sk: np.concatenate(sv_list) for sk, sv_list in shell_chunks[k].items()
            }
            s_agg = aggregate_shell_diagnostics(concat_shell)
            shell_rows.append(
                {
                    "track": track_key,
                    "dataset": ds_key,
                    "display_name": ds.display_name,
                    "attribute_group": ds.attribute_group,
                    "K": k,
                    "d_orig": int(ds.X.shape[1]),
                    **s_agg,
                    "dropped_cols_observed": str(sorted(list(fold_dropped_set))),
                }
            )

            for algo in cfg["algos"]:
                rep_metrics = []
                for r in range(n_repeats_run):
                    rm = evaluate_predictions(
                        ds.y,
                        oof_preds[(algo, k)][r],
                        oof_probas[(algo, k)][r],
                        log_loss_eps=log_loss_eps,
                    )
                    rep_metrics.append(rm)
                    repeat_rows.append(
                        {
                            "track": track_key,
                            "dataset": ds_key,
                            "attribute_group": ds.attribute_group,
                            "algo": algo,
                            "K": k,
                            "repeat": r,
                            **rm,
                        }
                    )

                acc_arr = np.array([m["accuracy"] for m in rep_metrics])
                f1_arr = np.array([m["macro_f1"] for m in rep_metrics])
                brier_arr = np.array([m["brier"] for m in rep_metrics])
                ll_arr = np.array([m["log_loss"] for m in rep_metrics])

                rec = {
                    "track": track_key,
                    "dataset": ds_key,
                    "display_name": ds.display_name,
                    "attribute_group": ds.attribute_group,
                    "K": k,
                    "algo": algo,
                    "n_repeats": n_repeats_run,
                    "d_orig": int(ds.X.shape[1]),
                    "d_eff_min": int(min(fold_d_eff_list)),
                    "d_eff_max": int(max(fold_d_eff_list)),
                    "acc_mean": float(np.mean(acc_arr)),
                    "acc_std": float(np.std(acc_arr, ddof=1)) if n_repeats_run > 1 else 0.0,
                    "f1_mean": float(np.mean(f1_arr)),
                    "f1_std": float(np.std(f1_arr, ddof=1)) if n_repeats_run > 1 else 0.0,
                    "brier_mean": float(np.mean(brier_arr)),
                    "brier_std": float(np.std(brier_arr, ddof=1)) if n_repeats_run > 1 else 0.0,
                    "logloss_mean": float(np.mean(ll_arr)),
                    "logloss_std": float(np.std(ll_arr, ddof=1)) if n_repeats_run > 1 else 0.0,
                    "avg_s_uniq": s_agg["avg_s_uniq"] if algo.startswith("SNI") else np.nan,
                    "avg_s_slots": s_agg["avg_s_slots"] if algo.startswith("SNI") else np.nan,
                    "miss_side_pct": s_agg["miss_side_pct"] if algo.startswith("SNI") else np.nan,
                    "avg_dup_factor": s_agg["avg_dup_factor"] if algo.startswith("SNI") else np.nan,
                    "dataset_sha256": ds.metadata["file_sha256"][:12],
                    "split_sha256": split_meta["file_sha256"][:12],
                }
                summary_rows.append(rec)

                shell_str = (
                    f"{s_agg['avg_s_uniq']:.2f} / {s_agg['avg_s_slots']:.2f} / {s_agg['miss_side_pct']:.2f}%"
                    if algo.startswith("SNI")
                    else "-"
                )
                ds_md_rows.append(
                    [
                        str(k),
                        algo,
                        f"{rec['acc_mean']:.2f}±{rec['acc_std']:.2f}",
                        f"{rec['f1_mean']:.2f}±{rec['f1_std']:.2f}",
                        f"{rec['brier_mean']:.4f}±{rec['brier_std']:.4f}",
                        f"{rec['logloss_mean']:.4f}±{rec['logloss_std']:.4f}",
                        shell_str,
                    ]
                )

        elapsed_ds = time.perf_counter() - t_ds
        print(
            f"\n[{ds.display_name}] ({ds.attribute_group} | d_orig={ds.X.shape[1]}, "
            f"d_eff={min(fold_d_eff_list)}..{max(fold_d_eff_list)}, "
            f"dropped={sorted(list(fold_dropped_set))} | {elapsed_ds:.1f}s)"
        )
        print(
            f"{'K':<4} | {'Algo':<10} | {'Acc(%)':>12} | {'Macro-F1(%)':>12} | "
            f"{'Brier':>13} | {'LogLoss':>13} | {'|S_u| / |S_s| / Miss%'}"
        )
        print("-" * 98)
        for row in ds_md_rows:
            print(
                f"{row[0]:<4} | {row[1]:<10} | {row[2]:>12} | {row[3]:>12} | "
                f"{row[4]:>13} | {row[5]:>13} | {row[6]}"
            )

        md_tables.append(
            {
                "subtitle": f"{cfg['label']} — {ds.display_name} (d_eff={min(fold_d_eff_list)}..{max(fold_d_eff_list)})",
                "headers": ["K", "Algo", "Acc(%)", "Macro-F1(%)", "Brier", "LogLoss", "|S_u|/|S_s|/Miss%"],
                "rows": ds_md_rows,
            }
        )

    suffix = f"r{repeats_limit}" if repeats_limit is not None else "r10_full"
    pd.DataFrame(summary_rows).to_csv(out_dir / f"summary_{suffix}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(repeat_rows).to_csv(out_dir / f"oof_repeats_{suffix}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_rows).to_csv(out_dir / f"folds_{suffix}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(shell_rows).to_csv(out_dir / f"shell_diagnostics_{suffix}.csv", index=False, encoding="utf-8-sig")

    elapsed_track = time.perf_counter() - t_track_start
    print(f"\n[{cfg['label']} 完成] 耗时 {elapsed_track:.1f}s | 输出目录: {out_dir}")
    return {"tables": md_tables, "out_dir": str(out_dir), "elapsed": elapsed_track}


def main():
    parser = argparse.ArgumentParser(description="Phase 2 Step 2.1 Dual-Track Baseline Evaluation")
    parser.add_argument("--track", type=str, default="both", choices=["track_a", "track_b", "both"])
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DAILY_DATASET_KEYS),
        choices=list(DAILY_DATASET_KEYS),
    )
    parser.add_argument("--k-list", nargs="+", type=int, default=[5, 10, 20, 30])
    parser.add_argument(
        "--repeats-limit",
        type=int,
        default=None,
        help="限制重复次数用于快速冒烟测试（默认 None 跑完整 10 次重复 / 50 折）",
    )
    parser.add_argument("--log-loss-eps", type=float, default=1e-6)
    parser.add_argument("--log", action="store_true", help="追加记录至 docs/auto_run_log.md")
    parser.add_argument("--note", type=str, default="")
    args = parser.parse_args()

    phase2_data_dir = ROOT / "data" / "phase2"
    results_root = ROOT / "results" / "phase2"
    tracks_to_run = ["track_a", "track_b"] if args.track == "both" else [args.track]

    all_tables: List[Dict[str, Any]] = []
    for tkey in tracks_to_run:
        res = run_single_track(
            track_key=tkey,
            dataset_keys=args.datasets,
            k_list=args.k_list,
            repeats_limit=args.repeats_limit,
            log_loss_eps=args.log_loss_eps,
            phase2_data_dir=phase2_data_dir,
            results_root=results_root,
        )
        all_tables.extend(res["tables"])

    if args.log:
        md_path = log_experiment_run(
            repo_root=ROOT,
            title=f"Phase 2 Step 2.1 基准评测 ({args.track}, repeats={'10' if args.repeats_limit is None else args.repeats_limit})",
            script_name="experiments/phase2/run_step2_1_baselines.py",
            config={
                "track": args.track,
                "datasets": args.datasets,
                "k_list": args.k_list,
                "repeats_limit": args.repeats_limit,
                "log_loss_eps": args.log_loss_eps,
            },
            tables=all_tables,
            note=args.note,
        )
        print(f"[自动记录完成] 已追加实验日志至: {md_path}")


if __name__ == "__main__":
    main()