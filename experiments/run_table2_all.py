"""
Step 2B-1: 严格按 Zhang (2011) 原文设定复现 Table 2 全部三个分类数据集（Iris, Wine, Letter）。
默认配置忠于原文 Section 4.1 & Section 4.2.1: norm=minmax_01, metric=centered_euclidean, deduplicate=False。
支持自动导出 CSV 及 --log 自动追加实验日志。
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sni.datasets import load_classification_dataset
from sni.experiment_logger import log_experiment_run
from sni.knni import OriginalKNNI, select_s_by_loocv
from sni.preprocessing import SNIScaler
from sni.shell_neighbor import OriginalSNI, find_k_neighbors_batch

# 原论文 Table 2 全部参考锚点 (单位: %)
PAPER_TABLE2 = {
    "Iris": {
        0.05: (94.4000, 87.5375),
        0.10: (94.0200, 86.9600),
        0.20: (93.7933, 87.0367),
        0.40: (93.9767, 86.9067),
    },
    "Wine": {
        0.05: (96.0667, 95.7889),
        0.10: (95.9667, 95.6333),
        0.20: (96.1278, 95.6889),
        0.40: (95.6972, 94.8352),
    },
    "Letter": {
        0.05: (96.5740, 96.1690),
        0.10: (96.4685, 96.0995),
        0.20: (96.2015, 95.7980),
        0.40: (95.3608, 94.9063),
    },
}


def run_table2_protocol(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    n_repeats: int,
    norm_mode: str,
    distance_metric: str,
    deduplicate: bool,
    loocv_max_samples: int,
    seed: int,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_samples = X.shape[0]
    missing_rates = [0.05, 0.10, 0.20, 0.40]
    s_candidates = list(range(1, 31))
    is_large = n_samples > 2500

    print(
        f"\n================ [Table 2 协议] {name} (n={n_samples}, d={X.shape[1]}, repeats={n_repeats}) ================"
    )
    print(
        f"配置: norm={norm_mode} | metric={distance_metric} | deduplicate={deduplicate} | loocv_cap={loocv_max_samples}"
    )
    print(
        f"{'Missing':<8} | {'SNI_CA(%)':>10} | {'kNNI_CA(%)':>10} | {'Paper_SNI':>10} | {'Paper_kNNI':>10} | {'Mean_s':>7} | {'Time(s)':>7}"
    )
    print("-" * 82)

    headers = ["Missing", "SNI_CA(%)", "kNNI_CA(%)", "Paper_SNI(%)", "Paper_kNNI(%)", "Mean_s", "Time(s)"]
    rows: List[List[str]] = []

    for rate in missing_rates:
        t0 = time.perf_counter()
        n_miss = max(1, int(round(n_samples * rate)))
        sni_accs = []
        knni_accs = []
        chosen_s_list = []

        for rep in range(1, n_repeats + 1):
            perm = rng.permutation(n_samples)
            test_idx = perm[:n_miss]
            train_idx = perm[n_miss:]

            scaler = SNIScaler(mode=norm_mode)
            X_tr = scaler.fit_transform(X[train_idx])
            X_te = scaler.transform(X[test_idx])
            y_tr, y_te = y[train_idx], y[test_idx]

            s_opt = select_s_by_loocv(
                X_tr,
                y_tr,
                s_candidates,
                task="classification",
                distance_metric=distance_metric,
                max_eval_samples=loocv_max_samples if is_large else None,
                seed=seed + rep,
            )
            chosen_s_list.append(s_opt)

            # kNNI 与 SNI 共享同一次近邻检索，直接省去一半耗时
            shared_nbrs = find_k_neighbors_batch(
                X_tr, X_te, k=s_opt, metric=distance_metric
            )

            knni = OriginalKNNI(
                k=s_opt, task="classification", distance_metric=distance_metric
            ).fit(X_tr, y_tr)
            sni = OriginalSNI(
                s=s_opt,
                task="classification",
                distance_metric=distance_metric,
                deduplicate=deduplicate,
            ).fit(X_tr, y_tr)

            pred_k = knni.predict_batch(X_te, precomputed_neighbors=shared_nbrs)
            pred_s = sni.predict_batch(X_te, precomputed_neighbors=shared_nbrs)

            knni_accs.append(accuracy_score(y_te, pred_k) * 100.0)
            sni_accs.append(accuracy_score(y_te, pred_s) * 100.0)

            if is_large and (rep % max(1, n_repeats // 5) == 0) and rep < n_repeats:
                elapsed = time.perf_counter() - t0
                eta = elapsed / rep * (n_repeats - rep)
                print(
                    f"   ... {name} {int(rate*100)}% 进度 {rep}/{n_repeats} "
                    f"(已用 {elapsed:.1f}s, 预计剩余 {eta:.1f}s)",
                    flush=True,
                )

        elapsed_total = time.perf_counter() - t0
        p_sni, p_knni = PAPER_TABLE2[name][rate]
        sni_mean = float(np.mean(sni_accs))
        knni_mean = float(np.mean(knni_accs))
        s_mean = float(np.mean(chosen_s_list))

        print(
            f"{int(rate*100):>6}%  | {sni_mean:>10.4f} | {knni_mean:>10.4f} | "
            f"{p_sni:>10.4f} | {p_knni:>10.4f} | {s_mean:>7.2f} | {elapsed_total:>7.1f}"
        )
        rows.append([
            f"{int(rate*100)}%",
            f"{sni_mean:.4f}",
            f"{knni_mean:.4f}",
            f"{p_sni:.4f}",
            f"{p_knni:.4f}",
            f"{s_mean:.2f}",
            f"{elapsed_total:.1f}",
        ])

    return {
        "subtitle": f"{name} — Table 2 随机缺失协议 (repeats={n_repeats})",
        "headers": headers,
        "rows": rows,
    }


def run_fixed_k_cv_and_diagnostics(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    norm_mode: str,
    distance_metric: str,
    deduplicate: bool,
    seed: int,
) -> Dict[str, Any]:
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    k_list = [5, 10, 20]
    max_k = max(k_list)

    print(f"\n================ [10-Fold CV 痛点诊断] {name} ================")
    print(
        f"{'K':<4} | {'kNN_Acc':>8} | {'SNI_Acc':>8} | {'kNN_F1':>7} | {'SNI_F1':>7} | "
        f"{'Avg|S|':>6} | {'MissSide%':>9} | {'RepeatPts%':>10} | {'MaxRep':>6}"
    )
    print("-" * 86)

    # 预先按折切分并检索 max_k 近邻，三个 K 值复用同一批检索结果
    fold_cache = []
    for tr_idx, te_idx in skf.split(X, y):
        scaler = SNIScaler(mode=norm_mode)
        X_tr = scaler.fit_transform(X[tr_idx])
        X_te = scaler.transform(X[te_idx])
        y_tr, y_te = y[tr_idx], y[te_idx]
        nbrs_max = find_k_neighbors_batch(X_tr, X_te, k=max_k, metric=distance_metric)
        fold_cache.append((X_tr, y_tr, X_te, y_te, nbrs_max))

    headers = ["K", "kNN_Acc", "SNI_Acc", "kNN_F1", "SNI_F1", "Avg|S|", "MissSide%", "RepeatPts%", "MaxRep"]
    rows: List[List[str]] = []

    for k in k_list:
        y_true_all, y_knn_all, y_sni_all = [], [], []
        shell_sizes, miss_ratios, rep_ratios, max_reps = [], [], [], []

        for X_tr, y_tr, X_te, y_te, nbrs_max in fold_cache:
            knni = OriginalKNNI(k=k, task="classification", distance_metric=distance_metric).fit(X_tr, y_tr)
            sni = OriginalSNI(
                s=k, task="classification", distance_metric=distance_metric, deduplicate=deduplicate
            ).fit(X_tr, y_tr)

            pred_k = knni.predict_batch(X_te, precomputed_neighbors=nbrs_max)
            pred_s, diag = sni.predict_batch(
                X_te, precomputed_neighbors=nbrs_max, return_diagnostics=True
            )
            y_true_all.append(y_te)
            y_knn_all.append(pred_k)
            y_sni_all.append(pred_s)
            shell_sizes.append(diag["avg_shell_size"])
            miss_ratios.append(diag["missing_side_ratio"])
            rep_ratios.append(diag["repeat_point_ratio"])
            max_reps.append(diag["avg_max_repeat"])

        y_true_cat = np.concatenate(y_true_all)
        y_knn_cat = np.concatenate(y_knn_all)
        y_sni_cat = np.concatenate(y_sni_all)

        knn_acc = accuracy_score(y_true_cat, y_knn_cat) * 100.0
        sni_acc = accuracy_score(y_true_cat, y_sni_cat) * 100.0
        knn_f1 = f1_score(y_true_cat, y_knn_cat, average="macro") * 100.0
        sni_f1 = f1_score(y_true_cat, y_sni_cat, average="macro") * 100.0
        avg_s = float(np.mean(shell_sizes))
        miss_pct = float(np.mean(miss_ratios) * 100.0)
        rep_pct = float(np.mean(rep_ratios) * 100.0)
        max_rep = float(np.mean(max_reps))

        print(
            f"{k:<4} | {knn_acc:>7.2f}% | {sni_acc:>7.2f}% | {knn_f1:>6.2f}% | {sni_f1:>6.2f}% | "
            f"{avg_s:>6.2f} | {miss_pct:>8.2f}% | {rep_pct:>9.2f}% | {max_rep:>6.2f}"
        )
        rows.append([
            str(k),
            f"{knn_acc:.2f}%",
            f"{sni_acc:.2f}%",
            f"{knn_f1:.2f}%",
            f"{sni_f1:.2f}%",
            f"{avg_s:.2f}",
            f"{miss_pct:.2f}%",
            f"{rep_pct:.2f}%",
            f"{max_rep:.2f}",
        ])

    return {
        "subtitle": f"{name} — 10-Fold CV 固定 K 对比与痛点诊断",
        "headers": headers,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Zhang (2011) Table 2 Full Classification Reproduction"
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["letter"],
        choices=["iris", "wine", "letter"],
        help="选择要运行的数据集，例如 --datasets iris wine letter",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=20,
        help="Table 2 随机缺失重复次数（Letter 建议先用 20 试跑，再跑 100 或 1000）",
    )
    parser.add_argument(
        "--norm",
        type=str,
        default="minmax_01",
        choices=["minmax_01", "paper_zscore_range", "zscore", "none"],
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="centered_euclidean",
        choices=["euclidean", "centered_euclidean"],
        help="默认采用原论文 Section 4.2.1 的 centered_euclidean",
    )
    parser.add_argument("--deduplicate", action="store_true")
    parser.add_argument(
        "--loocv-cap",
        type=int,
        default=2000,
        help="大数据集 LOOCV 寻优 s 时的验证子样本上限（对应 Section 3.1）",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-cv", action="store_true", help="跳过 10-Fold 固定 K 诊断")
    parser.add_argument("--log", action="store_true", help="将结果追加到 docs/auto_run_log.md")
    parser.add_argument("--note", type=str, default="")
    args = parser.parse_args()

    all_tables: List[Dict[str, Any]] = []
    csv_records: List[Dict[str, Any]] = []

    for ds in args.datasets:
        name, X, y = load_classification_dataset(ds, ROOT / "data")
        t1 = run_table2_protocol(
            name,
            X,
            y,
            n_repeats=args.repeats,
            norm_mode=args.norm,
            distance_metric=args.metric,
            deduplicate=args.deduplicate,
            loocv_max_samples=args.loocv_cap,
            seed=args.seed,
        )
        all_tables.append(t1)
        for row in t1["rows"]:
            csv_records.append(
                dict(zip(["Dataset"] + t1["headers"], [name] + row))
            )

        if not args.skip_cv:
            t2 = run_fixed_k_cv_and_diagnostics(
                name,
                X,
                y,
                norm_mode=args.norm,
                distance_metric=args.metric,
                deduplicate=args.deduplicate,
                seed=args.seed,
            )
            all_tables.append(t2)

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / f"table2_{'_'.join(args.datasets)}_{args.metric}_r{args.repeats}.csv"
    pd.DataFrame(csv_records).to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n[CSV 已导出] {csv_path}")

    if args.log:
        md_path = log_experiment_run(
            repo_root=ROOT,
            title=f"Step 2B-1: Table 2 复现 ({', '.join(args.datasets)} | {args.metric})",
            script_name="experiments/run_table2_all.py",
            config={
                "datasets": args.datasets,
                "repeats": args.repeats,
                "norm": args.norm,
                "metric": args.metric,
                "deduplicate": args.deduplicate,
                "loocv_cap": args.loocv_cap,
                "seed": args.seed,
            },
            tables=all_tables,
            note=args.note,
        )
        print(f"[自动记录完成] 已追加实验日志至: {md_path}")


if __name__ == "__main__":
    main()