"""
Step 2A: Iris 与 Wine 纯净基线复现脚本（已接入自动实验日志）。
- 实验 1: 严格复现 Zhang (2011) Table 2 协议（5%/10%/20%/40% 随机缺失 + LOOCV 选 s）。
- 实验 2: 固定 K in {5, 10, 20} 的分层 10 折交叉验证 + 三大痛点诊断探针（不改算法）。
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
from sklearn.datasets import load_iris, load_wine
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sni.experiment_logger import log_experiment_run
from sni.knni import OriginalKNNI, select_s_by_loocv
from sni.preprocessing import SNIScaler
from sni.shell_neighbor import OriginalSNI

# 原论文 Table 2 参考锚点 (单位: %)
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
}


def run_table2_protocol(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    n_repeats: int,
    norm_mode: str,
    distance_metric: str,
    deduplicate: bool,
    seed: int,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_samples = X.shape[0]
    missing_rates = [0.05, 0.10, 0.20, 0.40]
    s_candidates = list(range(1, 31))

    print(f"\n================ [实验 1] {name} — 原论文 Table 2 随机缺失协议 (repeats={n_repeats}) ================")
    print(f"配置: norm={norm_mode} | metric={distance_metric} | deduplicate={deduplicate}")
    print(f"{'Missing':<8} | {'SNI_CA(%)':>10} | {'kNNI_CA(%)':>10} | {'Paper_SNI':>10} | {'Paper_kNNI':>10} | {'Mean_s':>7}")
    print("-" * 72)

    headers = ["Missing", "SNI_CA(%)", "kNNI_CA(%)", "Paper_SNI(%)", "Paper_kNNI(%)", "Mean_s"]
    rows: List[List[str]] = []

    for rate in missing_rates:
        n_miss = max(1, int(round(n_samples * rate)))
        sni_accs = []
        knni_accs = []
        chosen_s_list = []

        for _ in range(n_repeats):
            perm = rng.permutation(n_samples)
            test_idx = perm[:n_miss]
            train_idx = perm[n_miss:]

            scaler = SNIScaler(mode=norm_mode)
            X_tr = scaler.fit_transform(X[train_idx])
            X_te = scaler.transform(X[test_idx])
            y_tr, y_te = y[train_idx], y[test_idx]

            s_opt = select_s_by_loocv(
                X_tr, y_tr, s_candidates, task="classification", distance_metric=distance_metric
            )
            chosen_s_list.append(s_opt)

            knni = OriginalKNNI(k=s_opt, task="classification", distance_metric=distance_metric).fit(X_tr, y_tr)
            sni = OriginalSNI(
                s=s_opt,
                task="classification",
                distance_metric=distance_metric,
                deduplicate=deduplicate,
            ).fit(X_tr, y_tr)

            knni_accs.append(accuracy_score(y_te, knni.predict(X_te)) * 100.0)
            sni_accs.append(accuracy_score(y_te, sni.predict(X_te)) * 100.0)

        p_sni, p_knni = PAPER_TABLE2[name][rate]
        sni_mean = float(np.mean(sni_accs))
        knni_mean = float(np.mean(knni_accs))
        s_mean = float(np.mean(chosen_s_list))

        print(
            f"{int(rate*100):>6}%  | {sni_mean:>10.4f} | {knni_mean:>10.4f} | "
            f"{p_sni:>10.4f} | {p_knni:>10.4f} | {s_mean:>7.2f}"
        )
        rows.append([
            f"{int(rate*100)}%",
            f"{sni_mean:.4f}",
            f"{knni_mean:.4f}",
            f"{p_sni:.4f}",
            f"{p_knni:.4f}",
            f"{s_mean:.2f}",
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

    print(f"\n================ [实验 2] {name} — 10-Fold CV 固定 K 对比与三大痛点诊断 ================")
    print(
        f"{'K':<4} | {'kNN_Acc':>8} | {'SNI_Acc':>8} | {'kNN_F1':>7} | {'SNI_F1':>7} | "
        f"{'Avg|S|':>6} | {'MissSide%':>9} | {'RepeatPts%':>10} | {'MaxRep':>6}"
    )
    print("-" * 86)

    headers = ["K", "kNN_Acc", "SNI_Acc", "kNN_F1", "SNI_F1", "Avg|S|", "MissSide%", "RepeatPts%", "MaxRep"]
    rows: List[List[str]] = []

    for k in k_list:
        y_true_all, y_knn_all, y_sni_all = [], [], []
        shell_sizes = []
        missing_side_ratios = []
        repeat_point_ratios = []
        max_repeats = []

        for tr_idx, te_idx in skf.split(X, y):
            scaler = SNIScaler(mode=norm_mode)
            X_tr = scaler.fit_transform(X[tr_idx])
            X_te = scaler.transform(X[te_idx])
            y_tr, y_te = y[tr_idx], y[te_idx]

            knni = OriginalKNNI(k=k, task="classification", distance_metric=distance_metric).fit(X_tr, y_tr)
            sni = OriginalSNI(
                s=k,
                task="classification",
                distance_metric=distance_metric,
                deduplicate=deduplicate,
            ).fit(X_tr, y_tr)

            y_knn_all.extend(knni.predict(X_te))
            for x_q in X_te:
                pred, info = sni.predict_one(x_q)
                y_sni_all.append(pred)
                u_len = len(info["unique_shell_indices"])
                shell_sizes.append(u_len)
                missing_side_ratios.append(info["missing_sides"] / info["total_sides"])
                if u_len > 0:
                    rep_cnts = list(info["repeat_counts"].values())
                    repeat_point_ratios.append(sum(1 for c in rep_cnts if c > 1) / u_len)
                    max_repeats.append(max(rep_cnts))
            y_true_all.extend(y_te)

        knn_acc = accuracy_score(y_true_all, y_knn_all) * 100.0
        sni_acc = accuracy_score(y_true_all, y_sni_all) * 100.0
        knn_f1 = f1_score(y_true_all, y_knn_all, average="macro") * 100.0
        sni_f1 = f1_score(y_true_all, y_sni_all, average="macro") * 100.0
        avg_s = float(np.mean(shell_sizes))
        miss_pct = float(np.mean(missing_side_ratios) * 100.0)
        rep_pct = float(np.mean(repeat_point_ratios) * 100.0)
        max_rep = float(np.mean(max_repeats))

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
    parser = argparse.ArgumentParser(description="Pure Original SNI Baseline on Iris & Wine")
    parser.add_argument("--repeats", type=int, default=100, help="Table 2 随机缺失重复次数 (原论文为 1000)")
    parser.add_argument("--norm", type=str, default="minmax_01", choices=["minmax_01", "paper_zscore_range", "zscore", "none"])
    parser.add_argument("--metric", type=str, default="euclidean", choices=["euclidean", "centered_euclidean"])
    parser.add_argument("--deduplicate", action="store_true", help="是否对壳集合去重后再投票")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log", action="store_true", help="将本次实验结果自动追加到 docs/auto_run_log.md")
    parser.add_argument("--note", type=str, default="", help="本次运行的简要备注")
    args = parser.parse_args()

    datasets = [
        ("Iris", *load_iris(return_X_y=True)),
        ("Wine", *load_wine(return_X_y=True)),
    ]

    all_tables: List[Dict[str, Any]] = []
    for name, X, y in datasets:
        t1 = run_table2_protocol(
            name, X, y,
            n_repeats=args.repeats,
            norm_mode=args.norm,
            distance_metric=args.metric,
            deduplicate=args.deduplicate,
            seed=args.seed,
        )
        t2 = run_fixed_k_cv_and_diagnostics(
            name, X, y,
            norm_mode=args.norm,
            distance_metric=args.metric,
            deduplicate=args.deduplicate,
            seed=args.seed,
        )
        all_tables.extend([t1, t2])

    if args.log:
        md_path = log_experiment_run(
            repo_root=ROOT,
            title=f"Step 2A: Iris & Wine 纯净基线 ({args.metric}, dedup={args.deduplicate})",
            script_name="experiments/run_table2_iris_wine.py",
            config={
                "repeats": args.repeats,
                "norm": args.norm,
                "metric": args.metric,
                "deduplicate": args.deduplicate,
                "seed": args.seed,
            },
            tables=all_tables,
            note=args.note,
        )
        print(f"\n[自动记录完成] 已追加实验日志至: {md_path}")


if __name__ == "__main__":
    main()