"""
Step 2B-2: 严格按 Zhang (2011) 原文设定复现 Fig. 4 全部 6 个回归数据集（RMSE 对比）：
- 纯连续 (3): Stock, Delta, Bodyfat
- 混合属性 (3): Abalone, Housing, Auto-mpg
输出: 终端对照表、results/fig4_reproduction.png (2x3 复现折线图)、CSV 及可选 --log 自动日志。
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sni.datasets import load_regression_dataset
from sni.experiment_logger import log_experiment_run
from sni.mixed_distance import MixedSNIScaler
from sni.mixed_sni import (
    MixedOriginalKNNI,
    MixedOriginalSNI,
    find_mixed_k_neighbors_batch,
    select_s_mixed_loocv,
)

# 原论文 Fig. 4 读图与 5.2 节文字给出的大致量级参考（仅作直观对照，非精确原始表）
PAPER_FIG4_NOTES = {
    "Stock": "Fig.4 10% 差值 0.0864 (SNI~0.63-0.76 vs kNNI~0.72-0.84)",
    "Delta": "Fig.4 10% 差值 0.000015 (SNI~1.77e-4 vs kNNI~1.93e-4)",
    "BodyFat": "Fig.4 10% 差值 0.0557 (SNI~2.83-3.09 vs kNNI~2.88-3.12)",
    "Abalone": "Fig.4 曲线量级 ~0.017-0.021 (疑似目标归一化，下表同步报告 Rings 原始与极差归一化 RMSE)",
    "Housing": "Fig.4 5% 差值 0.1158 (SNI~3.52-4.21 vs kNNI~3.63-4.29)",
    "Auto-mpg": "Fig.4 5% 差值 0.6353 (SNI~2.98-3.27 vs kNNI~3.62-3.76)",
}


def run_regression_dataset(
    ds_key: str,
    n_repeats: int,
    norm_mode: str,
    cont_metric: str,
    combine_mode: str,
    discrete_shell_mode: str,
    deduplicate: bool,
    loocv_cap: int,
    seed: int,
) -> Dict[str, Any]:
    ds = load_regression_dataset(ds_key, ROOT / "data")
    rng = np.random.default_rng(seed)
    n_samples = ds.X.shape[0]
    y_range = float(np.ptp(ds.y))
    missing_rates = [0.05, 0.10, 0.20, 0.40]
    s_candidates = list(range(1, 31))
    is_large = n_samples > 1500

    print(f"\n================ [Fig. 4 回归协议] {ds.name} ({ds.schema_note} | repeats={n_repeats}) ================")
    print(f"参考: {PAPER_FIG4_NOTES.get(ds.name, '')}")
    print(
        f"配置: norm={norm_mode} | metric={cont_metric} | combine={combine_mode} | "
        f"disc_shell={discrete_shell_mode} | dedup={deduplicate}"
    )

    is_abalone = ds.name == "Abalone"
    if is_abalone:
        print(
            f"{'Missing':<8} | {'SNI_RMSE':>10} | {'kNNI_RMSE':>10} | {'Diff(k-S)':>10} | "
            f"{'SNI_NormY':>10} | {'kNNI_NormY':>10} | {'Mean_s':>6} | {'Time(s)':>7}"
        )
        print("-" * 92)
        headers = ["Missing", "SNI_RMSE", "kNNI_RMSE", "Diff(kNNI-SNI)", "SNI_NormY", "kNNI_NormY", "Mean_s", "Time(s)"]
    else:
        print(
            f"{'Missing':<8} | {'SNI_RMSE':>11} | {'kNNI_RMSE':>11} | {'Diff(k-S)':>11} | {'Mean_s':>7} | {'Time(s)':>7}"
        )
        print("-" * 70)
        headers = ["Missing", "SNI_RMSE", "kNNI_RMSE", "Diff(kNNI-SNI)", "Mean_s", "Time(s)"]

    rows: List[List[str]] = []
    sni_curve = []
    knni_curve = []

    for rate in missing_rates:
        t0 = time.perf_counter()
        n_miss = max(1, int(round(n_samples * rate)))
        sni_rmses = []
        knni_rmses = []
        s_list = []

        for rep in range(1, n_repeats + 1):
            perm = rng.permutation(n_samples)
            te_idx = perm[:n_miss]
            tr_idx = perm[n_miss:]

            scaler = MixedSNIScaler(cont_cols=ds.cont_cols, mode=norm_mode)
            X_tr = scaler.fit_transform(ds.X[tr_idx])
            X_te = scaler.transform(ds.X[te_idx])
            y_tr, y_te = ds.y[tr_idx], ds.y[te_idx]

            s_opt = select_s_mixed_loocv(
                X_tr,
                y_tr,
                s_candidates,
                cont_cols=ds.cont_cols,
                bin_cols=ds.bin_cols,
                cat_cols=ds.cat_cols,
                cont_metric=cont_metric,
                combine_mode=combine_mode,
                max_eval_samples=loocv_cap if is_large else None,
                seed=seed + rep,
            )
            s_list.append(s_opt)

            shared_nbrs = find_mixed_k_neighbors_batch(
                X_tr,
                X_te,
                k=s_opt,
                cont_cols=ds.cont_cols,
                bin_cols=ds.bin_cols,
                cat_cols=ds.cat_cols,
                cont_metric=cont_metric,
                combine_mode=combine_mode,
            )

            knni = MixedOriginalKNNI(
                k=s_opt,
                cont_cols=ds.cont_cols,
                bin_cols=ds.bin_cols,
                cat_cols=ds.cat_cols,
                cont_metric=cont_metric,
                combine_mode=combine_mode,
            ).fit(X_tr, y_tr)
            sni = MixedOriginalSNI(
                s=s_opt,
                cont_cols=ds.cont_cols,
                bin_cols=ds.bin_cols,
                cat_cols=ds.cat_cols,
                cont_metric=cont_metric,
                combine_mode=combine_mode,
                discrete_shell_mode=discrete_shell_mode,
                deduplicate=deduplicate,
            ).fit(X_tr, y_tr)

            pred_k = knni.predict_batch(X_te, precomputed_neighbors=shared_nbrs)
            pred_s = sni.predict_batch(X_te, precomputed_neighbors=shared_nbrs)

            knni_rmses.append(float(np.sqrt(np.mean((y_te - pred_k) ** 2))))
            sni_rmses.append(float(np.sqrt(np.mean((y_te - pred_s) ** 2))))

        elapsed = time.perf_counter() - t0
        sni_m = float(np.mean(sni_rmses))
        knni_m = float(np.mean(knni_rmses))
        diff_m = knni_m - sni_m
        s_m = float(np.mean(s_list))

        sni_curve.append(sni_m)
        knni_curve.append(knni_m)

        fmt = ".6f" if ds.name == "Delta" else ".4f"
        if is_abalone:
            sni_ny = sni_m / y_range
            knni_ny = knni_m / y_range
            print(
                f"{int(rate*100):>6}%  | {sni_m:>10{fmt}} | {knni_m:>10{fmt}} | {diff_m:>+10{fmt}} | "
                f"{sni_ny:>10.5f} | {knni_ny:>10.5f} | {s_m:>6.2f} | {elapsed:>7.1f}"
            )
            rows.append([
                f"{int(rate*100)}%",
                f"{sni_m:{fmt}}",
                f"{knni_m:{fmt}}",
                f"{diff_m:+{fmt}}",
                f"{sni_ny:.5f}",
                f"{knni_ny:.5f}",
                f"{s_m:.2f}",
                f"{elapsed:.1f}",
            ])
        else:
            print(
                f"{int(rate*100):>6}%  | {sni_m:>11{fmt}} | {knni_m:>11{fmt}} | {diff_m:>+11{fmt}} | "
                f"{s_m:>7.2f} | {elapsed:>7.1f}"
            )
            rows.append([
                f"{int(rate*100)}%",
                f"{sni_m:{fmt}}",
                f"{knni_m:{fmt}}",
                f"{diff_m:+{fmt}}",
                f"{s_m:.2f}",
                f"{elapsed:.1f}",
            ])

    return {
        "name": ds.name,
        "rates": ["5%", "10%", "20%", "40%"],
        "sni_curve": sni_curve,
        "knni_curve": knni_curve,
        "table": {
            "subtitle": f"{ds.name} — Fig. 4 回归 RMSE ({ds.schema_note}, repeats={n_repeats})",
            "headers": headers,
            "rows": rows,
        },
    }


def plot_fig4(results: List[Dict[str, Any]], save_path: Path):
    n_ds = len(results)
    ncols = 2 if n_ds > 1 else 1
    nrows = (n_ds + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 3.8 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, res in zip(axes_flat, results):
        x = np.arange(len(res["rates"]))
        ax.plot(x, res["sni_curve"], "ks-", linewidth=1.6, markersize=5, label="SNI")
        ax.plot(x, res["knni_curve"], "ro-", linewidth=1.6, markersize=5, label="kNNI")
        ax.set_xticks(x)
        ax.set_xticklabels(res["rates"])
        ax.set_xlabel("Missing Rate")
        ax.set_ylabel("RMSE")
        ax.set_title(res["name"])
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=True)

    for ax in axes_flat[n_ds:]:
        ax.axis("off")

    fig.suptitle("Reproduction of Zhang (2011) Fig. 4: SNI vs. kNNI (RMSE)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Zhang (2011) Fig. 4 Regression Reproduction")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["stock", "delta", "bodyfat", "abalone", "housing", "auto-mpg"],
        choices=["stock", "delta", "bodyfat", "abalone", "housing", "auto-mpg"],
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=50,
        help="每个缺失率随机重复次数（建议先跑 20~50 次试跑，小数据集可跑 200~1000 次）",
    )
    parser.add_argument("--norm", type=str, default="minmax_01", choices=["minmax_01", "paper_zscore_range", "zscore", "none"])
    parser.add_argument("--metric", type=str, default="centered_euclidean", choices=["centered_euclidean", "euclidean"])
    parser.add_argument("--combine", type=str, default="per_attribute", choices=["per_attribute", "paper_type_avg"])
    parser.add_argument("--disc-shell", type=str, default="nearest_match", choices=["nearest_match", "all_matches"])
    parser.add_argument("--deduplicate", action="store_true")
    parser.add_argument("--loocv-cap", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log", action="store_true")
    parser.add_argument("--note", type=str, default="")
    args = parser.parse_args()

    results = []
    csv_records = []
    for ds_key in args.datasets:
        res = run_regression_dataset(
            ds_key=ds_key,
            n_repeats=args.repeats,
            norm_mode=args.norm,
            cont_metric=args.metric,
            combine_mode=args.combine,
            discrete_shell_mode=args.disc_shell,
            deduplicate=args.deduplicate,
            loocv_cap=args.loocv_cap,
            seed=args.seed,
        )
        results.append(res)
        tbl = res["table"]
        for row in tbl["rows"]:
            csv_records.append(dict(zip(["Dataset"] + tbl["headers"], [res["name"]] + row)))

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_path = results_dir / f"fig4_{args.metric}_{args.combine}_r{args.repeats}.png"
    plot_fig4(results, fig_path)
    print(f"\n[Fig. 4 折线图已保存] {fig_path}")

    csv_path = results_dir / f"fig4_{args.metric}_{args.combine}_r{args.repeats}.csv"
    pd.DataFrame(csv_records).to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[CSV 已导出] {csv_path}")

    if args.log:
        md_path = log_experiment_run(
            repo_root=ROOT,
            title=f"Step 2B-2: Fig. 4 回归复现 ({args.metric}, {args.combine}, r={args.repeats})",
            script_name="experiments/run_fig4_regression.py",
            config={
                "datasets": args.datasets,
                "repeats": args.repeats,
                "norm": args.norm,
                "metric": args.metric,
                "combine": args.combine,
                "disc_shell": args.disc_shell,
                "deduplicate": args.deduplicate,
                "loocv_cap": args.loocv_cap,
                "seed": args.seed,
            },
            tables=[r["table"] for r in results],
            note=args.note,
        )
        print(f"[自动记录完成] 已追加实验日志至: {md_path}")


if __name__ == "__main__":
    main()