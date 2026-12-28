"""
周报 11 图表一键导出脚本：
1. 读取 Track B 全量 5x10 折结果，导出表 2（9 数据集 Mean±Std 基线表）。
2. 读取壳诊断与准确率明细，绘制图 2（2x2 真实数据集痛点诊断 300 DPI 高清图）。
"""

import csv
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[3]
TRACK_B_DIR = ROOT / "results" / "phase2" / "track_b_modern_classification"
OUT_DIR = ROOT / "results" / "phase2" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_CSV = TRACK_B_DIR / "summary_r10_full.csv"
DIAG_CSV = TRACK_B_DIR / "shell_diagnostics_r10_full.csv"

# 9 个基准数据集的样本数 / 特征数（与 manifest.json 一致）
DATASET_ORDER = [
    ("iris", "Iris", "150 / 4"),
    ("wine", "Wine", "178 / 13"),
    ("breast_cancer", "Breast Cancer", "569 / 30"),
    ("ionosphere", "Ionosphere", "351 / 34 (33)"),
    ("sonar", "Sonar", "208 / 60"),
    ("glass", "Glass", "214 / 9"),
    ("vehicle", "Vehicle", "846 / 18"),
    ("pima", "Pima Diabetes", "768 / 8"),
    ("heart", "Heart (Statlog)*", "270 / 13"),
]

# 图 2 选取跨维度代表数据集（低 -> 中 -> 高维）
PLOT_DATASETS = [
    ("iris", "Iris (d=4)", "#1f77b4", "o"),
    ("wine", "Wine (d=13)", "#2ca02c", "s"),
    ("breast_cancer", "Breast Cancer (d=30)", "#ff7f0e", "^"),
    ("ionosphere", "Ionosphere (d=33)", "#9467bd", "D"),
    ("sonar", "Sonar (d=60)", "#d62728", "v"),
]


def setup_chinese_font() -> bool:
    """优先加载 WSL 中挂载的 Windows 中文字体或 Linux 系统 CJK 字体。"""
    candidate_files = [
        "/mnt/c/Windows/Fonts/msyh.ttc",
        "/mnt/c/Windows/Fonts/simhei.ttf",
        "/mnt/c/Windows/Fonts/simsun.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ]
    for path in candidate_files:
        p = Path(path)
        if p.exists():
            font_manager.fontManager.addfont(str(p))
            prop = font_manager.FontProperties(fname=str(p))
            plt.rcParams["font.family"] = prop.get_name()
            plt.rcParams["axes.unicode_minus"] = False
            return True

    plt.rcParams["axes.unicode_minus"] = False
    return False


def load_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def export_table2(summary_rows: List[Dict[str, str]], target_k: int = 10) -> None:
    """导出表 2：K=target_k 下的 9 数据集 5x10 折基线汇总（Accuracy Mean±Std）。"""
    lookup: Dict[Tuple[str, int, str], Tuple[float, float]] = {}
    for r in summary_rows:
        key = (r["dataset"], int(r["K"]), r["algo"])
        lookup[key] = (float(r["acc_mean"]), float(r["acc_std"]))

    algos = ["kNN", "DW-kNN", "SNI-Multi", "SNI-Set"]
    out_csv = OUT_DIR / f"table2_phase2_baselines_k{target_k}.csv"

    print(f"\n================ 表 2：Phase 2 九个真实数据集 5×10 折基线汇总 (Track B, K={target_k}) ================")
    header = ["数据集", "样本数/特征数", "经典 kNN (%)", "DW-kNN (%)", "原始 SNI-Multi (%)", "原始 SNI-Set (%)"]
    print("| " + " | ".join(header) + " |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")

    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for ds_key, label, shape_str in DATASET_ORDER:
            row = [label, shape_str]
            for algo in algos:
                mean_v, std_v = lookup[(ds_key, target_k, algo)]
                row.append(f"{mean_v:.2f} ± {std_v:.2f}")
            print("| " + " | ".join(row) + " |")
            writer.writerow(row)

    print("注：*Heart (Statlog) 为混合属性数据集，Ionosphere 剔除 1 列零方差常量特征后有效维度为 33。")
    print(f"[CSV 已导出] {out_csv}")


def plot_figure2(
    diag_rows: List[Dict[str, str]],
    summary_rows: List[Dict[str, str]],
    has_cn: bool,
) -> None:
    """绘制图 2：真实数据集下原始 SNI 随 K 变化的痛点诊断四联图。"""
    diag_map: Dict[Tuple[str, int], Dict[str, float]] = {}
    for r in diag_rows:
        diag_map[(r["dataset"], int(r["K"]))] = {
            "avg_s_uniq": float(r["avg_s_uniq"]),
            "miss_side_pct": float(r["miss_side_pct"]),
            "avg_dup_factor": float(r["avg_dup_factor"]),
            "repeat_pts_pct": float(r["repeat_pts_pct"]),
        }

    acc_map: Dict[Tuple[str, int], Tuple[float, float]] = {}
    for r in summary_rows:
        if r["algo"] == "SNI-Multi":
            acc_map[(r["dataset"], int(r["K"]))] = (float(r["acc_mean"]), float(r["acc_std"]))

    ks = [5, 10, 20, 30]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), dpi=300)
    plt.subplots_adjust(hspace=0.32, wspace=0.24)

    # (a) 平均唯一壳规模 Avg|S_uniq| vs K（含 y=K 退化参考线）
    ax = axes[0, 0]
    ax.plot(ks, ks, linestyle="--", color="#555555", linewidth=1.3, label="y = K (全员入壳退化上界)" if has_cn else "y = K (Full-candidate upper bound)")
    for ds_key, label, color, marker in PLOT_DATASETS:
        vals = [diag_map[(ds_key, k)]["avg_s_uniq"] for k in ks]
        ax.plot(ks, vals, marker=marker, color=color, linewidth=2.0, markersize=6, label=label)
    ax.set_title("(a) 高维成壳规模膨胀（平均唯一壳点数）" if has_cn else "(a) Shell Size Expansion (Avg |S_uniq|)", fontsize=11, fontweight="bold")
    ax.set_xlabel("初始候选集规模 K" if has_cn else "Initial Candidate Size K", fontsize=10)
    ax.set_ylabel("平均唯一壳点数 Avg|S_uniq|" if has_cn else "Avg Unique Shell Size", fontsize=10)
    ax.set_xticks(ks)
    ax.grid(True, linestyle=":", alpha=0.6)

    # (b) 单侧近邻缺失率 MissSide% vs K
    ax = axes[0, 1]
    for ds_key, label, color, marker in PLOT_DATASETS:
        vals = [diag_map[(ds_key, k)]["miss_side_pct"] for k in ks]
        ax.plot(ks, vals, marker=marker, color=color, linewidth=2.0, markersize=6, label=label)
    ax.set_title("(b) 小 K 下的单侧/边界近邻缺失率" if has_cn else "(b) Missing-Side Ratio vs K", fontsize=11, fontweight="bold")
    ax.set_xlabel("初始候选集规模 K" if has_cn else "Initial Candidate Size K", fontsize=10)
    ax.set_ylabel("单侧缺失率 MissSide (%)" if has_cn else "Missing-Side Ratio (%)", fontsize=10)
    ax.set_xticks(ks)
    ax.grid(True, linestyle=":", alpha=0.6)

    # (c) 跨维平均重复选点倍率 AvgDupFactor vs K
    ax = axes[1, 0]
    for ds_key, label, color, marker in PLOT_DATASETS:
        vals = [diag_map[(ds_key, k)]["avg_dup_factor"] for k in ks]
        ax.plot(ks, vals, marker=marker, color=color, linewidth=2.0, markersize=6, label=label)
    ax.set_title("(c) 跨维重复选点倍率（总壳槽位 / 唯一壳点数）" if has_cn else "(c) Cross-Dim Duplication Factor vs K", fontsize=11, fontweight="bold")
    ax.set_xlabel("初始候选集规模 K" if has_cn else "Initial Candidate Size K", fontsize=10)
    ax.set_ylabel("平均重复倍率 (slots / uniq)" if has_cn else "Avg Duplication Factor", fontsize=10)
    ax.set_xticks(ks)
    ax.grid(True, linestyle=":", alpha=0.6)

    # (d) 原始 SNI-Multi 分类准确率（Mean±Std）随 K 波动
    ax = axes[1, 1]
    for ds_key, label, color, marker in PLOT_DATASETS:
        means = [acc_map[(ds_key, k)][0] for k in ks]
        stds = [acc_map[(ds_key, k)][1] for k in ks]
        ax.errorbar(
            ks, means, yerr=stds, marker=marker, color=color,
            linewidth=2.0, markersize=6, capsize=3.5, elinewidth=1.2, label=label,
        )
    ax.set_title("(d) 原始 SNI 分类准确率对参数 K 的敏感性" if has_cn else "(d) Original SNI Accuracy Sensitivity to K", fontsize=11, fontweight="bold")
    ax.set_xlabel("初始候选集规模 K" if has_cn else "Initial Candidate Size K", fontsize=10)
    ax.set_ylabel("5×10 折准确率 (%)" if has_cn else "5x10-Fold Accuracy (%)", fontsize=10)
    ax.set_xticks(ks)
    ax.grid(True, linestyle=":", alpha=0.6)

    # 底部统一图例
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=3,
        frameon=True, fontsize=9.5, bbox_to_anchor=(0.5, -0.01),
    )

    out_png = OUT_DIR / "fig2_sni_painpoints_diagnostics.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[高清图 2 已保存] {out_png}")


def main() -> None:
    has_cn = setup_chinese_font()
    if not has_cn:
        print("[提示] 未检测到中文字体，图表标签将自动回退为英文。")

    summary_rows = load_csv_rows(SUMMARY_CSV)
    diag_rows = load_csv_rows(DIAG_CSV)

    export_table2(summary_rows, target_k=10)
    plot_figure2(diag_rows, summary_rows, has_cn=has_cn)


if __name__ == "__main__":
    main()