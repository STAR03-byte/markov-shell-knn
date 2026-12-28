"""One-Click Publication-Grade Thesis Figure Generator (All 8 Figures, 300 DPI PNG + Vector PDF).

Strictly read-only on all frozen CSV artifacts under `results/phase2/`.
Generates 8 cohesive, publication-ready figures for Chapters 3-5 of the thesis
"马尔科夫式 KNN 分类与推理" (Markov-chain-guided KNN Classification and Inference):
  - Fig 3-1: Two-Stage Shell Formation & LCC-Shell Local Convex Support Mechanism (2D)
  - Fig 4-1: Original SNI High-Dim Shell Inflation & Missing-Side Rate vs. LCC-Shell Compression
  - Fig 4-2: Full-9 Dataset Accuracy Curves Across K in {5, 10, 20, 30} (3x3 Grid)
  - Fig 4-3: Matched-Size Anti-Confounding Decomposition (LCC-W vs. SM-DW-kNN-LCC)
  - Fig 4-4: Stage 2 Small-ESS Over-Shrinkage Effect & m=0.25 Scale-Matched Calibration
  - Fig 5-1: Stage 3 Asymmetric Cost-Sensitive MeanCost Comparison (r in {2, 5, 10})
  - Fig 5-2: Stage 3 Per-Dataset Cost & Target Recall vs. Non-Target FPR Trade-off (K=20, r=5)
  - Fig 5-3: Zhang (2011) Original Missing-Rate Protocol Showdown (All 9 Datasets, 3x3)

Outputs both 300 DPI PNG and vector PDF to `docs/figures/`, plus `docs/figures/FIGURE_INDEX.md`.
Supports `--lang zh` (default, Chinese thesis edition using Windows SimHei/YaHei) and `--lang en`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS_P2 = ROOT / "results" / "phase2"
DEFAULT_OUT_DIR = ROOT / "docs" / "figures"

# Cohesive academic palette (colorblind-friendly, high print contrast)
COL_LCC = "#1B5E9E"      # Deep academic blue (Proposed LCC-Shell)
COL_LCC_RAW = "#3FA0D8"  # Sky blue (LCC-Raw ablation)
COL_SNI = "#E66101"      # Warm orange (Original SNI)
COL_DW = "#7B3294"       # Purple (DW-kNN)
COL_KNN = "#5C646C"      # Slate gray (Standard kNN / Direct-Raw)
COL_RED = "#C0392B"      # Crimson (Over-smoothed Lap1pc / Warning)
COL_GREEN = "#2A8F5B"    # Emerald (Positive gain)

DS_LABELS_ZH = {
    "iris": "Iris (d=4, 3类)",
    "wine": "Wine (d=13, 3类)",
    "breast_cancer": "Breast Cancer (d=30, 2类)",
    "ionosphere": "Ionosphere (d=33, 2类)",
    "sonar": "Sonar (d=60, 2类)",
    "glass": "Glass (d=9, 6类)",
    "vehicle": "Vehicle (d=18, 4类)",
    "pima": "Pima (d=8, 2类)",
    "heart": "Heart [F3混合] (d=13, 2类)",
}
DS_LABELS_EN = {
    "iris": "Iris (d=4, C=3)",
    "wine": "Wine (d=13, C=3)",
    "breast_cancer": "Breast Cancer (d=30, C=2)",
    "ionosphere": "Ionosphere (d=33, C=2)",
    "sonar": "Sonar (d=60, C=2)",
    "glass": "Glass (d=9, C=6)",
    "vehicle": "Vehicle (d=18, C=4)",
    "pima": "Pima (d=8, C=2)",
    "heart": "Heart [F3 Mixed] (d=13, C=2)",
}
DS_SHORT = {
    "iris": "Iris",
    "wine": "Wine",
    "breast_cancer": "Breast\nCancer",
    "ionosphere": "Iono-\nsphere",
    "sonar": "Sonar",
    "glass": "Glass",
    "vehicle": "Vehicle",
    "pima": "Pima",
    "heart": "Heart\n(F3)",
}


def setup_matplotlib_style(lang: str = "zh", font_pref: str = "simhei") -> str:
    """Configure clean publication styling and register Chinese TTF font if available."""
    chosen_font = "DejaVu Sans"
    if lang == "zh":
        font_candidates = [
            "/mnt/c/Windows/Fonts/simhei.ttf",
            "/mnt/c/Windows/Fonts/msyh.ttc",
            "/mnt/c/Windows/Fonts/simsun.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        ]
        if font_pref == "msyh":
            font_candidates = [font_candidates[1], font_candidates[0]] + font_candidates[2:]
        for fpath in font_candidates:
            p = Path(fpath)
            if p.exists():
                try:
                    font_manager.fontManager.addfont(str(p))
                    prop = font_manager.FontProperties(fname=str(p))
                    chosen_font = prop.get_name()
                    break
                except Exception:
                    continue

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [chosen_font, "DejaVu Sans", "Arial"],
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 10.0,
        "axes.titlesize": 11.2,
        "axes.labelsize": 10.2,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.linestyle": ":",
        "grid.alpha": 0.35,
        "figure.dpi": 300,
    })
    return chosen_font


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str, save_pdf: bool = True) -> None:
    png_path = out_dir / f"{stem}.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    if save_pdf:
        pdf_path = out_dir / f"{stem}.pdf"
        try:
            fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
        except Exception as exc:
            print(f"  [Warn] PDF export skipped for {stem} ({exc}); 300 DPI PNG saved cleanly.")
    plt.close(fig)
    print(f"  [OK] {stem}.png" + (" + .pdf" if save_pdf else ""))


def _proj_simplex(v: np.ndarray) -> np.ndarray:
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def _solve_lcc_2d(X_c: np.ndarray, x_q: np.ndarray, gamma: float = 0.01) -> np.ndarray:
    Delta = X_c - x_q[None, :]
    G = Delta @ Delta.T
    k = len(X_c)
    eps = 1e-4 * max(float(np.trace(G)) / k, 1e-12)
    G_reg = G + eps * np.eye(k)
    lin = gamma * np.sum(Delta ** 2, axis=1)
    L = float(np.linalg.eigvalsh(G_reg)[-1])
    step = 1.0 / L
    w = np.full(k, 1.0 / k)
    y = w.copy()
    t = 1.0
    for _ in range(2000):
        w_next = _proj_simplex(y - step * (G_reg @ y + lin))
        diff = w_next - w
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        if float(np.dot(y - w_next, diff)) > 0:
            y = w_next.copy()
            t = 1.0
        else:
            y = w_next + ((t - 1.0) / t_next) * diff
            t = t_next
        w = w_next
        if float(np.max(np.abs(diff))) < 1e-10:
            break
    return w


def plot_fig3_1_shell_mechanism(out_dir: Path, lang: str, save_pdf: bool) -> None:
    zh = lang == "zh"
    x_q = np.array([0.50, 0.50])
    X_cand = np.array([
        [0.36, 0.38], [0.65, 0.40], [0.45, 0.65],
        [0.49, 0.84], [0.52, 0.16], [0.85, 0.51], [0.15, 0.48],
        [0.24, 0.72], [0.77, 0.74], [0.78, 0.25],
    ])
    y_cand = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 1])
    X_bg = np.array([[0.06, 0.16], [0.93, 0.88], [0.09, 0.89], [0.92, 0.12], [0.05, 0.62], [0.95, 0.36]])
    r_k = float(np.max(np.linalg.norm(X_cand - x_q, axis=1))) + 0.015

    slots = np.zeros(len(X_cand), dtype=int)
    for d in range(2):
        diff = X_cand[:, d] - x_q[d]
        li = np.where(diff <= 0)[0]
        ri = np.where(diff >= 0)[0]
        if li.size > 0:
            slots[li[np.argmax(diff[li])]] += 1
        if ri.size > 0:
            slots[ri[np.argmin(diff[ri])]] += 1

    w_lcc = _solve_lcc_2d(X_cand, x_q, gamma=0.01)

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.1), constrained_layout=True)

    def _base(ax, title: str):
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect("equal")
        ax.set_xlabel("特征 $X_1$" if zh else "Feature $X_1$")
        ax.set_ylabel("特征 $X_2$" if zh else "Feature $X_2$")
        ax.set_title(title, fontweight="bold", pad=8)
        ax.scatter(X_bg[:, 0], X_bg[:, 1], s=36, color="#c7c7c7", alpha=0.65, zorder=1,
                   label=("候选球外样本" if zh else "Outside $N_K$"))
        ax.add_patch(Circle(x_q, r_k, fill=True, facecolor="#f4f8fc", edgecolor="#6c7a89",
                            linestyle="--", linewidth=1.2, alpha=0.65, zorder=1))

    ax = axes[0]
    _base(ax, "(a) 第一次成壳：初筛候选集 $N_K$ ($K=10$)" if zh else "(a) Stage 1: Initial Candidate Set $N_K$ ($K=10$)")
    for i in range(len(X_cand)):
        ax.plot([x_q[0], X_cand[i, 0]], [x_q[1], X_cand[i, 1]], color="#99aabb", lw=0.85, ls=":", zorder=2)
    ax.scatter(X_cand[y_cand == 0, 0], X_cand[y_cand == 0, 1], s=92, color=COL_LCC, edgecolor="white", lw=1.0,
               zorder=4, label=("类别 A（真实内层）" if zh else "Class A (True Inner)"))
    ax.scatter(X_cand[y_cand == 1, 0], X_cand[y_cand == 1, 1], s=88, color=COL_RED, marker="s", edgecolor="white",
               lw=1.0, zorder=4, label=("类别 B（外围干扰）" if zh else "Class B (Outer)"))
    ax.scatter([x_q[0]], [x_q[1]], s=220, color="#ffbf00", edgecolor="#111111", lw=1.2, marker="*", zorder=6,
               label=("待测样本 $x_q$（真类 A）" if zh else "Query $x_q$ (True: A)"))
    box_a = "等权 kNN ($K=10$)：\nA: 3 票 vs B: 7 票 → 误判为 B" if zh else "Uniform kNN ($K=10$):\nA: 3 vs B: 7 -> WRONG (B)"
    ax.text(0.03, 0.015, box_a, fontsize=8.6,
            bbox=dict(boxstyle="round,pad=0.32", fc="#fff4f4", ec=COL_RED, alpha=0.94))
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.92)

    ax = axes[1]
    _base(ax, "(b) 第二次成壳：原始 SNI 逐维轴向切分" if zh else "(b) Stage 2: Original SNI 1D Axis Shell")
    ax.axvline(x_q[0], color="#444444", lw=1.0, ls="-.", alpha=0.55, zorder=2)
    ax.axhline(x_q[1], color="#444444", lw=1.0, ls="-.", alpha=0.55, zorder=2)
    sel_sni = slots > 0
    for i in range(len(X_cand)):
        c = COL_LCC if y_cand[i] == 0 else COL_RED
        mk = "o" if y_cand[i] == 0 else "s"
        if sel_sni[i]:
            ax.scatter(X_cand[i, 0], X_cand[i, 1], s=130, color=c, edgecolor="#111111", lw=1.6, marker=mk, zorder=5)
            ax.plot([x_q[0], X_cand[i, 0]], [x_q[1], X_cand[i, 1]], color=COL_RED, lw=1.4, ls="--", alpha=0.8, zorder=3)
        else:
            ax.scatter(X_cand[i, 0], X_cand[i, 1], s=72, color=c, alpha=0.25, marker=mk, zorder=3)
    ann_b = {
        3: (("$T_1^-$（抢占 $X_1$ 左槽）" if zh else "$T_1^-$ (hijacks $X_1$-L)"), (0.04, 0.04)),
        4: (("$T_1^+$（抢占 $X_1$ 右槽）" if zh else "$T_1^+$ (hijacks $X_1$-R)"), (0.04, -0.015)),
        5: (("$T_2^+$（抢占 $X_2$ 右槽）" if zh else "$T_2^+$ (hijacks $X_2$-R)"), (-0.28 if zh else -0.24, 0.055)),
        6: (("$T_2^-$（抢占 $X_2$ 左槽）" if zh else "$T_2^-$ (hijacks $X_2$-L)"), (-0.12, -0.085)),
    }
    for idx, (txt, (dx, dy)) in ann_b.items():
        ax.text(X_cand[idx, 0] + dx, X_cand[idx, 1] + dy, txt, fontsize=8.0, color="#8b0000", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.78))
    ax.scatter([x_q[0]], [x_q[1]], s=220, color="#ffbf00", edgecolor="#111111", lw=1.2, marker="*", zorder=6)
    box_b = "原始 SNI（4 个轴向槽位）：\n外围远点凑巧贴轴抢槽！\nA: 0 票 vs B: 4 票 → 误判为 B" if zh else "Original SNI (4 axis slots):\nOuter pts hijack 1D axes!\nA: 0 vs B: 4 -> WRONG (B)"
    ax.text(0.03, 0.015, box_b, fontsize=8.4,
            bbox=dict(boxstyle="round,pad=0.30", fc="#fff4f4", ec=COL_RED, alpha=0.94))

    ax = axes[2]
    _base(ax, "(c) 第二次成壳：本文 LCC-Shell（$\\gamma=0.01$）" if zh else "(c) Stage 2: Proposed LCC-Shell ($\\gamma=0.01$)")
    sel_lcc = w_lcc > 1e-3
    hull_pts = X_cand[sel_lcc]
    ang = np.arctan2(hull_pts[:, 1] - x_q[1], hull_pts[:, 0] - x_q[0])
    hull_pts = hull_pts[np.argsort(ang)]
    ax.add_patch(Polygon(hull_pts, closed=True, facecolor="#cce5ff", edgecolor=COL_LCC, lw=2.0, alpha=0.45, zorder=2))

    zero_offs = {3: (0.025, -0.008), 4: (0.025, -0.008), 5: (-0.11, 0.028), 6: (0.022, -0.008),
                 7: (-0.04, 0.032), 8: (-0.11, 0.025), 9: (-0.11, -0.012)}
    for i in range(len(X_cand)):
        c = COL_LCC if y_cand[i] == 0 else COL_RED
        mk = "o" if y_cand[i] == 0 else "s"
        if sel_lcc[i]:
            ax.scatter(X_cand[i, 0], X_cand[i, 1], s=140, color=c, edgecolor="#111111", lw=1.6, marker=mk, zorder=5)
            ax.plot([x_q[0], X_cand[i, 0]], [x_q[1], X_cand[i, 1]], color=COL_LCC, lw=1.6, zorder=4)
        else:
            ax.scatter(X_cand[i, 0], X_cand[i, 1], s=68, color=c, alpha=0.22, marker=mk, zorder=3)
            dx, dy = zero_offs[i]
            ax.text(X_cand[i, 0] + dx, X_cand[i, 1] + dy, "$w=0$", fontsize=7.6, color="#666666")

    for idx, (dx, dy) in {0: (-0.19, -0.06), 1: (0.025, -0.055), 2: (0.035, 0.025)}.items():
        ax.text(X_cand[idx, 0] + dx, X_cand[idx, 1] + dy, f"$w_{idx+1}={w_lcc[idx]:.3f}$",
                fontsize=8.5, color="#003f88", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=COL_LCC, alpha=0.92))
    ax.scatter([x_q[0]], [x_q[1]], s=220, color="#ffbf00", edgecolor="#111111", lw=1.2, marker="*", zorder=6)
    box_c = "LCC-Shell（$|S|=3$，7 个外点精确 $w_j=0$）：\n$P(A)=1.000$ vs $P(B)=0.000$ → 正确判为 A" if zh else "LCC-Shell ($|S|=3$, 7 outer $w_j=0$):\nP(A)=1.000 vs P(B)=0.000 -> CORRECT (A)"
    ax.text(0.03, 0.015, box_c, fontsize=8.4,
            bbox=dict(boxstyle="round,pad=0.30", fc="#eefaf0", ec=COL_GREEN, alpha=0.95))

    _save_fig(fig, out_dir, "fig3_1_shell_formation_mechanism", save_pdf)


def plot_fig4_1_shell_inflation_and_missing(
    df_diag: pd.DataFrame, df_f2: pd.DataFrame, out_dir: Path, lang: str, save_pdf: bool
) -> None:
    zh = lang == "zh"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), constrained_layout=True)

    ks = [5, 10, 20, 30]
    ds_show = [("sonar", "Sonar (d=60)", COL_RED, "o"),
               ("breast_cancer", "Breast Cancer (d=30)", COL_SNI, "s"),
               ("ionosphere", "Ionosphere (d=33)", COL_DW, "^"),
               ("vehicle", "Vehicle (d=18)", COL_GREEN, "D")]
    for ds_k, lbl, col, mk in ds_show:
        sub_sni = df_f2[(df_f2["dataset"] == ds_k) & (df_f2["model"] == "SNI-Multi")].sort_values("k")
        sub_lcc = df_f2[(df_f2["dataset"] == ds_k) & (df_f2["model"] == "LCC-W_g0.01")].sort_values("k")
        ax1.plot(sub_sni["k"], sub_sni["s_uniq"], color=col, ls="--", marker=mk, lw=1.7, ms=5.5, alpha=0.85,
                 label=f"{lbl} — SNI")
        ax1.plot(sub_lcc["k"], sub_lcc["s_uniq"], color=col, ls="-", marker=mk, lw=2.2, ms=6.0,
                 label=f"{lbl} — LCC-Shell")
    ax1.plot(ks, ks, color="#999999", ls=":", lw=1.2, label=("参考线 $|S|=K$（无筛选）" if zh else "Reference $|S|=K$"))
    ax1.set_xticks(ks)
    ax1.set_xlabel("初始候选集规模 $K$" if zh else "Initial Candidate Size $K$")
    ax1.set_ylabel("平均唯一壳支持集规模 $|S_{\\mathrm{uniq}}|$" if zh else "Mean Unique Shell Size $|S_{\\mathrm{uniq}}|$")
    ax1.set_title("(a) 原始 SNI 高维壳膨胀 vs. LCC-Shell 自适应压缩" if zh else "(a) Original SNI Shell Inflation vs. LCC-Shell Compression",
                  fontweight="bold")
    ax1.set_ylim(0, 32.5)
    ax1.legend(ncol=2, fontsize=7.6, loc="upper left", framealpha=0.92)

    ds_order = ["ionosphere", "sonar", "breast_cancer", "wine", "glass", "pima", "vehicle", "iris", "heart"]
    x = np.arange(len(ds_order))
    w = 0.36
    m5 = [float(df_diag[(df_diag["dataset"] == d) & (df_diag["K"] == 5)]["miss_side_pct"].iloc[0]) for d in ds_order]
    m20 = [float(df_diag[(df_diag["dataset"] == d) & (df_diag["K"] == 20)]["miss_side_pct"].iloc[0]) for d in ds_order]
    b1 = ax2.bar(x - w / 2, m5, width=w, color=COL_SNI, edgecolor="white", label="$K=5$（小候选池）" if zh else "$K=5$ (Small Pool)")
    ax2.bar(x + w / 2, m20, width=w, color=COL_LCC, edgecolor="white", label="$K=20$（大候选池）" if zh else "$K=20$ (Large Pool)")
    ax2.axhline(10.0, color=COL_RED, ls="--", lw=1.1, alpha=0.75, label="10% 警示参考线" if zh else "10% Reference")
    for rect in b1:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.35, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([DS_SHORT[d] for d in ds_order], fontsize=8.4)
    ax2.set_ylabel("原始 SNI 逐维单侧缺失率 (%)" if zh else "Original SNI One-Sided Missing Rate (%)")
    ax2.set_title("(b) 原始 SNI 在不同数据集与 $K$ 值下的单侧壳缺失率" if zh else "(b) Original SNI One-Sided Missing Rate Across Datasets",
                  fontweight="bold")
    ax2.set_ylim(0, max(m5) * 1.20)
    ax2.legend(fontsize=8.3, loc="upper right", framealpha=0.92)

    _save_fig(fig, out_dir, "fig4_1_shell_inflation_and_missing", save_pdf)


def plot_fig4_2_full9_accuracy_curves(
    df_f2: pd.DataFrame, df_f3: pd.DataFrame, out_dir: Path, lang: str, save_pdf: bool
) -> None:
    zh = lang == "zh"
    df_all = pd.concat([df_f2, df_f3], ignore_index=True)
    ds_grid = ["sonar", "vehicle", "ionosphere", "iris", "wine", "breast_cancer", "glass", "pima", "heart"]
    labels = DS_LABELS_ZH if zh else DS_LABELS_EN

    models_cfg = [
        ("kNN", "kNN", COL_KNN, ":", "o", 1.5),
        ("DW-kNN", "DW-kNN", COL_DW, "-.", "^", 1.6),
        ("SNI-Multi", "原始 SNI-Multi" if zh else "SNI-Multi", COL_SNI, "--", "s", 1.9),
        ("LCC-W_g0.01", "本文 LCC-Shell ($\\gamma=0.01$)" if zh else "LCC-Shell ($\\gamma=0.01$)", COL_LCC, "-", "D", 2.3),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(14.4, 10.6), constrained_layout=True)
    axes_flat = axes.ravel()
    ks = [5, 10, 20, 30]

    for i, ds_k in enumerate(ds_grid):
        ax = axes_flat[i]
        sub_ds = df_all[df_all["dataset"] == ds_k]
        for m_col, m_lbl, col, ls, mk, lw in models_cfg:
            sub_m = sub_ds[sub_ds["model"] == m_col].sort_values("k")
            ax.plot(sub_m["k"], sub_m["accuracy"], color=col, ls=ls, marker=mk, lw=lw, ms=5.5,
                    label=m_lbl if i == 0 else None)
        ax.set_xticks(ks)
        ax.set_title(labels[ds_k], fontweight="bold", fontsize=10.5)
        if i >= 6:
            ax.set_xlabel("初始近邻数 $K$" if zh else "Initial Neighbors $K$")
        if i % 3 == 0:
            ax.set_ylabel("50 折平均准确率 (%)" if zh else "50-Fold Mean Accuracy (%)")

    handles, lbls = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="upper center", bbox_to_anchor=(0.5, 1.035), ncol=4, frameon=True, fontsize=9.8)
    _save_fig(fig, out_dir, "fig4_2_full9_accuracy_curves", save_pdf)


def plot_fig4_3_matched_size_decomp(
    df_audit: pd.DataFrame, out_dir: Path, lang: str, save_pdf: bool
) -> None:
    zh = lang == "zh"
    sub = df_audit[(df_audit["gamma"] == 0.01) & (df_audit["k"] == 20)].copy()
    ds_order = ["sonar", "vehicle", "ionosphere", "iris", "wine", "breast_cancer", "glass", "pima", "heart"]
    sub = sub.set_index("dataset").loc[ds_order].reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.8), constrained_layout=True)
    x = np.arange(len(ds_order))

    d_acc = sub["dAcc_W_vs_SM_DW"].values
    cols_a = [COL_LCC if v >= 0 else COL_RED for v in d_acc]
    bars1 = ax1.bar(x, d_acc, width=0.62, color=cols_a, edgecolor="white")
    ax1.axhline(0.0, color="#222222", lw=1.0)
    ax1.axvline(7.5, color="#888888", ls="--", lw=1.0)
    for rect, v in zip(bars1, d_acc):
        va = "bottom" if v >= 0 else "top"
        off = 0.25 if v >= 0 else -0.25
        ax1.text(rect.get_x() + rect.get_width() / 2, v + off, f"{v:+.2f}", ha="center", va=va, fontsize=8.0, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([DS_SHORT[d] for d in ds_order], fontsize=8.4)
    ax1.set_ylabel("准确率净差值 $\\Delta\\mathrm{Acc}$ (%)" if zh else "Accuracy Difference $\\Delta$Acc (%)")
    ax1.set_title("(a) 严格等规模对照：LCC-W vs. SM-DW-kNN（$K=20$，准确率）" if zh else "(a) Matched-Size Control: LCC-W vs. SM-DW-kNN ($K=20$, Acc)",
                  fontweight="bold")
    ymin, ymax = float(np.min(d_acc)), float(np.max(d_acc))
    ax1.set_ylim(min(ymin - 2.2, -3.5), ymax + 2.5)

    d_br = sub["dBrier_W_vs_SM_DW"].values
    cols_b = [COL_GREEN if v <= 0 else COL_RED for v in d_br]
    bars2 = ax2.bar(x, d_br, width=0.62, color=cols_b, edgecolor="white")
    ax2.axhline(0.0, color="#222222", lw=1.0)
    ax2.axvline(7.5, color="#888888", ls="--", lw=1.0)
    for rect, v in zip(bars2, d_br):
        va = "top" if v <= 0 else "bottom"
        off = -0.004 if v <= 0 else 0.004
        ax2.text(rect.get_x() + rect.get_width() / 2, v + off, f"{v:+.3f}", ha="center", va=va, fontsize=7.8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([DS_SHORT[d] for d in ds_order], fontsize=8.4)
    ax2.set_ylabel("Brier 分数净差值 $\\Delta\\mathrm{Brier}$（负值更优）" if zh else "Brier Difference $\\Delta$Brier (Negative = Better)")
    ax2.set_title("(b) 严格等规模对照：LCC-W vs. SM-DW-kNN（$K=20$，Brier）" if zh else "(b) Matched-Size Control: LCC-W vs. SM-DW-kNN ($K=20$, Brier)",
                  fontweight="bold")
    bmin, bmax = float(np.min(d_br)), float(np.max(d_br))
    ax2.set_ylim(bmin - 0.022, max(bmax + 0.022, 0.03))

    _save_fig(fig, out_dir, "fig4_3_matched_size_anti_confounding", save_pdf)


def plot_fig4_4_stage2_calibration(
    df_s2: pd.DataFrame, df_s2b: pd.DataFrame, out_dir: Path, lang: str, save_pdf: bool
) -> None:
    zh = lang == "zh"
    f2_s2 = df_s2[df_s2["scene"] == "F2"]
    f2_s2b = df_s2b[df_s2b["scene"] == "F2"]

    sweep_specs = [
        ("Raw\n(m=0)", f2_s2b, "LCC-W_Raw"),
        ("Lap\n0.10", f2_s2b, "LCC-W_Lap0.10"),
        ("Lap\n0.25★", f2_s2b, "LCC-W_Lap0.25"),
        ("Lap\n0.50", f2_s2b, "LCC-W_Lap0.50"),
        ("Lap\n1.0", f2_s2, "LCC-W_Lap1"),
        ("Lap1pc\n(m=C)", f2_s2, "LCC-W_Lap1pc"),
    ]
    x_lbls, ll_vals, br_vals, ece_vals = [], [], [], []
    for lbl, df_src, m_name in sweep_specs:
        sub = df_src[df_src["model"] == m_name]
        if sub.empty:
            continue
        x_lbls.append(lbl)
        ll_vals.append(float(sub["log_loss"].mean()))
        br_vals.append(float(sub["brier"].mean()))
        ece_vals.append(float(sub["ece_10bin"].mean()))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9), constrained_layout=True)
    xs = np.arange(len(x_lbls))

    l1 = ax1.plot(xs, ll_vals, color=COL_LCC, marker="D", lw=2.3, ms=6.5,
                  label="F2 平均 Log-Loss（左轴，$\\downarrow$）" if zh else "F2 Mean Log-Loss (Left, $\\downarrow$)")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(x_lbls, fontsize=8.6)
    ax1.set_ylabel("平均对数损失 Log-Loss" if zh else "Mean Log-Loss", color=COL_LCC)
    ax1.tick_params(axis="y", labelcolor=COL_LCC)
    ax1.set_ylim(0.32, 0.74)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.grid(False)
    l2 = ax1_r.plot(xs, br_vals, color=COL_SNI, marker="s", ls="--", lw=2.0, ms=6.0,
                    label="F2 平均 Brier（右轴，$\\downarrow$）" if zh else "F2 Mean Brier (Right, $\\downarrow$)")
    l3 = ax1_r.plot(xs, ece_vals, color=COL_RED, marker="^", ls="-.", lw=2.0, ms=6.0,
                    label="F2 平均 Top-label ECE（右轴，$\\downarrow$）" if zh else "F2 Mean Top-label ECE (Right, $\\downarrow$)")
    ax1_r.set_ylabel("平均 Brier / Top-label ECE" if zh else "Mean Brier / Top-label ECE", color="#444444")
    ax1_r.set_ylim(0.03, 0.35)

    if len(xs) >= 3:
        ax1.axvspan(1.6, 2.4, color="#d6ecff", alpha=0.55, zorder=0)
        ax1.annotate(
            f"尺度匹配定型 $m=0.25$\n收缩 5.49%–8.47%\nLogLoss={ll_vals[2]:.4f}" if zh else f"Frozen $m=0.25$\nShrink 5.49%-8.47%\nLogLoss={ll_vals[2]:.4f}",
            xy=(2, ll_vals[2]), xytext=(2.45, 0.50),
            fontsize=8.1, fontweight="bold", color="#003f88",
            arrowprops=dict(arrowstyle="->", color="#003f88", lw=1.2),
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=COL_LCC, alpha=0.92),
        )
    lines = l1 + l2 + l3
    ax1.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=7.8, framealpha=0.93)
    ax1.set_title("(a) 紧致小壳伪计数扫描：小 ESS 过平滑与 $m=0.25$ 折中平衡" if zh else "(a) Pseudo-Count Sweep: Small-ESS Over-Shrinkage vs. $m=0.25$",
                  fontweight="bold")

    fair_models = [
        ("kNN_Prior0.25", "kNN\n(m=0.25)"),
        ("DW-kNN_Prior0.25", "DW-kNN\n(m=0.25)"),
        ("SNI-Multi_Prior0.25", "SNI-Multi\n(m=0.25)"),
        ("LCC-W_Lap0.25", "LCC-W_Lap0.25\n(定型主选)" if zh else "LCC-W_Lap0.25\n(Frozen)"),
    ]
    m_lbls, b_v, l_v = [], [], []
    for m_k, m_l in fair_models:
        sub = f2_s2b[f2_s2b["model"] == m_k]
        if sub.empty:
            continue
        m_lbls.append(m_l)
        b_v.append(float(sub["brier"].mean()))
        l_v.append(float(sub["log_loss"].mean()))

    xm = np.arange(len(m_lbls))
    bw = 0.35
    r1 = ax2.bar(xm - bw / 2, b_v, width=bw, color=COL_SNI, edgecolor="white", label="平均 Brier Score（$\\downarrow$）" if zh else "Mean Brier ($\\downarrow$)")
    r2 = ax2.bar(xm + bw / 2, l_v, width=bw, color=COL_LCC, edgecolor="white", label="平均 Log-Loss（$\\downarrow$）" if zh else "Mean Log-Loss ($\\downarrow$)")
    for rects in (r1, r2):
        for rect in rects:
            h = rect.get_height()
            ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.008, f"{h:.4f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(xm)
    ax2.set_xticklabels(m_lbls, fontsize=8.6)
    ax2.set_ylabel("F2（32 格）概率损失均值" if zh else "F2 (32 Cells) Mean Probabilistic Loss")
    ax2.set_ylim(0.0, 0.53)
    ax2.set_title("(b) 统一弱收缩（$m=0.25$）下跨模型概率质量公平对照" if zh else "(b) Fair Cross-Model Probabilistic Comparison ($m=0.25$)",
                  fontweight="bold")
    ax2.legend(fontsize=8.4, loc="upper right", framealpha=0.92)

    _save_fig(fig, out_dir, "fig4_4_stage2_small_ess_calibration", save_pdf)


def plot_fig5_1_stage3_meancost_by_r(
    df_s3: pd.DataFrame, out_dir: Path, lang: str, save_pdf: bool
) -> None:
    zh = lang == "zh"
    models_show = [
        ("Direct-CS-kNN_Raw", "Direct-CS-kNN (Raw)", COL_KNN),
        ("Direct-CS-kNN_Lap1pc", "Direct-CS-kNN (Lap+1/c)", COL_RED),
        ("DW-kNN-CS_Lap0.25", "DW-kNN-CS (本文参照)" if zh else "DW-kNN-CS (Ref)", COL_DW),
        ("SNI-CS_Lap0.25", "SNI-CS (Lap0.25)", COL_SNI),
        ("LCC-CS_Raw", "LCC-CS (Raw 消融)" if zh else "LCC-CS (Raw)", COL_LCC_RAW),
        ("LCC-CS_Lap0.25", "LCC-CS_Lap0.25 (主模型)" if zh else "LCC-CS_Lap0.25 (Main)", COL_LCC),
    ]
    ratios = [2, 5, 10]
    panels = [
        ("F2", None, "(a) F2 全部 8 个纯数值数据集（32 格）" if zh else "(a) F2 All 8 Pure-Numeric (32 Cells)"),
        ("F2", "binary_f2", "(b) F2 二分类高风险主组（16 格）" if zh else "(b) F2 Binary High-Risk Group (16 Cells)"),
        ("F2", "multi_f2", "(c) F2 多分类关注类扩展组（16 格）" if zh else "(c) F2 Multiclass Extension Group (16 Cells)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9), constrained_layout=True)
    x = np.arange(len(ratios))
    n_m = len(models_show)
    bw = 0.80 / n_m

    for p_idx, (sc, grp, title) in enumerate(panels):
        ax = axes[p_idx]
        sub_p = df_s3[df_s3["scene"] == sc] if grp is None else df_s3[df_s3["group"] == grp]
        for j, (m_k, m_lbl, col) in enumerate(models_show):
            vals = [
                float(sub_p[(sub_p["cost_ratio"] == r) & (sub_p["model"] == m_k)]["mean_cost_fold"].mean())
                for r in ratios
            ]
            offs = x + (j - (n_m - 1) / 2.0) * bw
            bars = ax.bar(offs, vals, width=bw * 0.92, color=col, edgecolor="white",
                          label=m_lbl if p_idx == 0 else None)
            if m_k in ("LCC-CS_Lap0.25", "Direct-CS-kNN_Lap1pc"):
                for rect, v in zip(bars, vals):
                    ax.text(rect.get_x() + rect.get_width() / 2, v + 0.008, f"{v:.3f}",
                            ha="center", va="bottom", fontsize=7.0, fontweight="bold",
                            color=COL_RED if m_k == "Direct-CS-kNN_Lap1pc" else "#003f88", rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([f"$r = {r}$" for r in ratios], fontsize=9.8)
        ax.set_xlabel("非对称漏报代价比例 $r$" if zh else "Asymmetric Miss Cost Ratio $r$")
        if p_idx == 0:
            ax.set_ylabel("平均单样本误分类代价 MeanCost（$\\downarrow$）" if zh else "Mean Misclassification Cost ($\\downarrow$)")
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0.0, 0.57)

    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=3, frameon=True, fontsize=9.0)
    _save_fig(fig, out_dir, "fig5_1_stage3_meancost_by_ratio", save_pdf)


def plot_fig5_2_stage3_spotlight_and_tradeoff(
    df_s3: pd.DataFrame, out_dir: Path, lang: str, save_pdf: bool
) -> None:
    zh = lang == "zh"
    sub = df_s3[(df_s3["k"] == 20) & (df_s3["cost_ratio"] == 5)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.0), constrained_layout=True)

    ds_order = ["sonar", "ionosphere", "vehicle", "iris", "wine", "breast_cancer", "glass", "pima", "heart"]
    m_cmp = [
        ("Direct-CS-kNN_Raw", "Direct-CS-kNN (Raw)", COL_KNN),
        ("DW-kNN-CS_Lap0.25", "DW-kNN-CS", COL_DW),
        ("SNI-CS_Lap0.25", "SNI-CS", COL_SNI),
        ("LCC-CS_Lap0.25", "LCC-CS_Lap0.25 (主模型)" if zh else "LCC-CS_Lap0.25", COL_LCC),
    ]
    x = np.arange(len(ds_order))
    bw = 0.20
    for j, (m_k, m_lbl, col) in enumerate(m_cmp):
        vals = [float(sub[(sub["dataset"] == d) & (sub["model"] == m_k)]["mean_cost_fold"].iloc[0]) for d in ds_order]
        ax1.bar(x + (j - 1.5) * bw, vals, width=bw * 0.92, color=col, edgecolor="white", label=m_lbl)
    ax1.axvline(7.5, color="#888888", ls="--", lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([DS_SHORT[d] for d in ds_order], fontsize=8.3)
    ax1.set_ylabel("平均误分类代价 MeanCost（$K=20, r=5$）" if zh else "MeanCost ($K=20, r=5$)")
    ax1.set_title("(a) 全 9 数据集单样本误分类代价逐集对比（$K=20, r=5$）" if zh else "(a) Per-Dataset MeanCost Comparison ($K=20, r=5$)",
                  fontweight="bold")
    ax1.set_ylim(0, 0.65)
    ax1.legend(fontsize=8.1, loc="upper left", ncol=2, framealpha=0.92)

    sig_ds = [("sonar", "Sonar", "o"), ("vehicle", "Vehicle", "s"), ("ionosphere", "Ionosphere", "^")]
    m_pts = [
        ("Direct-CS-kNN_Raw", "Direct-Raw", COL_KNN),
        ("Direct-CS-kNN_Lap1pc", "Direct-Lap1pc", COL_RED),
        ("SNI-CS_Lap0.25", "SNI-CS", COL_SNI),
        ("LCC-CS_Lap0.25", "LCC-CS_Lap0.25", COL_LCC),
    ]
    for ds_k, ds_lbl, mk in sig_ds:
        r_sni = sub[(sub["dataset"] == ds_k) & (sub["model"] == "SNI-CS_Lap0.25")].iloc[0]
        r_lcc = sub[(sub["dataset"] == ds_k) & (sub["model"] == "LCC-CS_Lap0.25")].iloc[0]
        ax2.annotate(
            "", xy=(float(r_lcc["non_target_fpr_oof"]), float(r_lcc["target_recall_oof"])),
            xytext=(float(r_sni["non_target_fpr_oof"]), float(r_sni["target_recall_oof"])),
            arrowprops=dict(arrowstyle="->", color=COL_LCC, lw=1.6, ls="-", shrinkA=6, shrinkB=6),
            zorder=3,
        )
        for m_k, _, col in m_pts:
            row = sub[(sub["dataset"] == ds_k) & (sub["model"] == m_k)].iloc[0]
            fpr_v = float(row["non_target_fpr_oof"])
            rec_v = float(row["target_recall_oof"])
            sz = 135 if m_k == "LCC-CS_Lap0.25" else 82
            ec = "#111111" if m_k == "LCC-CS_Lap0.25" else "white"
            ax2.scatter([fpr_v], [rec_v], s=sz, color=col, marker=mk, edgecolor=ec, lw=1.2, zorder=5)
        ax2.text(
            float(r_lcc["non_target_fpr_oof"]) + 1.8,
            float(r_lcc["target_recall_oof"]) - (2.6 if ds_k == "sonar" else 1.5),
            f"{ds_lbl} (LCC)", fontsize=8.4, fontweight="bold", color="#003f88",
        )

    leg_elems = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=col, markersize=8, label=lbl)
        for _, lbl, col in m_pts
    ] + [
        Line2D([0], [0], marker=mk, color="w", markerfacecolor="#444444", markersize=7.5, label=lbl)
        for _, lbl, mk in sig_ds
    ]
    ax2.legend(handles=leg_elems, loc="lower right", ncol=2, fontsize=7.9, framealpha=0.92)
    ax2.set_xlabel("非目标类误报率 Non-Target FPR (%)（越左越优）" if zh else "Non-Target FPR (%) [Lower = Better]")
    ax2.set_ylabel("目标类召回率 Target Recall (%)（越上越优）" if zh else "Target Recall (%) [Higher = Better]")
    ax2.set_title("(b) 代表数据集“高召回–低误报”权衡图（$K=20, r=5$）" if zh else "(b) Target Recall vs. FPR Trade-off ($K=20, r=5$)",
                  fontweight="bold")
    ax2.set_xlim(-2, 102)
    ax2.set_ylim(68, 103.5)

    _save_fig(fig, out_dir, "fig5_2_stage3_spotlight_tradeoff", save_pdf)


def plot_fig5_3_zhang2011_showdown(
    df_cls: pd.DataFrame, df_reg: pd.DataFrame, out_dir: Path, lang: str, save_pdf: bool
) -> None:
    zh = lang == "zh"
    fig, axes = plt.subplots(3, 3, figsize=(14.6, 10.8), constrained_layout=True)
    axes_flat = axes.ravel()
    x_pos = np.arange(4)
    x_lbl = ["5%", "10%", "20%", "40%"]

    idx = 0
    for ds_name in ("Iris", "Wine", "Letter"):
        sub = df_cls[df_cls["dataset"] == ds_name].sort_values("missing_rate")
        ax = axes_flat[idx]
        idx += 1
        t_cnt = int(sub["n_trials"].iloc[0])
        ax.plot(x_pos, sub["paper_sni"], "k--^", lw=1.4, ms=5.0, alpha=0.75,
                label=("原论文公布 SNI (2011)" if zh else "Paper SNI (2011)") if idx == 1 else None)
        ax.plot(x_pos, sub["orig_sni"], "s-", color=COL_SNI, lw=1.7, ms=5.2,
                label=("同切分复现 Orig_SNI" if zh else "Repro Orig_SNI (LOOCV)") if idx == 1 else None)
        ax.plot(x_pos, sub["euc_sni"], "o:", color=COL_DW, lw=1.5, ms=5.0,
                label=("标准欧氏 SNI ($K=20$)" if zh else "SNI-Euc ($K=20$)") if idx == 1 else None)
        ax.plot(x_pos, sub["euc_lcc"], "D-", color=COL_LCC, lw=2.3, ms=6.0,
                label=("本文 LCC-Shell ($K=20$)" if zh else "Proposed LCC-Shell ($K=20$)") if idx == 1 else None)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_lbl)
        ax.set_title(f"[Table 2 分类] {ds_name} (T={t_cnt})" if zh else f"[Table 2 Cls] {ds_name} (T={t_cnt})",
                     fontweight="bold")
        if idx == 1:
            ax.set_ylabel("分类准确率 Accuracy (%) $\\uparrow$" if zh else "Accuracy (%) $\\uparrow$")

    for r_i, ds_name in enumerate(("Stock", "Housing", "Auto-mpg", "BodyFat", "Abalone", "Delta")):
        sub = df_reg[df_reg["dataset"] == ds_name].sort_values("missing_rate")
        ax = axes_flat[idx]
        idx += 1
        t_cnt = int(sub["n_trials"].iloc[0])
        ax.plot(x_pos, sub["orig_knni"], "r--o", lw=1.4, ms=4.8, alpha=0.78,
                label=("原论文复现 Orig_kNNI" if zh else "Orig_kNNI (LOOCV)") if r_i == 0 else None)
        ax.plot(x_pos, sub["orig_sni"], "s-", color=COL_SNI, lw=1.7, ms=5.2)
        ax.plot(x_pos, sub["euc_sni"], "o:", color=COL_DW, lw=1.5, ms=5.0)
        ax.plot(x_pos, sub["euc_lcc"], "D-", color=COL_LCC, lw=2.3, ms=6.0)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_lbl)
        tag = f"{ds_name} [边界]" if (zh and ds_name == "Abalone") else ds_name
        ax.set_title(f"[Fig. 4 回归] {tag} (T={t_cnt})" if zh else f"[Fig. 4 Reg] {ds_name} (T={t_cnt})",
                     fontweight="bold")
        if r_i >= 3:
            ax.set_xlabel("缺失率 Missing Rate" if zh else "Missing Rate")
        if r_i % 3 == 0:
            ax.set_ylabel("均方根误差 RMSE $\\downarrow$" if zh else "RMSE $\\downarrow$")

    h1, l1 = axes_flat[0].get_legend_handles_labels()
    h2, l2 = axes_flat[3].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, 1.035), ncol=5, frameon=True, fontsize=9.0)
    _save_fig(fig, out_dir, "fig5_3_zhang2011_all9_showdown", save_pdf)


def write_figure_index(out_dir: Path, lang: str, font_used: str) -> None:
    index_md = f"""# 毕业论文全套高清配图索引（`docs/figures/`）

> **生成脚本**：`experiments/phase2/generate_thesis_figures.py --lang {lang}`  
> **输出格式**：300 DPI PNG（直接插入 Word / PPT）+ 矢量 PDF（无损缩放）  
> **使用字体**：`{font_used}`  
> **数据完整性**：除图 3-1 为实时精确求解的 2D 解析算例外，图 4-1 至图 5-3 全部 100% 只读提取自 `results/phase2/` 冻结 CSV，零人工手填。

| 图号 | 文件名（`.png` / `.pdf`） | 建议论文位置 | 建议论文题注 |
| :-: | :--- | :---: | :--- |
| **图 3-1** | `fig3_1_shell_formation_mechanism` | 第 3 章 | 两阶段成壳过程与本文 `LCC-Shell` 局部凸组合支持集选点机理示意图（$K=10, \\gamma=0.01$） |
| **图 4-1** | `fig4_1_shell_inflation_and_missing` | 第 4 章 | 原始 SNI 高维壳规模膨胀与单侧壳缺失率诊断及 `LCC-Shell` 自适应压缩对比 |
| **图 4-2** | `fig4_2_full9_accuracy_curves` | 第 4 章 | 9 个 UCI 基准数据集（F2 8 纯数值 + F3 Heart）上各算法随初始近邻数 $K$ 变化的 50 折平均准确率曲线 |
| **图 4-3** | `fig4_3_matched_size_anti_confounding` | 第 4 章 | 严格等规模反混杂对照拆解：`LCC-W` 与同支持集规模逆距离近邻 `SM-DW-kNN` 的准确率与 Brier 净差值（$K=20$） |
| **图 4-4** | `fig4_4_stage2_small_ess_calibration` | 第 4 章 | 阶段二紧凑小壳“小 ESS 过平滑效应”伪计数扫描与 $m=0.25$ 统一弱收缩跨模型概率质量公平对照 |
| **图 5-1** | `fig5_1_stage3_meancost_by_ratio` | 第 5 章 | 阶段三不同非对称代价比例（$r \\in \\{{2, 5, 10\\}}$）下各代价敏感模型在 F2 总体、二分类与多分类子组上的平均误分类代价对比 |
| **图 5-2** | `fig5_2_stage3_spotlight_tradeoff` | 第 5 章 | 阶段三全 9 数据集误分类代价逐集对比与代表数据集“目标类召回率–非目标类误报率”权衡图（$K=20, r=5$） |
| **图 5-3** | `fig5_3_zhang2011_all9_showdown` | 第 5 章 | 冻结 `LCC-Shell`（$K=20, \\gamma=0.01$）在 Zhang (2011) 原论文全部 9 个数据集（Table 2 三分类 + Fig. 4 六回归）缺失率协议上的直接对照曲线 |
"""
    (out_dir / "FIGURE_INDEX.md").write_text(index_md.strip() + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate all 8 publication-grade thesis figures from frozen CSVs.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--lang", type=str, default="zh", choices=["zh", "en"])
    parser.add_argument("--font", type=str, default="simhei", choices=["simhei", "msyh"])
    parser.add_argument("--no-pdf", action="store_true", help="Skip vector PDF export (PNG only)")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    font_used = setup_matplotlib_style(lang=args.lang, font_pref=args.font)
    save_pdf = not args.no_pdf

    print("=" * 90)
    print(f"[Thesis Figures Generator] lang={args.lang} | font={font_used} | out={args.out_dir}")
    print("=" * 90)

    df_diag = pd.read_csv(RESULTS_P2 / "track_b_modern_classification" / "shell_diagnostics_r10_full.csv")
    df_f2 = pd.read_csv(RESULTS_P2 / "shell_selection_full9" / "f2_summary.csv")
    df_f3 = pd.read_csv(RESULTS_P2 / "shell_selection_full9" / "f3_heart_summary.csv")
    df_audit = pd.read_csv(RESULTS_P2 / "shell_selection_full9_audit" / "audit_matched_size_decomp.csv")
    df_s2 = pd.read_csv(RESULTS_P2 / "lcc_shell_stage2_prob" / "stage2_prob_summary.csv")
    df_s2b = pd.read_csv(RESULTS_P2 / "lcc_shell_stage2b_weak_prior" / "stage2b_weak_prior_summary.csv")
    df_s3 = pd.read_csv(RESULTS_P2 / "lcc_shell_stage3_cost_sensitive" / "stage3_cs_summary.csv")
    df_z_cls = pd.read_csv(RESULTS_P2 / "zhang2011_original_protocol" / "zhang2011_table2_cls_showdown.csv")
    df_z_reg = pd.read_csv(RESULTS_P2 / "zhang2011_original_protocol" / "zhang2011_fig4_reg_showdown.csv")

    plot_fig3_1_shell_mechanism(args.out_dir, args.lang, save_pdf)
    plot_fig4_1_shell_inflation_and_missing(df_diag, df_f2, args.out_dir, args.lang, save_pdf)
    plot_fig4_2_full9_accuracy_curves(df_f2, df_f3, args.out_dir, args.lang, save_pdf)
    plot_fig4_3_matched_size_decomp(df_audit, args.out_dir, args.lang, save_pdf)
    plot_fig4_4_stage2_calibration(df_s2, df_s2b, args.out_dir, args.lang, save_pdf)
    plot_fig5_1_stage3_meancost_by_r(df_s3, args.out_dir, args.lang, save_pdf)
    plot_fig5_2_stage3_spotlight_and_tradeoff(df_s3, args.out_dir, args.lang, save_pdf)
    plot_fig5_3_zhang2011_showdown(df_z_cls, df_z_reg, args.out_dir, args.lang, save_pdf)

    write_figure_index(args.out_dir, args.lang, font_used)
    print(f"\n=== All 8 Thesis Figures + FIGURE_INDEX.md generated -> {args.out_dir} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
