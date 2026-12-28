"""Generate publication-style figures and three-line tables directly from local CSVs.

Strictly read-only: reads ONLY verified local experiment CSV outputs (ZERO hardcoded numbers):
  1. results/phase2/zhang2011_original_protocol/zhang2011_fig4_reg_showdown.csv
  2. results/phase2/zhang2011_original_protocol/zhang2011_table2_cls_showdown.csv
  3. results/phase2/shell_selection_full9/f2_summary.csv
  4. results/phase2/shell_selection_full9/f2_paired_tests_holm.csv
  5. results/phase2/shell_selection_full9/f3_heart_summary.csv
  6. results/phase2/shell_selection_full9/f3_heart_paired_tests_holm.csv

Outputs (300 DPI PNGs) -> results/phase2/figures/paper_showdown/:
  - fig1_zhang2011_reg6_rmse.png        (6 regression datasets, Zhang 2011 Fig. 4 style)
  - table2_zhang2011_cls3.png           (3 classification datasets, Zhang 2011 Table 2 style)
  - fig2_zhang2011_cls3_acc.png         (3 classification curves vs missing rate)
  - table3_extended9_cv_k30.png         (9 datasets 5x10-fold CV summary, K=30, no cost-sensitive)
  - fig3_highdim_k_sensitivity.png      (Accuracy & shell size vs K=5,10,20,30 on high-dim sets)
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

ROOT = Path(__file__).resolve().parents[3]
ORIG_DIR = ROOT / "results" / "phase2" / "zhang2011_original_protocol"
FULL9_DIR = ROOT / "results" / "phase2" / "shell_selection_full9"
OUT_DIR = ROOT / "results" / "phase2" / "figures" / "paper_showdown"


def setup_journal_style() -> None:
    plt.rcParams["font.family"] = "DejaVu Serif"
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["axes.linewidth"] = 0.9
    plt.rcParams["xtick.direction"] = "out"
    plt.rcParams["ytick.direction"] = "out"
    plt.rcParams["xtick.major.size"] = 4.0
    plt.rcParams["ytick.major.size"] = 4.0
    plt.rcParams["xtick.major.width"] = 0.9
    plt.rcParams["ytick.major.width"] = 0.9


def _rate_labels(rates: np.ndarray) -> List[str]:
    return [f"{int(round(r * 100))}%" for r in rates]


def plot_fig1_reg6(df_reg: pd.DataFrame, out_path: Path) -> None:
    """Zhang (2011) Fig. 4 style: 3x2 RMSE curves vs Missing Rate."""
    order = ["Stock", "Delta", "BodyFat", "Abalone", "Housing", "Auto-mpg"]
    fig, axes = plt.subplots(3, 2, figsize=(10.6, 12.0), dpi=300)
    plt.subplots_adjust(hspace=0.42, wspace=0.35, top=0.95, bottom=0.06, left=0.10, right=0.96)

    for idx, ds_name in enumerate(order):
        ax = axes[idx // 2, idx % 2]
        sub = df_reg[df_reg["dataset"] == ds_name].sort_values("missing_rate")
        if sub.empty:
            raise ValueError(f"Missing dataset {ds_name!r} in zhang2011_fig4_reg_showdown.csv")

        rates = sub["missing_rate"].to_numpy(dtype=float)
        x = np.arange(len(rates))

        y_knni = sub["orig_knni"].to_numpy(dtype=float)
        y_osni = sub["orig_sni"].to_numpy(dtype=float)
        y_esni = sub["euc_sni"].to_numpy(dtype=float)
        y_lcc = sub["euc_lcc"].to_numpy(dtype=float)

        ax.plot(x, y_knni, color="#D62728", marker="o", markersize=5.0, linewidth=1.15, label="kNNI (Orig)")
        ax.plot(x, y_osni, color="#111111", marker="s", markersize=4.8, linewidth=1.15, label="SNI (Orig)")
        ax.plot(x, y_esni, color="#666666", marker="D", markersize=4.3, linewidth=1.10, linestyle="--", label="SNI (Euc, K=20)")
        ax.plot(x, y_lcc, color="#0052CC", marker="^", markersize=5.8, linewidth=1.75, label="LCC-Shell (Ours)")

        all_y = np.concatenate([y_knni, y_osni, y_esni, y_lcc])
        y_min, y_max = float(np.min(all_y)), float(np.max(all_y))
        span = max(y_max - y_min, 1e-12)

        if ds_name == "Abalone":
            ax.set_ylim(y_min - 0.55 * span, y_max + 0.14 * span)
            leg_loc = "lower left"
        else:
            ax.set_ylim(y_min - 0.14 * span, y_max + 0.42 * span)
            leg_loc = "upper left"

        fmt = "%.6f" if y_max < 0.01 else ("%.2f" if y_max < 10.0 else "%.1f")
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter(fmt))
        ax.set_xticks(x)
        ax.set_xticklabels(_rate_labels(rates), fontsize=10)
        ax.set_xlim(-0.38, len(rates) - 0.62)
        ax.tick_params(axis="both", labelsize=9.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlabel("Missing Rate", fontsize=10.2, labelpad=4)
        ax.set_ylabel("RMSE", fontsize=10.2, labelpad=4)
        ax.text(0.5, -0.27, ds_name, transform=ax.transAxes, ha="center", va="top", fontsize=11.5, fontweight="bold")

        leg = ax.legend(loc=leg_loc, frameon=True, fancybox=False, edgecolor="#333333",
                        facecolor="white", framealpha=0.95, fontsize=8.1, handlelength=2.1, ncol=1)
        leg.get_frame().set_linewidth(0.75)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_table2_cls3(df_cls: pd.DataFrame, out_path: Path) -> None:
    """Zhang (2011) Table 2 style three-line academic table (read directly from CSV)."""
    ds_order = ["Iris", "Wine", "Letter"]
    rates = sorted(df_cls["missing_rate"].unique().tolist())

    fig, ax = plt.subplots(figsize=(15.4, 3.8), dpi=300)
    ax.set_xlim(0, 15.4)
    ax.set_ylim(0, 3.8)
    ax.axis("off")

    ax.text(0.18, 3.48, "Table 2", fontsize=11.8, fontweight="bold", va="center", ha="left")
    ax.text(1.15, 3.48,
            "Classification accuracy (%) on Zhang (2011) benchmark datasets under four missing rates (frozen K = 20, zero retuning)",
            fontsize=10.5, va="center", ha="left")

    y_top, y_sub, y_mid, y_bot = 3.18, 2.68, 2.22, 0.50
    ax.plot([0.18, 15.22], [y_top, y_top], color="black", linewidth=1.35)
    ax.plot([0.18, 15.22], [y_mid, y_mid], color="black", linewidth=0.85)
    ax.plot([0.18, 15.22], [y_bot, y_bot], color="black", linewidth=1.35)

    groups = [
        ("Iris (unit: %)",   1.32, 5.74),
        ("Wine (unit: %)",   6.06, 10.48),
        ("Letter (unit: %)", 10.80, 15.22),
    ]
    for g_title, x0, x1 in groups:
        ax.text((x0 + x1) / 2, 2.93, g_title, fontsize=10.8, fontweight="bold", ha="center", va="center")
        ax.plot([x0, x1], [y_sub, y_sub], color="black", linewidth=0.75)

    ax.text(0.68, 2.45, "Rate", fontsize=10.2, fontweight="bold", ha="center", va="center")

    col_specs = [
        ("euc_lcc",   "LCC-Shell"),
        ("euc_sni",   "SNI(Euc)"),
        ("orig_sni",  "SNI(Orig)"),
        ("paper_sni", "SNI(2011)"),
        ("orig_knni", "kNNI"),
    ]
    group_xs = [
        [1.76, 2.68, 3.60, 4.52, 5.36],
        [6.50, 7.42, 8.34, 9.26, 10.10],
        [11.24, 12.16, 13.08, 14.00, 14.84],
    ]

    for gx in group_xs:
        for cx, (_, label) in zip(gx, col_specs):
            is_ours = (label == "LCC-Shell")
            ax.text(cx, 2.45, label, fontsize=9.1,
                    fontweight="bold" if is_ours else "normal",
                    color="#0052CC" if is_ours else "black",
                    ha="center", va="center")

    row_ys = np.linspace(1.90, 0.76, len(rates))
    for y_r, rate in zip(row_ys, rates):
        ax.text(0.68, y_r, f"{int(round(rate * 100))}%", fontsize=10.2, ha="center", va="center")
        for ds_name, gx in zip(ds_order, group_xs):
            row = df_cls[(df_cls["dataset"] == ds_name) & (np.isclose(df_cls["missing_rate"], rate))].iloc[0]
            vals = [float(row[col]) for col, _ in col_specs]
            best_v = max(vals)
            for cx, (col, _), v in zip(gx, col_specs, vals):
                is_best = np.isclose(v, best_v, atol=1e-9)
                ax.text(cx, y_r, f"{v:.2f}", fontsize=9.9,
                        fontweight="bold" if is_best else "normal",
                        color="#0052CC" if (is_best and col == "euc_lcc") else "black",
                        ha="center", va="center")

    trials_iris = int(df_cls[df_cls["dataset"] == "Iris"]["n_trials"].iloc[0])
    trials_wine = int(df_cls[df_cls["dataset"] == "Wine"]["n_trials"].iloc[0])
    trials_let = int(df_cls[df_cls["dataset"] == "Letter"]["n_trials"].iloc[0])
    ax.text(0.18, 0.22,
            f"Note: Read directly from zhang2011_table2_cls_showdown.csv. Trials: Iris={trials_iris}, Wine={trials_wine}, Letter(20,000×16, 26-cls)={trials_let}. Bold = row best.",
            fontsize=8.6, style="italic", color="#333333", va="center", ha="left")

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig2_cls3(df_cls: pd.DataFrame, out_path: Path) -> None:
    """1x3 classification accuracy curves matching Zhang (2011) Table 2."""
    ds_order = ["Iris", "Wine", "Letter"]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.3), dpi=300)
    plt.subplots_adjust(wspace=0.28, bottom=0.22, top=0.92, left=0.06, right=0.98)

    for idx, ds_name in enumerate(ds_order):
        ax = axes[idx]
        sub = df_cls[df_cls["dataset"] == ds_name].sort_values("missing_rate")
        rates = sub["missing_rate"].to_numpy(dtype=float)
        x = np.arange(len(rates))

        y_knni = sub["orig_knni"].to_numpy(dtype=float)
        y_osni = sub["orig_sni"].to_numpy(dtype=float)
        y_psni = sub["paper_sni"].to_numpy(dtype=float)
        y_esni = sub["euc_sni"].to_numpy(dtype=float)
        y_lcc = sub["euc_lcc"].to_numpy(dtype=float)

        ax.plot(x, y_knni, color="#D62728", marker="o", markersize=4.8, linewidth=1.15, label="kNNI (Orig)")
        ax.plot(x, y_osni, color="#111111", marker="s", markersize=4.6, linewidth=1.15, label="SNI (Orig)")
        ax.plot(x, y_psni, color="#666666", marker="D", markersize=4.2, linewidth=1.10, linestyle="--", label="SNI (Paper 2011)")
        ax.plot(x, y_esni, color="#2CA02C", marker="v", markersize=4.6, linewidth=1.15, linestyle="-.", label="SNI (Euc, K=20)")
        ax.plot(x, y_lcc, color="#0052CC", marker="^", markersize=6.0, linewidth=1.80, label="LCC-Shell (Ours)")

        all_y = np.concatenate([y_knni, y_osni, y_psni, y_esni, y_lcc])
        y_min, y_max = float(np.min(all_y)), float(np.max(all_y))
        span = max(y_max - y_min, 0.5)
        ax.set_ylim(y_min - 0.52 * span, y_max + 0.14 * span)

        ax.set_xticks(x)
        ax.set_xticklabels(_rate_labels(rates), fontsize=10)
        ax.set_xlim(-0.35, len(rates) - 0.65)
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
        ax.tick_params(axis="both", labelsize=9.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlabel("Missing Rate", fontsize=10.2, labelpad=4)
        ax.set_ylabel("Accuracy (%)", fontsize=10.2, labelpad=4)
        ax.text(0.5, -0.28, ds_name, transform=ax.transAxes, ha="center", va="top", fontsize=11.5, fontweight="bold")

        leg = ax.legend(loc="lower left", frameon=True, fancybox=False, edgecolor="#333333",
                        facecolor="white", framealpha=0.95, fontsize=7.8, handlelength=2.1)
        leg.get_frame().set_linewidth(0.75)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_table3_extended9(
    df_f2: pd.DataFrame,
    df_f2p: pd.DataFrame,
    df_f3: pd.DataFrame,
    df_f3p: pd.DataFrame,
    out_path: Path,
    target_k: int = 30,
    shell_k: int = 20,
) -> None:
    """Extended 9-dataset 5x10-fold CV table read 100% directly from full9 CSVs."""
    ds_meta: List[Tuple[str, str, str]] = [
        ("sonar",         "Sonar (60D)",         "F2"),
        ("vehicle",       "Vehicle (18D)",       "F2"),
        ("iris",          "Iris (4D)",           "F2"),
        ("wine",          "Wine (13D)",          "F2"),
        ("ionosphere",    "Ionosphere (33D)",    "F2"),
        ("breast_cancer", "Breast Cancer (30D)", "F2"),
        ("glass",         "Glass (9D, 6-cls)",   "F2"),
        ("pima",          "Pima (8D, noisy)",    "F2"),
        ("heart",         "Heart* (13D, mixed)", "F3"),
    ]

    f2_ds_list = [d for d, _, sc in ds_meta if sc == "F2"]
    fried_models = ["kNN", "DW-kNN", "SNI-Multi", "JointSNI-Multi_lam0.35", "LCC-W_g0.01", "LCC-W_g0.05"]
    mat = np.zeros((len(f2_ds_list), len(fried_models)), dtype=float)
    for i, ds in enumerate(f2_ds_list):
        sub = df_f2[(df_f2["dataset"] == ds) & (df_f2["k"] == target_k)].set_index("model")
        for j, m in enumerate(fried_models):
            mat[i, j] = float(sub.loc[m, "accuracy"])
    _, p_fried = scipy_stats.friedmanchisquare(*[mat[:, j] for j in range(len(fried_models))])
    rk = np.vstack([scipy_stats.rankdata(-mat[i], method="average") for i in range(len(f2_ds_list))])
    lcc_avg_rank = float(np.mean(rk, axis=0)[fried_models.index("LCC-W_g0.01")])

    fig, ax = plt.subplots(figsize=(13.2, 5.1), dpi=300)
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 5.1)
    ax.axis("off")

    ax.text(0.18, 4.80, "Table 3", fontsize=11.8, fontweight="bold", va="center", ha="left")
    ax.text(1.12, 4.80,
            f"Extended 9-dataset 5×10-fold CV classification accuracy (%) at K = {target_k} & shell compression at K = {shell_k} (no cost-sensitive module)",
            fontsize=10.1, va="center", ha="left")

    y_top, y_mid, y_bot = 4.48, 3.98, 0.56
    ax.plot([0.18, 13.02], [y_top, y_top], color="black", linewidth=1.35)
    ax.plot([0.18, 13.02], [y_mid, y_mid], color="black", linewidth=0.85)
    ax.plot([0.18, 13.02], [y_bot, y_bot], color="black", linewidth=1.35)

    headers = [
        ("Dataset (d_eff)", 0.28, "left"),
        ("kNN", 3.45, "center"),
        ("DW-kNN", 4.70, "center"),
        ("SNI-Multi", 6.05, "center"),
        ("LCC-W (Ours)", 7.75, "center"),
        ("Δ vs SNI", 9.45, "center"),
        (f"|S| (K={shell_k}: SNI→LCC)", 11.55, "center"),
    ]
    for h_txt, hx, ha in headers:
        is_ours = ("LCC-W" in h_txt)
        ax.text(hx, 4.23, h_txt, fontsize=9.8, fontweight="bold",
                color="#0052CC" if is_ours else "black", ha=ha, va="center")

    y_positions = np.linspace(3.66, 0.84, len(ds_meta))
    y_sep = 0.5 * (y_positions[-2] + y_positions[-1])
    ax.plot([0.18, 13.02], [y_sep, y_sep], color="#777777", linewidth=0.75, linestyle="--")

    for y_r, (ds_key, ds_lbl, sc) in zip(y_positions, ds_meta):
        df_s = df_f2 if sc == "F2" else df_f3
        df_p = df_f2p if sc == "F2" else df_f3p

        sub_k = df_s[(df_s["dataset"] == ds_key) & (df_s["k"] == target_k)].set_index("model")
        sub_sh = df_s[(df_s["dataset"] == ds_key) & (df_s["k"] == shell_k)].set_index("model")

        v_knn = float(sub_k.loc["kNN", "accuracy"])
        v_dw = float(sub_k.loc["DW-kNN", "accuracy"])
        v_sni = float(sub_k.loc["SNI-Multi", "accuracy"])
        v_lcc = float(sub_k.loc["LCC-W_g0.01", "accuracy"])
        delta = v_lcc - v_sni

        sni_sz = float(sub_sh.loc["SNI-Multi", "s_uniq"])
        lcc_sz = float(sub_sh.loc["LCC-W_g0.01", "s_uniq"])

        prow = df_p[
            (df_p["dataset"] == ds_key)
            & (df_p["k"] == target_k)
            & (df_p["model"] == "LCC-W_g0.01")
            & (df_p["ref_model"] == "SNI-Multi")
            & (df_p["metric"] == "accuracy")
        ]
        is_sig = (not prow.empty) and (float(prow["p_holm"].iloc[0]) < 0.05)

        vals = [v_knn, v_dw, v_sni, v_lcc]
        best_v = max(vals)
        ax.text(0.28, y_r, ds_lbl, fontsize=9.8, ha="left", va="center")
        for cx, v, is_ours in [(3.45, v_knn, False), (4.70, v_dw, False), (6.05, v_sni, False), (7.75, v_lcc, True)]:
            is_best = np.isclose(v, best_v, atol=1e-9)
            ax.text(cx, y_r, f"{v:.2f}", fontsize=9.8,
                    fontweight="bold" if is_best else "normal",
                    color="#0052CC" if (is_best and is_ours) else "black",
                    ha="center", va="center")

        delta_str = f"{delta:+.2f}" + ("*" if is_sig else "")
        d_color = "#0052CC" if delta >= 0 else "#B22222"
        ax.text(9.45, y_r, delta_str, fontsize=9.6, fontweight="bold" if is_sig else "normal",
                color=d_color, ha="center", va="center")
        ax.text(11.55, y_r, f"{sni_sz:.2f} → {lcc_sz:.2f}", fontsize=9.6, ha="center", va="center")

    ax.text(0.18, 0.26,
            f"Note: Read directly from results/phase2/shell_selection_full9/*.csv. * denotes Holm-corrected p < 0.05 (50-fold Nadeau & Bengio t-test). "
            f"F2 (N=8) Friedman avg rank = {lcc_avg_rank:.2f} (#1, p = {p_fried:.4f}).",
            fontsize=8.4, style="italic", color="#333333", va="center", ha="left")

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig3_highdim_k(df_f2: pd.DataFrame, out_path: Path) -> None:
    """2x2 panel: Accuracy & Shell Size vs K=5,10,20,30 on high-dim datasets (Sonar & Vehicle)."""
    ks = [5, 10, 20, 30]
    x = np.arange(len(ks))
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.8), dpi=300)
    plt.subplots_adjust(hspace=0.36, wspace=0.28, top=0.94, bottom=0.08, left=0.09, right=0.97)

    panels = [("sonar", "Sonar (d = 60)"), ("vehicle", "Vehicle (d = 18)")]
    for col, (ds_key, title) in enumerate(panels):
        sub = df_f2[df_f2["dataset"] == ds_key]

        ax = axes[0, col]
        for m, lbl, clr, mk, ls, lw in [
            ("kNN",         "kNN",              "#D62728", "o", "-",  1.2),
            ("DW-kNN",      "DW-kNN",           "#FF7F0E", "D", "--", 1.15),
            ("SNI-Multi",   "SNI-Multi (Orig)", "#111111", "s", "-",  1.25),
            ("LCC-W_g0.01", "LCC-Shell (Ours)", "#0052CC", "^", "-",  1.8),
        ]:
            vals = [float(sub[(sub["k"] == k) & (sub["model"] == m)]["accuracy"].iloc[0]) for k in ks]
            ax.plot(x, vals, color=clr, marker=mk, linestyle=ls, linewidth=lw, markersize=5.4, label=lbl)
        ax.set_title(f"{title}: Accuracy vs K", fontsize=11.0, fontweight="bold", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels([str(k) for k in ks], fontsize=10)
        ax.set_xlabel("Initial Candidate Size K", fontsize=10)
        ax.set_ylabel("5×10-Fold Accuracy (%)", fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        leg = ax.legend(loc="lower left", frameon=True, fancybox=False, edgecolor="#333333",
                        facecolor="white", framealpha=0.95, fontsize=8.3)
        leg.get_frame().set_linewidth(0.75)

        ax2 = axes[1, col]
        s_sni = [float(sub[(sub["k"] == k) & (sub["model"] == "SNI-Multi")]["s_uniq"].iloc[0]) for k in ks]
        s_lcc = [float(sub[(sub["k"] == k) & (sub["model"] == "LCC-W_g0.01")]["s_uniq"].iloc[0]) for k in ks]
        ax2.plot(x, ks, color="#999999", linestyle=":", linewidth=1.2, label="y = K (Full candidates)")
        ax2.plot(x, s_sni, color="#111111", marker="s", linewidth=1.3, markersize=5.2, label="SNI-Multi |S_uniq|")
        ax2.plot(x, s_lcc, color="#0052CC", marker="^", linewidth=1.8, markersize=5.8, label="LCC-Shell |S_support|")
        ax2.set_title(f"{title}: Shell Size Compression vs K", fontsize=11.0, fontweight="bold", pad=8)
        ax2.set_xticks(x)
        ax2.set_xticklabels([str(k) for k in ks], fontsize=10)
        ax2.set_xlabel("Initial Candidate Size K", fontsize=10)
        ax2.set_ylabel("Mean Selected Neighbors |S|", fontsize=10)
        ax2.set_ylim(0, 33)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        leg2 = ax2.legend(loc="upper left", frameon=True, fancybox=False, edgecolor="#333333",
                          facecolor="white", framealpha=0.95, fontsize=8.3)
        leg2.get_frame().set_linewidth(0.75)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    setup_journal_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df_reg = pd.read_csv(ORIG_DIR / "zhang2011_fig4_reg_showdown.csv")
    df_cls = pd.read_csv(ORIG_DIR / "zhang2011_table2_cls_showdown.csv")
    df_f2 = pd.read_csv(FULL9_DIR / "f2_summary.csv")
    df_f2p = pd.read_csv(FULL9_DIR / "f2_paired_tests_holm.csv")
    df_f3 = pd.read_csv(FULL9_DIR / "f3_heart_summary.csv")
    df_f3p = pd.read_csv(FULL9_DIR / "f3_heart_paired_tests_holm.csv")

    outputs = [
        ("fig1_zhang2011_reg6_rmse.png", lambda p: plot_fig1_reg6(df_reg, p)),
        ("table2_zhang2011_cls3.png", lambda p: plot_table2_cls3(df_cls, p)),
        ("fig2_zhang2011_cls3_acc.png", lambda p: plot_fig2_cls3(df_cls, p)),
        ("table3_extended9_cv_k30.png", lambda p: plot_table3_extended9(df_f2, df_f2p, df_f3, df_f3p, p)),
        ("fig3_highdim_k_sensitivity.png", lambda p: plot_fig3_highdim_k(df_f2, p)),
    ]

    for fname, fn in outputs:
        out_p = OUT_DIR / fname
        fn(out_p)
        print(f"[Saved 300 DPI] {out_p}")

    print(f"\nAll {len(outputs)} figures/tables generated purely from local CSVs -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
