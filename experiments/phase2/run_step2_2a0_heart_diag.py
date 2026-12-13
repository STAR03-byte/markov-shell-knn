"""
Step 2.2A-0 (及 Step 2.2A-1 对照补充) Heart (Statlog) 细粒度诊断运行入口。

默认模式 (不加 --include-dimcap):
    运行 Step 2.2A-0，仅基于 Step 2.1 冻结基线模型 {1-NN, kNN, DW-kNN, SNI-Multi, SNI-Set}
    输出 baseline_heart_*.csv 至 results/phase2/step2_2a0_heart_diagnostics/。

对照模式 (加 --include-dimcap):
    供 Step 2.2A-1 补充 SNI-DimCap 对照诊断，输出 with_dimcap_heart_*.csv。
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sni.experiment_logger import log_experiment_run
from msni.datasets import load_verified_dataset
from msni.dimcap import DEFAULT_SHELL_TOL
from msni.heart_diagnostics import POOLED_STAT_NOTE, run_heart_diagnostics
from msni.splits import load_verified_splits


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _fmt_ms(mean_v: float, std_v: float, scale: float = 100.0, digits: int = 2) -> str:
    if mean_v != mean_v:  # NaN
        return "NaN"
    return f"{mean_v * scale:.{digits}f}±{std_v * scale:.{digits}f}"


def _print_summary(tables: Dict[str, List[Dict[str, Any]]], k_values: List[int]) -> None:
    print("\n" + "=" * 96)
    print("1) 预测一致率与错误样本重合率 (主口径: 10 次重复 Mean±Std, %; 括号内为 2700 描述性池化值)")
    print("=" * 96)
    print(
        f"{'K':>3s} | {'Ref vs Target':<22s} | {'Agree%':<14s} | "
        f"{'ErrJaccard%':<14s} | {'Cov(T|R)%':<14s} | {'Cov(R|T)%':<14s} | {'BothW/RefO/TgtO (2700)'}"
    )
    for r in tables["agreement_error_overlap"]:
        pair = f"{r['ref_model']} vs {r['target_model']}"
        print(
            f"{r['K']:3d} | {pair:<22s} | "
            f"{_fmt_ms(r['pred_agreement_mean'], r['pred_agreement_std']):<14s} | "
            f"{_fmt_ms(r['err_jaccard_mean'], r['err_jaccard_std']):<14s} | "
            f"{_fmt_ms(r['err_cov_target_by_ref_mean'], r['err_cov_target_by_ref_std']):<14s} | "
            f"{_fmt_ms(r['err_cov_ref_by_target_mean'], r['err_cov_ref_by_target_std']):<14s} | "
            f"{r['pooled_both_wrong']}/{r['pooled_ref_only_wrong']}/{r['pooled_target_only_wrong']}"
        )

    print("\n" + "=" * 96)
    print("2) 连续 vs 离散特征组零差值候选比例 & 实际双槽命中率 (10 次重复 Mean±Std, %)")
    print("=" * 96)
    print(
        f"{'K':>3s} | {'Group':<12s} | {'Cols':>4s} | {'CandZero%':<15s} | "
        f"{'DimHasZero%':<15s} | {'DoubleSlotHit%':<15s}"
    )
    for r in tables["feature_group_zero_diff"]:
        print(
            f"{r['K']:3d} | {r['feature_group']:<12s} | {r['n_features']:4d} | "
            f"{_fmt_ms(r['cand_zero_diff_rate_mean'], r['cand_zero_diff_rate_std']):<15s} | "
            f"{_fmt_ms(r['dim_has_zero_diff_rate_mean'], r['dim_has_zero_diff_rate_std']):<15s} | "
            f"{_fmt_ms(r['double_slot_hit_rate_mean'], r['double_slot_hit_rate_std']):<15s}"
        )

    print("\n" + "=" * 96)
    print("3) Heart 全部 13 列逐特征双槽命中率 / 零差值候选比例 (10 次重复均值, %)")
    print("=" * 96)
    feat_by_idx: Dict[int, Dict[int, Dict[str, Any]]] = {}
    for r in tables["per_feature_zero_diff"]:
        feat_by_idx.setdefault(int(r["feature_idx"]), {})[int(r["K"])] = r
    k_hdr = " | ".join(f"K={k:2d}(Cand0/Dbl)" for k in k_values)
    print(f"{'Idx':>3s} | {'Feature':<36s} | {'Type':<17s} | {k_hdr}")
    for f_idx in sorted(feat_by_idx.keys()):
        sample_row = feat_by_idx[f_idx][k_values[0]]
        cells = []
        for k in k_values:
            rk = feat_by_idx[f_idx][k]
            cells.append(
                f"{100*rk['cand_zero_diff_rate_mean']:5.1f}/{100*rk['double_slot_hit_rate_mean']:5.1f}"
            )
        print(
            f"{f_idx:3d} | {sample_row['feature_name'][:36]:<36s} | "
            f"{sample_row['feature_raw_type']:<17s} | " + " | ".join(f"{c:^15s}" for c in cells)
        )

    print("\n" + "=" * 96)
    print("4) 逐样本最大票权占比分布 (非空壳, %) & 壳组成结构 (10 次重复 Mean±Std)")
    print("=" * 96)
    print(
        f"{'K':>3s} | {'Algo':<10s} | {'Emp%':>5s} | {'Mean%':<12s} | {'Med%':<12s} | "
        f"{'P90%':<12s} | {'>50%':<12s} | {'>75%':<12s} | {'Top1NN%':<12s} | "
        f"{'|S|/K':<10s} | {'ClsN':<9s} | {'Pure%':<11s}"
    )
    for r in tables["vote_share_and_shell_comp"]:
        print(
            f"{r['K']:3d} | {r['algo']:<10s} | {r['empty_shell_pct_mean']:5.2f} | "
            f"{_fmt_ms(r['max_vote_share_mean_mean'], r['max_vote_share_mean_std']):<12s} | "
            f"{_fmt_ms(r['max_vote_share_median_mean'], r['max_vote_share_median_std']):<12s} | "
            f"{_fmt_ms(r['max_vote_share_p90_mean'], r['max_vote_share_p90_std']):<12s} | "
            f"{_fmt_ms(r['max_vote_share_pct_gt_50_mean'], r['max_vote_share_pct_gt_50_std']):<12s} | "
            f"{_fmt_ms(r['max_vote_share_pct_gt_75_mean'], r['max_vote_share_pct_gt_75_std']):<12s} | "
            f"{_fmt_ms(r['top_voter_is_1nn_pct_mean'], r['top_voter_is_1nn_pct_std'], scale=1.0):<12s} | "
            f"{_fmt_ms(r['shell_to_k_ratio_mean'], r['shell_to_k_ratio_std'], scale=1.0, digits=3):<10s} | "
            f"{_fmt_ms(r['shell_n_classes_mean'], r['shell_n_classes_std'], scale=1.0, digits=3):<9s} | "
            f"{_fmt_ms(r['pure_shell_ratio_mean'], r['pure_shell_ratio_std']):<11s}"
        )

    print("\n" + "=" * 96)
    print("5) 预测类别分布、逐类 Precision / Recall / F1 与混淆矩阵 (10 次重复 Mean±Std)")
    print("=" * 96)
    cm_map = {(r["K"], r["algo"]): r for r in tables["confusion_matrices"]}
    print(
        f"{'K':>3s} | {'Algo':<10s} | {'Acc%':<12s} | {'MacF1%':<12s} | "
        f"{'Pred1%':<11s} | {'C0 P/R/F1':<19s} | {'C1 P/R/F1':<19s} | {'TN/FP/FN/TP (2700)'}"
    )
    for r in tables["per_class_metrics"]:
        cm = cm_map[(r["K"], r["algo"])]
        c0_str = (
            f"{100*r['cls0_precision_mean']:.1f}/{100*r['cls0_recall_mean']:.1f}/{100*r['cls0_f1_mean']:.1f}"
        )
        c1_str = (
            f"{100*r['cls1_precision_mean']:.1f}/{100*r['cls1_recall_mean']:.1f}/{100*r['cls1_f1_mean']:.1f}"
        )
        cm_str = f"{cm['pooled_tn']}/{cm['pooled_fp']}/{cm['pooled_fn']}/{cm['pooled_tp']}"
        print(
            f"{r['K']:3d} | {r['algo']:<10s} | "
            f"{_fmt_ms(r['acc_pct_mean'], r['acc_pct_std'], scale=1.0):<12s} | "
            f"{_fmt_ms(r['macro_f1_pct_mean'], r['macro_f1_pct_std'], scale=1.0):<12s} | "
            f"{_fmt_ms(r['pred_cls1_ratio_mean'], r['pred_cls1_ratio_std']):<11s} | "
            f"{c0_str:<19s} | {c1_str:<19s} | {cm_str}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2.2A-0/A-1 Heart Fine-Grained Diagnostics")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "phase2")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "phase2" / "step2_2a0_heart_diagnostics",
    )
    parser.add_argument("--k-values", type=int, nargs="+", default=[5, 10, 20, 30])
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--tol", type=float, default=DEFAULT_SHELL_TOL)
    parser.add_argument(
        "--include-dimcap",
        action="store_true",
        help="Include SNI-DimCap comparison rows (Step 2.2A-1 mode).",
    )
    parser.add_argument("--log", action="store_true", help="将结果追加到 docs/auto_run_log.md")
    parser.add_argument("--note", type=str, default="", help="本次实验备注")
    args = parser.parse_args()

    t0 = time.perf_counter()
    ds = load_verified_dataset("heart", args.data_dir)
    _, split_meta = load_verified_splits("heart", args.data_dir)

    tables = run_heart_diagnostics(
        phase2_data_dir=args.data_dir,
        k_values=args.k_values,
        repeats_limit=args.repeats,
        tol=args.tol,
        include_dimcap=args.include_dimcap,
    )

    prefix = "with_dimcap_" if args.include_dimcap else "baseline_"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for tbl_name, rows in tables.items():
        _write_csv(args.output_dir / f"{prefix}heart_{tbl_name}.csv", rows)

    elapsed = time.perf_counter() - t0
    meta = {
        "stage": "step2_2a1_heart_with_dimcap" if args.include_dimcap else "step2_2a0_heart_baseline",
        "include_dimcap": bool(args.include_dimcap),
        "tol": float(args.tol),
        "k_values": list(args.k_values),
        "repeats_limit": args.repeats,
        "dataset_sha256": ds.metadata.get("file_sha256", ""),
        "split_sha256": split_meta.get("file_sha256", split_meta.get("sha256", ""))
        if isinstance(split_meta, dict)
        else "",
        "pooled_stat_note": POOLED_STAT_NOTE,
        "elapsed_sec": round(elapsed, 3),
    }
    (args.output_dir / f"{prefix}heart_diag_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    _print_summary(tables, args.k_values)
    print(f"\n[DONE] Saved 6 CSV tables + meta JSON ({prefix}*) to {args.output_dir} in {elapsed:.2f}s.")
    if args.log:
        tbl_cls = {
            "subtitle": f"Heart 诊断 ({prefix.rstrip('_')}) 分类表现 (10 次重复 Mean±Std)",
            "headers": ["K", "Algo", "Acc(%)", "Macro-F1(%)", "Pred1(%)"],
            "rows": [
                [r["K"], r["algo"], f"{r['acc_pct_mean']:.2f}±{r['acc_pct_std']:.2f}",
                 f"{r['macro_f1_pct_mean']:.2f}±{r['macro_f1_pct_std']:.2f}",
                 f"{100*r['pred_cls1_ratio_mean']:.2f}"]
                for r in tables["per_class_metrics"]
            ],
        }
        p_log = log_experiment_run(
            repo_root=ROOT,
            title=f"Heart 细粒度诊断 ({prefix.rstrip('_')})",
            script_name="experiments/phase2/run_step2_2a0_heart_diag.py",
            config={"K": args.k_values, "repeats": args.repeats, "tol": args.tol, "include_dimcap": args.include_dimcap},
            tables=[tbl_cls],
            note=args.note,
        )
        print(f"[自动记录完成] {p_log}")


if __name__ == "__main__":
    main()