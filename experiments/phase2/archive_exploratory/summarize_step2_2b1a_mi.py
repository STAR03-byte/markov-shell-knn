"""Step 2.2B-1A (v0.3 Final): Read-Only Panoramic Audit & Objective Verdict Script.

Reads all 10 output files produced by experiments/phase2/run_step2_2b1a_mi.py
under results/phase2/step2_2b1a_mi/ without re-running any experiment, and prints:
  [Audit 1] 10/10 artifact integrity & software environment versions
  [Audit 2] Feature-level MI stability, concentration, k_MI=3 vs 5, per-class k_effective & jitter check
  [Audit 3] 7-model 10-repeat OOF summary (Accuracy, Macro-F1, Brier, Log-Loss)
  [Audit 4] 4 metrics x 4 independent Holm families (m=32/32/32/96) + p_holm_all192 + PermMI attribution & empirical position
  [Audit 5] Voting dynamics (ESS_0 -> ESS_1 / ESS_1_nonfallback, MaxVoteShare, Flip/Fix/Break, fallback & PermMI 4-state rates)
  [Audit 6] k_MI=5 sensitivity direction consistency & auxiliary Friedman-Holm rankings (n_datasets=8)
  [Audit 7] Pre-specified objective rule-based verdict (v0.3 Final Section 5.4)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from msni import stats


EXPECTED_10_FILES: Tuple[str, ...] = (
    "mi_per_fold_raw.csv",
    "mi_feature_stability_summary.csv",
    "f2_folds_r10_full.csv",
    "f2_oof_repeats_r10_full.csv",
    "f2_summary_r10_full.csv",
    "f2_random_draws_detail.csv",
    "f2_paired_tests_primary_and_controls.csv",
    "f2_voting_diagnostics.csv",
    "f2_sensitivity_kmi5.csv",
    "run_meta.json",
)

ALL_7_MODELS: Tuple[str, ...] = (
    "kNN",
    "DW-kNN",
    "SNI-Multi",
    "SNI-Set",
    "SNI-Multi-MI",
    "SNI-Multi-PermMI",
    "SNI-Multi-RandW",
)

METRIC_SPECS: Tuple[Tuple[str, bool], ...] = (
    ("accuracy", True),
    ("macro_f1", True),
    ("brier", False),
    ("log_loss", False),
)

FAMILY_ORDER: Tuple[str, ...] = (
    "F2-Primary-vs-Multi",
    "F2-Dependency-vs-PermMI",
    "F2-Control-vs-RandW",
    "F2-Aux-vs-External",
)


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _f(val: Any) -> float:
    if val is None or val == "":
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def _b(val: Any) -> bool:
    return str(val).strip().lower() in ("true", "1", "yes")


def _fmt(val: float, digits: int = 4, signed: bool = False) -> str:
    if np.isnan(val):
        return "NaN"
    return f"{val:+.{digits}f}" if signed else f"{val:.{digits}f}"


def _section(title: str) -> None:
    print("\n" + "=" * 104)
    print(title)
    print("=" * 104)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-Only Panoramic Audit for Step 2.2B-1A (v0.3 Final)"
    )
    parser.add_argument(
        "--res-dir",
        type=Path,
        default=ROOT / "results" / "phase2" / "step2_2b1a_mi",
        help="Directory containing the 10 Step 2.2B-1A output files.",
    )
    args = parser.parse_args()
    res_dir = args.res_dir

    # -----------------------------------------------------------------------
    # [Audit 1] 10/10 artifact integrity & software environment
    # -----------------------------------------------------------------------
    _section("[Audit 1] 10/10 产物完整性与运行环境核验")
    missing = [fn for fn in EXPECTED_10_FILES if not (res_dir / fn).exists()]
    if missing:
        raise FileNotFoundError(f"Missing expected output files in {res_dir}: {missing}")

    meta = json.loads((res_dir / "run_meta.json").read_text(encoding="utf-8"))
    print(
        f"Spec: {meta.get('spec_version')} | Timestamp: {meta.get('timestamp')} | "
        f"Elapsed: {meta.get('total_elapsed_sec')}s"
    )
    print(
        f"Env : Python={meta.get('python_version')}, NumPy={meta.get('numpy_version')}, "
        f"SciPy={meta.get('scipy_version')}, scikit-learn={meta.get('scikit_learn_version')}"
    )
    print(
        f"Cfg : Scope={meta.get('scope')} | K={meta.get('k_values')} | "
        f"k_mi={meta.get('default_n_neighbors')} (sens={meta.get('sensitivity_n_neighbors')}) | "
        f"M={meta.get('m_random_draws')} | repeats_limit={meta.get('repeats_limit')}"
    )

    tables: Dict[str, List[Dict[str, str]]] = {}
    for fn in EXPECTED_10_FILES:
        p = res_dir / fn
        size_kb = p.stat().st_size / 1024.0
        if fn.endswith(".csv"):
            rows = _read_csv(p)
            tables[fn] = rows
            print(f"  [OK] {fn:<42s} | rows={len(rows):>7d} | size={size_kb:8.1f} KB")
        else:
            print(f"  [OK] {fn:<42s} | json          | size={size_kb:8.1f} KB")

    stab_rows = tables["mi_feature_stability_summary.csv"]
    raw_mi_rows = tables["mi_per_fold_raw.csv"]
    summary_rows = tables["f2_summary_r10_full.csv"]
    paired_rows = tables["f2_paired_tests_primary_and_controls.csv"]
    vdiag_rows = tables["f2_voting_diagnostics.csv"]
    kmi5_rows = tables["f2_sensitivity_kmi5.csv"]

    ds_order: List[str] = []
    for r in stab_rows:
        if r["dataset"] not in ds_order:
            ds_order.append(r["dataset"])
    k_order = sorted({int(r["K"]) for r in summary_rows})

    # -----------------------------------------------------------------------
    # [Audit 2] Feature-level MI stability, concentration, k_eff & jitter
    # -----------------------------------------------------------------------
    _section("[Audit 2] 特征级 MI 稳定性、集中度、k_MI=3 vs 5、逐类 k_effective 与抖动种子检验")
    print(
        f"{'Dataset':14s} | {'d':>2s} | {'Spear(min)':>13s} | {'Kend':>6s} | {'Top50J':>6s} | {'Top25J':>6s} | "
        f"{'ENF(rat)':>10s} | {'MaxW':>5s} | {'ZeroW%':>6s} | {'H_n':>5s} | {'Gini':>5s} | "
        f"{'k3v5':>5s} | {'Clamp%':>6s} | {'Warn':>4s}"
    )
    for r in stab_rows:
        if int(r["k_mi"]) != 3:
            continue
        sp_s = f"{_f(r['spearman_mean']):.3f}({_f(r['spearman_min']):.2f})"
        enf_s = f"{_f(r['enf_mean']):4.1f}({_f(r['enf_ratio_mean']):.2f})"
        t25 = _fmt(_f(r["top25_jaccard_mean"]), 3)
        warn_s = "YES" if _b(r["rare_class_locality_warning"]) else "no"
        print(
            f"{r['dataset']:14s} | {int(r['d_eff']):2d} | {sp_s:>13s} | "
            f"{_f(r['kendall_mean']):6.3f} | {_f(r['top50_jaccard_mean']):6.3f} | {t25:>6s} | "
            f"{enf_s:>10s} | {_f(r['max_weight_share_mean']):5.3f} | {_f(r['zero_weight_feat_pct_mean']):6.1f} | "
            f"{_f(r['norm_entropy_mean']):5.3f} | {_f(r['gini_mean']):5.3f} | "
            f"{_f(r['spearman_k3_k5_mean']):5.3f} | {_f(r['k_clamped_fold_pct']):6.1f} | {warn_s:>4s}"
        )

    print("\n  [Per-class k_effective & Rare-Class Locality Audit (k_mi=3 & k_mi=5)]")
    for ds_key in ds_order:
        dmeta = meta.get("datasets", {}).get(ds_key, {})
        ka = dmeta.get("keff_audit", {})
        k3a = ka.get("k_mi_3", {})
        k5a = ka.get("k_mi_5", {})
        jchk = dmeta.get("jitter_check")
        j_str = ""
        if jchk:
            j3 = jchk.get("k_mi_3", {})
            j_str = f" | Jitter(5 seeds,k3) Spear={j3.get('spearman_mean', float('nan')):.4f} (min={j3.get('spearman_min', float('nan')):.4f})"
        print(
            f"    {ds_key:14s}: min_cls={k3a.get('min_train_class_count_min')} | "
            f"k3_eff_range={k3a.get('per_class_k_effective_range')} (max k/n={k3a.get('k_over_min_class_pct_max')}%, warn={k3a.get('rare_class_locality_warning')}) | "
            f"k5_clamped={k5a.get('k_clamped_fold_pct')}%{j_str}"
        )

    # Top-3 & Bottom-1 feature MI summary from mi_per_fold_raw.csv (k_mi=3)
    print("\n  [Per-Feature MI Range Snapshot (k_mi=3, Top-2 & Bottom-1 features per dataset)]")
    feat_buckets: Dict[Tuple[str, str], List[Tuple[float, float]]] = {}
    for r in raw_mi_rows:
        if int(r["k_mi"]) != 3:
            continue
        feat_buckets.setdefault((r["dataset"], r["feature_name"]), []).append(
            (_f(r["mi_raw"]), _f(r["rank"]))
        )
    for ds_key in ds_order:
        fstats = []
        for (dk, fn), pairs in feat_buckets.items():
            if dk != ds_key:
                continue
            mis = np.array([p[0] for p in pairs], dtype=np.float64)
            rks = np.array([p[1] for p in pairs], dtype=np.float64)
            fstats.append((float(np.mean(mis)), float(np.std(mis, ddof=1 if mis.size > 1 else 0)), 100.0 * float(np.mean(mis == 0.0)), float(np.mean(rks)), fn))
        fstats.sort(key=lambda x: x[0], reverse=True)
        top_str = ", ".join(f"{x[4]}={x[0]:.3f}±{x[1]:.3f}(Z={x[2]:.0f}%)" for x in fstats[:2])
        bot = fstats[-1]
        print(f"    {ds_key:14s}: Top=[{top_str}] | Min=[{bot[4]}={bot[0]:.3f}±{bot[1]:.3f}(Z={bot[2]:.0f}%)]")

    # -----------------------------------------------------------------------
    # [Audit 3] 7-Model 10-Repeat OOF Performance Summary
    # -----------------------------------------------------------------------
    _section("[Audit 3] 7 模型 10 次重复 OOF 性能汇总 (Accuracy% & Brier 快照)")
    smap = {(r["dataset"], int(r["K"]), r["algo"]): r for r in summary_rows}
    print(
        f"{'Dataset':14s} | {'K':>2s} | "
        + " | ".join(
            f"{lbl:>10s}"
            for lbl in ("kNN", "DW-kNN", "SNI-Multi", "SNI-Set", "SNI-MI", "PermMI", "RandW")
        )
    )
    print("  -- Accuracy (%) Mean --")
    for ds_key in ds_order:
        for k_val in k_order:
            vals = [f"{_f(smap[(ds_key, k_val, a)]['accuracy_mean']):10.2f}" for a in ALL_7_MODELS]
            print(f"{ds_key:14s} | {k_val:2d} | " + " | ".join(vals))
    print("  -- Brier Score Mean (lower is better) --")
    for ds_key in ds_order:
        for k_val in k_order:
            vals = [f"{_f(smap[(ds_key, k_val, a)]['brier_mean']):10.4f}" for a in ALL_7_MODELS]
            print(f"{ds_key:14s} | {k_val:2d} | " + " | ".join(vals))

    # -----------------------------------------------------------------------
    # [Audit 4] 4 Metrics x 4 Independent Holm Families + p_holm_all192 + PermMI
    # -----------------------------------------------------------------------
    _section("[Audit 4] 全 4 指标 × 4 独立 Holm 族 (m=32/32/32/96) + 保守参考 p_holm_all192 + PermMI 归因")
    for mk, hib in METRIC_SPECS:
        mrows = [r for r in paired_rows if r["metric"] == mk]
        print(f"\n  >>> Metric: {mk} ({'higher is better' if hib else 'lower is better'})")
        print(
            f"  {'Family':24s} | {'m':>3s} | {'HolmImp':>7s} | {'HolmDeg':>7s} | "
            f"{'RawImp':>6s} | {'RawDeg':>6s} | {'All192Imp':>9s} | {'All192Deg':>9s} | {'Min pH':>7s} | {'Inconcl':>7s}"
        )
        for fam in FAMILY_ORDER:
            frows = [r for r in mrows if r["family"] == fam]
            if not frows:
                continue
            h_imp = sum(1 for r in frows if _b(r["significant_holm_family"]) and r["direction_for_mi"] == "improve")
            h_deg = sum(1 for r in frows if _b(r["significant_holm_family"]) and r["direction_for_mi"] == "degrade")
            r_imp = sum(1 for r in frows if _f(r["p_raw"]) < 0.05 and r["direction_for_mi"] == "improve")
            r_deg = sum(1 for r in frows if _f(r["p_raw"]) < 0.05 and r["direction_for_mi"] == "degrade")
            a_imp = sum(1 for r in frows if _f(r["p_holm_all192"]) < 0.05 and r["direction_for_mi"] == "improve")
            a_deg = sum(1 for r in frows if _f(r["p_holm_all192"]) < 0.05 and r["direction_for_mi"] == "degrade")
            min_ph = min(_f(r["p_holm_family"]) for r in frows)
            n_inc = sum(1 for r in frows if r["perm_attribution_status"] == "inconclusive")
            print(
                f"  {fam:24s} | {len(frows):3d} | {h_imp:7d} | {h_deg:7d} | "
                f"{r_imp:6d} | {r_deg:6d} | {a_imp:9d} | {a_deg:9d} | {min_ph:7.4f} | {n_inc:7d}"
            )

        # Print all Holm-significant or nominal p_raw < 0.05 rows for this metric
        notable = [r for r in mrows if _b(r["significant_holm_family"]) or _f(r["p_raw"]) < 0.05]
        if notable:
            print(f"    Notable rows (p_raw < 0.05, total={len(notable)}):")
            for r in sorted(notable, key=lambda x: (_f(x["p_holm_family"]), _f(x["p_raw"])))[:16]:
                tag = "HOLM*" if _b(r["significant_holm_family"]) else "raw  "
                extra = ""
                if r["ref_algo"] in ("SNI-Multi-PermMI", "SNI-Multi-RandW"):
                    extra = (
                        f" | Pct={_fmt(_f(r['mi_vs_ctrl_percentile']),1)}% "
                        f"Z={_fmt(_f(r['mi_vs_ctrl_zscore']),2,True)} "
                        f"Beat={_fmt(_f(r['mi_beat_draw_rate_pct']),1)}%"
                    )
                    if r["ref_algo"] == "SNI-Multi-PermMI":
                        extra += f" Attr={r['perm_attribution_status']}"
                print(
                    f"      [{tag}] {r['dataset']:13s} K={int(r['K']):2d} vs {r['ref_algo']:16s} | "
                    f"d={_fmt(_f(r['delta_fold_mean']),4,True)} ({r['direction_for_mi']:7s}) | "
                    f"p_raw={_f(r['p_raw']):.4f} pH_fam={_f(r['p_holm_family']):.4f} "
                    f"pH_192={_f(r['p_holm_all192']):.4f}{extra}"
                )
        else:
            print("    Notable rows: None (all p_raw >= 0.05).")

    # Full PermMI empirical position snapshot on Accuracy
    print("\n  [PermMI Empirical Position & Non-Degenerate Attribution Table (Accuracy)]")
    print(
        f"  {'Dataset':14s} | {'K':>2s} | {'dAcc':>7s} | {'pH_fam':>6s} | {'pH_ND':>6s} | "
        f"{'Attr':>12s} | {'WFStd':>6s} | {'FBeat%':>6s} | {'OOFBeat%':>8s} | {'Pct%':>6s} | {'Z':>6s}"
    )
    for r in paired_rows:
        if r["metric"] == "accuracy" and r["ref_algo"] == "SNI-Multi-PermMI":
            print(
                f"  {r['dataset']:14s} | {int(r['K']):2d} | {_fmt(_f(r['delta_fold_mean']),2,True):>7s} | "
                f"{_fmt(_f(r['p_holm_family']),4):>6s} | {_fmt(_f(r['non_degenerate_sensitivity_p_holm']),4):>6s} | "
                f"{r['perm_attribution_status']:>12s} | {_fmt(_f(r['within_fold_ctrl_std_mean']),2):>6s} | "
                f"{_fmt(_f(r['fold_mi_beat_draw_rate_pct']),1):>6s} | {_fmt(_f(r['mi_beat_draw_rate_pct']),1):>8s} | "
                f"{_fmt(_f(r['mi_vs_ctrl_percentile']),1):>6s} | {_fmt(_f(r['mi_vs_ctrl_zscore']),2,True):>6s}"
            )

    # -----------------------------------------------------------------------
    # [Audit 5] Voting Dynamics & PermMI 4-State Breakdown
    # -----------------------------------------------------------------------
    _section("[Audit 5] 投票动力学诊断 (ESS_0 -> ESS_1 / NonFB, MaxVoteShare, Flip/Fix/Break, 回退率, PermMI四状态)")
    print(
        f"{'Dataset':14s} | {'K':>2s} | {'ESS0':>5s} | {'ESS1':>5s} | {'ESS1nf':>6s} | {'dESS':>6s} | "
        f"{'MSh0->1':>11s} | {'Flip/Fix/Brk%':>17s} | {'ZWFB%':>5s} | {'Emp%':>5s} | {'Perm(U/Deg/Exh/Cap)':>21s}"
    )
    for r in vdiag_rows:
        msh = f"{100*_f(r['max_vote_share_0_mean']):4.1f}->{100*_f(r['max_vote_share_1_mean']):4.1f}"
        ffb = f"{_f(r['flip_vs_multi_pct']):5.2f}/{_f(r['fix_vs_multi_pct']):4.2f}/{_f(r['break_vs_multi_pct']):4.2f}"
        pst = (
            f"{_f(r['perm_mi_unique_vectors_mean']):4.1f}/"
            f"{_f(r['perm_mi_all_equal_degenerate_fold_pct']):3.0f}/"
            f"{_f(r['perm_mi_exhaustive_finite_enum_fold_pct']):3.0f}/"
            f"{_f(r['perm_mi_sampling_capped_fold_pct']):3.0f}"
        )
        print(
            f"{r['dataset']:14s} | {int(r['K']):2d} | {_fmt(_f(r['ess_0_mean']),2):>5s} | "
            f"{_fmt(_f(r['ess_1_mean']),2):>5s} | {_fmt(_f(r['ess_1_nonfallback_mean']),2):>6s} | "
            f"{_fmt(_f(r['delta_ess_mean']),2,True):>6s} | {msh:>11s} | {ffb:>17s} | "
            f"{_f(r['zero_weight_shell_fallback_pct']):5.2f} | {_f(r['empty_shell_pct']):5.2f} | {pst:>21s}"
        )

    # -----------------------------------------------------------------------
    # [Audit 6] k_MI=5 Sensitivity Consistency & Auxiliary Friedman-Holm
    # -----------------------------------------------------------------------
    _section("[Audit 6] k_MI=5 敏感性方向一致率 & 辅助跨数据集 Friedman-Holm (auxiliary_low_power)")
    kmi5_dir_rates: Dict[str, float] = {}
    for mk, _ in METRIC_SPECS:
        sub = [r for r in kmi5_rows if r["metric"] == mk]
        cons = sum(1 for r in sub if _b(r["direction_consistent_with_kmi3"]))
        rate = 100.0 * cons / len(sub) if sub else float("nan")
        kmi5_dir_rates[mk] = rate
        mean_abs_diff = float(np.mean([abs(_f(r["delta_kmi5_vs_kmi3_fold_mean"])) for r in sub])) if sub else float("nan")
        n_sig_k5 = sum(1 for r in sub if _f(r["p_holm_kmi5_vs_multi"]) < 0.05)
        print(
            f"  k_mi=5 vs k_mi=3 [{mk:<8s}]: direction_agreement={cons}/{len(sub)} ({rate:5.1f}%) | "
            f"mean |d(k5-k3)|={mean_abs_diff:.4f} | k5_vs_Multi_Holm_sig={n_sig_k5}"
        )

    print("\n  [Auxiliary Friedman + Iman-Davenport + Bonferroni-Dunn-Holm (control=SNI-Multi-MI, Accuracy)]")
    if len(ds_order) >= 2:
        for k_val in k_order:
            mat = np.array(
                [[_f(smap[(ds_k, k_val, a)]["accuracy_mean"]) for a in ALL_7_MODELS] for ds_k in ds_order],
                dtype=np.float64,
            )
            fh = stats.friedman_holm_posthoc(
                mat, ALL_7_MODELS, control_algo="SNI-Multi-MI", higher_is_better=True, alpha=0.05
            )
            ranks_str = ", ".join(f"{a}:{fh['average_ranks'][a]:.2f}" for a in ALL_7_MODELS)
            sig_pairs = [
                f"{p['other_algo']}(pH={p['p_holm']:.3f},better={p['control_better_rank']})"
                for p in fh.get("pairwise", [])
                if p.get("rejected")
            ]
            print(
                f"    K={k_val:2d} (n_ds={len(ds_order)}): Iman-F p={fh['iman_davenport_p']:.4f} "
                f"(omnibus={fh['omnibus_rejected']}) | AvgRanks=[{ranks_str}] | "
                f"PostHocSig={sig_pairs if sig_pairs else 'None'}"
            )
    else:
        print("    Skipped Friedman (requires >= 2 datasets).")

    # -----------------------------------------------------------------------
    # [Audit 7] Objective Rule-Based Verdict (v0.3 Final Section 5.4)
    # -----------------------------------------------------------------------
    _section("[Audit 7] 对照 v0.3 Final 第五节 4 项事前锁定规则的客观自动裁决")

    def _fam_counts(metric: str, family: str, require_consistent: bool = False) -> Tuple[int, int, int]:
        rows = [r for r in paired_rows if r["metric"] == metric and r["family"] == family]
        imp = 0
        deg = 0
        inc = 0
        for r in rows:
            if r["perm_attribution_status"] == "inconclusive":
                inc += 1
            if _b(r["significant_holm_family"]):
                if r["direction_for_mi"] == "improve":
                    if (not require_consistent) or (r["perm_attribution_status"] == "consistent"):
                        imp += 1
                elif r["direction_for_mi"] == "degrade":
                    deg += 1
        return imp, deg, inc

    acc_multi_imp, acc_multi_deg, _ = _fam_counts("accuracy", "F2-Primary-vs-Multi")
    acc_perm_imp, acc_perm_deg, acc_perm_inc = _fam_counts(
        "accuracy", "F2-Dependency-vs-PermMI", require_consistent=True
    )
    acc_ext_imp, acc_ext_deg, _ = _fam_counts("accuracy", "F2-Aux-vs-External")

    brier_perm_imp, brier_perm_deg, _ = _fam_counts(
        "brier", "F2-Dependency-vs-PermMI", require_consistent=True
    )
    ll_perm_imp, ll_perm_deg, _ = _fam_counts(
        "log_loss", "F2-Dependency-vs-PermMI", require_consistent=True
    )

    k5_acc_ok = kmi5_dir_rates.get("accuracy", 0.0) >= 70.0
    strong_cond1 = (acc_multi_imp >= 1) and (acc_multi_deg == 0)
    strong_cond2 = (acc_perm_imp >= 1) and (acc_perm_deg == 0)
    strong_signal = strong_cond1 and strong_cond2 and k5_acc_ok

    dir_calib_acc = (acc_perm_imp >= 1) and (acc_perm_deg == 0)
    dir_calib_brier = (brier_perm_imp >= 1) and (brier_perm_deg == 0)
    dir_calib_ll = (ll_perm_imp >= 1) and (ll_perm_deg == 0)
    directional_or_calib = (not strong_signal) and (dir_calib_acc or dir_calib_brier or dir_calib_ll)

    print(f"  1) Accuracy F2-Primary-vs-Multi     (m=32): Holm_Imp={acc_multi_imp}, Holm_Deg={acc_multi_deg} -> Cond1={strong_cond1}")
    print(f"  2) Accuracy F2-Dependency-vs-PermMI (m=32): Holm_Imp(consistent)={acc_perm_imp}, Holm_Deg={acc_perm_deg}, Inconclusive={acc_perm_inc} -> Cond2={strong_cond2}")
    print(f"  3) Accuracy F2-Aux-vs-External      (m=96): Holm_Imp={acc_ext_imp}, Holm_Deg={acc_ext_deg}")
    print(f"  4) Calibration PermMI (consistent)        : Brier(Imp={brier_perm_imp},Deg={brier_perm_deg}), LogLoss(Imp={ll_perm_imp},Deg={ll_perm_deg})")
    print(f"  5) Sensitivity k_mi=5 Accuracy DirAgree   : {kmi5_dir_rates.get('accuracy', float('nan')):.1f}% (>=70% -> {k5_acc_ok})")

    if strong_signal:
        verdict = "STRONG_EFFECTIVE_SIGNAL"
        msg = "达到强有效信号标准：Accuracy 在 vs SNI-Multi 与 vs PermMI (consistent) 上均获 Holm 显著改善且零 Holm 显著退化，且 k_mi=5 方向一致。"
    elif directional_or_calib:
        verdict = "DIRECTIONAL_OR_CALIBRATION_SIGNAL"
        msg = "未达 Accuracy 强有效标准，但在 F2-Dependency-vs-PermMI (consistent) 上出现 Accuracy 或概率校准 (Brier/Log-Loss) Holm 显著改善且无 Holm 显著退化；归档为定向/校准有效参照，衔接 Step 2.2B-1B (CMI)。"
    else:
        verdict = "INSUFFICIENT_EVIDENCE"
        msg = "当前实验未能提供足够证据支持边缘 MI 线性原生槽位加权改善分类性能；保留全部权重分布、稳定性与投票动力学数据，作为推进 Step 2.2B-1B (CMI) 与 Step 2.2B-2 (mRMR) 的基线依据。"

    print(f"\n  >>> OBJECTIVE VERDICT: [{verdict}]")
    print(f"      {msg}")
    print("=" * 104)


if __name__ == "__main__":
    main()