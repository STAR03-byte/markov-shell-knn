"""Step 2.3 (v0.4 Final): Read-Only Panoramic Audit & Statistical Summary Script.

Reads all 8 output files produced by experiments/phase2/run_step2_3_geom_shield.py
under results/phase2/step2_3_geom_shield/ without re-running any experiment:
  [Audit 1] 8/8 artifact integrity, environment versions & squared-distance scale audit
  [Audit 2] F2 geometric pruning, shell dynamics & defensive EmptyShell% == 0 check
  [Audit 3] F2 12-model 10-repeat OOF summary (Accuracy% & Brier)
  [Audit 4] F2 4 metrics x 5 independent Holm families + merged p_holm_primary128
  [Audit 5] F2 Mechanism (ShellOnGeom) & Confound (GeomVsSizeMatched) summary + Friedman-Holm
  [Audit 6] F3 Heart (Statlog) strictly separated mixed-attribute supplement
  [Audit 7] Pre-registered confirmation signal check & 3-tier interpretive guidance (v0.4)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from msni import stats


EXPECTED_8_FILES: Tuple[str, ...] = (
    "f2_folds_r10_full.csv",
    "f2_oof_repeats_r10_full.csv",
    "f2_summary_r10_full.csv",
    "f2_paired_tests.csv",
    "f2_geom_diagnostics.csv",
    "f3_heart_summary_and_tests.csv",
    "f3_heart_diagnostics.csv",
    "run_meta.json",
)

ALL_12_MODELS: Tuple[str, ...] = (
    "kNN",
    "DW-kNN",
    "SNI-Multi",
    "SNI-Set",
    "GG-SNI-Multi",
    "GG-SNI-Set",
    "RNG-SNI-Multi",
    "RNG-SNI-Set",
    "GG-kNN",
    "RNG-kNN",
    "SizeMatched-kNN(GG)",
    "SizeMatched-kNN(RNG)",
)

SHORT_LABELS: Tuple[str, ...] = (
    "kNN", "DW-kNN", "SNI-M", "SNI-S",
    "GG-M", "GG-S", "RNG-M", "RNG-S",
    "GG-kNN", "RNG-kNN", "SM(GG)", "SM(RNG)",
)

METRIC_SPECS: Tuple[Tuple[str, bool], ...] = (
    ("accuracy", True),
    ("macro_f1", True),
    ("brier", False),
    ("log_loss", False),
)

F2_FAMILY_ORDER: Tuple[str, ...] = (
    "F2-Primary-GG",
    "F2-Primary-RNG",
    "F2-Mechanism-ShellOnGeom",
    "F2-Confound-GeomVsSizeMatched",
    "F2-Aux-vs-External",
)


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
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
    print("\n" + "=" * 112)
    print(title)
    print("=" * 112)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-Only Panoramic Audit for Step 2.3 (v0.4 Final)"
    )
    parser.add_argument(
        "--res-dir",
        type=Path,
        default=ROOT / "results" / "phase2" / "step2_3_geom_shield",
    )
    args = parser.parse_args()
    res_dir = args.res_dir

    # -----------------------------------------------------------------------
    # [Audit 1] 8/8 artifacts, environment & squared-distance scale audit
    # -----------------------------------------------------------------------
    _section("[Audit 1] 8/8 产物完整性、运行环境与跨数据集平方距离尺度审计 (eps_geo=1e-12 固定)")
    missing = [fn for fn in EXPECTED_8_FILES if not (res_dir / fn).exists()]
    if missing:
        raise FileNotFoundError(f"Missing expected files in {res_dir}: {missing}")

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
        f"Cfg : eps_geo={meta.get('eps_geo_locked')} | shell_tol={meta.get('shell_tol_locked')} | "
        f"K={meta.get('k_values')} | repeats_limit={meta.get('repeats_limit')}"
    )

    tables: Dict[str, List[Dict[str, str]]] = {}
    for fn in EXPECTED_8_FILES:
        p = res_dir / fn
        size_kb = p.stat().st_size / 1024.0
        if fn.endswith(".csv"):
            rows = _read_csv(p)
            tables[fn] = rows
            print(f"  [OK] {fn:<34s} | rows={len(rows):>7d} | size={size_kb:8.1f} KB")
        else:
            print(f"  [OK] {fn:<34s} | json          | size={size_kb:8.1f} KB")

    print("\n  [Squared-Distance Scale & Near-Boundary Audit (at K_max, across all folds)]")
    print(
        f"  {'Dataset':14s} | {'Grp':>3s} | {'d':>2s} | {'min_dq2':>10s} | {'max_dq2':>8s} | "
        f"{'GG<=1e-9%':>9s} | {'RNG<=1e-9%':>10s} | {'GG_eps12':>8s} | {'RNG_eps12':>9s}"
    )
    for dk, dmeta in meta.get("datasets", {}).items():
        sa = dmeta.get("scale_audit_summary", {})
        grp = "F3" if dmeta.get("group", "").startswith("F3") else "F2"
        print(
            f"  {dk:14s} | {grp:>3s} | {int(dmeta.get('d_eff', 0)):2d} | "
            f"{sa.get('min_pos_dq2', float('nan')):10.3e} | {sa.get('max_dq2', float('nan')):8.3f} | "
            f"{sa.get('gg_near_boundary_1e9_pct', 0.0):9.5f} | {sa.get('rng_near_boundary_1e9_pct', 0.0):10.5f} | "
            f"{int(sa.get('gg_eps_1e12_band_count', 0)):8d} | {int(sa.get('rng_eps_1e12_band_count', 0)):9d}"
        )

    f2_summary = tables["f2_summary_r10_full.csv"]
    f2_paired = tables["f2_paired_tests.csv"]
    f2_diag = tables["f2_geom_diagnostics.csv"]
    f3_rows = tables["f3_heart_summary_and_tests.csv"]
    f3_diag = tables["f3_heart_diagnostics.csv"]

    ds_order: List[str] = []
    for r in f2_summary:
        if r["dataset"] not in ds_order:
            ds_order.append(r["dataset"])
    k_order = sorted({int(r["K"]) for r in f2_summary})

    # -----------------------------------------------------------------------
    # [Audit 2] F2 Pruning, Shell Dynamics & Defensive EmptyShell% Check
    # -----------------------------------------------------------------------
    _section("[Audit 2] F2 几何剪枝动力学、成壳变化与防御性 EmptyShell% 核验")
    max_empty_f2 = max((_f(r["geo_empty_shell_pct"]) for r in f2_diag), default=0.0)
    max_empty_f3 = max((_f(r["geo_empty_shell_pct"]) for r in f3_diag), default=0.0)
    empty_status = (
        "PASS (0.00% across F2 & F3)"
        if (max_empty_f2 == 0.0 and max_empty_f3 == 0.0)
        else f"ALERT! F2={max_empty_f2:.4f}%, F3={max_empty_f3:.4f}%"
    )
    print(f"  Defensive EmptyShell% Check: {empty_status}\n")

    print(
        f"{'Dataset':14s} | {'K':>2s} | {'Geo':>3s} | {'|N_g|(med)':>11s} | {'Rho%':>5s} | "
        f"{'NoPrn%':>6s} | {'Col1%':>5s} | {'G=R%':>5s} | {'Su(b->g)':>11s} | "
        f"{'Miss%(b->g)':>11s} | {'ESS_M(b->g)':>11s} | {'Flip/Fix/Brk_M%':>15s}"
    )
    for r in f2_diag:
        sz_s = f"{_f(r['size_mean']):5.2f}({_f(r['size_median']):4.1f})"
        su_s = f"{_f(r['base_s_uniq_mean']):4.1f}->{_f(r['geo_s_uniq_mean']):4.1f}"
        ms_s = f"{_f(r['base_miss_side_pct_mean']):4.1f}->{_f(r['geo_miss_side_pct_mean']):4.1f}"
        es_s = f"{_f(r['base_ess_multi_mean']):4.1f}->{_f(r['geo_ess_multi_mean']):4.1f}"
        ffb = f"{_f(r['flip_multi_pct']):4.1f}/{_f(r['fix_multi_pct']):4.1f}/{_f(r['break_multi_pct']):4.1f}"
        print(
            f"{r['dataset']:14s} | {int(r['K']):2d} | {r['geo']:>3s} | {sz_s:>11s} | "
            f"{100.0 * _f(r['rho_mean']):5.1f} | {_f(r['no_pruning_pct']):6.1f} | "
            f"{_f(r['collapse_1nn_pct']):5.1f} | {_f(r['gg_eq_rng_pct']):5.1f} | "
            f"{su_s:>11s} | {ms_s:>11s} | {es_s:>11s} | {ffb:>15s}"
        )

    # -----------------------------------------------------------------------
    # [Audit 3] F2 12-Model 10-Repeat OOF Performance Summary
    # -----------------------------------------------------------------------
    _section("[Audit 3] F2 12 模型 10 次重复 OOF 性能汇总 (Accuracy% & Brier)")
    smap = {(r["dataset"], int(r["K"]), r["algo"]): r for r in f2_summary}
    hdr = f"{'Dataset':13s}|{'K':>2s}|" + "|".join(f"{lb:>7s}" for lb in SHORT_LABELS)
    print("  -- Accuracy (%) Mean --")
    print(hdr)
    for dk in ds_order:
        for kv in k_order:
            vals = [f"{_f(smap[(dk, kv, a)]['accuracy_mean']):7.2f}" for a in ALL_12_MODELS]
            print(f"{dk:13s}|{kv:2d}|" + "|".join(vals))
    print("\n  -- Brier Score Mean (lower is better) --")
    print(hdr)
    for dk in ds_order:
        for kv in k_order:
            vals = [f"{_f(smap[(dk, kv, a)]['brier_mean']):7.4f}" for a in ALL_12_MODELS]
            print(f"{dk:13s}|{kv:2d}|" + "|".join(vals))

    # -----------------------------------------------------------------------
    # [Audit 4] F2 4 Metrics x 5 Independent Holm Families + p_holm_primary128
    # -----------------------------------------------------------------------
    _section("[Audit 4] F2 全 4 指标 × 5 独立 Holm 族 (按指标独立校正) + 合并参考 p_holm_primary128")
    for mk, hib in METRIC_SPECS:
        mrows = [r for r in f2_paired if r["metric"] == mk]
        print(f"\n  >>> Metric: {mk} ({'higher is better' if hib else 'lower is better'})")
        print(
            f"  {'Family':30s} | {'m':>3s} | {'H_Imp':>5s} | {'H_Deg':>5s} | "
            f"{'RawImp':>6s} | {'RawDeg':>6s} | {'P128_I':>6s} | {'P128_D':>6s} | {'Min pH':>7s}"
        )
        for fam in F2_FAMILY_ORDER:
            frows = [r for r in mrows if r["family"] == fam]
            if not frows:
                continue
            h_imp = sum(1 for r in frows if _b(r["significant_holm_family"]) and r["direction"] == "improve")
            h_deg = sum(1 for r in frows if _b(r["significant_holm_family"]) and r["direction"] == "degrade")
            r_imp = sum(1 for r in frows if _f(r["p_raw"]) < 0.05 and r["direction"] == "improve")
            r_deg = sum(1 for r in frows if _f(r["p_raw"]) < 0.05 and r["direction"] == "degrade")
            p128_i = sum(1 for r in frows if _b(r["significant_holm_primary128"]) and r["direction"] == "improve")
            p128_d = sum(1 for r in frows if _b(r["significant_holm_primary128"]) and r["direction"] == "degrade")
            min_ph = min(_f(r["p_holm_family"]) for r in frows)
            p128_i_s = f"{p128_i:6d}" if fam in ("F2-Primary-GG", "F2-Primary-RNG") else f"{'-':>6s}"
            p128_d_s = f"{p128_d:6d}" if fam in ("F2-Primary-GG", "F2-Primary-RNG") else f"{'-':>6s}"
            print(
                f"  {fam:30s} | {len(frows):3d} | {h_imp:5d} | {h_deg:5d} | "
                f"{r_imp:6d} | {r_deg:6d} | {p128_i_s} | {p128_d_s} | {min_ph:7.4f}"
            )

        core_sig = [
            r for r in mrows
            if r["family"] != "F2-Aux-vs-External" and _b(r["significant_holm_family"])
        ]
        if core_sig:
            print(f"    Core Holm-significant rows (Primary/Mechanism/Confound, total={len(core_sig)}):")
            for r in sorted(core_sig, key=lambda x: (x["family"], _f(x["p_holm_family"]), _f(x["p_raw"])))[:24]:
                p128_s = (
                    f" p128={_f(r['p_holm_primary128']):.4f}"
                    if r["family"] in ("F2-Primary-GG", "F2-Primary-RNG")
                    else ""
                )
                print(
                    f"      [{r['family']:29s}] {r['dataset']:13s} K={int(r['K']):2d} "
                    f"{r['algo']:14s} vs {r['ref_algo']:20s} | d={_fmt(_f(r['delta_fold_mean']),4,True)} "
                    f"({r['direction']:7s}) | p_raw={_f(r['p_raw']):.4f} pH={_f(r['p_holm_family']):.4f}{p128_s}"
                )
        else:
            print("    Core Holm-significant rows (Primary/Mechanism/Confound): None.")

    # -----------------------------------------------------------------------
    # [Audit 5] Confound (GeomVsSizeMatched) Snapshot & Auxiliary Friedman-Holm
    # -----------------------------------------------------------------------
    _section("[Audit 5] 混杂排查 (GG/RNG-kNN vs SizeMatched-kNN) 详情 & 辅助 Friedman-Holm")
    print("  [Accuracy: GG-kNN vs SizeMatched-kNN(GG) & RNG-kNN vs SizeMatched-kNN(RNG)]")
    cmap = {
        (r["dataset"], int(r["K"]), r["algo"]): r
        for r in f2_paired
        if r["metric"] == "accuracy" and r["family"] == "F2-Confound-GeomVsSizeMatched"
    }
    print(f"  {'Dataset':14s} | {'K':>2s} | {'GG-kNN vs SM(GG) (pH)':>24s} | {'RNG-kNN vs SM(RNG) (pH)':>24s}")
    for dk in ds_order:
        for kv in k_order:
            rg = cmap[(dk, kv, "GG-kNN")]
            rr = cmap[(dk, kv, "RNG-kNN")]
            s_gg = f"{_f(rg['delta_fold_mean']):+6.2f} (pH={_f(rg['p_holm_family']):6.4f})"
            s_rn = f"{_f(rr['delta_fold_mean']):+6.2f} (pH={_f(rr['p_holm_family']):6.4f})"
            print(f"  {dk:14s} | {kv:2d} | {s_gg:>24s} | {s_rn:>24s}")

    print("\n  [Auxiliary Friedman + Iman-Davenport + Bonferroni-Dunn-Holm (Accuracy, auxiliary_low_power)]")
    if len(ds_order) >= 2:
        for kv in k_order:
            mat = np.array(
                [[_f(smap[(dk, kv, a)]["accuracy_mean"]) for a in ALL_12_MODELS] for dk in ds_order],
                dtype=np.float64,
            )
            fh = stats.friedman_holm_posthoc(
                mat, ALL_12_MODELS, control_algo="SNI-Multi", higher_is_better=True, alpha=0.05
            )
            rk_str = ", ".join(
                f"{lb}:{fh['average_ranks'][a]:.2f}" for a, lb in zip(ALL_12_MODELS, SHORT_LABELS)
            )
            print(
                f"    K={kv:2d} (n_ds={len(ds_order)}): Iman-F p={fh['iman_davenport_p']:.4f} "
                f"(omnibus={fh['omnibus_rejected']}) | Ranks=[{rk_str}]"
            )

    # -----------------------------------------------------------------------
    # [Audit 6] F3 Heart (Statlog) Strictly Separated Supplement
    # -----------------------------------------------------------------------
    _section("[Audit 6] F3 Heart (Statlog) 独立混合属性补充分析 (严禁混入 F2)")
    if f3_rows:
        h_sum = [r for r in f3_rows if r["row_type"] == "f3_summary"]
        h_tst = [r for r in f3_rows if r["row_type"] == "f3_paired_test"]
        hmap = {(int(r["K"]), r["algo"], r["metric"]): r for r in h_sum}
        print("  -- Heart Accuracy (%) Mean --")
        print(f"  {'K':>2s}|" + "|".join(f"{lb:>7s}" for lb in SHORT_LABELS))
        for kv in k_order:
            vals = [f"{_f(hmap[(kv, a, 'accuracy')]['algo_oof_mean']):7.2f}" for a in ALL_12_MODELS]
            print(f"  {kv:2d}|" + "|".join(vals))

        print("\n  -- Heart F3-Heart-Separate Paired Tests (m=16 per metric, Accuracy & Brier) --")
        for mk in ("accuracy", "brier", "log_loss"):
            sub = [r for r in h_tst if r["metric"] == mk]
            h_imp = sum(1 for r in sub if _b(r["significant_holm_family"]) and r["direction"] == "improve")
            h_deg = sum(1 for r in sub if _b(r["significant_holm_family"]) and r["direction"] == "degrade")
            print(f"    {mk:<8s} (m={len(sub)}): Holm_Imp={h_imp}, Holm_Deg={h_deg}")
            for r in sub:
                if _b(r["significant_holm_family"]) or mk == "accuracy":
                    mark = "*" if _b(r["significant_holm_family"]) else " "
                    print(
                        f"     {mark} K={int(r['K']):2d} {r['algo']:14s} vs {r['ref_algo']:10s} | "
                        f"d={_fmt(_f(r['delta_fold_mean']),4,True)} ({r['direction']:7s}) | "
                        f"p_raw={_f(r['p_raw']):.4f} pH={_f(r['p_holm_family']):.4f}"
                    )

        print("\n  -- Heart Geometry & 1-NN Dominance Diagnostics --")
        print(
            f"  {'K':>2s} | {'Geo':>3s} | {'|N_g|':>5s} | {'NoPrn%':>6s} | {'Col1%':>5s} | "
            f"{'Agr1NN(bM->gM/gS/gK)%':>23s} | {'MaxSh_M(b->g)%':>15s} | {'Empty%':>6s}"
        )
        for r in f3_diag:
            agr = (
                f"{_f(r['base_agree_1nn_multi_pct']):4.1f}->"
                f"{_f(r['geo_agree_1nn_multi_pct']):4.1f}/"
                f"{_f(r['geo_agree_1nn_set_pct']):4.1f}/"
                f"{_f(r['geo_agree_1nn_knn_pct']):4.1f}"
            )
            msh = f"{100*_f(r['base_max_share_multi_mean']):4.1f}->{100*_f(r['geo_max_share_multi_mean']):4.1f}"
            print(
                f"  {int(r['K']):2d} | {r['geo']:>3s} | {_f(r['size_mean']):5.2f} | "
                f"{_f(r['no_pruning_pct']):6.1f} | {_f(r['collapse_1nn_pct']):5.1f} | "
                f"{agr:>23s} | {msh:>15s} | {_f(r['geo_empty_shell_pct']):6.2f}"
            )
    else:
        print("  Heart F3 was skipped in this run.")

    # -----------------------------------------------------------------------
    # [Audit 7] Pre-Registered Statistical Signal Check & 3-Tier Interpretive Guide
    # -----------------------------------------------------------------------
    _section("[Audit 7] 对照 v0.4 事前锁定统计口径核查与三层级综合解释提示")
    acc_p = [
        r for r in f2_paired
        if r["metric"] == "accuracy" and r["family"] in ("F2-Primary-GG", "F2-Primary-RNG")
    ]
    acc_cf = [
        r for r in f2_paired
        if r["metric"] == "accuracy" and r["family"] == "F2-Confound-GeomVsSizeMatched"
    ]

    p128_imp_rows = [r for r in acc_p if _b(r["significant_holm_primary128"]) and r["direction"] == "improve"]
    p128_deg_rows = [r for r in acc_p if _b(r["significant_holm_primary128"]) and r["direction"] == "degrade"]
    gg64_imp = [r for r in acc_p if r["family"] == "F2-Primary-GG" and _b(r["significant_holm_family"]) and r["direction"] == "improve"]
    gg64_deg = [r for r in acc_p if r["family"] == "F2-Primary-GG" and _b(r["significant_holm_family"]) and r["direction"] == "degrade"]
    rng64_imp = [r for r in acc_p if r["family"] == "F2-Primary-RNG" and _b(r["significant_holm_family"]) and r["direction"] == "improve"]
    rng64_deg = [r for r in acc_p if r["family"] == "F2-Primary-RNG" and _b(r["significant_holm_family"]) and r["direction"] == "degrade"]
    cf_imp = sum(1 for r in acc_cf if _b(r["significant_holm_family"]) and r["direction"] == "improve")
    cf_deg = sum(1 for r in acc_cf if _b(r["significant_holm_family"]) and r["direction"] == "degrade")

    print("  [1] 主确认口径 (Step 2.3 双候选默认强制使用合并 128 项 p_holm_primary128, Accuracy):")
    print(f"      Primary128: Holm_Imp={len(p128_imp_rows)}, Holm_Deg={len(p128_deg_rows)}")
    if p128_imp_rows:
        imp_ds = sorted({r["dataset"] for r in p128_imp_rows})
        imp_ks = sorted({int(r["K"]) for r in p128_imp_rows})
        imp_algos = sorted({r["algo"] for r in p128_imp_rows})
        print(f"      显著改善分布 -> datasets({len(imp_ds)})={imp_ds}, Ks({len(imp_ks)})={imp_ks}, algos={imp_algos}")
    print("  [2] 分族 64 项参考 (仅在实验前预先指定单一确认对象时才可用作单方法声明，严禁事后择优包装):")
    print(f"      F2-Primary-GG  (m=64): Holm_Imp={len(gg64_imp)}, Holm_Deg={len(gg64_deg)}")
    print(f"      F2-Primary-RNG (m=64): Holm_Imp={len(rng64_imp)}, Holm_Deg={len(rng64_deg)}")
    print(f"  [3] 混杂排查 F2-Confound-GeomVsSizeMatched (m=64, Accuracy): Holm_Imp={cf_imp}, Holm_Deg={cf_deg}")

    for mk in ("macro_f1", "brier", "log_loss"):
        sub_p = [
            r for r in f2_paired
            if r["metric"] == mk and r["family"] in ("F2-Primary-GG", "F2-Primary-RNG")
        ]
        si = sum(1 for r in sub_p if _b(r["significant_holm_primary128"]) and r["direction"] == "improve")
        sd = sum(1 for r in sub_p if _b(r["significant_holm_primary128"]) and r["direction"] == "degrade")
        print(f"  [4] 次要支持指标 {mk:<8s} (指标内 Primary128, 仅作支持性解释): Holm_Imp={si}, Holm_Deg={sd}")

    print("\n  [综合解释提示 (v0.4 终审锁定)]")
    print("    - 三层级适用范围 (局部有效信号 / 条件性优势 / 跨场景稳定优势) 为综合解释规则，不设任意自动化数量阈值。")
    print("    - 若 Primary128 在 Accuracy 上无 Holm 显著改善或伴随显著退化/混杂反证，应客观归档为无足够确认性证据，")
    print("      并结合 Audit 2 的跨维剪枝率 (NoPruning% / CollapseTo1NN% / MissSide%) 与次要指标做完整机制阐释。")
    print("=" * 112)


if __name__ == "__main__":
    main()