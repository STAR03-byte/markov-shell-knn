"""Full 9-Dataset Shell-Selection Verification Runner (F2 8 Pure-Numeric + Isolated F3 Heart).

Reuses the verified `msni.shell_selection_pilot` engine (zero modification to `src/sni/` or
frozen Step 2.1 modules) across ALL 9 frozen datasets x 5x10 = 50 folds x K in {5, 10, 20, 30}:
- Scene F2 (8 pure-numeric): iris, wine, breast_cancer, ionosphere, sonar, glass, vehicle, pima
- Scene F3 (mixed-attribute, strictly isolated): heart

Saves 5 artifacts to `results/phase2/shell_selection_full9/`:
1. `f2_summary.csv`
2. `f2_paired_tests_holm.csv`       (Nadeau & Bengio + Holm m=32 per (model, ref, metric))
3. `f3_heart_summary.csv`
4. `f3_heart_paired_tests_holm.csv` (Nadeau & Bengio + Holm m=4 per (model, ref, metric))
5. `run_meta.json`

Usage:
    python experiments/phase2/run_shell_selection_full9.py --log
    python experiments/phase2/run_shell_selection_full9.py --workers 4 --log --note "Full 9-dataset LCC-Shell vs JointSNI verification"
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy
import sklearn

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from msni import datasets, metrics, preprocessing, shell_selection_pilot as ssp, splits, stats

SPEC_VERSION = "Shell-Selection Full-9 Verification (Candidate B JointSNI & Candidate D1 LCC-Shell)"
DEFAULT_DATA_DIR = ROOT / "data" / "phase2"
DEFAULT_OUT_DIR = ROOT / "results" / "phase2" / "shell_selection_full9"

F2_DATASETS: Tuple[str, ...] = (
    "iris",
    "wine",
    "breast_cancer",
    "ionosphere",
    "sonar",
    "glass",
    "vehicle",
    "pima",
)
F3_DATASETS: Tuple[str, ...] = ("heart",)
K_VALUES: Tuple[int, ...] = (5, 10, 20, 30)

# Primary candidate models compared against frozen baselines (and SM-kNN-LCC for LCC models)
EVAL_CANDIDATES: Tuple[str, ...] = (
    "JointSNI-Multi_lam0.20",
    "JointSNI-Multi_lam0.35",
    "JointSNI-Multi_lam0.50",
    "TieSplitSNI-Multi_lam0.00",
    "TieSplitSNI-Multi_lam0.35",
    "LCC-W_g0.01",
    "LCC-W_g0.05",
    "LCC-W_g0.15",
    "LCC-Set_g0.01",
    "LCC-Set_g0.05",
    "LCC-Set_g0.15",
)
REF_BASELINES: Tuple[str, ...] = ("SNI-Multi", "SNI-Set", "kNN", "DW-kNN")


def _run_fold_worker(
    args: Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, Tuple[int, ...]],
) -> Dict[str, Any]:
    g_fold, rep_idx, te_idx, X_tr, y_tr, X_te, y_te, n_classes, k_values = args
    by_k: Dict[int, Dict[str, Any]] = {}
    for k in k_values:
        res = ssp.evaluate_shell_selection_pilot_on_fold(X_tr, y_tr, X_te, n_classes=n_classes, k=k)
        orig_act = res["orig_active"]
        y_1nn = res["y_1nn"]
        m_out: Dict[str, Dict[str, Any]] = {}
        for m_name, sr in res["models"].items():
            ev = metrics.evaluate_predictions(y_te, sr.y_pred, sr.proba)
            jacc = ssp.compute_shell_jaccard_vs_orig(sr.active_mask, orig_act)
            m_out[m_name] = {
                "y_pred": sr.y_pred,
                "accuracy": float(ev["accuracy"]),
                "brier": float(ev["brier"]),
                "log_loss": float(ev["log_loss"]),
                "s_uniq": float(np.mean(sr.s_uniq)),
                "ess": float(np.nanmean(sr.ess)),
                "mean_shell_dist": float(np.nanmean(sr.mean_shell_dist)),
                "w_shell_dist": float(np.nanmean(sr.weighted_shell_dist)),
                "jaccard_vs_orig": float(np.mean(jacc)),
                "agree_1nn_pct": 100.0 * float(np.mean(sr.y_pred == y_1nn)),
            }
        by_k[k] = m_out
    return {
        "global_fold_id": g_fold,
        "repeat_idx": rep_idx,
        "test_idx": te_idx,
        "y_test": y_te,
        "by_k": by_k,
    }


def _apply_holm_by_family(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Apply Holm-Bonferroni step-down adjustment within each (scene, model, ref_model, metric) family."""
    out = [dict(r) for r in rows]
    groups: Dict[Tuple[str, str, str, str], List[int]] = {}
    for idx, r in enumerate(out):
        key = (r["scene"], r["model"], r["ref_model"], r["metric"])
        groups.setdefault(key, []).append(idx)
    for idxs in groups.values():
        p_raws = [out[i]["p_raw"] for i in idxs]
        adj = stats.holm_bonferroni_adjust(p_raws)
        for i, ph in zip(idxs, adj.tolist()):
            out[i]["family_size_m"] = len(idxs)
            out[i]["p_holm"] = float(ph) if np.isfinite(ph) else np.nan
    return out


def _get_git_rev(repo_root: Path) -> str:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=repo_root, stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo_root, stderr=subprocess.DEVNULL, text=True
        ).strip()
        return f"{commit}{'-dirty' if dirty else ''}"
    except Exception:
        return "unknown"


def _append_auto_run_log(
    repo_root: Path,
    title: str,
    script_rel: str,
    config: Dict[str, Any],
    tables: List[Dict[str, Any]],
    note: str = "",
) -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    git_rev = _get_git_rev(repo_root)

    results_dir = repo_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / "run_history.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({
            "timestamp": timestamp,
            "git_rev": git_rev,
            "title": title,
            "script": script_rel,
            "config": config,
            "tables": tables,
            "note": note,
        }, ensure_ascii=False) + "\n")

    docs_dir = repo_root / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    md_path = docs_dir / "auto_run_log.md"
    if not md_path.exists():
        md_path.write_text("# 实验自动运行日志（Auto Run Log）\n\n", encoding="utf-8")

    cfg_str = ", ".join(f"`{k}={v}`" for k, v in config.items())
    lines = [
        f"## [{timestamp}] {title}",
        f"- **脚本**：`{script_rel}` | **Git**：`{git_rev}`",
        f"- **配置**：{cfg_str}",
    ]
    if note:
        lines.append(f"- **备注**：{note}")
    lines.append("")
    for tbl in tables:
        lines.append(f"### {tbl['subtitle']}")
        headers = tbl["headers"]
        lines.append("| " + " | ".join(str(h) for h in headers) + " |")
        lines.append("| " + " | ".join(":---:" for _ in headers) + " |")
        for row in tbl["rows"]:
            lines.append("| " + " | ".join(str(c) for c in row) + " |")
        lines.append("")
    lines.append("---\n")
    with md_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return md_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Full 9-Dataset Shell-Selection Verification Runner")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--repeats", type=int, default=None, help="Limit repeats (None = full 10 repeats = 50 folds)")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--log", action="store_true", help="Append summary to docs/auto_run_log.md")
    parser.add_argument("--note", type=str, default="", help="Optional note for auto_run_log.md")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, int(args.workers))

    print(f"[{SPEC_VERSION}] Running F2 (8 datasets) + F3 (Heart) | K={list(K_VALUES)} | workers={n_workers}")

    f2_sum_rows: List[Dict[str, Any]] = []
    f2_pair_rows: List[Dict[str, Any]] = []
    f3_sum_rows: List[Dict[str, Any]] = []
    f3_pair_rows: List[Dict[str, Any]] = []
    ds_audit: Dict[str, Any] = {}

    all_scene_ds = [("F2", d) for d in F2_DATASETS] + [("F3_Heart", d) for d in F3_DATASETS]

    for scene, ds_key in all_scene_ds:
        tds0 = time.perf_counter()
        ds = datasets.load_verified_dataset(ds_key, args.data_dir)
        fa, _ = splits.load_verified_splits(ds_key, args.data_dir)
        n_samples = int(ds.X.shape[0])
        n_classes = int(len(ds.class_names))

        jobs = []
        d_eff_set = set()
        for g_fold, rep_idx, _, tr_idx, te_idx in splits.iter_folds(fa, repeats_limit=args.repeats):
            prep = preprocessing.FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
            X_tr_f = prep.fit_transform(ds.X[tr_idx])
            X_te_f = prep.transform(ds.X[te_idx])
            d_eff_set.add(int(X_tr_f.shape[1]))
            jobs.append((int(g_fold), int(rep_idx), te_idx, X_tr_f, ds.y[tr_idx], X_te_f, ds.y[te_idx], n_classes, K_VALUES))

        if n_workers == 1:
            fouts = [_run_fold_worker(j) for j in jobs]
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                fouts = list(pool.map(_run_fold_worker, jobs))
        fouts.sort(key=lambda d: d["global_fold_id"])
        repeats = sorted({fo["repeat_idx"] for fo in fouts})
        model_names = list(fouts[0]["by_k"][K_VALUES[0]].keys())

        target_sum = f2_sum_rows if scene == "F2" else f3_sum_rows
        target_pair = f2_pair_rows if scene == "F2" else f3_pair_rows

        for k in K_VALUES:
            fold_acc = {m: np.array([fo["by_k"][k][m]["accuracy"] for fo in fouts]) for m in model_names}
            fold_br = {m: np.array([fo["by_k"][k][m]["brier"] for fo in fouts]) for m in model_names}
            fold_ll = {m: np.array([fo["by_k"][k][m]["log_loss"] for fo in fouts]) for m in model_names}
            fold_f1_oof = {}

            for m in model_names:
                f1s = []
                for r in repeats:
                    y_t_all = np.empty(n_samples, dtype=np.int64)
                    y_p_all = np.empty(n_samples, dtype=np.int64)
                    for fo in fouts:
                        if fo["repeat_idx"] == r:
                            y_t_all[fo["test_idx"]] = fo["y_test"]
                            y_p_all[fo["test_idx"]] = fo["by_k"][k][m]["y_pred"]
                    f1s.append(float(metrics.compute_macro_f1(y_t_all, y_p_all)))
                fold_f1_oof[m] = np.array(f1s, dtype=np.float64)

            for m in model_names:
                acc_m = float(np.mean(fold_acc[m]))
                br_m = float(np.mean(fold_br[m]))
                ll_m = float(np.mean(fold_ll[m]))
                f1_m = float(np.mean(fold_f1_oof[m]))
                f1_s = float(np.std(fold_f1_oof[m], ddof=1)) if fold_f1_oof[m].size > 1 else 0.0
                target_sum.append({
                    "scene": scene,
                    "dataset": ds_key,
                    "d_eff": int(next(iter(d_eff_set))),
                    "k": k,
                    "n_folds": len(fouts),
                    "model": m,
                    "accuracy": acc_m,
                    "accuracy_fold_std": float(np.std(fold_acc[m], ddof=1)),
                    "macro_f1": f1_m,
                    "macro_f1_rep_std": f1_s,
                    "brier": br_m,
                    "log_loss": ll_m,
                    "s_uniq": float(np.mean([fo["by_k"][k][m]["s_uniq"] for fo in fouts])),
                    "ess": float(np.mean([fo["by_k"][k][m]["ess"] for fo in fouts])),
                    "mean_shell_dist": float(np.mean([fo["by_k"][k][m]["mean_shell_dist"] for fo in fouts])),
                    "w_shell_dist": float(np.mean([fo["by_k"][k][m]["w_shell_dist"] for fo in fouts])),
                    "jaccard_vs_orig": float(np.mean([fo["by_k"][k][m]["jaccard_vs_orig"] for fo in fouts])),
                    "agree_1nn_pct": float(np.mean([fo["by_k"][k][m]["agree_1nn_pct"] for fo in fouts])),
                    "dAcc_vs_SNI_Multi": acc_m - float(np.mean(fold_acc["SNI-Multi"])),
                    "dAcc_vs_kNN": acc_m - float(np.mean(fold_acc["kNN"])),
                    "dAcc_vs_DWkNN": acc_m - float(np.mean(fold_acc["DW-kNN"])),
                    "dBrier_vs_SNI_Multi": br_m - float(np.mean(fold_br["SNI-Multi"])),
                    "dLL_vs_SNI_Multi": ll_m - float(np.mean(fold_ll["SNI-Multi"])),
                })

            for m in EVAL_CANDIDATES:
                if m not in fold_acc:
                    continue
                refs = list(REF_BASELINES)
                if m.startswith("LCC-W_") or m.startswith("LCC-Set_"):
                    gtag = m.split("_", 1)[1]
                    refs.append(f"SM-kNN-LCC_{gtag}")
                for ref in refs:
                    ref_label = "SM-kNN-LCC" if ref.startswith("SM-kNN-LCC_") else ref
                    for met_name, vec_m, vec_r, higher_better in (
                        ("accuracy", fold_acc[m], fold_acc[ref], True),
                        ("brier", fold_br[m], fold_br[ref], False),
                        ("log_loss", fold_ll[m], fold_ll[ref], False),
                    ):
                        nb = stats.nadeau_bengio_corrected_t_test(vec_m, vec_r, n_splits=5)
                        diff = float(nb["mean_diff"])
                        direction = (
                            "improve" if ((diff > 0 and higher_better) or (diff < 0 and not higher_better))
                            else ("degrade" if ((diff < 0 and higher_better) or (diff > 0 and not higher_better)) else "tie")
                        )
                        target_pair.append({
                            "scene": scene,
                            "dataset": ds_key,
                            "k": k,
                            "model": m,
                            "ref_model": ref_label,
                            "ref_model_exact": ref,
                            "metric": met_name,
                            "mean_diff": diff,
                            "direction": direction,
                            "t_stat": float(nb.get("t_stat", np.nan)),
                            "p_raw": float(nb["p_value"]),
                        })

        ds_audit[ds_key] = {"scene": scene, "n_samples": n_samples, "d_eff": int(next(iter(d_eff_set))), "folds": len(fouts)}
        print(f"  -> [{scene:<8s}] {ds_key:<14s} done in {time.perf_counter() - tds0:5.2f}s (d_eff={ds_audit[ds_key]['d_eff']}, folds={len(fouts)})")

    f2_pair_adj = _apply_holm_by_family(f2_pair_rows)
    f3_pair_adj = _apply_holm_by_family(f3_pair_rows)

    df_f2_sum = pd.DataFrame(f2_sum_rows)
    df_f2_pair = pd.DataFrame(f2_pair_adj)
    df_f3_sum = pd.DataFrame(f3_sum_rows)
    df_f3_pair = pd.DataFrame(f3_pair_adj)

    df_f2_sum.to_csv(out_dir / "f2_summary.csv", index=False)
    df_f2_pair.to_csv(out_dir / "f2_paired_tests_holm.csv", index=False)
    df_f3_sum.to_csv(out_dir / "f3_heart_summary.csv", index=False)
    df_f3_pair.to_csv(out_dir / "f3_heart_paired_tests_holm.csv", index=False)

    elapsed = time.perf_counter() - t0
    meta = {
        "spec_version": SPEC_VERSION,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "elapsed_sec": round(elapsed, 3),
        "git_rev": _get_git_rev(ROOT),
        "environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "pandas_version": pd.__version__,
            "scikit_learn_version": sklearn.__version__,
        },
        "config": {
            "f2_datasets": list(F2_DATASETS),
            "f3_datasets": list(F3_DATASETS),
            "k_values": list(K_VALUES),
            "joint_lambdas": list(ssp.JOINT_LAMBDAS),
            "lcc_gammas": list(ssp.LCC_GAMMAS),
            "lcc_active_tau": ssp.LCC_ACTIVE_TAU,
            "repeats_limit": args.repeats,
            "workers": n_workers,
        },
        "datasets_audit": ds_audit,
        "output_files": [
            "f2_summary.csv",
            "f2_paired_tests_holm.csv",
            "f3_heart_summary.csv",
            "f3_heart_paired_tests_holm.csv",
            "run_meta.json",
        ],
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== {SPEC_VERSION} Complete in {elapsed:.2f}s | 5/5 files saved -> {out_dir} ===")

    if args.log:
        df_all = pd.concat([df_f2_sum, df_f3_sum], ignore_index=True)
        k20 = df_all[df_all["k"] == 20]
        rows_md = []
        for ds_k in list(F2_DATASETS) + list(F3_DATASETS):
            sub = k20[k20["dataset"] == ds_k].set_index("model")
            rows_md.append([
                ds_k,
                f"{sub.loc['kNN', 'accuracy']:.2f}",
                f"{sub.loc['DW-kNN', 'accuracy']:.2f}",
                f"{sub.loc['SNI-Multi', 'accuracy']:.2f}",
                f"{sub.loc['JointSNI-Multi_lam0.35', 'accuracy']:.2f}",
                f"{sub.loc['LCC-W_g0.01', 'accuracy']:.2f}",
                f"{sub.loc['LCC-W_g0.05', 'accuracy']:.2f}",
                f"{sub.loc['LCC-Set_g0.05', 'accuracy']:.2f}",
                f"{sub.loc['SM-kNN-LCC_g0.05', 'accuracy']:.2f}",
            ])
        log_path = _append_auto_run_log(
            repo_root=ROOT,
            title="Shell-Selection Full-9 Verification (JointSNI vs LCC-Shell vs Frozen Baselines)",
            script_rel="experiments/phase2/run_shell_selection_full9.py",
            config={"datasets": "F2(8)+F3(Heart)", "K": list(K_VALUES), "elapsed_s": round(elapsed, 2)},
            tables=[{
                "subtitle": "All 9 Frozen Datasets Accuracy(%) Snapshot at K=20 (5x10 Folds)",
                "headers": ["Dataset", "kNN", "DW-kNN", "SNI-Multi", "Joint0.35", "LCC-W(0.01)", "LCC-W(0.05)", "LCC-Set(0.05)", "SM-kNN(LCC)"],
                "rows": rows_md,
            }],
            note=args.note,
        )
        print(f"[Auto-Log] Appended summary -> {log_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())