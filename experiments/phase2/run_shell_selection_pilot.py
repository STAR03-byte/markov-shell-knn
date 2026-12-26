"""Small-Scale Shell-Selection Verification Pilot Runner (4 Representative Frozen Datasets).

Evaluates and prints a clean side-by-side comparison of:
- Frozen baselines: `kNN`, `DW-kNN`, `SNI-Multi`, `SNI-Set`
- Candidate B (Joint-Distance Shell Selection `J_a`): `JointSNI-Multi/Set` (lam=0.00, 0.20, 0.35, 0.50)
  and `TieSplitSNI-Multi/Set` (lam=0.00, 0.35)
- Candidate D1 (Delaunay-Lifted Local Convex Reconstruction Shell): `LCC-W`, `LCC-Set`,
  and anti-confounding control `SM-kNN-LCC` (gamma=0.01, 0.05, 0.15)

Outputs:
- `results/phase2/shell_selection_pilot/pilot_summary.csv`
- `results/phase2/shell_selection_pilot/pilot_paired_tests.csv`

Usage:
    python experiments/phase2/run_shell_selection_pilot.py
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from msni import datasets, metrics, preprocessing, shell_selection_pilot as ssp, splits, stats

DEFAULT_DATA_DIR = ROOT / "data" / "phase2"
DEFAULT_OUT_DIR = ROOT / "results" / "phase2" / "shell_selection_pilot"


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
    return {"global_fold_id": g_fold, "repeat_idx": rep_idx, "test_idx": te_idx, "y_test": y_te, "by_k": by_k}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Small-Scale Shell-Selection Verification Pilot")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--repeats", type=int, default=None, help="Limit repeats (None = full 10 repeats = 50 folds)")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, int(args.workers))
    k_values = ssp.PILOT_KS

    summary_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []

    print(f"[Shell-Selection Pilot] Datasets={list(ssp.PILOT_DATASETS)} | K={list(k_values)} | workers={n_workers}")

    for ds_key in ssp.PILOT_DATASETS:
        tds0 = time.perf_counter()
        ds = datasets.load_verified_dataset(ds_key, args.data_dir)
        fa, _ = splits.load_verified_splits(ds_key, args.data_dir)
        n_samples = int(ds.X.shape[0])
        n_classes = int(len(ds.class_names))

        jobs = []
        for g_fold, rep_idx, _, tr_idx, te_idx in splits.iter_folds(fa, repeats_limit=args.repeats):
            prep = preprocessing.FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
            X_tr_f = prep.fit_transform(ds.X[tr_idx])
            X_te_f = prep.transform(ds.X[te_idx])
            jobs.append((int(g_fold), int(rep_idx), te_idx, X_tr_f, ds.y[tr_idx], X_te_f, ds.y[te_idx], n_classes, k_values))

        if n_workers == 1:
            fouts = [_run_fold_worker(j) for j in jobs]
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                fouts = list(pool.map(_run_fold_worker, jobs))
        fouts.sort(key=lambda d: d["global_fold_id"])
        repeats = sorted({fo["repeat_idx"] for fo in fouts})
        model_names = list(fouts[0]["by_k"][k_values[0]].keys())

        for k in k_values:
            fold_acc = {m: np.array([fo["by_k"][k][m]["accuracy"] for fo in fouts]) for m in model_names}
            fold_br = {m: np.array([fo["by_k"][k][m]["brier"] for fo in fouts]) for m in model_names}
            fold_ll = {m: np.array([fo["by_k"][k][m]["log_loss"] for fo in fouts]) for m in model_names}

            oof_f1: Dict[str, float] = {}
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
                oof_f1[m] = float(np.mean(f1s))

            for m in model_names:
                acc_m = float(np.mean(fold_acc[m]))
                br_m = float(np.mean(fold_br[m]))
                ll_m = float(np.mean(fold_ll[m]))
                summary_rows.append({
                    "dataset": ds_key,
                    "k": k,
                    "model": m,
                    "accuracy": acc_m,
                    "macro_f1": oof_f1[m],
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
                    "dLL_vs_SNI_Multi": ll_m - float(np.mean(fold_ll["SNI-Multi"])),
                })

                if m not in ("kNN", "DW-kNN", "SNI-Multi", "SNI-Set"):
                    nb_acc = stats.nadeau_bengio_corrected_t_test(fold_acc[m], fold_acc["SNI-Multi"], n_splits=5)
                    nb_ll = stats.nadeau_bengio_corrected_t_test(fold_ll[m], fold_ll["SNI-Multi"], n_splits=5)
                    sm_dacc = sm_p = np.nan
                    if m.startswith("LCC-W_") or m.startswith("LCC-Set_"):
                        gtag = m.split("_", 1)[1]
                        nb_sm = stats.nadeau_bengio_corrected_t_test(fold_acc[m], fold_acc[f"SM-kNN-LCC_{gtag}"], n_splits=5)
                        sm_dacc = float(nb_sm["mean_diff"])
                        sm_p = float(nb_sm["p_value"])
                    paired_rows.append({
                        "dataset": ds_key,
                        "k": k,
                        "model": m,
                        "dAcc_vs_SNI_Multi": float(nb_acc["mean_diff"]),
                        "p_raw_acc_vs_SNI_Multi": float(nb_acc["p_value"]),
                        "dLL_vs_SNI_Multi": float(nb_ll["mean_diff"]),
                        "p_raw_ll_vs_SNI_Multi": float(nb_ll["p_value"]),
                        "dAcc_vs_SM_kNN": sm_dacc,
                        "p_raw_acc_vs_SM_kNN": sm_p,
                    })

        print(f"  -> {ds_key:<10s} done in {time.perf_counter() - tds0:5.2f}s (folds={len(fouts)})")

    df_sum = pd.DataFrame(summary_rows)
    df_pair = pd.DataFrame(paired_rows)
    df_sum.to_csv(args.out_dir / "pilot_summary.csv", index=False)
    df_pair.to_csv(args.out_dir / "pilot_paired_tests.csv", index=False)

    key_models = [
        "kNN", "DW-kNN", "SNI-Multi", "SNI-Set",
        "JointSNI-Multi_lam0.20", "JointSNI-Multi_lam0.35", "JointSNI-Multi_lam0.50",
        "TieSplitSNI-Multi_lam0.00", "TieSplitSNI-Multi_lam0.35",
        "LCC-W_g0.01", "LCC-W_g0.05", "LCC-W_g0.15",
        "LCC-Set_g0.05", "SM-kNN-LCC_g0.05",
    ]
    for ds_key in ssp.PILOT_DATASETS:
        print("\n" + "=" * 116)
        print(f"[Dataset: {ds_key}] Shell Selection Behavior & Performance Across K = 5, 10, 20, 30")
        print("=" * 116)
        for k in (5, 10, 20, 30):
            sub = df_sum[(df_sum["dataset"] == ds_key) & (df_sum["k"] == k) & (df_sum["model"].isin(key_models))]
            print(f"\n--- {ds_key} | K={k} ---")
            print(f"{'Model':<26s} | {'Acc%':>6s} | {'dSNI':>6s} | {'F1%':>6s} | {'Brier':>6s} | {'LogL':>6s} | {'|Su|':>5s} | {'ESS':>5s} | {'JaccO':>5s} | {'mDist':>5s} | {'Ag1NN':>5s}")
            for m in key_models:
                row_df = sub[sub["model"] == m]
                if row_df.empty:
                    continue
                r = row_df.iloc[0]
                print(
                    f"{m:<26s} | {r['accuracy']:6.2f} | {r['dAcc_vs_SNI_Multi']:+6.2f} | {r['macro_f1']:6.2f} | "
                    f"{r['brier']:6.4f} | {r['log_loss']:6.4f} | {r['s_uniq']:5.2f} | {r['ess']:5.2f} | "
                    f"{r['jaccard_vs_orig']:5.3f} | {r['mean_shell_dist']:5.3f} | {r['agree_1nn_pct']:5.1f}"
                )

    print(f"\n=== Shell-Selection Pilot Complete in {time.perf_counter() - t0:.2f}s | saved -> {args.out_dir} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())