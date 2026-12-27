"""Stage 2 Experiment: Probability Output Formalization (Laplace & Prior Smoothing + ECE).

Runs full 9 frozen UCI datasets (F2 8 pure-numeric + isolated F3 Heart) x 50 folds (5x10)
x K in {5, 10, 20, 30} on top of frozen Stage 1 `src/msni/lcc_shell.py`.
Supports `--log` and `--note` to automatically archive results into `docs/auto_run_log.md`
and `results/run_history.jsonl` via `src/sni/experiment_logger.py`.
Saves structured tables to `results/phase2/lcc_shell_stage2_prob/`.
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
from scipy import stats as scipy_stats

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from msni import baselines, datasets, lcc_shell, metrics, preprocessing, prob_calibration as pc, splits, stats
from sni.experiment_logger import log_experiment_run

DEFAULT_DATA_DIR = ROOT / "data" / "phase2"
DEFAULT_OUT_DIR = ROOT / "results" / "phase2" / "lcc_shell_stage2_prob"

F2_DATASETS: Tuple[str, ...] = ("iris", "wine", "breast_cancer", "ionosphere", "sonar", "glass", "vehicle", "pima")
F3_DATASETS: Tuple[str, ...] = ("heart",)
K_VALUES: Tuple[int, ...] = (5, 10, 20, 30)

MODEL_ORDER: Tuple[str, ...] = (
    "kNN_Raw",
    "DW-kNN_Raw",
    "SNI-Multi_Raw",
    "kNN_Prior1",
    "DW-kNN_Prior1",
    "SNI-Multi_Prior1",
    "LCC-Set_Raw",
    "LCC-W_Raw",
    "LCC-W_Lap1",
    "LCC-W_Lap1pc",
    "LCC-W_Prior1",
    "LCC-W_Prior2",
)


def _eval_fold_worker(
    args: Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int],
) -> Dict[str, Any]:
    g_fold, rep_idx, te_idx, X_tr, y_tr, X_te, y_te, n_classes = args
    y_tr = np.asarray(y_tr, dtype=np.int64)
    y_te = np.asarray(y_te, dtype=np.int64)
    gc = np.bincount(y_tr, minlength=n_classes)
    prior = pc.compute_training_prior(y_tr, n_classes)
    n_te = X_te.shape[0]

    by_k: Dict[int, Dict[str, Any]] = {}

    for k in K_VALUES:
        k_eff = min(int(k), X_tr.shape[0])
        cand_idx, cand_dists = baselines.find_exact_k_neighbors(X_tr, X_te, k=k_eff, metric="euclidean")
        cand_y = y_tr[cand_idx]
        all_act = np.ones((n_te, k_eff), dtype=bool)

        base_preds, _ = baselines.evaluate_baselines_on_fold(
            X_tr, y_tr, X_te, n_classes=n_classes, k=k_eff,
            distance_metric="euclidean", include_dw_knn=True,
            precomputed_neighbors=(cand_idx, cand_dists),
        )
        ess_knn = np.full(n_te, float(k_eff), dtype=np.float64)

        zero_m = cand_dists == 0.0
        has_z = np.any(zero_m, axis=1)
        w_dw = np.zeros((n_te, k_eff), dtype=np.float64)
        act_dw = all_act.copy()
        if np.any(has_z):
            w_dw[has_z] = zero_m[has_z].astype(np.float64)
            act_dw[has_z] = zero_m[has_z]
        if np.any(~has_z):
            w_dw[~has_z] = 1.0 / cand_dists[~has_z]
        ess_dw = pc.compute_kish_ess(w_dw, act_dw)

        slot_counts, _ = baselines.compute_shell_slots_by_index(X_tr, X_te, cand_idx)
        in_shell = slot_counts > 0
        ess_sni = pc.compute_kish_ess(slot_counts.astype(np.float64), in_shell)

        lcc_out = lcc_shell.evaluate_lcc_shell_on_fold(
            X_tr, y_tr, X_te, n_classes=n_classes, k=k_eff,
            precomputed_neighbors=(cand_idx, cand_dists),
        )
        lcc_act = lcc_out["active_mask"]
        ess_lcc = lcc_out["ess"]

        preds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
            "kNN_Raw": base_preds["kNN"],
            "DW-kNN_Raw": base_preds["DW-kNN"],
            "SNI-Multi_Raw": base_preds["SNI-Multi"],
            "LCC-Set_Raw": lcc_out["predictions"]["LCC-Set"],
            "LCC-W_Raw": lcc_out["predictions"]["LCC-W"],
        }

        for name_raw, name_sm, ess_v, act_m in (
            ("kNN_Raw", "kNN_Prior1", ess_knn, all_act),
            ("DW-kNN_Raw", "DW-kNN_Prior1", ess_dw, act_dw),
            ("SNI-Multi_Raw", "SNI-Multi_Prior1", ess_sni, in_shell),
        ):
            _, pr_r = preds[name_raw]
            pr_s = pc.smooth_probabilities(pr_r, ess_v, method="prior", alpha=1.0, class_prior=prior)
            yp_s = pc.predict_from_smoothed_proba(pr_s, gc, act_m, cand_y, cand_dists)
            preds[name_sm] = (yp_s, pr_s)

        _, pr_lcc_raw = preds["LCC-W_Raw"]
        for name_sm, meth, alp in (
            ("LCC-W_Lap1", "laplace", 1.0),
            ("LCC-W_Lap1pc", "laplace_1pc", 0.0),
            ("LCC-W_Prior1", "prior", 1.0),
            ("LCC-W_Prior2", "prior", 2.0),
        ):
            pr_s = pc.smooth_probabilities(pr_lcc_raw, ess_lcc, method=meth, alpha=alp, class_prior=prior)
            yp_s = pc.predict_from_smoothed_proba(pr_s, gc, lcc_act, cand_y, cand_dists)
            preds[name_sm] = (yp_s, pr_s)

        fold_metrics: Dict[str, Dict[str, float]] = {}
        oof_store: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for m_name in MODEL_ORDER:
            yp, pr = preds[m_name]
            ev = metrics.evaluate_predictions(y_te, yp, pr)
            fold_metrics[m_name] = {
                "accuracy": float(ev["accuracy"]),
                "macro_f1": float(ev["macro_f1"]),
                "brier": float(ev["brier"]),
                "log_loss": float(ev["log_loss"]),
                "zero_ptrue_pct": pc.compute_zero_ptrue_rate(y_te, pr),
            }
            oof_store[m_name] = (yp, pr)

        by_k[k] = {"metrics": fold_metrics, "oof": oof_store}

    return {"global_fold_id": g_fold, "repeat_idx": rep_idx, "te_idx": te_idx, "by_k": by_k}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 2: Probability Output Formalization (Laplace/Prior Smoothing + ECE)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--log", action="store_true", help="Automatically append results to docs/auto_run_log.md & results/run_history.jsonl")
    parser.add_argument("--note", type=str, default="", help="Optional run note for auto-logger")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, int(args.workers))

    print("=" * 124)
    print(f"[Stage 2] Probability Output Formalization on Frozen LCC-Shell (9 datasets x 50 folds x 4 K, workers={n_workers})")
    print("=" * 124)

    all_ds = [("F2", d) for d in F2_DATASETS] + [("F3_Heart", d) for d in F3_DATASETS]
    summary_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []

    pair_specs: Tuple[Tuple[str, str, str], ...] = (
        ("LCC-W_Lap1", "LCC-W_Raw", "SmoothVsRaw"),
        ("LCC-W_Lap1pc", "LCC-W_Raw", "SmoothVsRaw"),
        ("LCC-W_Prior1", "LCC-W_Raw", "SmoothVsRaw"),
        ("LCC-W_Prior2", "LCC-W_Raw", "SmoothVsRaw"),
        ("LCC-W_Prior1", "SNI-Multi_Raw", "Prior1VsRawBase"),
        ("LCC-W_Prior1", "SNI-Multi_Prior1", "Prior1VsSmoothBase"),
        ("LCC-W_Prior1", "kNN_Prior1", "Prior1VsSmoothBase"),
        ("LCC-W_Prior1", "DW-kNN_Prior1", "Prior1VsSmoothBase"),
        ("LCC-W_Lap1", "SNI-Multi_Prior1", "Lap1VsSmoothBase"),
        ("LCC-W_Lap1", "kNN_Prior1", "Lap1VsSmoothBase"),
        ("LCC-W_Lap1", "DW-kNN_Prior1", "Lap1VsSmoothBase"),
    )

    for scene, ds_key in all_ds:
        tds = time.perf_counter()
        ds = datasets.load_verified_dataset(ds_key, args.data_dir)
        fa, _ = splits.load_verified_splits(ds_key, args.data_dir)
        n_classes = int(len(ds.class_names))
        n_total = ds.X.shape[0]
        n_repeats = fa.shape[0] if args.repeats is None else min(int(args.repeats), fa.shape[0])

        jobs = []
        for g_fold, rep_idx, _, tr_idx, te_idx in splits.iter_folds(fa, repeats_limit=args.repeats):
            prep = preprocessing.FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
            X_tr_f = prep.fit_transform(ds.X[tr_idx])
            X_te_f = prep.transform(ds.X[te_idx])
            jobs.append((int(g_fold), int(rep_idx), te_idx, X_tr_f, ds.y[tr_idx], X_te_f, ds.y[te_idx], n_classes))

        if n_workers == 1:
            fouts = [_eval_fold_worker(j) for j in jobs]
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                fouts = list(pool.map(_eval_fold_worker, jobs))
        fouts.sort(key=lambda d: d["global_fold_id"])

        for k in K_VALUES:
            for m_name in MODEL_ORDER:
                rep_eces = np.zeros(n_repeats, dtype=np.float64)
                for r in range(n_repeats):
                    yp_oof = np.empty(n_total, dtype=np.int64)
                    pr_oof = np.empty((n_total, n_classes), dtype=np.float64)
                    for fo in fouts:
                        if fo["repeat_idx"] == r:
                            te = fo["te_idx"]
                            yp_f, pr_f = fo["by_k"][k]["oof"][m_name]
                            yp_oof[te] = yp_f
                            pr_oof[te] = pr_f
                    rep_eces[r] = pc.compute_ece(ds.y, yp_oof, pr_oof, n_bins=10)

                f_acc = np.array([fo["by_k"][k]["metrics"][m_name]["accuracy"] for fo in fouts])
                f_f1 = np.array([fo["by_k"][k]["metrics"][m_name]["macro_f1"] for fo in fouts])
                f_br = np.array([fo["by_k"][k]["metrics"][m_name]["brier"] for fo in fouts])
                f_ll = np.array([fo["by_k"][k]["metrics"][m_name]["log_loss"] for fo in fouts])
                f_z0 = np.array([fo["by_k"][k]["metrics"][m_name]["zero_ptrue_pct"] for fo in fouts])

                summary_rows.append({
                    "scene": scene,
                    "dataset": ds_key,
                    "k": k,
                    "model": m_name,
                    "accuracy": float(np.mean(f_acc)),
                    "accuracy_std": float(np.std(f_acc, ddof=1)),
                    "macro_f1": float(np.mean(f_f1)),
                    "brier": float(np.mean(f_br)),
                    "log_loss": float(np.mean(f_ll)),
                    "ece_10bin": float(np.mean(rep_eces)),
                    "ece_std": float(np.std(rep_eces, ddof=1)) if n_repeats > 1 else 0.0,
                    "zero_ptrue_pct": float(np.mean(f_z0)),
                })

            for cand_m, ref_m, fam in pair_specs:
                for met, higher in (("accuracy", True), ("macro_f1", True), ("brier", False), ("log_loss", False)):
                    v_c = np.array([fo["by_k"][k]["metrics"][cand_m][met] for fo in fouts])
                    v_r = np.array([fo["by_k"][k]["metrics"][ref_m][met] for fo in fouts])
                    nb = stats.nadeau_bengio_corrected_t_test(v_c, v_r, n_splits=5)
                    md = float(nb["mean_diff"])
                    direction = "tie" if abs(md) < 1e-12 else ("improve" if (md > 0 if higher else md < 0) else "degrade")
                    paired_rows.append({
                        "scene": scene,
                        "family": fam,
                        "dataset": ds_key,
                        "k": k,
                        "cand_model": cand_m,
                        "ref_model": ref_m,
                        "metric": met,
                        "mean_diff": md,
                        "p_raw": float(nb["p_value"]),
                        "direction": direction,
                    })

        print(f"  -> [{scene:<8s}] {ds_key:<14s} done in {time.perf_counter() - tds:5.2f}s")

    df_sum = pd.DataFrame(summary_rows)
    df_pair = pd.DataFrame(paired_rows)

    df_pair["p_holm"] = np.nan
    for (sc, cm, rm, met), grp in df_pair.groupby(["scene", "cand_model", "ref_model", "metric"]):
        df_pair.loc[grp.index, "p_holm"] = stats.holm_bonferroni_adjust(grp["p_raw"].values)

    df_sum.to_csv(args.out_dir / "stage2_prob_summary.csv", index=False)
    df_pair.to_csv(args.out_dir / "stage2_prob_paired_holm.csv", index=False)

    f2_s = df_sum[df_sum["scene"] == "F2"]
    f2_p = df_pair[df_pair["scene"] == "F2"]

    print("\n" + "=" * 124)
    print("[Stage 2 Report 1] F2 (8 pure-numeric datasets x 4 K = 32 cells) Mean Summary Across All 12 Models")
    print("=" * 124)
    log_f2_rows = []
    print(f"{'Model':<18s} | {'Acc%':>6s} | {'MacF1%':>6s} | {'Brier':>7s} | {'LogLoss':>7s} | {'ECE_10':>7s} | {'P0_All%':>7s}")
    for m_name in MODEL_ORDER:
        g = f2_s[f2_s["model"] == m_name]
        row_vals = [
            m_name,
            f"{g['accuracy'].mean():.2f}",
            f"{g['macro_f1'].mean():.2f}",
            f"{g['brier'].mean():.4f}",
            f"{g['log_loss'].mean():.4f}",
            f"{g['ece_10bin'].mean():.4f}",
            f"{g['zero_ptrue_pct'].mean():.3f}",
        ]
        log_f2_rows.append(row_vals)
        print(
            f"{m_name:<18s} | {row_vals[1]:>6s} | {row_vals[2]:>6s} | "
            f"{row_vals[3]:>7s} | {row_vals[4]:>7s} | {row_vals[5]:>7s} | {row_vals[6]:>7s}"
        )

    print("\n" + "=" * 124)
    print("[Stage 2 Report 2] F2 Holm(m=32) Paired Summary (Smoothed vs Raw & Fair Smoothed-vs-Smoothed)")
    print("=" * 124)
    log_pair_rows = []
    for cm, rm, _ in pair_specs:
        line = f"  {cm:<13s} vs {rm:<16s} |"
        cells = [f"{cm} vs {rm}"]
        for met, fmt in (("accuracy", "+5.2f"), ("brier", "+.4f"), ("log_loss", "+.4f")):
            g = f2_p[(f2_p["cand_model"] == cm) & (f2_p["ref_model"] == rm) & (f2_p["metric"] == met)]
            hi = int(((g["p_holm"] < 0.05) & (g["direction"] == "improve")).sum())
            hd = int(((g["p_holm"] < 0.05) & (g["direction"] == "degrade")).sum())
            w = int((g["direction"] == "improve").sum())
            l = int((g["direction"] == "degrade").sum())
            c_txt = f"{g['mean_diff'].mean():{fmt}} ({w}W/{l}L, H={hi}/{hd})"
            cells.append(c_txt)
            line += f" {met[:3]}:{g['mean_diff'].mean():{fmt}} ({w:2d}W/{l:2d}L, H={hi:2d}/{hd:2d}) |"
        log_pair_rows.append(cells)
        print(line)

    print("\n" + "=" * 124)
    print("[Stage 2 Report 3] Per-Dataset Spotlight at K=20 (Checking Vehicle, Ionosphere, Pima, Glass, Heart)")
    print("=" * 124)
    s20 = df_sum[(df_sum["k"] == 20) & (df_sum["model"].isin([
        "kNN_Prior1", "SNI-Multi_Raw", "SNI-Multi_Prior1", "LCC-W_Raw", "LCC-W_Lap1", "LCC-W_Prior1", "LCC-W_Prior2"
    ]))]
    print(f"{'Dataset':<13s} | {'Model':<17s} | {'Acc%':>6s} | {'MacF1%':>6s} | {'Brier':>7s} | {'LogLoss':>7s} | {'ECE_10':>7s} | {'P0_All%':>7s}")
    for ds_k in list(F2_DATASETS) + list(F3_DATASETS):
        sub = s20[s20["dataset"] == ds_k]
        for m_name in ("kNN_Prior1", "SNI-Multi_Raw", "SNI-Multi_Prior1", "LCC-W_Raw", "LCC-W_Lap1", "LCC-W_Prior1", "LCC-W_Prior2"):
            r = sub[sub["model"] == m_name].iloc[0]
            print(
                f"{ds_k:<13s} | {m_name:<17s} | {r['accuracy']:6.2f} | {r['macro_f1']:6.2f} | "
                f"{r['brier']:7.4f} | {r['log_loss']:7.4f} | {r['ece_10bin']:7.4f} | {r['zero_ptrue_pct']:7.3f}"
            )
        print("-" * 92)

    print("\n" + "=" * 124)
    print("[Stage 2 Report 4] F2 (N=8) Friedman Average Ranks at K=20 & K=30 (Including Smoothed Baselines!)")
    print("=" * 124)
    rk_models = [
        ("kNN_Prior1", "kNN_P1"),
        ("DW-kNN_Prior1", "DW_P1"),
        ("SNI-Multi_Prior1", "SNI_P1"),
        ("LCC-W_Raw", "LCC_Raw"),
        ("LCC-W_Lap1", "LCC_L1"),
        ("LCC-W_Prior1", "LCC_P1"),
        ("LCC-W_Prior2", "LCC_P2"),
    ]
    for met, higher in (("accuracy", True), ("brier", False), ("log_loss", False), ("ece_10bin", False)):
        print(f"  Metric={met}:")
        print(f"  {'K':>2s} | {'Fried_p':>8s} | " + " | ".join(f"{lbl:>8s}" for _, lbl in rk_models))
        for k in (20, 30):
            mat = np.zeros((len(F2_DATASETS), len(rk_models)), dtype=np.float64)
            for i, ds_k in enumerate(F2_DATASETS):
                sub = df_sum[(df_sum["dataset"] == ds_k) & (df_sum["k"] == k)].set_index("model")
                for j, (m_full, _) in enumerate(rk_models):
                    mat[i, j] = float(sub.loc[m_full, met])
            rk = np.vstack([scipy_stats.rankdata(-mat[i] if higher else mat[i], method="average") for i in range(len(F2_DATASETS))])
            _, p_fr = scipy_stats.friedmanchisquare(*[mat[:, j] for j in range(len(rk_models))])
            print(f"  {k:2d} | {p_fr:8.4g} | " + " | ".join(f"{r:8.2f}" for r in np.mean(rk, axis=0)))

    elapsed = time.perf_counter() - t0
    if args.log:
        md_path = log_experiment_run(
            repo_root=ROOT,
            title="Stage 2 Probability Output Formalization (LCC-Shell Laplace/Prior Smoothing & ECE)",
            script_name="experiments/phase2/run_stage2_prob_calibration.py",
            config={
                "datasets": "F2(8)+F3(heart)",
                "K": list(K_VALUES),
                "gamma": lcc_shell.DEFAULT_LCC_GAMMA,
                "tie_ridge": lcc_shell.DEFAULT_LCC_TIE_RIDGE,
                "tau": lcc_shell.DEFAULT_LCC_ACTIVE_TAU,
                "max_iter": lcc_shell.DEFAULT_LCC_MAX_ITER,
                "repeats": args.repeats if args.repeats is not None else "full_50fold",
                "elapsed_s": f"{elapsed:.2f}",
            },
            tables=[
                {
                    "subtitle": "F2 (32 cells) Mean Classification & Calibration Summary",
                    "headers": ["Model", "Acc(%)", "MacroF1(%)", "Brier", "LogLoss", "ECE_10", "P0_All(%)"],
                    "rows": log_f2_rows,
                },
                {
                    "subtitle": "F2 (m=32) Paired Holm Summary (Smoothed vs Raw & Fair Smoothed vs Smoothed)",
                    "headers": ["Comparison", "dAcc (W/L, Holm)", "dBrier (W/L, Holm)", "dLogLoss (W/L, Holm)"],
                    "rows": log_pair_rows,
                },
            ],
            note=args.note or "Stage 2 formal probability smoothing (Kish ESS Laplace/Prior) & 10-bin OOF ECE.",
        )
        print(f"\n[Auto-Logger] Appended Stage 2 run log -> {md_path} (+ results/run_history.jsonl)")

    print(f"\n=== Stage 2 Probability Formalization Complete in {elapsed:.2f}s | CSVs -> {args.out_dir} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())