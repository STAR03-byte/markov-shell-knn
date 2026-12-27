"""Stage 1 Formalization Verification: Parity, Convergence, Coordinate Scaling & Runtime Profiling.

Strictly read-only verification on all 9 frozen UCI datasets (100% of samples out-of-fold
at K in {5, 10, 20, 30}):
1. Exact bit-level parity check against audited `shell_selection_pilot.py` at pilot `max_iter=350`,
   PLUS explicit convergence audit comparing `max_iter=350` vs formal `max_iter=2000` (tracking
   weight difference, prediction flips, and non-convergence rate);
2. Full 9-dataset global coordinate scaling invariance verification across c in {0.01, 0.1, 10, 100}
   (direct solver) and end-to-end scales c in {0.25, 16.0} & {0.1, 10.0};
3. Single-query inference runtime profiling (ms/query) comparing kNN, SNI-Multi, and LCC-Shell.

Saves structured CSVs to `results/phase2/lcc_shell_stage1_formal/`.
"""

from __future__ import annotations

import argparse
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

from msni import baselines, datasets, lcc_shell, preprocessing, shell_selection_pilot as ssp, splits

DEFAULT_DATA_DIR = ROOT / "data" / "phase2"
DEFAULT_OUT_DIR = ROOT / "results" / "phase2" / "lcc_shell_stage1_formal"
ALL_9_DATASETS: Tuple[str, ...] = (
    "iris", "wine", "breast_cancer", "ionosphere", "sonar", "glass", "vehicle", "pima", "heart"
)
K_VALUES: Tuple[int, ...] = (5, 10, 20, 30)
SCALES_DIRECT: Tuple[float, ...] = (0.01, 0.1, 10.0, 100.0)
SCALES_E2E_BIN: Tuple[float, ...] = (0.25, 16.0)
SCALES_E2E_DEC: Tuple[float, ...] = (0.1, 10.0)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 1 LCC-Shell Formalization Verification & Runtime Profiling")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--repeats", type=int, default=1, help="Number of 5-fold repeats (default=1 covers 100% of samples once)")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    scale_rows: List[Dict[str, Any]] = []
    time_rows: List[Dict[str, Any]] = []
    conv_rows: List[Dict[str, Any]] = []
    max_pilot_350_diff = 0.0

    print("=" * 122)
    print(f"[Stage 1 Verification] LCC-Shell Formal Module: Parity, Convergence, Scale-Invariance & Runtime (repeats={args.repeats})")
    print("=" * 122)

    cfg_350 = lcc_shell.LCCShellConfig(max_iter=350)

    for ds_key in ALL_9_DATASETS:
        ds = datasets.load_verified_dataset(ds_key, args.data_dir)
        fa, _ = splits.load_verified_splits(ds_key, args.data_dir)
        n_classes = int(len(ds.class_names))

        folds_prep = []
        for g_fold, rep_idx, _, tr_idx, te_idx in splits.iter_folds(fa, repeats_limit=args.repeats):
            prep = preprocessing.FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
            X_tr = prep.fit_transform(ds.X[tr_idx])
            X_te = prep.transform(ds.X[te_idx])
            folds_prep.append((X_tr, ds.y[tr_idx], X_te, ds.y[te_idx]))

        n_samples_eval = sum(x[2].shape[0] for x in folds_prep)
        d_eff = folds_prep[0][0].shape[1]

        for k in K_VALUES:
            max_dir_err = {c: 0.0 for c in SCALES_DIRECT}
            max_e2e_bin_err = {c: 0.0 for c in SCALES_E2E_BIN}
            e2e_bin_pred_mismatch = {c: 0 for c in SCALES_E2E_BIN}
            max_e2e_dec_same_err = {c: 0.0 for c in SCALES_E2E_DEC}
            e2e_dec_pred_mismatch = {c: 0 for c in SCALES_E2E_DEC}
            e2e_dec_cand_diff = {c: 0 for c in SCALES_E2E_DEC}
            tr_floor_hits = 0
            iter_list: List[int] = []
            nonconv_2000_folds = 0
            hit_350_folds = 0
            max_w_diff_350_vs_2000 = 0.0
            pred_flips_350_vs_2000 = 0

            t_knn_search = 0.0
            t_sni_shell = 0.0
            t_lcc_qp = 0.0

            for X_tr, y_tr, X_te, _ in folds_prep:
                k_eff = min(int(k), X_tr.shape[0])

                ts = time.perf_counter()
                cand_idx, cand_dists = baselines.find_exact_k_neighbors(X_tr, X_te, k=k_eff, metric="euclidean")
                t_knn_search += time.perf_counter() - ts

                ts = time.perf_counter()
                baselines.compute_shell_slots_by_index(X_tr, X_te, cand_idx)
                t_sni_shell += time.perf_counter() - ts

                ts = time.perf_counter()
                out_base = lcc_shell.evaluate_lcc_shell_on_fold(
                    X_tr, y_tr, X_te, n_classes=n_classes, k=k_eff,
                    precomputed_neighbors=(cand_idx, cand_dists),
                )
                t_lcc_qp += time.perf_counter() - ts

                W_base = out_base["W_raw"]
                yp_base = out_base["predictions"]["LCC-W"][0]
                tr_floor_hits += int(out_base["solve_diag"]["n_tr_floor"])
                it_2000 = int(out_base["solve_diag"]["iters"])
                iter_list.append(it_2000)
                if it_2000 >= lcc_shell.DEFAULT_LCC_MAX_ITER:
                    nonconv_2000_folds += 1
                if it_2000 > 350:
                    hit_350_folds += 1

                # Exact bit-level parity at pilot max_iter=350 + convergence diff vs 2000
                W_pilot = ssp.solve_lcc_simplex_shell_batch(
                    X_tr, X_te, cand_idx, cand_dists, gamma=lcc_shell.DEFAULT_LCC_GAMMA
                )
                out_350 = lcc_shell.evaluate_lcc_shell_on_fold(
                    X_tr, y_tr, X_te, n_classes=n_classes, k=k_eff,
                    config=cfg_350, precomputed_neighbors=(cand_idx, cand_dists),
                )
                max_pilot_350_diff = max(max_pilot_350_diff, float(np.max(np.abs(out_350["W_raw"] - W_pilot))))
                max_w_diff_350_vs_2000 = max(max_w_diff_350_vs_2000, float(np.max(np.abs(W_base - out_350["W_raw"]))))
                pred_flips_350_vs_2000 += int(np.sum(yp_base != out_350["predictions"]["LCC-W"][0]))

                for c in SCALES_DIRECT:
                    W_c, d_c = lcc_shell.solve_lcc_weights_batch(
                        X_tr * c, X_te * c, cand_idx, cand_dists * c, return_diagnostics=True
                    )
                    tr_floor_hits += int(d_c["n_tr_floor"])
                    max_dir_err[c] = max(max_dir_err[c], float(np.max(np.abs(W_c - W_base))))

                for c in SCALES_E2E_BIN:
                    out_c = lcc_shell.evaluate_lcc_shell_on_fold(X_tr * c, y_tr, X_te * c, n_classes=n_classes, k=k_eff)
                    max_e2e_bin_err[c] = max(max_e2e_bin_err[c], float(np.max(np.abs(out_c["W_raw"] - W_base))))
                    e2e_bin_pred_mismatch[c] += int(np.sum(out_c["predictions"]["LCC-W"][0] != yp_base))

                for c in SCALES_E2E_DEC:
                    out_c = lcc_shell.evaluate_lcc_shell_on_fold(X_tr * c, y_tr, X_te * c, n_classes=n_classes, k=k_eff)
                    same_cand = np.all(out_c["cand_idx"] == cand_idx, axis=1)
                    e2e_dec_cand_diff[c] += int(np.sum(~same_cand))
                    if np.any(same_cand):
                        max_e2e_dec_same_err[c] = max(
                            max_e2e_dec_same_err[c],
                            float(np.max(np.abs(out_c["W_raw"][same_cand] - W_base[same_cand]))),
                        )
                    e2e_dec_pred_mismatch[c] += int(np.sum(out_c["predictions"]["LCC-W"][0] != yp_base))

            conv_rows.append({
                "dataset": ds_key,
                "k": k,
                "n_queries": n_samples_eval,
                "n_folds": len(folds_prep),
                "mean_iters_2000": float(np.mean(iter_list)),
                "max_iters_2000": int(np.max(iter_list)),
                "folds_gt_350": hit_350_folds,
                "folds_nonconv_2000": nonconv_2000_folds,
                "max_w_diff_350_vs_2000": max_w_diff_350_vs_2000,
                "pred_flips_350_vs_2000": pred_flips_350_vs_2000,
            })

            scale_rows.append({
                "dataset": ds_key,
                "d_eff": d_eff,
                "k": k,
                "n_queries": n_samples_eval,
                "tr_floor_hits": tr_floor_hits,
                "direct_max_err_c0.01": max_dir_err[0.01],
                "direct_max_err_c0.1": max_dir_err[0.1],
                "direct_max_err_c10": max_dir_err[10.0],
                "direct_max_err_c100": max_dir_err[100.0],
                "e2e_bin_max_err_c0.25": max_e2e_bin_err[0.25],
                "e2e_bin_max_err_c16": max_e2e_bin_err[16.0],
                "e2e_bin_pred_mismatches": e2e_bin_pred_mismatch[0.25] + e2e_bin_pred_mismatch[16.0],
                "e2e_dec_same_cand_max_err": max(max_e2e_dec_same_err[0.1], max_e2e_dec_same_err[10.0]),
                "e2e_dec_cand_tie_flips_c0.1_10": e2e_dec_cand_diff[0.1] + e2e_dec_cand_diff[10.0],
                "e2e_dec_pred_mismatches_c0.1_10": e2e_dec_pred_mismatch[0.1] + e2e_dec_pred_mismatch[10.0],
            })

            ms_knn = 1000.0 * t_knn_search / n_samples_eval
            ms_sni_tot = 1000.0 * (t_knn_search + t_sni_shell) / n_samples_eval
            ms_lcc_qp = 1000.0 * t_lcc_qp / n_samples_eval
            ms_lcc_tot = 1000.0 * (t_knn_search + t_lcc_qp) / n_samples_eval
            time_rows.append({
                "dataset": ds_key,
                "n_train_fold": folds_prep[0][0].shape[0],
                "d_eff": d_eff,
                "k": k,
                "mean_fista_iters": float(np.mean(iter_list)),
                "knn_ms_per_q": ms_knn,
                "sni_total_ms_per_q": ms_sni_tot,
                "lcc_qp_only_ms_per_q": ms_lcc_qp,
                "lcc_total_ms_per_q": ms_lcc_tot,
            })

    df_conv = pd.DataFrame(conv_rows)
    df_scale = pd.DataFrame(scale_rows)
    df_time = pd.DataFrame(time_rows)
    df_conv.to_csv(args.out_dir / "stage1_convergence_audit.csv", index=False)
    df_scale.to_csv(args.out_dir / "stage1_scale_invariance_audit.csv", index=False)
    df_time.to_csv(args.out_dir / "stage1_runtime_profile.csv", index=False)

    print(f"\n[Check 1A] Bit-Level Parity vs Pilot (`max_iter=350`) : max |diff| = {max_pilot_350_diff:.3e} (assert <= 1e-14)")
    assert max_pilot_350_diff <= 1e-14

    print("\n[Check 1B] Convergence Audit (`max_iter=350` pilot cap vs formal `max_iter=2000`, all 9 ds x 4 K):")
    tot_q = int(df_conv["n_queries"].sum())
    tot_flips = int(df_conv["pred_flips_350_vs_2000"].sum())
    tot_nc = int(df_conv["folds_nonconv_2000"].sum())
    print(f"  Total queries checked: {tot_q} | Non-converged folds at max_iter=2000: {tot_nc} | Total pred flips (350 vs 2000): {tot_flips}")
    c20 = df_conv[df_conv["k"] == 20]
    print(f"  {'Dataset':<13s} | {'K=20 MeanIt':>11s} | {'MaxIt':>5s} | {'Folds>350':>9s} | {'Max|dW|':>9s} | {'PredFlips':>9s}")
    for _, r in c20.iterrows():
        print(
            f"  {r['dataset']:<13s} | {r['mean_iters_2000']:11.1f} | {int(r['max_iters_2000']):5d} | "
            f"{int(r['folds_gt_350']):4d}/{int(r['n_folds']):<4d} | {r['max_w_diff_350_vs_2000']:9.2e} | {int(r['pred_flips_350_vs_2000']):9d}"
        )

    print("\n[Check 2] Global Coordinate Scaling Invariance Across All 9 Datasets (K=20 summary, all 4 K saved to CSV):")
    print(f"{'Dataset':<13s} | {'n_q':>4s} | {'trFlr':>5s} | {'Dir(0.01)':>9s} | {'Dir(0.1)':>9s} | {'Dir(10)':>9s} | {'Dir(100)':>9s} | {'E2E_BinErr':>10s} | {'DecSameErr':>10s} | {'DecTieFlp':>9s} | {'DecPredMis':>10s}")
    s20 = df_scale[df_scale["k"] == 20]
    for _, r in s20.iterrows():
        e2e_b = max(r["e2e_bin_max_err_c0.25"], r["e2e_bin_max_err_c16"])
        print(
            f"{r['dataset']:<13s} | {int(r['n_queries']):4d} | {int(r['tr_floor_hits']):5d} | "
            f"{r['direct_max_err_c0.01']:9.2e} | {r['direct_max_err_c0.1']:9.2e} | "
            f"{r['direct_max_err_c10']:9.2e} | {r['direct_max_err_c100']:9.2e} | "
            f"{e2e_b:10.2e} | {r['e2e_dec_same_cand_max_err']:10.2e} | "
            f"{int(r['e2e_dec_cand_tie_flips_c0.1_10']):9d} | {int(r['e2e_dec_pred_mismatches_c0.1_10']):10d}"
        )
    print(f"All-36 (9 ds x 4 K) max direct scaling diff : {df_scale[['direct_max_err_c0.01','direct_max_err_c0.1','direct_max_err_c10','direct_max_err_c100']].to_numpy().max():.3e}")
    print(f"All-36 max E2E binary scaling diff          : {df_scale[['e2e_bin_max_err_c0.25','e2e_bin_max_err_c16']].to_numpy().max():.3e} | pred mismatches = {int(df_scale['e2e_bin_pred_mismatches'].sum())}")
    print(f"All-36 max E2E decimal same-cand diff       : {df_scale['e2e_dec_same_cand_max_err'].max():.3e} | tie flips = {int(df_scale['e2e_dec_cand_tie_flips_c0.1_10'].sum())} | pred mismatches = {int(df_scale['e2e_dec_pred_mismatches_c0.1_10'].sum())}")

    print("\n[Check 3] Single-Query Wall-Clock Runtime Profile at K=20 (ms / query, single-threaded):")
    print(f"{'Dataset':<13s} | {'n_tr':>4s} | {'d':>3s} | {'FISTA_it':>8s} | {'kNN(ms)':>8s} | {'SNI(ms)':>8s} | {'LCC_QP(ms)':>10s} | {'LCC_Tot(ms)':>11s}")
    t20 = df_time[df_time["k"] == 20]
    for _, r in t20.iterrows():
        print(
            f"{r['dataset']:<13s} | {int(r['n_train_fold']):4d} | {int(r['d_eff']):3d} | "
            f"{r['mean_fista_iters']:8.1f} | {r['knn_ms_per_q']:8.4f} | {r['sni_total_ms_per_q']:8.4f} | "
            f"{r['lcc_qp_only_ms_per_q']:10.4f} | {r['lcc_total_ms_per_q']:11.4f}"
        )

    print(f"\n=== Stage 1 Formal Verification Complete in {time.perf_counter() - t0:.2f}s | CSVs -> {args.out_dir} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())