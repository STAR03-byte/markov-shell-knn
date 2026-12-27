"""Read-Only Forensic Mechanism & Statistical Audit for Frozen Full-9 LCC-Shell Results.

Strictly read-only audit:
- Does NOT modify `src/sni/`, frozen Step 2.1 modules, `src/msni/shell_selection_pilot.py`,
  or any file in `results/phase2/shell_selection_full9/`.
- Does NOT introduce any new candidate algorithm, probability smoothing, or gamma tuning.
- Replays exact frozen `shell_selection_pilot` computations on all 9 datasets x 50 folds x 4 K,
  asserts bit-level reproducibility (max |diff| < 1e-11) against frozen `f2_summary.csv` &
  `f3_heart_summary.csv`, and saves forensic audit tables to `results/phase2/shell_selection_full9_audit/`.

Usage:
    python experiments/phase2/audit_lcc_shell_full9.py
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

from msni import baselines, datasets, metrics, preprocessing, shell_selection_pilot as ssp, splits, stats

DEFAULT_DATA_DIR = ROOT / "data" / "phase2"
DEFAULT_FROZEN_DIR = ROOT / "results" / "phase2" / "shell_selection_full9"
DEFAULT_AUDIT_DIR = ROOT / "results" / "phase2" / "shell_selection_full9_audit"

F2_DATASETS: Tuple[str, ...] = ("iris", "wine", "breast_cancer", "ionosphere", "sonar", "glass", "vehicle", "pima")
F3_DATASETS: Tuple[str, ...] = ("heart",)
PILOT_3_F2: Tuple[str, ...] = ("iris", "sonar", "vehicle")
UNSEEN_5_F2: Tuple[str, ...] = ("wine", "breast_cancer", "ionosphere", "glass", "pima")
K_VALUES: Tuple[int, ...] = (5, 10, 20, 30)
GAMMAS: Tuple[float, ...] = ssp.LCC_GAMMAS
TAU_SWEEP: Tuple[float, ...] = (0.0, 1e-6, 1e-4, 1e-3, 1e-2)
LL_EPS: float = 1e-6


def _banner(title: str) -> None:
    print("\n" + "=" * 120)
    print(title)
    print("=" * 120)


def _per_sample_prob_stats(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray,
) -> Dict[str, Any]:
    """Compute exact per-sample accuracy, Brier, Log-Loss, p_true==0 clip share, and error confidence."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    P = np.asarray(proba, dtype=np.float64)
    n, nc = P.shape
    rows = np.arange(n)

    err = (y_t != y_p)
    p_true_raw = P[rows, y_t]
    max_p = np.max(P, axis=1)
    is_zero_ptrue = (p_true_raw <= 1e-15)

    oh = np.zeros((n, nc), dtype=np.float64)
    oh[rows, y_t] = 1.0
    brier = np.sum((P - oh) ** 2, axis=1)

    Pc = np.clip(P, LL_EPS, 1.0 - LL_EPS)
    Pc = Pc / np.sum(Pc, axis=1, keepdims=True)
    ll = -np.log(Pc[rows, y_t])

    return {
        "err": err,
        "brier": brier,
        "ll": ll,
        "p_true_raw": p_true_raw,
        "max_p": max_p,
        "is_zero_ptrue": is_zero_ptrue,
    }


def _sm_dw_knn_from_active(
    active_lcc: np.ndarray,
    cand_y: np.ndarray,
    cand_dists: np.ndarray,
    n_classes: int,
    global_counts: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Matched-size inverse-distance kNN (`SM-DW-kNN-LCC`) using exact same support size m = |S_lcc|."""
    n_q, k_eff = active_lcc.shape
    m_vec = np.sum(active_lcc, axis=1)
    sm_act = np.arange(k_eff)[None, :] < m_vec[:, None]

    w_sm_dw = np.zeros((n_q, k_eff), dtype=np.float64)
    act_eff = sm_act.copy()
    for i in range(n_q):
        am = sm_act[i]
        d_i = cand_dists[i]
        zm = am & (d_i == 0.0)
        if np.any(zm):
            w_sm_dw[i, zm] = 1.0
            act_eff[i] = zm
        else:
            w_sm_dw[i, am] = 1.0 / d_i[am]

    yp, pr = baselines._predict_from_weights(w_sm_dw, act_eff, cand_y, cand_dists, n_classes, global_counts)
    return yp, pr, sm_act


def _audit_fold_worker(
    args: Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int],
) -> Dict[str, Any]:
    g_fold, rep_idx, te_idx, X_tr, y_tr, X_te, y_te, n_classes = args
    y_tr = np.asarray(y_tr, dtype=np.int64)
    y_te = np.asarray(y_te, dtype=np.int64)
    global_counts = np.bincount(y_tr, minlength=n_classes)
    n_te = X_te.shape[0]

    by_k: Dict[int, Dict[str, Any]] = {}

    for k in K_VALUES:
        k_eff = min(int(k), X_tr.shape[0])
        cand_idx, cand_dists = baselines.find_exact_k_neighbors(X_tr, X_te, k=k_eff, metric="euclidean")
        cand_y = y_tr[cand_idx]

        base_preds, _ = baselines.evaluate_baselines_on_fold(
            X_tr, y_tr, X_te, n_classes=n_classes, k=k_eff,
            distance_metric="euclidean", include_dw_knn=True,
            precomputed_neighbors=(cand_idx, cand_dists),
        )

        base_stats = {}
        for bm in ("kNN", "DW-kNN", "SNI-Multi", "SNI-Set"):
            yp, pr = base_preds[bm]
            ps = _per_sample_prob_stats(y_te, yp, pr)
            base_stats[bm] = {
                "y_pred": yp,
                "acc": float(np.mean(~ps["err"]) * 100.0),
                "brier": float(np.mean(ps["brier"])),
                "ll": float(np.mean(ps["ll"])),
                "ps": ps,
            }

        gamma_data: Dict[float, Dict[str, Any]] = {}
        Delta = X_tr[cand_idx] - X_te[:, None, :]
        G_diag_sum = np.sum(Delta * Delta, axis=(1, 2))
        tr_clamp_count = int(np.sum((G_diag_sum / float(k_eff)) < 1e-12))

        for gam in GAMMAS:
            W = ssp.solve_lcc_simplex_shell_batch(X_tr, X_te, cand_idx, cand_dists, gamma=gam)
            exact_zero_frac = float(np.mean(W == 0.0))

            act = W > ssp.LCC_ACTIVE_TAU
            empty_rows = ~np.any(act, axis=1)
            if np.any(empty_rows):
                act[np.where(empty_rows)[0], np.argmax(W[empty_rows], axis=1)] = True
            W_clean = np.where(act, W, 0.0)
            W_norm = W_clean / np.sum(W_clean, axis=1, keepdims=True)

            yp_w, pr_w = baselines._predict_from_weights(W_clean, act, cand_y, cand_dists, n_classes, global_counts)
            yp_s, pr_s = baselines._predict_from_weights(act.astype(np.float64), act, cand_y, cand_dists, n_classes, global_counts)

            m_vec = np.sum(act, axis=1)
            sm_act = np.arange(k_eff)[None, :] < m_vec[:, None]
            yp_sm, pr_sm = baselines._predict_from_weights(sm_act.astype(np.float64), sm_act, cand_y, cand_dists, n_classes, global_counts)
            yp_smdw, pr_smdw, _ = _sm_dw_knn_from_active(act, cand_y, cand_dists, n_classes, global_counts)

            ps_w = _per_sample_prob_stats(y_te, yp_w, pr_w)
            ps_s = _per_sample_prob_stats(y_te, yp_s, pr_s)
            ps_sm = _per_sample_prob_stats(y_te, yp_sm, pr_sm)
            ps_smdw = _per_sample_prob_stats(y_te, yp_smdw, pr_smdw)

            max_w = np.max(W_norm, axis=1)
            argmax_is_1nn = (np.argmax(W_norm, axis=1) == 0)
            ess = 1.0 / np.sum(W_norm * W_norm, axis=1)

            recon_err_vec = np.einsum("nk,nkd->nd", W_norm, Delta)
            recon_resid = np.linalg.norm(recon_err_vec, axis=1)
            mean_cand_d = np.maximum(np.mean(cand_dists, axis=1), 1e-12)
            rel_resid = recon_resid / mean_cand_d

            inter_sm = np.sum(act & sm_act, axis=1).astype(np.float64)
            union_sm = np.sum(act | sm_act, axis=1).astype(np.float64)
            overlap_rate = inter_sm / np.maximum(m_vec.astype(np.float64), 1.0)
            jaccard_sm = inter_sm / np.maximum(union_sm, 1.0)
            beyond_topm_frac = np.sum(act & (~sm_act), axis=1).astype(np.float64) / np.maximum(m_vec.astype(np.float64), 1.0)

            ranks_mat = np.broadcast_to(np.arange(1, k_eff + 1, dtype=np.float64)[None, :], (n_te, k_eff))
            max_rank_lcc = np.max(np.where(act, ranks_mat, 0.0), axis=1)

            same_cls = (cand_y == y_te[:, None]).astype(np.float64)
            purity_lcc_unw = np.sum(same_cls * act, axis=1) / np.maximum(m_vec.astype(np.float64), 1.0)
            purity_lcc_w = np.sum(same_cls * W_norm, axis=1)
            purity_sm_unw = np.sum(same_cls * sm_act, axis=1) / np.maximum(m_vec.astype(np.float64), 1.0)

            tau_res: Dict[float, Dict[str, float]] = {}
            for tau in TAU_SWEEP:
                act_t = W > float(tau)
                emp_t = ~np.any(act_t, axis=1)
                if np.any(emp_t):
                    act_t[np.where(emp_t)[0], np.argmax(W[emp_t], axis=1)] = True
                Wt = np.where(act_t, W, 0.0)
                yt_w, pt_w = baselines._predict_from_weights(Wt, act_t, cand_y, cand_dists, n_classes, global_counts)
                yt_s, pt_s = baselines._predict_from_weights(act_t.astype(np.float64), act_t, cand_y, cand_dists, n_classes, global_counts)
                ev_tw = metrics.evaluate_predictions(y_te, yt_w, pt_w)
                ev_ts = metrics.evaluate_predictions(y_te, yt_s, pt_s)
                tau_res[tau] = {
                    "s_uniq": float(np.mean(np.sum(act_t, axis=1))),
                    "acc_w": float(ev_tw["accuracy"]),
                    "ll_w": float(ev_tw["log_loss"]),
                    "acc_s": float(ev_ts["accuracy"]),
                }

            gamma_data[gam] = {
                "acc_w": float(np.mean(~ps_w["err"]) * 100.0),
                "brier_w": float(np.mean(ps_w["brier"])),
                "ll_w": float(np.mean(ps_w["ll"])),
                "acc_s": float(np.mean(~ps_s["err"]) * 100.0),
                "brier_s": float(np.mean(ps_s["brier"])),
                "ll_s": float(np.mean(ps_s["ll"])),
                "acc_sm": float(np.mean(~ps_sm["err"]) * 100.0),
                "brier_sm": float(np.mean(ps_sm["brier"])),
                "ll_sm": float(np.mean(ps_sm["ll"])),
                "acc_smdw": float(np.mean(~ps_smdw["err"]) * 100.0),
                "brier_smdw": float(np.mean(ps_smdw["brier"])),
                "ll_smdw": float(np.mean(ps_smdw["ll"])),
                "ps_w": ps_w,
                "ps_s": ps_s,
                "ps_sm": ps_sm,
                "ps_smdw": ps_smdw,
                "m_vec": m_vec,
                "max_w": max_w,
                "argmax_is_1nn": argmax_is_1nn,
                "ess": ess,
                "recon_resid": recon_resid,
                "rel_resid": rel_resid,
                "overlap_rate": overlap_rate,
                "jaccard_sm": jaccard_sm,
                "beyond_topm_frac": beyond_topm_frac,
                "max_rank_lcc": max_rank_lcc,
                "purity_lcc_unw": purity_lcc_unw,
                "purity_lcc_w": purity_lcc_w,
                "purity_sm_unw": purity_sm_unw,
                "exact_zero_frac": exact_zero_frac,
                "tau_res": tau_res,
            }

        by_k[k] = {
            "tr_clamp_count": tr_clamp_count,
            "n_te": n_te,
            "base": base_stats,
            "gamma": gamma_data,
        }

    return {"global_fold_id": g_fold, "repeat_idx": rep_idx, "by_k": by_k}


def _agg_prob_forensics(ps_list: List[Dict[str, Any]]) -> Dict[str, float]:
    err = np.concatenate([p["err"] for p in ps_list])
    ll = np.concatenate([p["ll"] for p in ps_list])
    br = np.concatenate([p["brier"] for p in ps_list])
    zp = np.concatenate([p["is_zero_ptrue"] for p in ps_list])
    mp = np.concatenate([p["max_p"] for p in ps_list])

    tot_ll = float(np.sum(ll))
    zp_ll = float(np.sum(ll[zp]))
    return {
        "acc_pct": 100.0 * float(np.mean(~err)),
        "brier": float(np.mean(br)),
        "log_loss": float(np.mean(ll)),
        "zero_ptrue_all_pct": 100.0 * float(np.mean(zp)),
        "zero_ptrue_on_err_pct": 100.0 * float(np.mean(zp[err])) if np.any(err) else 0.0,
        "zero_ptrue_ll_share_pct": 100.0 * (zp_ll / tot_ll) if tot_ll > 0.0 else 0.0,
        "mean_max_p_err": float(np.mean(mp[err])) if np.any(err) else np.nan,
        "mean_max_p_corr": float(np.mean(mp[~err])) if np.any(~err) else np.nan,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Forensic Read-Only Audit for Frozen Full-9 LCC-Shell Results")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--frozen-dir", type=Path, default=DEFAULT_FROZEN_DIR)
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT_AUDIT_DIR)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    args.audit_dir.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, int(args.workers))

    df_f2_frz = pd.read_csv(args.frozen_dir / "f2_summary.csv")
    df_f2p_frz = pd.read_csv(args.frozen_dir / "f2_paired_tests_holm.csv")
    df_f3_frz = pd.read_csv(args.frozen_dir / "f3_heart_summary.csv")
    df_all_frz = pd.concat([df_f2_frz, df_f3_frz], ignore_index=True)

    print(f"[Forensic Audit] Replaying frozen 9 datasets x 50 folds x 4 K (workers={n_workers}, read-only)...")

    all_ds = [("F2", d) for d in F2_DATASETS] + [("F3_Heart", d) for d in F3_DATASETS]
    max_replay_diff = 0.0

    smdw_rows: List[Dict[str, Any]] = []
    prob_rows: List[Dict[str, Any]] = []
    geom_rows: List[Dict[str, Any]] = []
    tau_rows: List[Dict[str, Any]] = []
    switch_rows: List[Dict[str, Any]] = []
    total_queries_all = 0
    total_tr_clamps = 0

    for scene, ds_key in all_ds:
        tds = time.perf_counter()
        ds = datasets.load_verified_dataset(ds_key, args.data_dir)
        fa, _ = splits.load_verified_splits(ds_key, args.data_dir)
        n_classes = int(len(ds.class_names))

        jobs = []
        for g_fold, rep_idx, _, tr_idx, te_idx in splits.iter_folds(fa, repeats_limit=args.repeats):
            prep = preprocessing.FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
            X_tr_f = prep.fit_transform(ds.X[tr_idx])
            X_te_f = prep.transform(ds.X[te_idx])
            jobs.append((int(g_fold), int(rep_idx), te_idx, X_tr_f, ds.y[tr_idx], X_te_f, ds.y[te_idx], n_classes))

        if n_workers == 1:
            fouts = [_audit_fold_worker(j) for j in jobs]
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                fouts = list(pool.map(_audit_fold_worker, jobs))
        fouts.sort(key=lambda d: d["global_fold_id"])

        for k in K_VALUES:
            total_queries_all += sum(fo["by_k"][k]["n_te"] for fo in fouts)
            total_tr_clamps += sum(fo["by_k"][k]["tr_clamp_count"] for fo in fouts)

            if args.repeats is None:
                sub_frz = df_all_frz[(df_all_frz["dataset"] == ds_key) & (df_all_frz["k"] == k)].set_index("model")
                for bm in ("SNI-Multi", "kNN", "DW-kNN"):
                    acc_r = float(np.mean([fo["by_k"][k]["base"][bm]["acc"] for fo in fouts]))
                    ll_r = float(np.mean([fo["by_k"][k]["base"][bm]["ll"] for fo in fouts]))
                    max_replay_diff = max(
                        max_replay_diff,
                        abs(acc_r - float(sub_frz.loc[bm, "accuracy"])),
                        abs(ll_r - float(sub_frz.loc[bm, "log_loss"])),
                    )
                for gam in GAMMAS:
                    gt = f"g{gam:.2f}"
                    acc_r = float(np.mean([fo["by_k"][k]["gamma"][gam]["acc_w"] for fo in fouts]))
                    ll_r = float(np.mean([fo["by_k"][k]["gamma"][gam]["ll_w"] for fo in fouts]))
                    max_replay_diff = max(
                        max_replay_diff,
                        abs(acc_r - float(sub_frz.loc[f"LCC-W_{gt}", "accuracy"])),
                        abs(ll_r - float(sub_frz.loc[f"LCC-W_{gt}", "log_loss"])),
                    )

            for bm in ("kNN", "DW-kNN", "SNI-Multi"):
                pf = _agg_prob_forensics([fo["by_k"][k]["base"][bm]["ps"] for fo in fouts])
                prob_rows.append({"scene": scene, "dataset": ds_key, "k": k, "model": bm, **pf})

            for gam in GAMMAS:
                gt = f"g{gam:.2f}"
                pf_w = _agg_prob_forensics([fo["by_k"][k]["gamma"][gam]["ps_w"] for fo in fouts])
                pf_s = _agg_prob_forensics([fo["by_k"][k]["gamma"][gam]["ps_s"] for fo in fouts])
                pf_sm = _agg_prob_forensics([fo["by_k"][k]["gamma"][gam]["ps_sm"] for fo in fouts])
                pf_smdw = _agg_prob_forensics([fo["by_k"][k]["gamma"][gam]["ps_smdw"] for fo in fouts])
                prob_rows.append({"scene": scene, "dataset": ds_key, "k": k, "model": f"LCC-W_{gt}", **pf_w})
                if gam == 0.05:
                    prob_rows.append({"scene": scene, "dataset": ds_key, "k": k, "model": f"LCC-Set_{gt}", **pf_s})
                    prob_rows.append({"scene": scene, "dataset": ds_key, "k": k, "model": f"SM-kNN-LCC_{gt}", **pf_sm})
                if gam == 0.01:
                    prob_rows.append({"scene": scene, "dataset": ds_key, "k": k, "model": f"SM-DW-kNN-LCC_{gt}", **pf_smdw})

                f_acc_w = np.array([fo["by_k"][k]["gamma"][gam]["acc_w"] for fo in fouts])
                f_acc_s = np.array([fo["by_k"][k]["gamma"][gam]["acc_s"] for fo in fouts])
                f_acc_sm = np.array([fo["by_k"][k]["gamma"][gam]["acc_sm"] for fo in fouts])
                f_acc_smdw = np.array([fo["by_k"][k]["gamma"][gam]["acc_smdw"] for fo in fouts])
                f_br_w = np.array([fo["by_k"][k]["gamma"][gam]["brier_w"] for fo in fouts])
                f_br_smdw = np.array([fo["by_k"][k]["gamma"][gam]["brier_smdw"] for fo in fouts])
                f_ll_w = np.array([fo["by_k"][k]["gamma"][gam]["ll_w"] for fo in fouts])
                f_ll_smdw = np.array([fo["by_k"][k]["gamma"][gam]["ll_smdw"] for fo in fouts])

                nb_w_smdw_acc = stats.nadeau_bengio_corrected_t_test(f_acc_w, f_acc_smdw, n_splits=5)
                nb_w_smdw_br = stats.nadeau_bengio_corrected_t_test(f_br_w, f_br_smdw, n_splits=5)
                nb_w_smdw_ll = stats.nadeau_bengio_corrected_t_test(f_ll_w, f_ll_smdw, n_splits=5)
                nb_s_sm_acc = stats.nadeau_bengio_corrected_t_test(f_acc_s, f_acc_sm, n_splits=5)
                nb_w_s_acc = stats.nadeau_bengio_corrected_t_test(f_acc_w, f_acc_s, n_splits=5)

                smdw_rows.append({
                    "scene": scene,
                    "dataset": ds_key,
                    "k": k,
                    "gamma": gam,
                    "acc_lcc_w": float(np.mean(f_acc_w)),
                    "acc_lcc_set": float(np.mean(f_acc_s)),
                    "acc_sm_knn": float(np.mean(f_acc_sm)),
                    "acc_sm_dw_knn": float(np.mean(f_acc_smdw)),
                    "dAcc_W_vs_SM_DW": float(nb_w_smdw_acc["mean_diff"]),
                    "p_raw_W_vs_SM_DW": float(nb_w_smdw_acc["p_value"]),
                    "dBrier_W_vs_SM_DW": float(nb_w_smdw_br["mean_diff"]),
                    "p_raw_Br_W_vs_SM_DW": float(nb_w_smdw_br["p_value"]),
                    "dLL_W_vs_SM_DW": float(nb_w_smdw_ll["mean_diff"]),
                    "dAcc_Set_vs_SM_kNN": float(nb_s_sm_acc["mean_diff"]),
                    "p_raw_Set_vs_SM_kNN": float(nb_s_sm_acc["p_value"]),
                    "dAcc_W_vs_Set": float(nb_w_s_acc["mean_diff"]),
                    "p_raw_W_vs_Set": float(nb_w_s_acc["p_value"]),
                })

                err_w = np.concatenate([fo["by_k"][k]["gamma"][gam]["ps_w"]["err"] for fo in fouts])
                max_w = np.concatenate([fo["by_k"][k]["gamma"][gam]["max_w"] for fo in fouts])
                arg1 = np.concatenate([fo["by_k"][k]["gamma"][gam]["argmax_is_1nn"] for fo in fouts])
                ess = np.concatenate([fo["by_k"][k]["gamma"][gam]["ess"] for fo in fouts])
                m_v = np.concatenate([fo["by_k"][k]["gamma"][gam]["m_vec"] for fo in fouts])
                rel_r = np.concatenate([fo["by_k"][k]["gamma"][gam]["rel_resid"] for fo in fouts])
                ovl = np.concatenate([fo["by_k"][k]["gamma"][gam]["overlap_rate"] for fo in fouts])
                jsm = np.concatenate([fo["by_k"][k]["gamma"][gam]["jaccard_sm"] for fo in fouts])
                btm = np.concatenate([fo["by_k"][k]["gamma"][gam]["beyond_topm_frac"] for fo in fouts])
                mrk = np.concatenate([fo["by_k"][k]["gamma"][gam]["max_rank_lcc"] for fo in fouts])
                p_lu = np.concatenate([fo["by_k"][k]["gamma"][gam]["purity_lcc_unw"] for fo in fouts])
                p_lw = np.concatenate([fo["by_k"][k]["gamma"][gam]["purity_lcc_w"] for fo in fouts])
                p_su = np.concatenate([fo["by_k"][k]["gamma"][gam]["purity_sm_unw"] for fo in fouts])
                ez_f = float(np.mean([fo["by_k"][k]["gamma"][gam]["exact_zero_frac"] for fo in fouts]))

                m_lo = max_w <= 0.5
                m_mid = (max_w > 0.5) & (max_w <= 0.8)
                m_hi = max_w > 0.8
                sp_res_err = float(scipy_stats.spearmanr(rel_r, err_w.astype(float)).statistic) if np.ptp(rel_r) > 0 else np.nan
                sp_res_pur = float(scipy_stats.spearmanr(rel_r, p_lw).statistic) if np.ptp(rel_r) > 0 and np.ptp(p_lw) > 0 else np.nan

                geom_rows.append({
                    "scene": scene,
                    "dataset": ds_key,
                    "k": k,
                    "gamma": gam,
                    "s_uniq_mean": float(np.mean(m_v)),
                    "ess_mean": float(np.mean(ess)),
                    "exact_zero_w_pct": 100.0 * ez_f,
                    "max_w_mean": float(np.mean(max_w)),
                    "max_w_gt50_pct": 100.0 * float(np.mean(max_w > 0.5)),
                    "max_w_gt80_pct": 100.0 * float(np.mean(max_w > 0.8)),
                    "argmax_is_1nn_pct": 100.0 * float(np.mean(arg1)),
                    "err_when_maxw_le50": 100.0 * float(np.mean(err_w[m_lo])) if np.any(m_lo) else np.nan,
                    "err_when_maxw_50_80": 100.0 * float(np.mean(err_w[m_mid])) if np.any(m_mid) else np.nan,
                    "err_when_maxw_gt80": 100.0 * float(np.mean(err_w[m_hi])) if np.any(m_hi) else np.nan,
                    "overlap_with_topm_pct": 100.0 * float(np.mean(ovl)),
                    "jaccard_vs_topm": float(np.mean(jsm)),
                    "beyond_topm_pct": 100.0 * float(np.mean(btm)),
                    "max_rank_in_cand_mean": float(np.mean(mrk)),
                    "purity_lcc_unw_pct": 100.0 * float(np.mean(p_lu)),
                    "purity_lcc_w_pct": 100.0 * float(np.mean(p_lw)),
                    "purity_sm_unw_pct": 100.0 * float(np.mean(p_su)),
                    "rel_resid_mean": float(np.mean(rel_r)),
                    "rel_resid_on_err": float(np.mean(rel_r[err_w])) if np.any(err_w) else np.nan,
                    "rel_resid_on_corr": float(np.mean(rel_r[~err_w])) if np.any(~err_w) else np.nan,
                    "spearman_resid_vs_err": sp_res_err,
                    "spearman_resid_vs_purity": sp_res_pur,
                })

                for tau in TAU_SWEEP:
                    tau_rows.append({
                        "scene": scene,
                        "dataset": ds_key,
                        "k": k,
                        "gamma": gam,
                        "tau": tau,
                        "s_uniq": float(np.mean([fo["by_k"][k]["gamma"][gam]["tau_res"][tau]["s_uniq"] for fo in fouts])),
                        "acc_w": float(np.mean([fo["by_k"][k]["gamma"][gam]["tau_res"][tau]["acc_w"] for fo in fouts])),
                        "ll_w": float(np.mean([fo["by_k"][k]["gamma"][gam]["tau_res"][tau]["ll_w"] for fo in fouts])),
                        "acc_s": float(np.mean([fo["by_k"][k]["gamma"][gam]["tau_res"][tau]["acc_s"] for fo in fouts])),
                    })

            err_w01 = np.concatenate([fo["by_k"][k]["gamma"][0.01]["ps_w"]["err"] for fo in fouts])
            err_s01 = np.concatenate([fo["by_k"][k]["gamma"][0.01]["ps_s"]["err"] for fo in fouts])
            err_sni = np.concatenate([fo["by_k"][k]["base"]["SNI-Multi"]["ps"]["err"] for fo in fouts])
            err_knn = np.concatenate([fo["by_k"][k]["base"]["kNN"]["ps"]["err"] for fo in fouts])
            max_w01 = np.concatenate([fo["by_k"][k]["gamma"][0.01]["max_w"] for fo in fouts])
            ess_01 = np.concatenate([fo["by_k"][k]["gamma"][0.01]["ess"] for fo in fouts])
            btm_01 = np.concatenate([fo["by_k"][k]["gamma"][0.01]["beyond_topm_frac"] for fo in fouts])
            res_01 = np.concatenate([fo["by_k"][k]["gamma"][0.01]["rel_resid"] for fo in fouts])
            for ref_n, err_ref in (("SNI-Multi", err_sni), ("kNN", err_knn), ("LCC-Set_g0.01", err_s01)):
                win_m = (~err_w01) & err_ref
                los_m = err_w01 & (~err_ref)
                switch_rows.append({
                    "scene": scene,
                    "dataset": ds_key,
                    "k": k,
                    "ref": ref_n,
                    "n_wins": int(np.sum(win_m)),
                    "n_losses": int(np.sum(los_m)),
                    "net_wins": int(np.sum(win_m) - np.sum(los_m)),
                    "win_maxw_mean": float(np.mean(max_w01[win_m])) if np.any(win_m) else np.nan,
                    "loss_maxw_mean": float(np.mean(max_w01[los_m])) if np.any(los_m) else np.nan,
                    "win_ess_mean": float(np.mean(ess_01[win_m])) if np.any(win_m) else np.nan,
                    "loss_ess_mean": float(np.mean(ess_01[los_m])) if np.any(los_m) else np.nan,
                    "win_beyond_topm_pct": 100.0 * float(np.mean(btm_01[win_m])) if np.any(win_m) else np.nan,
                    "loss_beyond_topm_pct": 100.0 * float(np.mean(btm_01[los_m])) if np.any(los_m) else np.nan,
                    "win_rel_resid": float(np.mean(res_01[win_m])) if np.any(win_m) else np.nan,
                    "loss_rel_resid": float(np.mean(res_01[los_m])) if np.any(los_m) else np.nan,
                })

        print(f"  -> [{scene:<8s}] {ds_key:<14s} audited in {time.perf_counter() - tds:5.2f}s")

    df_smdw = pd.DataFrame(smdw_rows)
    for col_p, col_h in (
        ("p_raw_W_vs_SM_DW", "p_holm_W_vs_SM_DW"),
        ("p_raw_Br_W_vs_SM_DW", "p_holm_Br_W_vs_SM_DW"),
        ("p_raw_Set_vs_SM_kNN", "p_holm_Set_vs_SM_kNN"),
        ("p_raw_W_vs_Set", "p_holm_W_vs_Set"),
    ):
        df_smdw[col_h] = np.nan
        for (sc, gm), grp in df_smdw.groupby(["scene", "gamma"]):
            adj = stats.holm_bonferroni_adjust(grp[col_p].values)
            df_smdw.loc[grp.index, col_h] = adj

    df_prob = pd.DataFrame(prob_rows)
    df_geom = pd.DataFrame(geom_rows)
    df_tau = pd.DataFrame(tau_rows)
    df_sw = pd.DataFrame(switch_rows)

    df_smdw.to_csv(args.audit_dir / "audit_matched_size_decomp.csv", index=False)
    df_prob.to_csv(args.audit_dir / "audit_prob_forensics.csv", index=False)
    df_geom.to_csv(args.audit_dir / "audit_geometry_concentration.csv", index=False)
    df_tau.to_csv(args.audit_dir / "audit_tau_sensitivity.csv", index=False)
    df_sw.to_csv(args.audit_dir / "audit_switch_anatomy.csv", index=False)

    # ------------------------------------------------------------------
    # PRINT CLEAN FORENSIC AUDIT REPORT
    # ------------------------------------------------------------------
    _banner("[Forensic Audit 0] Reproducibility & Scale-Invariance Numerical Lock")
    print(f"Max replay deviation vs frozen full9 CSVs : {max_replay_diff:.3e} (assert < 1e-11)")
    if args.repeats is None and max_replay_diff > 1e-11:
        raise AssertionError(f"Replay deviation exceeded 1e-11: {max_replay_diff}")
    print(f"tr(G)/K < 1e-12 clamp triggers            : {total_tr_clamps} / {total_queries_all} queries ({100.0 * total_tr_clamps / max(total_queries_all, 1):.6f}%)")

    _banner("[Forensic Audit 1] Strict Matched-Size Decomposition: Pure Selection vs Weighting (F2 m=32 & F3 Heart m=4)")
    for sc in ("F2", "F3_Heart"):
        print(f"\n--- Scene: {sc} ---")
        sub = df_smdw[df_smdw["scene"] == sc]
        for gam in GAMMAS:
            g = sub[sub["gamma"] == gam]
            n_m = len(g)
            w_smdw_i = int(((g["p_holm_W_vs_SM_DW"] < 0.05) & (g["dAcc_W_vs_SM_DW"] > 0)).sum())
            w_smdw_d = int(((g["p_holm_W_vs_SM_DW"] < 0.05) & (g["dAcc_W_vs_SM_DW"] < 0)).sum())
            br_smdw_i = int(((g["p_holm_Br_W_vs_SM_DW"] < 0.05) & (g["dBrier_W_vs_SM_DW"] < 0)).sum())
            br_smdw_d = int(((g["p_holm_Br_W_vs_SM_DW"] < 0.05) & (g["dBrier_W_vs_SM_DW"] > 0)).sum())
            s_sm_i = int(((g["p_holm_Set_vs_SM_kNN"] < 0.05) & (g["dAcc_Set_vs_SM_kNN"] > 0)).sum())
            s_sm_d = int(((g["p_holm_Set_vs_SM_kNN"] < 0.05) & (g["dAcc_Set_vs_SM_kNN"] < 0)).sum())
            print(
                f"  gamma={gam:.2f} (m={n_m:2d}) | LCC-W vs SM-DW-kNN: dAcc={g['dAcc_W_vs_SM_DW'].mean():+6.2f}% "
                f"(W/L={(g['dAcc_W_vs_SM_DW']>0).sum():2d}/{(g['dAcc_W_vs_SM_DW']<0).sum():2d}, Holm={w_smdw_i}/{w_smdw_d}) | "
                f"dBrier={g['dBrier_W_vs_SM_DW'].mean():+.4f} (Holm={br_smdw_i}/{br_smdw_d}) | dLL={g['dLL_W_vs_SM_DW'].mean():+.4f} || "
                f"LCC-Set vs SM-kNN: dAcc={g['dAcc_Set_vs_SM_kNN'].mean():+6.2f}% (Holm={s_sm_i}/{s_sm_d})"
            )

    print("\n--- Per-Dataset Matched-Size Breakdown at K=20 & K=30 (gamma=0.01) ---")
    print(f"{'Dataset':<13s} | {'K':>2s} | {'LCC-W':>6s} | {'SM-DW':>6s} | {'dW_SMDW':>7s} (pH)   | {'LCC-S':>6s} | {'SM-kN':>6s} | {'dS_SMkN':>7s} | {'Ovl%':>5s} | {'BydM%':>5s} | {'PurLW%':>6s} | {'PurSM%':>6s}")
    g01 = df_smdw[(df_smdw["gamma"] == 0.01) & (df_smdw["k"].isin([20, 30]))].merge(
        df_geom[(df_geom["gamma"] == 0.01) & (df_geom["k"].isin([20, 30]))],
        on=["scene", "dataset", "k", "gamma"],
    )
    for _, r in g01.iterrows():
        print(
            f"{r['dataset']:<13s} | {int(r['k']):2d} | {r['acc_lcc_w']:6.2f} | {r['acc_sm_dw_knn']:6.2f} | "
            f"{r['dAcc_W_vs_SM_DW']:+7.2f} ({r['p_holm_W_vs_SM_DW']:.3f}) | {r['acc_lcc_set']:6.2f} | {r['acc_sm_knn']:6.2f} | "
            f"{r['dAcc_Set_vs_SM_kNN']:+7.2f} | {r['overlap_with_topm_pct']:5.1f} | {r['beyond_topm_pct']:5.1f} | "
            f"{r['purity_lcc_w_pct']:6.1f} | {r['purity_sm_unw_pct']:6.1f}"
        )

    _banner("[Forensic Audit 2] Per-Sample Probability & Error Forensics at K=20 (Why Log-Loss Rises While Brier Drops)")
    p20 = df_prob[(df_prob["k"] == 20) & (df_prob["model"].isin(["SNI-Multi", "kNN", "LCC-W_g0.01", "SM-DW-kNN-LCC_g0.01"]))]
    print(f"{'Dataset':<13s} | {'Model':<19s} | {'Acc%':>6s} | {'Brier':>6s} | {'LogL':>6s} | {'P0_All%':>7s} | {'P0_Err%':>7s} | {'P0_LLSh%':>8s} | {'MaxP_Err':>8s} | {'MaxP_Cor':>8s}")
    for ds_k in list(F2_DATASETS) + list(F3_DATASETS):
        sub = p20[p20["dataset"] == ds_k]
        for m in ("SNI-Multi", "kNN", "LCC-W_g0.01", "SM-DW-kNN-LCC_g0.01"):
            r = sub[sub["model"] == m].iloc[0]
            print(
                f"{ds_k:<13s} | {m:<19s} | {r['acc_pct']:6.2f} | {r['brier']:6.4f} | {r['log_loss']:6.4f} | "
                f"{r['zero_ptrue_all_pct']:7.2f} | {r['zero_ptrue_on_err_pct']:7.1f} | {r['zero_ptrue_ll_share_pct']:8.1f} | "
                f"{r['mean_max_p_err']:8.3f} | {r['mean_max_p_corr']:8.3f}"
            )

    print("\n--- Weight Concentration, Exact Zero Sparsity & Residual Forensics (LCC-W_g0.01, K=20) ---")
    gm20 = df_geom[(df_geom["gamma"] == 0.01) & (df_geom["k"] == 20)]
    print(f"{'Dataset':<13s} | {'|S|':>4s} | {'ESS':>4s} | {'ZeroW%':>6s} | {'maxW':>5s} | {'>.5%':>5s} | {'>.8%':>5s} | {'Arg1%':>5s} | {'Err<=.5':>7s} {'50-80':>6s} {'>.8':>6s} | {'ResErr':>6s} {'ResCor':>6s} {'r(R,E)':>6s}")
    for _, r in gm20.iterrows():
        e1 = f"{r['err_when_maxw_le50']:7.1f}" if pd.notna(r["err_when_maxw_le50"]) else "    NaN"
        e2 = f"{r['err_when_maxw_50_80']:6.1f}" if pd.notna(r["err_when_maxw_50_80"]) else "   NaN"
        e3 = f"{r['err_when_maxw_gt80']:6.1f}" if pd.notna(r["err_when_maxw_gt80"]) else "   NaN"
        print(
            f"{r['dataset']:<13s} | {r['s_uniq_mean']:4.2f} | {r['ess_mean']:4.2f} | {r['exact_zero_w_pct']:6.1f} | "
            f"{r['max_w_mean']:5.3f} | {r['max_w_gt50_pct']:5.1f} | {r['max_w_gt80_pct']:5.1f} | {r['argmax_is_1nn_pct']:5.1f} | "
            f"{e1} {e2} {e3} | {r['rel_resid_on_err']:6.3f} {r['rel_resid_on_corr']:6.3f} {r['spearman_resid_vs_err']:+6.3f}"
        )

    print("\n--- Per-Sample Switch Anatomy at K=20 (LCC-W_g0.01 vs SNI-Multi, kNN & LCC-Set_g0.01) on Key Datasets ---")
    sw20 = df_sw[(df_sw["k"] == 20) & (df_sw["dataset"].isin(["sonar", "vehicle", "ionosphere", "pima", "glass", "heart"]))]
    print(f"{'Dataset':<11s} | {'Ref':<13s} | {'Win/Loss(Net)':>15s} | {'Win_maxW vs Loss_maxW':>21s} | {'Win_BydM% vs Loss_BydM%':>23s} | {'Win_Res vs Loss_Res':>19s}")
    for _, r in sw20.iterrows():
        print(
            f"{r['dataset']:<11s} | {r['ref']:<13s} | {int(r['n_wins']):4d}/{int(r['n_losses']):<4d}({int(r['net_wins']):+5d}) | "
            f"{r['win_maxw_mean']:9.3f} vs {r['loss_maxw_mean']:<9.3f} | "
            f"{r['win_beyond_topm_pct']:10.1f}% vs {r['loss_beyond_topm_pct']:<9.1f}% | "
            f"{r['win_rel_resid']:8.3f} vs {r['loss_rel_resid']:<8.3f}"
        )

    _banner("[Forensic Audit 3] Support Threshold tau Sensitivity Sweep at K=20, gamma=0.01 (Zero Re-Solve)")
    t20 = df_tau[(df_tau["k"] == 20) & (df_tau["gamma"] == 0.01)]
    print(f"{'Dataset':<13s} | {'tau=0.0 (|S|/W/S)':>19s} | {'tau=1e-6 (|S|/W/S)':>19s} | {'tau=1e-4 (|S|/W/S)':>19s} | {'tau=1e-3 (|S|/W/S)':>19s} | {'tau=1e-2 (|S|/W/S)':>19s}")
    for ds_k in list(F2_DATASETS) + list(F3_DATASETS):
        sub = t20[t20["dataset"] == ds_k].set_index("tau")
        cells = [f"{sub.loc[t,'s_uniq']:4.2f}/{sub.loc[t,'acc_w']:5.2f}/{sub.loc[t,'acc_s']:5.2f}" for t in TAU_SWEEP]
        print(f"{ds_k:<13s} | " + " | ".join(f"{c:>19s}" for c in cells))

    _banner("[Forensic Audit 4] Statistical Audit: Pilot-3 vs Unseen-5 Split, Stricter Holm (m=96 / m=192) & Clean Friedman")
    print("--- 4A. Exploratory Pilot-3 (iris, sonar, vehicle) vs Unseen-5 Extension (wine, BC, ionosphere, glass, pima) ---")
    for m_chk in ("LCC-W_g0.01", "LCC-W_g0.05", "LCC-Set_g0.05", "JointSNI-Multi_lam0.35"):
        for ref_chk in ("SNI-Multi", "kNN", "DW-kNN", "SM-kNN-LCC"):
            sub_p = df_f2p_frz[(df_f2p_frz["model"] == m_chk) & (df_f2p_frz["ref_model"] == ref_chk) & (df_f2p_frz["metric"] == "accuracy")]
            if sub_p.empty:
                continue
            p3 = sub_p[sub_p["dataset"].isin(PILOT_3_F2)]
            u5 = sub_p[sub_p["dataset"].isin(UNSEEN_5_F2)]
            print(
                f"  {m_chk:<22s} vs {ref_chk:<10s} | Pilot-3 (12): dAcc={p3['mean_diff'].mean():+6.2f}% (W/L={(p3['direction']=='improve').sum():2d}/{(p3['direction']=='degrade').sum():2d}, H32={((p3['p_holm']<0.05)&(p3['direction']=='improve')).sum()}/{((p3['p_holm']<0.05)&(p3['direction']=='degrade')).sum()}) | "
                f"Unseen-5 (20): dAcc={u5['mean_diff'].mean():+6.2f}% (W/L={(u5['direction']=='improve').sum():2d}/{(u5['direction']=='degrade').sum():2d}, H32={((u5['p_holm']<0.05)&(u5['direction']=='improve')).sum()}/{((u5['p_holm']<0.05)&(u5['direction']=='degrade')).sum()})"
            )

    print("\n--- 4B. Stricter Multi-Gamma Merged Holm Families on Frozen F2 Accuracy (m=96 across 3 gammas; m=192 across 3 gammas x W/Set) ---")
    for ref_chk in ("SNI-Multi", "kNN", "DW-kNN", "SM-kNN-LCC"):
        g_w96 = df_f2p_frz[
            (df_f2p_frz["model"].isin(["LCC-W_g0.01", "LCC-W_g0.05", "LCC-W_g0.15"]))
            & (df_f2p_frz["ref_model"] == ref_chk) & (df_f2p_frz["metric"] == "accuracy")
        ].copy()
        g_w96["p_h96"] = stats.holm_bonferroni_adjust(g_w96["p_raw"].values)
        g_all192 = df_f2p_frz[
            (df_f2p_frz["model"].isin(["LCC-W_g0.01", "LCC-W_g0.05", "LCC-W_g0.15", "LCC-Set_g0.01", "LCC-Set_g0.05", "LCC-Set_g0.15"]))
            & (df_f2p_frz["ref_model"] == ref_chk) & (df_f2p_frz["metric"] == "accuracy")
        ].copy()
        g_all192["p_h192"] = stats.holm_bonferroni_adjust(g_all192["p_raw"].values)

        w01_96 = g_w96[g_w96["model"] == "LCC-W_g0.01"]
        w01_192 = g_all192[g_all192["model"] == "LCC-W_g0.01"]
        hi96 = int(((w01_96["p_h96"] < 0.05) & (w01_96["direction"] == "improve")).sum())
        hd96 = int(((w01_96["p_h96"] < 0.05) & (w01_96["direction"] == "degrade")).sum())
        hi192 = int(((w01_192["p_h192"] < 0.05) & (w01_192["direction"] == "improve")).sum())
        hd192 = int(((w01_192["p_h192"] < 0.05) & (w01_192["direction"] == "degrade")).sum())
        print(
            f"  LCC-W_g0.01 vs {ref_chk:<10s} | m=32 Holm={int(((w01_96['p_holm']<0.05)&(w01_96['direction']=='improve')).sum())}/{int(((w01_96['p_holm']<0.05)&(w01_96['direction']=='degrade')).sum())} | "
            f"Cross-Gamma m=96 Holm={hi96}/{hd96} (min p96={w01_96['p_h96'].min():.4g}) | "
            f"Cross-All6 m=192 Holm={hi192}/{hd192} (min p192={w01_192['p_h192'].min():.4g})"
        )

    print("\n--- 4C. Clean Untruncated F2 (N=8) Friedman Average Ranks Table (Fixing Display Truncation) ---")
    rank_specs = [
        ("kNN", "kNN"),
        ("DW-kNN", "DW-kNN"),
        ("SNI-Multi", "SNI-Multi"),
        ("SNI-Set", "SNI-Set"),
        ("JointSNI-Multi_lam0.35", "Joint0.35"),
        ("LCC-W_g0.01", "LCC-W(.01)"),
        ("LCC-W_g0.05", "LCC-W(.05)"),
        ("LCC-Set_g0.05", "LCC-S(.05)"),
    ]
    for met, higher in (("accuracy", True), ("brier", False), ("log_loss", False)):
        print(f"  Metric={met}:")
        print(f"  {'K':>2s} | {'Fried_p':>8s} | " + " | ".join(f"{lbl:>10s}" for _, lbl in rank_specs))
        for k in K_VALUES:
            mat = np.zeros((len(F2_DATASETS), len(rank_specs)), dtype=np.float64)
            for i, ds_k in enumerate(F2_DATASETS):
                sub = df_f2_frz[(df_f2_frz["dataset"] == ds_k) & (df_f2_frz["k"] == k)].set_index("model")
                for j, (m_full, _) in enumerate(rank_specs):
                    mat[i, j] = float(sub.loc[m_full, met])
            rk = np.vstack([scipy_stats.rankdata(-mat[i] if higher else mat[i], method="average") for i in range(len(F2_DATASETS))])
            _, p_fr = scipy_stats.friedmanchisquare(*[mat[:, j] for j in range(len(rank_specs))])
            print(f"  {k:2d} | {p_fr:8.4g} | " + " | ".join(f"{r:10.2f}" for r in np.mean(rk, axis=0)))

    print(f"\n=== Forensic Audit Complete in {time.perf_counter() - t0:.2f}s | 5 audit CSVs saved -> {args.audit_dir} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())