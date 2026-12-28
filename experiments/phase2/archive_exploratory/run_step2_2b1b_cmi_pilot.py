"""Step 2.2B-1B (v0.7 Frozen + Implementation Notes): CMI Estimator Reliability Pilot Runner.

Pure statistical reliability & finite-sample boundary pilot for CMI estimators (E1 & E2).
Strictly isolated from SNI classification / voting formulas and from Phase 1 (`src/sni/`).

Outputs written to `results/phase2/step2_2b1b_cmi_pilot/` (9 files = 8 protocol files + S1/S2-Linear Holm companion):
1. `synth_calibration_30reps.csv`
2. `synth_xor_oracle_sign_tests.csv`         (Pre-registered Family 1: S2-XOR Oracle, m=5)
3. `synth_s1_s2linear_sign_tests.csv`        (Pre-registered Family 2: S2-Linear m=9 & Family 3: S1 m=7 per (d,n))
4. `real_cmi_stability_summary.csv`
5. `real_sentinel_bias_summary.csv`
6. `real_sample_size_sensitivity.csv`
7. `real_mi_vs_cmi_rank_shifts.csv`
8. `real_z1_minpair_partners.csv`
9. `run_meta.json`

Usage:
    python experiments/phase2/run_step2_2b1b_cmi_pilot.py --log
    python experiments/phase2/run_step2_2b1b_cmi_pilot.py --workers 4 --log --note "Step 2.2B-1B v0.7 full pilot"
"""

from __future__ import annotations

import argparse
from collections import Counter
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
from scipy import special as scipy_special
from scipy import stats as scipy_stats
import sklearn
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from msni import datasets, feature_cmi as fcmi, preprocessing, splits

SPEC_VERSION = "Step 2.2B-1B v0.7 Frozen + Implementation Notes"
DEFAULT_OUT_DIR = ROOT / "results" / "phase2" / "step2_2b1b_cmi_pilot"
DEFAULT_DATA_DIR = ROOT / "data" / "phase2"


# ---------------------------------------------------------------------------
# Fast Exact Multi-k E1 Batch Evaluator (Bit-for-Bit Identical to feature_cmi)
# ---------------------------------------------------------------------------

def _eval_e1_all_schemes_multi_k_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    jitter_seed: int,
    sentinel_X: Optional[np.ndarray] = None,
    k_grid: Tuple[int, ...] = fcmi.K_CMI_GRID,
) -> Dict[Tuple[int, str], fcmi.FoldCMIResult]:
    """Evaluate E1 across all 6 schemes and all k in `k_grid` simultaneously on one training fold.

    Uses symmetry of D_xz(j, p) = max(D_x[j], D_x[p]) and single-pass multi-k `np.partition`
    for ~3.4x speedup while maintaining exact numerical parity (atol <= 1e-13) with
    `fcmi.estimate_fold_cmi_scheme`. Preserves strict one-way sentinel isolation.
    """
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.int64)
    n_samples, d_eff = X_tr.shape

    # Step 1: Deterministic jitter on real features ONLY (strict one-way sentinel isolation)
    X_real_j = fcmi.apply_deterministic_jitter(X_tr, seed=jitter_seed, jitter_std=fcmi.JITTER_STD)
    abs_corr_real = fcmi._abs_spearman_matrix(X_tr)

    audits = {k: fcmi.audit_valid_sample_set(y_tr, k_cmi=k) for k in k_grid}
    base_audit = audits[k_grid[0]]
    valid_mask = base_audit["valid_mask"]
    valid_classes = base_audit["valid_classes"]
    n_valid = base_audit["n_valid"]
    per_class_counts = base_audit["per_class_counts"]

    Xv = X_real_j[valid_mask]
    yv = y_tr[valid_mask]
    D1_real = [np.abs(Xv[:, j:j + 1] - Xv[None, :, j]) for j in range(d_eff)]
    cls_indices = [np.where(yv == c)[0] for c in valid_classes]
    cls_keffs = [[audits[k]["per_class_k_effective"][c] for k in k_grid] for c in valid_classes]
    D1_cls = [[D1_real[j][np.ix_(idx, idx)] for idx in cls_indices] for j in range(d_eff)]

    digamma_k: Dict[int, np.ndarray] = {}
    n_cls_vec = np.empty(n_valid, dtype=np.int64)
    for c_i, (c, idx) in enumerate(zip(valid_classes, cls_indices)):
        n_cls_vec[idx] = per_class_counts[c]
    for k_i, k in enumerate(k_grid):
        dk = np.empty(n_valid, dtype=np.float64)
        for c_i, idx in enumerate(cls_indices):
            dk[idx] = scipy_special.digamma(float(cls_keffs[c_i][k_i]))
        digamma_k[k] = dk

    def _e1_multi_k_single(D_target: np.ndarray, D_z: Optional[np.ndarray]) -> Dict[int, Tuple[float, float, int]]:
        if n_valid == 0 or len(valid_classes) < 2:
            return {k: (0.0, 0.0, 0) for k in k_grid}
        D_xz = D_target if D_z is None else np.maximum(D_target, D_z)
        rhos = {k: np.empty(n_valid, dtype=np.float64) for k in k_grid}
        for c_i, idx in enumerate(cls_indices):
            sub = D_xz[np.ix_(idx, idx)]
            uniq_k = sorted(set(cls_keffs[c_i]))
            part = np.partition(sub, uniq_k, axis=1)
            for k_i, k in enumerate(k_grid):
                rhos[k][idx] = part[:, cls_keffs[c_i][k_i]]
        out_k: Dict[int, Tuple[float, float, int]] = {}
        for k in k_grid:
            rho = rhos[k]
            pos_r = rho > 0.0
            zero_r = ~pos_r
            zr_cnt = int(np.sum(zero_r))
            if zr_cnt == 0:
                m_xz = np.sum(D_xz < rho[:, None], axis=1)
                if D_z is None:
                    m_z = np.full(n_valid, n_valid, dtype=np.int64)
                    m_zy = n_cls_vec
                else:
                    m_z = np.sum(D_z < rho[:, None], axis=1)
                    m_zy = np.empty(n_valid, dtype=np.int64)
                    for c_i, idx in enumerate(cls_indices):
                        m_zy[idx] = np.sum(D_z[np.ix_(idx, idx)] < rho[idx, None], axis=1)
            else:
                m_xz = np.where(pos_r, np.sum(D_xz < rho[:, None], axis=1), np.sum(D_xz <= 0.0, axis=1))
                if D_z is None:
                    m_z = np.full(n_valid, n_valid, dtype=np.int64)
                    m_zy = n_cls_vec
                else:
                    m_z = np.where(pos_r, np.sum(D_z < rho[:, None], axis=1), np.sum(D_z <= 0.0, axis=1))
                    m_zy = np.empty(n_valid, dtype=np.int64)
                    for c_i, idx in enumerate(cls_indices):
                        rc = rho[idx]
                        pc = rc > 0.0
                        sub_z = D_z[np.ix_(idx, idx)]
                        m_zy[idx] = np.where(pc, np.sum(sub_z < rc[:, None], axis=1), np.sum(sub_z <= 0.0, axis=1))
            terms = (
                digamma_k[k]
                + scipy_special.digamma(m_z.astype(np.float64))
                - scipy_special.digamma(m_xz.astype(np.float64))
                - scipy_special.digamma(m_zy.astype(np.float64))
            )
            raw_v = float(np.mean(terms))
            out_k[k] = (raw_v, max(0.0, raw_v), zr_cnt)
        return out_k

    # 1) Z0-MI across all k
    z0_raw = {k: np.empty(d_eff, dtype=np.float64) for k in k_grid}
    z0_zr = {k: 0 for k in k_grid}
    for j in range(d_eff):
        res_j = _e1_multi_k_single(D1_real[j], None)
        for k in k_grid:
            z0_raw[k][j] = res_j[k][0]
            z0_zr[k] += res_j[k][2]

    # 2) All ordered pairs (j | p) via symmetric unordered pairs (j < p) -> feeds BOTH Z1-MinPair & Z1-TopCorr!
    pair_raw = {k: np.full((d_eff, d_eff), np.inf, dtype=np.float64) for k in k_grid}
    pair_zr = {k: 0 for k in k_grid}
    for j in range(d_eff):
        for p in range(j + 1, d_eff):
            if n_valid == 0 or len(valid_classes) < 2:
                for k in k_grid:
                    pair_raw[k][j, p] = 0.0
                    pair_raw[k][p, j] = 0.0
                continue
            D_xz = np.maximum(D1_real[j], D1_real[p])
            rhos = {k: np.empty(n_valid, dtype=np.float64) for k in k_grid}
            for c_i, idx in enumerate(cls_indices):
                sub = np.maximum(D1_cls[j][c_i], D1_cls[p][c_i])
                uniq_k = sorted(set(cls_keffs[c_i]))
                part = np.partition(sub, uniq_k, axis=1)
                for k_i, k in enumerate(k_grid):
                    rhos[k][idx] = part[:, cls_keffs[c_i][k_i]]
            for k in k_grid:
                rho = rhos[k]
                pos_r = rho > 0.0
                zr_cnt = int(np.sum(~pos_r))
                pair_zr[k] += 2 * zr_cnt
                if zr_cnt == 0:
                    m_xz = np.sum(D_xz < rho[:, None], axis=1)
                    m_zp = np.sum(D1_real[p] < rho[:, None], axis=1)
                    m_zj = np.sum(D1_real[j] < rho[:, None], axis=1)
                    m_zyp = np.empty(n_valid, dtype=np.int64)
                    m_zyj = np.empty(n_valid, dtype=np.int64)
                    for c_i, idx in enumerate(cls_indices):
                        rc = rho[idx, None]
                        m_zyp[idx] = np.sum(D1_cls[p][c_i] < rc, axis=1)
                        m_zyj[idx] = np.sum(D1_cls[j][c_i] < rc, axis=1)
                else:
                    m_xz = np.where(pos_r, np.sum(D_xz < rho[:, None], axis=1), np.sum(D_xz <= 0.0, axis=1))
                    m_zp = np.where(pos_r, np.sum(D1_real[p] < rho[:, None], axis=1), np.sum(D1_real[p] <= 0.0, axis=1))
                    m_zj = np.where(pos_r, np.sum(D1_real[j] < rho[:, None], axis=1), np.sum(D1_real[j] <= 0.0, axis=1))
                    m_zyp = np.empty(n_valid, dtype=np.int64)
                    m_zyj = np.empty(n_valid, dtype=np.int64)
                    for c_i, idx in enumerate(cls_indices):
                        rc = rho[idx]
                        pc = rc > 0.0
                        m_zyp[idx] = np.where(pc, np.sum(D1_cls[p][c_i] < rc[:, None], axis=1), np.sum(D1_cls[p][c_i] <= 0.0, axis=1))
                        m_zyj[idx] = np.where(pc, np.sum(D1_cls[j][c_i] < rc[:, None], axis=1), np.sum(D1_cls[j][c_i] <= 0.0, axis=1))
                base = digamma_k[k] - scipy_special.digamma(m_xz.astype(np.float64))
                pair_raw[k][j, p] = float(np.mean(base + scipy_special.digamma(m_zp.astype(np.float64)) - scipy_special.digamma(m_zyp.astype(np.float64))))
                pair_raw[k][p, j] = float(np.mean(base + scipy_special.digamma(m_zj.astype(np.float64)) - scipy_special.digamma(m_zyj.astype(np.float64))))

    # 3) Z1-TopCorr (extracted directly from pair_raw), Z2-TopCorr, Z3-TopCorr, ZFull
    z1_tc_cond = [fcmi.select_top_corr_indices(abs_corr_real[j], m=1, exclude_idx=j) for j in range(d_eff)]
    z2_tc_cond = [fcmi.select_top_corr_indices(abs_corr_real[j], m=2, exclude_idx=j) for j in range(d_eff)]
    z3_tc_cond = [fcmi.select_top_corr_indices(abs_corr_real[j], m=3, exclude_idx=j) for j in range(d_eff)]
    zfull_cond = [tuple(p for p in range(d_eff) if p != j) for j in range(d_eff)]

    z1_tc_raw = {k: np.array([pair_raw[k][j, z1_tc_cond[j][0]] for j in range(d_eff)], dtype=np.float64) for k in k_grid}
    z2_tc_raw = {k: np.empty(d_eff, dtype=np.float64) for k in k_grid}
    z3_tc_raw = {k: np.empty(d_eff, dtype=np.float64) for k in k_grid}
    zfull_raw = {k: np.empty(d_eff, dtype=np.float64) for k in k_grid}
    z2_zr = {k: 0 for k in k_grid}
    z3_zr = {k: 0 for k in k_grid}
    zf_zr = {k: 0 for k in k_grid}

    # Precompute prefix/suffix max of D1_real for O(d) ZFull conditioning matrices
    prefix_max: List[Optional[np.ndarray]] = [None] * (d_eff + 1)
    suffix_max: List[Optional[np.ndarray]] = [None] * (d_eff + 1)
    for j in range(d_eff):
        prefix_max[j + 1] = D1_real[j] if prefix_max[j] is None else np.maximum(prefix_max[j], D1_real[j])
    for j in range(d_eff - 1, -1, -1):
        suffix_max[j] = D1_real[j] if suffix_max[j + 1] is None else np.maximum(suffix_max[j + 1], D1_real[j])

    for j in range(d_eff):
        # Z2-TopCorr
        c2 = z2_tc_cond[j]
        D_z2 = D1_real[c2[0]] if len(c2) == 1 else np.maximum(D1_real[c2[0]], D1_real[c2[1]])
        res2 = _e1_multi_k_single(D1_real[j], D_z2)
        for k in k_grid:
            z2_tc_raw[k][j] = res2[k][0]
            z2_zr[k] += res2[k][2]

        # Z3-TopCorr
        c3 = z3_tc_cond[j]
        if len(c3) == len(c2):
            res3 = res2
        else:
            D_z3 = D_z2.copy()
            for idx_c in c3[len(c2):]:
                np.maximum(D_z3, D1_real[idx_c], out=D_z3)
            res3 = _e1_multi_k_single(D1_real[j], D_z3)
        for k in k_grid:
            z3_tc_raw[k][j] = res3[k][0]
            z3_zr[k] += res3[k][2]

        # ZFull: max of all features except j
        if prefix_max[j] is None:
            D_zf = suffix_max[j + 1]
        elif suffix_max[j + 1] is None:
            D_zf = prefix_max[j]
        else:
            D_zf = np.maximum(prefix_max[j], suffix_max[j + 1])
        resf = _e1_multi_k_single(D1_real[j], D_zf)
        for k in k_grid:
            zfull_raw[k][j] = resf[k][0]
            zf_zr[k] += resf[k][2]

    # 4) Sentinels (strict one-way isolation: conditioned ONLY on real X_train)
    sent_raw_by_scheme_k: Dict[Tuple[int, str], List[Tuple[float, Optional[int]]]] = {
        (k, sc): [] for k in k_grid for sc in fcmi.CONDITION_SCHEMES
    }
    if sentinel_X is not None:
        U_tr = np.asarray(sentinel_X, dtype=np.float64)
        if U_tr.ndim == 1:
            U_tr = U_tr[:, None]
        sent_j_seed = fcmi.derive_sha256_seed("sentinel_jitter", jitter_seed)
        U_j = fcmi.apply_deterministic_jitter(U_tr, seed=sent_j_seed, jitter_std=fcmi.JITTER_STD)
        abs_corr_sent = fcmi._abs_spearman_matrix(X_tr, U_tr)
        D_all_real = prefix_max[d_eff]

        for s_idx in range(U_tr.shape[1]):
            uv = U_j[valid_mask, s_idx]
            D_u = np.abs(uv[:, None] - uv[None, :])
            # Z0-MI
            r0 = _e1_multi_k_single(D_u, None)
            for k in k_grid:
                sent_raw_by_scheme_k[(k, "Z0-MI")].append((r0[k][0], None))
            # All 1D real partners for Z1-MinPair & Z1-TopCorr
            spair = {k: np.empty(d_eff, dtype=np.float64) for k in k_grid}
            for p in range(d_eff):
                rp = _e1_multi_k_single(D_u, D1_real[p])
                for k in k_grid:
                    spair[k][p] = rp[k][0]
            sc1 = fcmi.select_top_corr_indices(abs_corr_sent[s_idx], m=1, exclude_idx=None)
            sc2 = fcmi.select_top_corr_indices(abs_corr_sent[s_idx], m=2, exclude_idx=None)
            sc3 = fcmi.select_top_corr_indices(abs_corr_sent[s_idx], m=3, exclude_idx=None)
            for k in k_grid:
                best_p = int(np.argmin(spair[k]))
                sent_raw_by_scheme_k[(k, "Z1-MinPair")].append((float(spair[k][best_p]), best_p))
                sent_raw_by_scheme_k[(k, "Z1-TopCorr")].append((float(spair[k][sc1[0]]), None))
            D_sz2 = D1_real[sc2[0]] if len(sc2) == 1 else np.maximum(D1_real[sc2[0]], D1_real[sc2[1]])
            rs2 = _e1_multi_k_single(D_u, D_sz2)
            for k in k_grid:
                sent_raw_by_scheme_k[(k, "Z2-TopCorr")].append((rs2[k][0], None))
            if len(sc3) == len(sc2):
                rs3 = rs2
            else:
                D_sz3 = D_sz2.copy()
                for c_idx in sc3[len(sc2):]:
                    np.maximum(D_sz3, D1_real[c_idx], out=D_sz3)
                rs3 = _e1_multi_k_single(D_u, D_sz3)
            for k in k_grid:
                sent_raw_by_scheme_k[(k, "Z3-TopCorr")].append((rs3[k][0], None))
            rsf = _e1_multi_k_single(D_u, D_all_real)
            for k in k_grid:
                sent_raw_by_scheme_k[(k, "ZFull")].append((rsf[k][0], None))

    # 5) Package into FoldCMIResult objects
    results: Dict[Tuple[int, str], fcmi.FoldCMIResult] = {}
    for k in k_grid:
        aud_k = audits[k]
        z1_mp_arg = np.argmin(pair_raw[k], axis=1).astype(np.int64)
        z1_mp_raw = pair_raw[k][np.arange(d_eff), z1_mp_arg]
        z1_mp_cond = [(int(z1_mp_arg[j]),) for j in range(d_eff)]

        scheme_data = {
            "Z0-MI": (z0_raw[k], [() for _ in range(d_eff)], None, z0_zr[k]),
            "Z1-MinPair": (z1_mp_raw, z1_mp_cond, z1_mp_arg, pair_zr[k]),
            "Z1-TopCorr": (z1_tc_raw[k], z1_tc_cond, None, 0),
            "Z2-TopCorr": (z2_tc_raw[k], z2_tc_cond, None, z2_zr[k]),
            "Z3-TopCorr": (z3_tc_raw[k], z3_tc_cond, None, z3_zr[k]),
            "ZFull": (zfull_raw[k], zfull_cond, None, zf_zr[k]),
        }
        for sc, (raw_vec, cond_list, arg_p, zr_tot) in scheme_data.items():
            pos_vec = np.maximum(0.0, raw_vec)
            s_evals = [
                fcmi.evaluate_sentinel_upper_half(
                    real_scores_pos=pos_vec,
                    sentinel_score_raw=s_raw,
                    sentinel_score_pos=max(0.0, s_raw),
                    sentinel_idx=s_i,
                    argmin_partner=s_arg,
                )
                for s_i, (s_raw, s_arg) in enumerate(sent_raw_by_scheme_k[(k, sc)])
            ]
            results[(k, sc)] = fcmi.FoldCMIResult(
                scheme=sc,
                estimator="E1",
                param=int(k),
                cmi_raw=raw_vec,
                cmi_pos=pos_vec,
                ranks=scipy_stats.rankdata(-pos_vec, method="average").astype(np.float64),
                cond_indices=cond_list,
                argmin_partners=arg_p,
                neg_raw_pct=100.0 * float(np.mean(raw_vec < 0.0)),
                zero_cmi_pct=100.0 * float(np.mean(pos_vec == 0.0)),
                zero_radius_count_total=int(zr_tot),
                singleton_ignored_sample_pct=aud_k["singleton_ignored_sample_pct"],
                effective_sample_coverage_pct=aud_k["effective_sample_coverage_pct"],
                k_clamped_any=aud_k["k_clamped_any"],
                concentration_preview=fcmi.compute_concentration_preview(pos_vec),
                sentinel_evals=s_evals,
            )
    return results


# ---------------------------------------------------------------------------
# Worker 1: Synthetic Benchmark S1 (1 Setting = (d_total, n_samples), 30 Reps)
# ---------------------------------------------------------------------------

def _run_s1_setting_worker(args: Tuple[int, int, int, int]) -> Dict[str, Any]:
    d_total, n_samples, n_reps, n_folds = args
    # Targets evaluated per fold: X1 (0), X2 (1), and i.i.d. noise probes X3 (2) & X4 (3).
    # Conditioning pool ALWAYS includes ALL `d_total` columns (so ZFull has |Z|=d_total-1 and
    # Z1-MinPair searches all d_total-1 partners).
    target_cols = (0, 1, 2, 3)
    schemes_e1 = fcmi.CONDITION_SCHEMES

    configs: List[Tuple[str, int, str]] = [("E1", 5, sc) for sc in schemes_e1] + [
        ("E2", 3, "Z1-TopCorr"),
        ("E2", 4, "Z1-TopCorr"),
    ]
    rep_records: Dict[Tuple[str, int, str], List[Dict[str, float]]] = {cfg: [] for cfg in configs}
    fold_x2_raw: Dict[Tuple[str, int, str], List[float]] = {cfg: [] for cfg in configs}
    fold_noise_raw: Dict[Tuple[str, int, str], List[float]] = {cfg: [] for cfg in configs}

    for rep in range(n_reps):
        X, y, meta = fcmi.generate_s1_dataset(n_samples=n_samples, d_total=d_total, rep_idx=rep)
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=int(meta["seed"]))
        per_cfg_folds: Dict[Tuple[str, int, str], List[Dict[str, float]]] = {cfg: [] for cfg in configs}

        for f_idx, (tr_idx, _) in enumerate(skf.split(X, y)):
            X_tr = fcmi.minmax_scale_train_only(X[tr_idx])
            y_tr = y[tr_idx]
            j_seed = fcmi.derive_sha256_seed("s1_j", d_total, n_samples, rep, f_idx)
            X_j = fcmi.apply_deterministic_jitter(X_tr, seed=j_seed, jitter_std=fcmi.JITTER_STD)
            abs_corr = fcmi._abs_spearman_matrix(X_tr)

            aud = fcmi.audit_valid_sample_set(y_tr, k_cmi=5)
            vm = aud["valid_mask"]
            Xv = X_j[vm]
            yv = y_tr[vm]
            D1 = [np.abs(Xv[:, j:j + 1] - Xv[None, :, j]) for j in range(d_total)]

            def _e1_t(t_idx: int, cond_tup: Tuple[int, ...]) -> Tuple[float, float]:
                if len(cond_tup) == 0:
                    D_z = None
                elif len(cond_tup) == 1:
                    D_z = D1[cond_tup[0]]
                else:
                    D_z = D1[cond_tup[0]].copy()
                    for c_i in cond_tup[1:]:
                        np.maximum(D_z, D1[c_i], out=D_z)
                est = fcmi._estimate_e1_from_distance_matrices(D1[t_idx], D_z, yv, aud, 5, len(cond_tup))
                return est.cmi_raw, est.cmi_pos

            # Z0-MI on targets
            z0_vals = {t: _e1_t(t, ()) for t in target_cols}
            # Fixed single-noise-condition reference I(X1; Y | X3) for Z1-MinPair selection-bias audit
            x1_given_x3_raw, _ = _e1_t(0, (2,))

            per_cfg_folds[("E1", 5, "Z0-MI")].append({
                "x1_raw": z0_vals[0][0], "x1_pos": z0_vals[0][1],
                "x2_raw": z0_vals[1][0], "x2_pos": z0_vals[1][1],
                "noise_raw": 0.5 * (z0_vals[2][0] + z0_vals[3][0]),
                "noise_pos": 0.5 * (z0_vals[2][1] + z0_vals[3][1]),
                "delta_sel_x1": np.nan, "x2_arg_x1": np.nan,
            })

            # Z1/2/3-TopCorr on targets (conditioning pool = all d_total columns)
            for sc, m_c in (("Z1-TopCorr", 1), ("Z2-TopCorr", 2), ("Z3-TopCorr", 3)):
                vals_sc = {}
                for t in target_cols:
                    ct = fcmi.select_top_corr_indices(abs_corr[t], m=m_c, exclude_idx=t)
                    vals_sc[t] = _e1_t(t, ct)
                per_cfg_folds[("E1", 5, sc)].append({
                    "x1_raw": vals_sc[0][0], "x1_pos": vals_sc[0][1],
                    "x2_raw": vals_sc[1][0], "x2_pos": vals_sc[1][1],
                    "noise_raw": 0.5 * (vals_sc[2][0] + vals_sc[3][0]),
                    "noise_pos": 0.5 * (vals_sc[2][1] + vals_sc[3][1]),
                    "delta_sel_x1": np.nan, "x2_arg_x1": np.nan,
                })

            # ZFull
            vals_zf = {}
            for t in target_cols:
                ct = tuple(p for p in range(d_total) if p != t)
                vals_zf[t] = _e1_t(t, ct)
            per_cfg_folds[("E1", 5, "ZFull")].append({
                "x1_raw": vals_zf[0][0], "x1_pos": vals_zf[0][1],
                "x2_raw": vals_zf[1][0], "x2_pos": vals_zf[1][1],
                "noise_raw": 0.5 * (vals_zf[2][0] + vals_zf[3][0]),
                "noise_pos": 0.5 * (vals_zf[2][1] + vals_zf[3][1]),
                "delta_sel_x1": np.nan, "x2_arg_x1": np.nan,
            })

            # Z1-MinPair searching ALL d_total - 1 partners
            mp_vals = {}
            mp_args = {}
            for t in target_cols:
                best_r = float("inf")
                best_k = -1
                for k_p in range(d_total):
                    if k_p == t:
                        continue
                    r_v, _ = _e1_t(t, (k_p,))
                    if r_v < best_r:
                        best_r = r_v
                        best_k = k_p
                mp_vals[t] = (best_r, max(0.0, best_r))
                mp_args[t] = best_k
            per_cfg_folds[("E1", 5, "Z1-MinPair")].append({
                "x1_raw": mp_vals[0][0], "x1_pos": mp_vals[0][1],
                "x2_raw": mp_vals[1][0], "x2_pos": mp_vals[1][1],
                "noise_raw": 0.5 * (mp_vals[2][0] + mp_vals[3][0]),
                "noise_pos": 0.5 * (mp_vals[2][1] + mp_vals[3][1]),
                "delta_sel_x1": mp_vals[0][0] - x1_given_x3_raw,
                "x2_arg_x1": 1.0 if mp_args[1] == 0 else 0.0,
            })

            # E2 (B=3, 4) on Z1-TopCorr
            for B in fcmi.E2_BIN_GRID:
                vals_e2 = {}
                for t in target_cols:
                    ct = fcmi.select_top_corr_indices(abs_corr[t], m=1, exclude_idx=t)
                    est2 = fcmi.estimate_cmi_e2_binned(
                        X_j[:, t], y_tr, X_tr[:, ct[0]], n_bins=B, k_mi=fcmi.E2_ROSS_K_MI, apply_jitter=False
                    )
                    vals_e2[t] = (est2.cmi_raw_renorm, est2.cmi_pos_renorm)
                per_cfg_folds[("E2", B, "Z1-TopCorr")].append({
                    "x1_raw": vals_e2[0][0], "x1_pos": vals_e2[0][1],
                    "x2_raw": vals_e2[1][0], "x2_pos": vals_e2[1][1],
                    "noise_raw": 0.5 * (vals_e2[2][0] + vals_e2[3][0]),
                    "noise_pos": 0.5 * (vals_e2[2][1] + vals_e2[3][1]),
                    "delta_sel_x1": np.nan, "x2_arg_x1": np.nan,
                })

        # Average over 5 folds to produce 1 independent repetition unit
        for cfg in configs:
            flist = per_cfg_folds[cfg]
            for d_f in flist:
                fold_x2_raw[cfg].append(d_f["x2_raw"])
                fold_noise_raw[cfg].append(d_f["noise_raw"])
            rep_dict = {
                key: float(np.nanmean([d_f[key] for d_f in flist]))
                if any(np.isfinite(d_f[key]) for d_f in flist)
                else np.nan
                for key in flist[0].keys()
            }
            rep_records[cfg].append(rep_dict)

    calib_rows: List[Dict[str, Any]] = []
    mi_x2_raw_reps = np.array([r["x2_raw"] for r in rep_records[("E1", 5, "Z0-MI")]], dtype=np.float64)
    mi_x2_pos_reps = np.array([r["x2_pos"] for r in rep_records[("E1", 5, "Z0-MI")]], dtype=np.float64)

    for cfg in configs:
        est_name, param_v, sc = cfg
        recs = rep_records[cfg]
        x1_r = np.array([r["x1_raw"] for r in recs], dtype=np.float64)
        x1_p = np.array([r["x1_pos"] for r in recs], dtype=np.float64)
        x2_r = np.array([r["x2_raw"] for r in recs], dtype=np.float64)
        x2_p = np.array([r["x2_pos"] for r in recs], dtype=np.float64)
        nz_r = np.array([r["noise_raw"] for r in recs], dtype=np.float64)
        nz_p = np.array([r["noise_pos"] for r in recs], dtype=np.float64)
        dsel = np.array([r["delta_sel_x1"] for r in recs], dtype=np.float64)
        arg1 = np.array([r["x2_arg_x1"] for r in recs], dtype=np.float64)

        supp_ratio = np.where(mi_x2_pos_reps > 1e-12, x2_p / mi_x2_pos_reps, np.nan)
        ddof = 1 if n_reps > 1 else 0
        calib_rows.append({
            "benchmark": "S1",
            "d_total": d_total,
            "n_samples": n_samples,
            "n_reps": n_reps,
            "estimator": est_name,
            "param": param_v,
            "scheme": sc,
            "x1_raw_median": float(np.median(x1_r)),
            "x1_raw_iqr": float(np.percentile(x1_r, 75) - np.percentile(x1_r, 25)),
            "x1_raw_mean": float(np.mean(x1_r)),
            "x1_raw_std": float(np.std(x1_r, ddof=ddof)),
            "x1_pos_mean": float(np.mean(x1_p)),
            "x2_raw_median": float(np.median(x2_r)),
            "x2_raw_iqr": float(np.percentile(x2_r, 75) - np.percentile(x2_r, 25)),
            "x2_raw_mean": float(np.mean(x2_r)),
            "x2_raw_std": float(np.std(x2_r, ddof=ddof)),
            "x2_pos_mean": float(np.mean(x2_p)),
            "x2_suppression_ratio_median": float(np.nanmedian(supp_ratio)) if np.any(np.isfinite(supp_ratio)) else np.nan,
            "x2_suppression_ratio_mean": float(np.nanmean(supp_ratio)) if np.any(np.isfinite(supp_ratio)) else np.nan,
            "x3_raw_mean": np.nan,
            "noise_raw_median": float(np.median(nz_r)),
            "noise_raw_iqr": float(np.percentile(nz_r, 75) - np.percentile(nz_r, 25)),
            "noise_raw_mean": float(np.mean(nz_r)),
            "noise_raw_std": float(np.std(nz_r, ddof=ddof)),
            "noise_pos_mean": float(np.mean(nz_p)),
            "z1_minpair_delta_sel_x1_median": float(np.nanmedian(dsel)) if np.any(np.isfinite(dsel)) else np.nan,
            "z1_minpair_delta_sel_x1_mean": float(np.nanmean(dsel)) if np.any(np.isfinite(dsel)) else np.nan,
            "z1_minpair_x2_argmin_x1_pct": 100.0 * float(np.nanmean(arg1)) if np.any(np.isfinite(arg1)) else np.nan,
            "x3_gt_x2_rep_pct": np.nan,
            "xor_synergy_diff_raw_median": np.nan,
            "xor_synergy_diff_raw_iqr": np.nan,
            "xor_synergy_diff_pos_median": np.nan,
            "xor_delta_vs_mi_median": np.nan,
            "fold_all_x2_raw_mean": float(np.mean(fold_x2_raw[cfg])),
            "fold_all_x2_raw_std": float(np.std(fold_x2_raw[cfg], ddof=1)),
            "fold_all_noise_raw_mean": float(np.mean(fold_noise_raw[cfg])),
            "fold_all_noise_raw_std": float(np.std(fold_noise_raw[cfg], ddof=1)),
        })

    # Pre-registered Family 3: S1 redundancy collapse d_r = I_raw(X2; Y) - I_raw(X2; Y | Z) (m = 7 per (d, n))
    named_s1_diffs = []
    for est_name, param_v, sc in fcmi.S1_REDUNDANCY_SCHEMES_PER_SETTING:
        cmi_x2_reps = np.array([r["x2_raw"] for r in rep_records[(est_name, param_v, sc)]], dtype=np.float64)
        label = f"{est_name}(p={param_v})|{sc}"
        named_s1_diffs.append((label, mi_x2_raw_reps - cmi_x2_reps))
    s1_sign_rows = fcmi.run_sign_test_holm_family(
        family_name=f"S1-RedundancyCollapse_d{d_total}_n{n_samples}",
        named_diffs=named_s1_diffs,
    )
    return {"calib_rows": calib_rows, "sign_rows": s1_sign_rows}


# ---------------------------------------------------------------------------
# Worker 2: Synthetic Benchmarks S2-Linear & S2-XOR (30 Independent Reps)
# ---------------------------------------------------------------------------

def _run_s2_worker(args: Tuple[str, int, int]) -> Dict[str, Any]:
    mode, n_reps, n_folds = args
    is_xor = (mode == "xor")

    if is_xor:
        oracle_cfgs = [("Oracle", est, p) for est, p in fcmi.S2_XOR_ORACLE_HOLM_FAMILY]
        non_oracle_cfgs = [(sc, "E1", 5) for sc in fcmi.CONDITION_SCHEMES]
        all_cfgs = oracle_cfgs + non_oracle_cfgs
    else:
        all_cfgs = [("Z0-MI", "E1", 5)] + [(sc, est, p) for est, p, sc in fcmi.S2_LINEAR_HOLM_FAMILY]

    rep_raw_vecs: Dict[Tuple[str, str, int], List[np.ndarray]] = {cfg: [] for cfg in all_cfgs}
    rep_pos_vecs: Dict[Tuple[str, str, int], List[np.ndarray]] = {cfg: [] for cfg in all_cfgs}

    for rep in range(n_reps):
        X, y, meta = fcmi.generate_s2_dataset(mode=mode, rep_idx=rep)
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=int(meta["seed"]))
        fold_raw: Dict[Tuple[str, str, int], List[np.ndarray]] = {cfg: [] for cfg in all_cfgs}
        fold_pos: Dict[Tuple[str, str, int], List[np.ndarray]] = {cfg: [] for cfg in all_cfgs}

        for f_idx, (tr_idx, _) in enumerate(skf.split(X, y)):
            X_tr = fcmi.minmax_scale_train_only(X[tr_idx])
            y_tr = y[tr_idx]
            j_seed = fcmi.derive_sha256_seed(f"s2_{mode}_j", rep, f_idx)
            for cfg in all_cfgs:
                sc, est_name, param_v = cfg
                res = fcmi.estimate_fold_cmi_scheme(
                    X_tr,
                    y_tr,
                    scheme=sc,
                    estimator=est_name,
                    k_cmi=param_v if est_name == "E1" else 5,
                    n_bins=param_v if est_name == "E2" else 3,
                    jitter_seed=j_seed,
                    apply_jitter=True,
                    oracle_cond_map=meta["oracle_cond_map"] if sc == "Oracle" else None,
                )
                fold_raw[cfg].append(res.cmi_raw)
                fold_pos[cfg].append(res.cmi_pos)

        for cfg in all_cfgs:
            rep_raw_vecs[cfg].append(np.mean(np.vstack(fold_raw[cfg]), axis=0))
            rep_pos_vecs[cfg].append(np.mean(np.vstack(fold_pos[cfg]), axis=0))

    mi_raw_mat = np.vstack(rep_raw_vecs[("Z0-MI", "E1", 5)])
    ddof = 1 if n_reps > 1 else 0
    calib_rows: List[Dict[str, Any]] = []

    for cfg in all_cfgs:
        sc, est_name, param_v = cfg
        R = np.vstack(rep_raw_vecs[cfg])
        P = np.vstack(rep_pos_vecs[cfg])
        nz_r = 0.5 * (R[:, 3] + R[:, 4])
        nz_p = 0.5 * (P[:, 3] + P[:, 4])

        x3_gt_x2 = 100.0 * float(np.mean(R[:, 2] > R[:, 1])) if not is_xor else np.nan
        if is_xor:
            xor_diff_raw = np.array([fcmi.compute_s2_xor_oracle_paired_diff(R[r]) for r in range(n_reps)], dtype=np.float64)
            xor_diff_pos = np.array([min(P[r, 0], P[r, 2]) - max(P[r, 3], P[r, 4]) for r in range(n_reps)], dtype=np.float64)
            xor_vs_mi = 0.5 * ((R[:, 0] - mi_raw_mat[:, 0]) + (R[:, 2] - mi_raw_mat[:, 2]))
            xd_med = float(np.median(xor_diff_raw))
            xd_iqr = float(np.percentile(xor_diff_raw, 75) - np.percentile(xor_diff_raw, 25))
            xd_pos_med = float(np.median(xor_diff_pos))
            xd_mi_med = float(np.median(xor_vs_mi))
        else:
            xd_med = xd_iqr = xd_pos_med = xd_mi_med = np.nan

        calib_rows.append({
            "benchmark": f"S2-{mode.upper()}",
            "d_total": 5,
            "n_samples": fcmi.S2_N,
            "n_reps": n_reps,
            "estimator": est_name,
            "param": param_v,
            "scheme": sc,
            "x1_raw_median": float(np.median(R[:, 0])),
            "x1_raw_iqr": float(np.percentile(R[:, 0], 75) - np.percentile(R[:, 0], 25)),
            "x1_raw_mean": float(np.mean(R[:, 0])),
            "x1_raw_std": float(np.std(R[:, 0], ddof=ddof)),
            "x1_pos_mean": float(np.mean(P[:, 0])),
            "x2_raw_median": float(np.median(R[:, 1])),
            "x2_raw_iqr": float(np.percentile(R[:, 1], 75) - np.percentile(R[:, 1], 25)),
            "x2_raw_mean": float(np.mean(R[:, 1])),
            "x2_raw_std": float(np.std(R[:, 1], ddof=ddof)),
            "x2_pos_mean": float(np.mean(P[:, 1])),
            "x2_suppression_ratio_median": np.nan,
            "x2_suppression_ratio_mean": np.nan,
            "x3_raw_mean": float(np.mean(R[:, 2])),
            "noise_raw_median": float(np.median(nz_r)),
            "noise_raw_iqr": float(np.percentile(nz_r, 75) - np.percentile(nz_r, 25)),
            "noise_raw_mean": float(np.mean(nz_r)),
            "noise_raw_std": float(np.std(nz_r, ddof=ddof)),
            "noise_pos_mean": float(np.mean(nz_p)),
            "z1_minpair_delta_sel_x1_median": np.nan,
            "z1_minpair_delta_sel_x1_mean": np.nan,
            "z1_minpair_x2_argmin_x1_pct": np.nan,
            "x3_gt_x2_rep_pct": x3_gt_x2,
            "xor_synergy_diff_raw_median": xd_med,
            "xor_synergy_diff_raw_iqr": xd_iqr,
            "xor_synergy_diff_pos_median": xd_pos_med,
            "xor_delta_vs_mi_median": xd_mi_med,
            "fold_all_x2_raw_mean": np.nan,
            "fold_all_x2_raw_std": np.nan,
            "fold_all_noise_raw_mean": np.nan,
            "fold_all_noise_raw_std": np.nan,
        })

    if is_xor:
        named_xor = []
        for est_name, param_v in fcmi.S2_XOR_ORACLE_HOLM_FAMILY:
            R = np.vstack(rep_raw_vecs[("Oracle", est_name, param_v)])
            diffs = [fcmi.compute_s2_xor_oracle_paired_diff(R[r]) for r in range(n_reps)]
            named_xor.append((f"{est_name}(p={param_v})|Oracle", diffs))
        sign_rows = fcmi.run_sign_test_holm_family("S2-XOR-Oracle", named_xor)
        return {"calib_rows": calib_rows, "xor_sign_rows": sign_rows, "s2lin_sign_rows": []}
    else:
        named_lin = []
        for est_name, param_v, sc in fcmi.S2_LINEAR_HOLM_FAMILY:
            R = np.vstack(rep_raw_vecs[(sc, est_name, param_v)])
            diffs = R[:, 2] - R[:, 1]
            named_lin.append((f"{est_name}(p={param_v})|{sc}", diffs))
        sign_rows = fcmi.run_sign_test_holm_family("S2-Linear-Complementarity", named_lin)
        return {"calib_rows": calib_rows, "xor_sign_rows": [], "s2lin_sign_rows": sign_rows}


# ---------------------------------------------------------------------------
# Worker 3: Single Real Frozen Dataset Fold Evaluation
# ---------------------------------------------------------------------------

def _run_real_fold_worker(
    args: Tuple[str, int, int, np.ndarray, np.ndarray],
) -> Dict[str, Any]:
    ds_key, global_fold_id, repeat_idx, X_tr, y_tr = args
    n_tr, d_eff = X_tr.shape

    j_seed = fcmi.derive_fold_cmi_seed(ds_key, global_fold_id, tag="cmi_jitter")
    s_seed = fcmi.derive_fold_cmi_seed(ds_key, global_fold_id, tag="cmi_sentinel")
    U_tr = fcmi.generate_sentinel_columns(n_tr, seed=s_seed, n_sentinels=fcmi.N_SENTINELS, scale_minmax=True)

    # 1) E1 across all 6 schemes x k_cmi in (3, 5, 7) with exact multi-k batching
    e1_map = _eval_e1_all_schemes_multi_k_fold(
        X_tr, y_tr, jitter_seed=j_seed, sentinel_X=U_tr, k_grid=fcmi.K_CMI_GRID
    )

    # 2) E2 (B=3, 4) cross-estimator family reference on |Z|=1 (Z1-TopCorr) with SAME sentinels U_tr
    e2_map: Dict[Tuple[int, str], fcmi.FoldCMIResult] = {}
    for B in fcmi.E2_BIN_GRID:
        e2_map[(B, "Z1-TopCorr")] = fcmi.estimate_fold_cmi_scheme(
            X_tr,
            y_tr,
            scheme="Z1-TopCorr",
            estimator="E2",
            n_bins=B,
            e2_k_mi=fcmi.E2_ROSS_K_MI,
            jitter_seed=j_seed,
            apply_jitter=True,
            sentinel_X=U_tr,
        )

    # 3) Fold 0 only: 5 deterministic jitter seeds sensitivity audit for E1(k=5) across all 6 schemes
    jitter_5seed_pos: Optional[Dict[str, List[np.ndarray]]] = None
    if global_fold_id == 0:
        jitter_5seed_pos = {sc: [] for sc in fcmi.CONDITION_SCHEMES}
        for js_i in range(5):
            alt_seed = fcmi.derive_sha256_seed(ds_key, "jitter_sens", f"seed_{js_i}")
            alt_map = _eval_e1_all_schemes_multi_k_fold(
                X_tr, y_tr, jitter_seed=alt_seed, sentinel_X=None, k_grid=(fcmi.DEFAULT_K_CMI,)
            )
            for sc in fcmi.CONDITION_SCHEMES:
                jitter_5seed_pos[sc].append(alt_map[(fcmi.DEFAULT_K_CMI, sc)].cmi_pos)

    # 4) Repeat 0 (folds 0..4): Stratified sample-size sensitivity (50% / 75% / 100%) for E1(k=5)
    subsample_results: Optional[Dict[float, Dict[str, Any]]] = None
    if repeat_idx == 0:
        subsample_results = {}
        for frac in fcmi.SUBSAMPLE_FRACTIONS:
            if frac >= 1.0:
                subsample_results[1.0] = {
                    "n_train_sub": n_tr,
                    "schemes": {sc: e1_map[(fcmi.DEFAULT_K_CMI, sc)] for sc in fcmi.CONDITION_SCHEMES},
                }
            else:
                sub_seed = fcmi.derive_fold_cmi_seed(ds_key, global_fold_id, tag=f"subsample_{frac:.2f}")
                sub_idx = fcmi.stratified_subsample_indices(y_tr, fraction=frac, seed=sub_seed)
                X_sub = fcmi.minmax_scale_train_only(X_tr[sub_idx])
                y_sub = y_tr[sub_idx]
                U_sub = fcmi.generate_sentinel_columns(
                    X_sub.shape[0],
                    seed=fcmi.derive_sha256_seed(ds_key, f"sent_sub_{frac:.2f}", global_fold_id),
                    n_sentinels=fcmi.N_SENTINELS,
                    scale_minmax=True,
                )
                sub_j_seed = fcmi.derive_sha256_seed(ds_key, f"jitter_sub_{frac:.2f}", global_fold_id)
                sub_map = _eval_e1_all_schemes_multi_k_fold(
                    X_sub, y_sub, jitter_seed=sub_j_seed, sentinel_X=U_sub, k_grid=(fcmi.DEFAULT_K_CMI,)
                )
                subsample_results[frac] = {
                    "n_train_sub": int(X_sub.shape[0]),
                    "schemes": {sc: sub_map[(fcmi.DEFAULT_K_CMI, sc)] for sc in fcmi.CONDITION_SCHEMES},
                }

    return {
        "global_fold_id": global_fold_id,
        "repeat_idx": repeat_idx,
        "e1_map": e1_map,
        "e2_map": e2_map,
        "jitter_5seed_pos": jitter_5seed_pos,
        "subsample_results": subsample_results,
    }


def _aggregate_real_dataset(
    ds_key: str,
    feature_names: Sequence[str],
    fold_outputs: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    fold_outputs = sorted(fold_outputs, key=lambda d: d["global_fold_id"])
    n_folds = len(fold_outputs)
    d_eff = len(feature_names)

    mi_k5_pos = np.vstack([fo["e1_map"][(5, "Z0-MI")].cmi_pos for fo in fold_outputs])
    mi_k5_sent_summ = fcmi.summarize_sentinel_events([fo["e1_map"][(5, "Z0-MI")].sentinel_evals for fo in fold_outputs])

    fold0 = fold_outputs[0]
    jitter_agreements: Dict[str, Tuple[float, float]] = {}
    if fold0["jitter_5seed_pos"] is not None:
        for sc in fcmi.CONDITION_SCHEMES:
            vecs = fold0["jitter_5seed_pos"][sc]
            rhos = []
            for i in range(len(vecs)):
                for j in range(i + 1, len(vecs)):
                    if np.ptp(vecs[i]) > 0.0 and np.ptp(vecs[j]) > 0.0:
                        r = float(scipy_stats.spearmanr(vecs[i], vecs[j]).statistic)
                        if np.isfinite(r):
                            rhos.append(r)
            jitter_agreements[sc] = (
                float(np.mean(rhos)) if rhos else np.nan,
                float(np.min(rhos)) if rhos else np.nan,
            )

    stab_rows: List[Dict[str, Any]] = []
    sent_rows: List[Dict[str, Any]] = []
    shift_rows: List[Dict[str, Any]] = []
    partner_rows: List[Dict[str, Any]] = []

    e1_pos_mats: Dict[Tuple[int, str], np.ndarray] = {}
    for k in fcmi.K_CMI_GRID:
        for sc in fcmi.CONDITION_SCHEMES:
            e1_pos_mats[(k, sc)] = np.vstack([fo["e1_map"][(k, sc)].cmi_pos for fo in fold_outputs])

    eval_entries: List[Tuple[str, int, str, List[fcmi.FoldCMIResult]]] = []
    for k in fcmi.K_CMI_GRID:
        for sc in fcmi.CONDITION_SCHEMES:
            eval_entries.append(("E1", k, sc, [fo["e1_map"][(k, sc)] for fo in fold_outputs]))
    for B in fcmi.E2_BIN_GRID:
        eval_entries.append(("E2", B, "Z1-TopCorr", [fo["e2_map"][(B, "Z1-TopCorr")] for fo in fold_outputs]))

    for est_name, param_v, sc, res_list in eval_entries:
        raw_mat = np.vstack([r.cmi_raw for r in res_list])
        pos_mat = np.vstack([r.cmi_pos for r in res_list])
        stab = fcmi.compute_cross_fold_cmi_stability(pos_mat)

        mi_ref_mat = e1_pos_mats[(param_v, "Z0-MI")] if est_name == "E1" else mi_k5_pos
        vs_mi = fcmi.compute_paired_ranking_agreement(mi_ref_mat, pos_mat)

        k3_vs_k5 = k5_vs_k7 = jit_mean = jit_min = np.nan
        if est_name == "E1" and param_v == 5:
            k3_vs_k5 = fcmi.compute_paired_ranking_agreement(e1_pos_mats[(3, sc)], e1_pos_mats[(5, sc)])["spearman_mean"]
            k5_vs_k7 = fcmi.compute_paired_ranking_agreement(e1_pos_mats[(5, sc)], e1_pos_mats[(7, sc)])["spearman_mean"]
            if sc in jitter_agreements:
                jit_mean, jit_min = jitter_agreements[sc]

        e1_vs_e2_sp = e1_vs_e2_kd = e2_skip = e2_cov = e2_orig_pos = e2_r_vs_o_sp = np.nan
        if est_name == "E2":
            ag = fcmi.compute_paired_ranking_agreement(e1_pos_mats[(5, sc)], pos_mat)
            e1_vs_e2_sp = ag["spearman_mean"]
            e1_vs_e2_kd = ag["kendall_mean"]
            e2_skip = float(np.nanmean([r.e2_bin_skip_rate_pct_mean for r in res_list]))
            e2_cov = float(np.nanmean([r.e2_effective_sample_coverage_pct_mean for r in res_list]))
            orig_pos_mat = np.vstack([r.e2_cmi_pos_orig_denom for r in res_list if r.e2_cmi_pos_orig_denom is not None])
            e2_orig_pos = float(np.nanmean(orig_pos_mat))
            e2_r_vs_o_sp = fcmi.compute_paired_ranking_agreement(pos_mat, orig_pos_mat)["spearman_mean"]

        stab_rows.append({
            "dataset": ds_key,
            "d_eff": d_eff,
            "n_folds": n_folds,
            "estimator": est_name,
            "param": param_v,
            "scheme": sc,
            "spearman_mean": stab["spearman_mean"],
            "spearman_std": stab["spearman_std"],
            "spearman_min": stab["spearman_min"],
            "kendall_mean": stab["kendall_mean"],
            "kendall_std": stab["kendall_std"],
            "kendall_min": stab["kendall_min"],
            "top50_jaccard_mean": stab["top50_jaccard_mean"],
            "top50_jaccard_min": stab["top50_jaccard_min"],
            "top25_jaccard_mean": stab["top25_jaccard_mean"],
            "top25_jaccard_min": stab["top25_jaccard_min"],
            "cmi_raw_mean": float(np.nanmean(raw_mat)),
            "cmi_pos_mean": float(np.nanmean(pos_mat)),
            "neg_raw_pct_mean": float(np.nanmean([r.neg_raw_pct for r in res_list])),
            "zero_cmi_pct_mean": float(np.nanmean([r.zero_cmi_pct for r in res_list])),
            "zero_radius_count_total": int(sum(r.zero_radius_count_total for r in res_list)),
            "singleton_ignored_sample_pct_mean": float(np.mean([r.singleton_ignored_sample_pct for r in res_list])),
            "effective_sample_coverage_pct_mean": float(np.mean([r.effective_sample_coverage_pct for r in res_list])),
            "k_clamped_folds": int(sum(1 for r in res_list if r.k_clamped_any)),
            "enf_ratio_mean": float(np.mean([r.concentration_preview["enf_ratio"] for r in res_list])),
            "max_weight_share_mean": float(np.mean([r.concentration_preview["max_weight_share"] for r in res_list])),
            "gini_mean": float(np.mean([r.concentration_preview["gini"] for r in res_list])),
            "all_zero_fallback_folds": int(sum(1 for r in res_list if r.concentration_preview["all_zero_fallback"] > 0.5)),
            "param_sens_k3_vs_k5_spearman": k3_vs_k5,
            "param_sens_k5_vs_k7_spearman": k5_vs_k7,
            "jitter_5seed_fold0_spearman_mean": jit_mean,
            "jitter_5seed_fold0_spearman_min": jit_min,
            "e1_vs_e2_spearman_mean": e1_vs_e2_sp,
            "e1_vs_e2_kendall_mean": e1_vs_e2_kd,
            "e2_bin_skip_rate_pct_mean": e2_skip,
            "e2_effective_sample_coverage_pct_mean": e2_cov,
            "e2_orig_denom_pos_mean": e2_orig_pos,
            "e2_renorm_vs_orig_spearman_mean": e2_r_vs_o_sp,
            "vs_mi_spearman_mean": vs_mi["spearman_mean"],
            "vs_mi_spearman_min": vs_mi["spearman_min"],
            "vs_mi_kendall_mean": vs_mi["kendall_mean"],
        })

        s_summ = fcmi.summarize_sentinel_events([r.sentinel_evals for r in res_list])
        mi_ref_sent = (
            fcmi.summarize_sentinel_events([fo["e1_map"][(param_v, "Z0-MI")].sentinel_evals for fo in fold_outputs])
            if est_name == "E1"
            else mi_k5_sent_summ
        )
        s_row = {
            "dataset": ds_key,
            "d_eff": d_eff,
            "estimator": est_name,
            "param": param_v,
            "scheme": sc,
        }
        s_row.update(s_summ)
        s_row["delta_upper_half_pct_vs_mi"] = (
            s_summ["sentinel_event_upper_half_pct"] - mi_ref_sent["sentinel_event_upper_half_pct"]
        )
        s_row["delta_raw_mean_vs_mi"] = s_summ["sentinel_raw_mean"] - mi_ref_sent["sentinel_raw_mean"]
        sent_rows.append(s_row)

        if est_name == "E1" and param_v == 5 and sc != "Z0-MI":
            for sh in fcmi.compute_mi_vs_cmi_rank_shifts(mi_k5_pos, pos_mat, feature_names=feature_names):
                sh_row = {"dataset": ds_key, "estimator": est_name, "param": param_v, "scheme": sc}
                sh_row.update(sh)
                shift_rows.append(sh_row)

        if est_name == "E1" and param_v == 5 and sc == "Z1-MinPair":
            arg_mat = np.vstack([r.argmin_partners for r in res_list if r.argmin_partners is not None])
            for j in range(d_eff):
                cnt = Counter(arg_mat[:, j].tolist())
                top_items = cnt.most_common(3)
                top_idx, top_freq = top_items[0]
                top3_str = "; ".join(
                    f"{feature_names[idx]}({100.0 * f / n_folds:.1f}%)" for idx, f in top_items
                )
                partner_rows.append({
                    "dataset": ds_key,
                    "estimator": est_name,
                    "param": param_v,
                    "feature_idx": j,
                    "feature_name": feature_names[j],
                    "top_argmin_partner_idx": int(top_idx),
                    "top_argmin_partner_name": feature_names[int(top_idx)],
                    "top_argmin_freq_pct": 100.0 * float(top_freq) / float(n_folds),
                    "n_unique_partners_across_folds": len(cnt),
                    "top3_partners_summary": top3_str,
                })

    rep0_folds = [fo for fo in fold_outputs if fo["repeat_idx"] == 0 and fo["subsample_results"] is not None]
    sub_rows: List[Dict[str, Any]] = []
    if rep0_folds:
        for sc in fcmi.CONDITION_SCHEMES:
            full_mat = np.vstack([fo["subsample_results"][1.0]["schemes"][sc].cmi_pos for fo in rep0_folds])
            for frac in fcmi.SUBSAMPLE_FRACTIONS:
                sub_res_list = [fo["subsample_results"][frac]["schemes"][sc] for fo in rep0_folds]
                sub_mat = np.vstack([r.cmi_pos for r in sub_res_list])
                ag = fcmi.compute_paired_ranking_agreement(full_mat, sub_mat)
                s_sub = fcmi.summarize_sentinel_events([r.sentinel_evals for r in sub_res_list])
                sub_rows.append({
                    "dataset": ds_key,
                    "d_eff": d_eff,
                    "estimator": "E1",
                    "param": fcmi.DEFAULT_K_CMI,
                    "scheme": sc,
                    "fraction": frac,
                    "n_folds_rep0": len(rep0_folds),
                    "n_train_sub_mean": float(np.mean([fo["subsample_results"][frac]["n_train_sub"] for fo in rep0_folds])),
                    "vs_100pct_spearman_mean": ag["spearman_mean"],
                    "vs_100pct_spearman_min": ag["spearman_min"],
                    "vs_100pct_kendall_mean": ag["kendall_mean"],
                    "sentinel_event_upper_half_pct": s_sub["sentinel_event_upper_half_pct"],
                    "sentinel_raw_mean": s_sub["sentinel_raw_mean"],
                    "sentinel_pos_mean": s_sub["sentinel_pos_mean"],
                    "neg_raw_pct_mean": float(np.mean([r.neg_raw_pct for r in sub_res_list])),
                    "zero_cmi_pct_mean": float(np.mean([r.zero_cmi_pct for r in sub_res_list])),
                })

    return {
        "stab_rows": stab_rows,
        "sent_rows": sent_rows,
        "shift_rows": shift_rows,
        "partner_rows": partner_rows,
        "sub_rows": sub_rows,
    }


# ---------------------------------------------------------------------------
# Self-Contained Auto-Run Logger (No src/sni/ Import Required)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Step 2.2B-1B (v0.7 Frozen) CMI Estimator Reliability Pilot")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--synth-reps", type=int, default=fcmi.SYNTH_N_REPS, help="Independent synthetic reps (frozen=30)")
    parser.add_argument("--real-repeats", type=int, default=None, help="Limit real CV repeats (None = full 10 repeats = 50 folds)")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="Parallel worker processes")
    parser.add_argument("--log", action="store_true", help="Append summary to docs/auto_run_log.md")
    parser.add_argument("--note", type=str, default="", help="Optional note for auto_run_log.md")
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, int(args.workers))

    # Gate 0: Verify SHA-256 seed uniqueness before any experiment starts
    fcmi.verify_unique_pilot_seeds(fcmi.CMI_PILOT_DATASETS, n_folds=50)
    print(f"[Seed Gate PASS] Unique SHA-256 seeds verified | workers={n_workers} | synth_reps={args.synth_reps}")

    # ------------------------------------------------------------------
    # Part A: Synthetic Ground-Truth Calibration (S1 + S2-Linear + S2-XOR)
    # ------------------------------------------------------------------
    t_synth0 = time.perf_counter()
    s1_jobs = [(d, n, int(args.synth_reps), fcmi.SYNTH_N_FOLDS) for d in fcmi.S1_D_GRID for n in fcmi.S1_N_GRID]
    s2_jobs = [("linear", int(args.synth_reps), fcmi.SYNTH_N_FOLDS), ("xor", int(args.synth_reps), fcmi.SYNTH_N_FOLDS)]

    print(f"[Part A] Running S1 ({len(s1_jobs)} settings x {args.synth_reps} reps) + S2 (Linear & XOR x {args.synth_reps} reps)...")
    synth_calib_rows: List[Dict[str, Any]] = []
    xor_sign_rows: List[Dict[str, Any]] = []
    s1_s2lin_sign_rows: List[Dict[str, Any]] = []

    if n_workers == 1:
        for job in s1_jobs:
            res = _run_s1_setting_worker(job)
            synth_calib_rows.extend(res["calib_rows"])
            s1_s2lin_sign_rows.extend(res["sign_rows"])
        for job in s2_jobs:
            res = _run_s2_worker(job)
            synth_calib_rows.extend(res["calib_rows"])
            xor_sign_rows.extend(res["xor_sign_rows"])
            s1_s2lin_sign_rows.extend(res["s2lin_sign_rows"])
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            s1_futs = [pool.submit(_run_s1_setting_worker, job) for job in s1_jobs]
            s2_futs = [pool.submit(_run_s2_worker, job) for job in s2_jobs]
            for fut in s1_futs:
                res = fut.result()
                synth_calib_rows.extend(res["calib_rows"])
                s1_s2lin_sign_rows.extend(res["sign_rows"])
            for fut in s2_futs:
                res = fut.result()
                synth_calib_rows.extend(res["calib_rows"])
                xor_sign_rows.extend(res["xor_sign_rows"])
                s1_s2lin_sign_rows.extend(res["s2lin_sign_rows"])

    print(f"  -> Part A (Synthetic S1/S2) complete in {time.perf_counter() - t_synth0:.2f}s")

    # ------------------------------------------------------------------
    # Part B: 4 Frozen Representative Real Datasets (Full 50 Folds)
    # ------------------------------------------------------------------
    real_stab_rows: List[Dict[str, Any]] = []
    real_sent_rows: List[Dict[str, Any]] = []
    real_shift_rows: List[Dict[str, Any]] = []
    real_partner_rows: List[Dict[str, Any]] = []
    real_sub_rows: List[Dict[str, Any]] = []
    dataset_meta_audit: Dict[str, Any] = {}

    for ds_key in fcmi.CMI_PILOT_DATASETS:
        t_ds0 = time.perf_counter()
        ds = datasets.load_verified_dataset(ds_key, args.data_dir)
        fa, sp_meta = splits.load_verified_splits(ds_key, args.data_dir)

        fold_jobs: List[Tuple[str, int, int, np.ndarray, np.ndarray]] = []
        d_eff_set = set()
        kept_names_ref: Optional[List[str]] = None

        for g_fold, rep_idx, f_idx, tr_idx, te_idx in splits.iter_folds(fa, repeats_limit=args.real_repeats):
            prep = preprocessing.FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
            X_tr_f = prep.fit_transform(ds.X[tr_idx])
            y_tr_f = ds.y[tr_idx]
            d_eff_set.add(int(X_tr_f.shape[1]))
            if kept_names_ref is None:
                flog = prep.get_fold_feature_log() if hasattr(prep, "get_fold_feature_log") else {}
                kept_idx = flog.get("kept_feature_indices", None)
                if kept_idx is not None and len(kept_idx) == X_tr_f.shape[1]:
                    kept_names_ref = [str(ds.feature_names[i]) for i in kept_idx]
                elif len(ds.feature_names) == X_tr_f.shape[1]:
                    kept_names_ref = [str(nm) for nm in ds.feature_names]
                else:
                    kept_names_ref = [f"f{i}" for i in range(X_tr_f.shape[1])]
            fold_jobs.append((ds_key, int(g_fold), int(rep_idx), X_tr_f, y_tr_f))

        if len(d_eff_set) != 1:
            raise ValueError(f"Varying d_eff across folds on {ds_key}: {d_eff_set}")
        assert kept_names_ref is not None

        if n_workers == 1:
            fold_outputs = [_run_real_fold_worker(job) for job in fold_jobs]
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                fold_outputs = list(pool.map(_run_real_fold_worker, fold_jobs))

        agg = _aggregate_real_dataset(ds_key, kept_names_ref, fold_outputs)
        real_stab_rows.extend(agg["stab_rows"])
        real_sent_rows.extend(agg["sent_rows"])
        real_shift_rows.extend(agg["shift_rows"])
        real_partner_rows.extend(agg["partner_rows"])
        real_sub_rows.extend(agg["sub_rows"])

        dataset_meta_audit[ds_key] = {
            "n_samples": int(ds.X.shape[0]),
            "d_eff": int(next(iter(d_eff_set))),
            "n_classes": int(len(ds.class_names)),
            "n_folds_evaluated": len(fold_jobs),
            "arrays_sha256": getattr(ds, "arrays_sha256", None),
            "file_sha256": getattr(ds, "file_sha256", None),
        }
        print(f"  -> Real dataset {ds_key:<14s} done in {time.perf_counter() - t_ds0:5.2f}s (d_eff={dataset_meta_audit[ds_key]['d_eff']}, folds={len(fold_jobs)})")

    # ------------------------------------------------------------------
    # Part C: Persist All 9 Output Artifacts
    # ------------------------------------------------------------------
    df_synth_calib = pd.DataFrame(synth_calib_rows)
    df_xor_sign = pd.DataFrame(xor_sign_rows)
    df_s1_s2lin_sign = pd.DataFrame(s1_s2lin_sign_rows)
    df_real_stab = pd.DataFrame(real_stab_rows)
    df_real_sent = pd.DataFrame(real_sent_rows)
    df_real_sub = pd.DataFrame(real_sub_rows)
    df_real_shift = pd.DataFrame(real_shift_rows)
    df_real_partner = pd.DataFrame(real_partner_rows)

    df_synth_calib.to_csv(out_dir / "synth_calibration_30reps.csv", index=False)
    df_xor_sign.to_csv(out_dir / "synth_xor_oracle_sign_tests.csv", index=False)
    df_s1_s2lin_sign.to_csv(out_dir / "synth_s1_s2linear_sign_tests.csv", index=False)
    df_real_stab.to_csv(out_dir / "real_cmi_stability_summary.csv", index=False)
    df_real_sent.to_csv(out_dir / "real_sentinel_bias_summary.csv", index=False)
    df_real_sub.to_csv(out_dir / "real_sample_size_sensitivity.csv", index=False)
    df_real_shift.to_csv(out_dir / "real_mi_vs_cmi_rank_shifts.csv", index=False)
    df_real_partner.to_csv(out_dir / "real_z1_minpair_partners.csv", index=False)

    elapsed = time.perf_counter() - t_start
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
            "base_seed": fcmi.BASE_SEED,
            "jitter_std": fcmi.JITTER_STD,
            "n_sentinels": fcmi.N_SENTINELS,
            "k_cmi_grid": list(fcmi.K_CMI_GRID),
            "default_k_cmi": fcmi.DEFAULT_K_CMI,
            "e2_bin_grid": list(fcmi.E2_BIN_GRID),
            "e2_ross_k_mi": fcmi.E2_ROSS_K_MI,
            "subsample_fractions": list(fcmi.SUBSAMPLE_FRACTIONS),
            "synth_reps": int(args.synth_reps),
            "real_repeats_limit": args.real_repeats,
            "workers": n_workers,
            "pilot_datasets": list(fcmi.CMI_PILOT_DATASETS),
        },
        "datasets_audit": dataset_meta_audit,
        "output_files": [
            "synth_calibration_30reps.csv",
            "synth_xor_oracle_sign_tests.csv",
            "synth_s1_s2linear_sign_tests.csv",
            "real_cmi_stability_summary.csv",
            "real_sentinel_bias_summary.csv",
            "real_sample_size_sensitivity.csv",
            "real_mi_vs_cmi_rank_shifts.csv",
            "real_z1_minpair_partners.csv",
            "run_meta.json",
        ],
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== {SPEC_VERSION} Complete in {elapsed:.2f}s | 9/9 files saved -> {out_dir} ===")

    if args.log:
        sub_stab = df_real_stab[(df_real_stab["estimator"] == "E1") & (df_real_stab["param"] == 5)]
        sub_sent = df_real_sent[(df_real_sent["estimator"] == "E1") & (df_real_sent["param"] == 5)]
        merged = sub_stab.merge(
            sub_sent[["dataset", "scheme", "sentinel_event_upper_half_pct", "sentinel_raw_mean", "actual_selected_ratio_mean"]],
            on=["dataset", "scheme"],
            how="left",
        )
        rows_md = []
        for _, r in merged.iterrows():
            rows_md.append([
                r["dataset"],
                r["scheme"],
                f"{r['spearman_mean']:.3f}",
                f"{r['param_sens_k3_vs_k5_spearman']:.3f}",
                f"{r['vs_mi_spearman_mean']:.3f}",
                f"{r['sentinel_event_upper_half_pct']:.1f}%",
                f"{r['actual_selected_ratio_mean']:.3f}",
                f"{r['sentinel_raw_mean']:+.4f}",
            ])
        xor_rows_md = [
            [
                r["config_label"],
                f"{int(r['n_pos'])}/{int(r['n_reps'])} (eff={int(r['n_eff'])})",
                f"{r['median_d']:+.4f}",
                f"{r['p_raw']:.4g}",
                f"{r['p_holm']:.4g}",
                "YES" if bool(r["significant_holm"]) else "no",
            ]
            for _, r in df_xor_sign.iterrows()
        ]
        log_path = _append_auto_run_log(
            repo_root=ROOT,
            title="Step 2.2B-1B (v0.7 Frozen) CMI Estimator Reliability Pilot",
            script_rel="experiments/phase2/run_step2_2b1b_cmi_pilot.py",
            config={
                "synth_reps": int(args.synth_reps),
                "real_repeats": args.real_repeats if args.real_repeats is not None else "full_10(50folds)",
                "k_cmi_grid": list(fcmi.K_CMI_GRID),
                "e2_bins": list(fcmi.E2_BIN_GRID),
                "elapsed_s": round(elapsed, 2),
            },
            tables=[
                {
                    "subtitle": "S2-XOR Oracle One-Sided Exact Paired Sign Test (Holm m=5)",
                    "headers": ["Config", "Pos/Reps", "Median(d)[desc]", "p_raw", "p_holm", "Sig(0.05)"],
                    "rows": xor_rows_md,
                },
                {
                    "subtitle": "Real Pilot (E1 k=5) Stability, MI Shift & Sentinel Upper-Half Gate",
                    "headers": ["Dataset", "Scheme", "Spear50", "k3v5", "vsMI", "SentUH%", "PoolSelR", "SentRaw"],
                    "rows": rows_md,
                },
            ],
            note=args.note,
        )
        print(f"[Auto-Log] Appended summary -> {log_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())