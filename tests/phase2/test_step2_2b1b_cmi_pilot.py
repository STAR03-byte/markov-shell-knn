"""Unit & integration test suite for Step 2.2B-1B CMI Pilot (v0.7 Frozen + Implementation Notes).

Covers all 8 required verification gates:
1. Z = empty exact mathematical degeneration to independent Ross (2014) formula (blocking, atol=1e-12);
2. sklearn.feature_selection.mutual_info_classif non-blocking external reference check;
3. Strict zero-leakage signature/invariance and SHA-256 deterministic seed uniqueness/reproducibility;
4. Synthetic ground-truth S1 / S2 (incl. S2-XOR Oracle), one-sided exact paired sign test & Holm family;
5. Rare-class k_eff clamping, singleton-class exclusion/coverage audit & zero-radius closed-ball guard;
6. Sentinel strict one-way isolation & Upper-Half Rank Indicator (UpperHalfHit) hand-calculated audit;
7. Estimator E2 quantile-binned reference: duplicate-cut deduplication, bin-skip audit & dual weighting;
8. Read-only code isolation AST gate (zero src/sni imports, zero SNI classifier/voting functions).
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import stats as scipy_stats
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from msni import feature_cmi as fcmi


# ---------------------------------------------------------------------------
# Gate 1 (Blocking): Z = empty Mathematical Exact Degeneration to Ross (2014)
# ---------------------------------------------------------------------------

def test_gate1_z_empty_exact_degeneration_to_ross():
    rng = np.random.default_rng(20261)
    # Mix of informative, continuous, multi-class, and rare-class + singleton cases
    for n, n_cls, k_cmi in [(60, 2, 3), (90, 3, 5), (75, 4, 7)]:
        X = rng.normal(size=(n, 3))
        y = rng.integers(0, n_cls, size=n, dtype=np.int64)
        # Inject one singleton class in the 3rd case to test V = {i | n_{y_i} >= 2} identity too
        if n_cls == 4:
            y[0] = 99
        X_j = fcmi.apply_deterministic_jitter(X, seed=fcmi.derive_fold_cmi_seed("gate1", n, "cmi_jitter"))

        for col in range(3):
            ref = fcmi.estimate_ross_mi_reference(X_j[:, col], y, k_mi=k_cmi, apply_jitter=False)
            e1_none = fcmi.estimate_cmi_e1(X_j[:, col], y, Z_train=None, k_cmi=k_cmi, apply_jitter=False)
            e1_empty = fcmi.estimate_cmi_e1(
                X_j[:, col], y, Z_train=np.empty((n, 0), dtype=np.float64), k_cmi=k_cmi, apply_jitter=False
            )
            assert np.isclose(e1_none.cmi_raw, ref.cmi_raw, rtol=0.0, atol=1e-12)
            assert np.isclose(e1_none.cmi_pos, ref.cmi_pos, rtol=0.0, atol=1e-12)
            assert np.isclose(e1_empty.cmi_raw, ref.cmi_raw, rtol=0.0, atol=1e-12)
            assert e1_none.n_valid == ref.n_valid
            assert e1_none.n_singleton_ignored == ref.n_singleton_ignored
            assert e1_none.zero_radius_count == ref.zero_radius_count

    # Also verify exact degeneration when rho_i == 0 occurs (exact duplicate coordinates, jitter off)
    x_dup = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    y_dup = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    ref_dup = fcmi.estimate_ross_mi_reference(x_dup, y_dup, k_mi=3, apply_jitter=False)
    e1_dup = fcmi.estimate_cmi_e1(x_dup, y_dup, Z_train=None, k_cmi=3, apply_jitter=False)
    assert e1_dup.zero_radius_count == 8
    assert np.isclose(e1_dup.cmi_raw, ref_dup.cmi_raw, rtol=0.0, atol=1e-12)
    assert np.isfinite(e1_dup.cmi_raw)


# ---------------------------------------------------------------------------
# Gate 2 (Non-Blocking External Reference): sklearn mutual_info_classif Check
# ---------------------------------------------------------------------------

def test_gate2_sklearn_nonblocking_external_reference():
    # Synthetic S1 check: strong rank agreement and small discrepancy vs sklearn
    X, y, _ = fcmi.generate_s1_dataset(n_samples=400, d_total=8, rep_idx=0)
    X_s = fcmi.minmax_scale_train_only(X)
    seed = fcmi.derive_fold_cmi_seed("s1_ref", 0, "cmi_jitter")

    res_z0 = fcmi.estimate_fold_cmi_scheme(
        X_s, y, scheme="Z0-MI", estimator="E1", k_cmi=3, jitter_seed=seed, apply_jitter=True
    )
    sk_mi = mutual_info_classif(X_s, y, discrete_features=False, n_neighbors=3, random_state=seed)

    assert np.all(np.isfinite(res_z0.cmi_pos))
    assert np.all(np.isfinite(sk_mi))
    rho = float(scipy_stats.spearmanr(res_z0.cmi_pos, sk_mi).statistic)
    max_abs_diff = float(np.max(np.abs(res_z0.cmi_pos - sk_mi)))
    # Non-blocking external reference sanity check: same top signal/redundant ordering, bounded gap
    assert res_z0.cmi_pos[0] > res_z0.cmi_pos[1] > float(np.max(res_z0.cmi_pos[2:]))
    assert sk_mi[0] > sk_mi[1] > float(np.max(sk_mi[2:]))
    assert rho >= 0.80 and max_abs_diff < 0.08

    # Optional real frozen dataset first-fold reference check (runs automatically if local data exists)
    data_dir = ROOT / "data" / "phase2"
    if (data_dir / "manifest.json").exists():
        from msni import datasets, preprocessing, splits

        for ds_key in ("iris", "vehicle"):
            ds = datasets.load_verified_dataset(ds_key, data_dir)
            sp, _ = splits.load_verified_splits(ds_key, data_dir)
            _, _, _, tr_i, te_i = next(splits.iter_folds(sp, repeats_limit=1))
            X_tr_f, _, _ = preprocessing.preprocess_fold(
                ds.X[tr_i], ds.X[te_i], norm_mode="minmax_01", drop_zero_variance=True
            )
            y_tr_f = ds.y[tr_i]
            f_seed = fcmi.derive_fold_cmi_seed(ds_key, 0, "cmi_jitter")
            e1_z0 = fcmi.estimate_fold_cmi_scheme(
                X_tr_f, y_tr_f, scheme="Z0-MI", estimator="E1", k_cmi=3, jitter_seed=f_seed
            )
            sk_real = mutual_info_classif(
                X_tr_f, y_tr_f, discrete_features=False, n_neighbors=3, random_state=f_seed
            )
            assert np.all(np.isfinite(e1_z0.cmi_pos))
            rho_real = float(scipy_stats.spearmanr(e1_z0.cmi_pos, sk_real).statistic)
            assert rho_real >= 0.90


# ---------------------------------------------------------------------------
# Gate 3: Strict Zero-Leakage & Deterministic SHA-256 Reproducibility
# ---------------------------------------------------------------------------

def test_gate3_zero_leakage_and_deterministic_reproducibility():
    # Signature audit: no estimation function may accept X_test or y_test
    for fn in (fcmi.estimate_cmi_e1, fcmi.estimate_cmi_e2_binned, fcmi.estimate_fold_cmi_scheme):
        params = set(inspect.signature(fn).parameters.keys())
        assert "X_test" not in params and "y_test" not in params and "x_test" not in params

    # Seed uniqueness across all 4 pilot datasets x 50 folds x 4 tags
    pilot_seeds = fcmi.verify_unique_pilot_seeds(fcmi.CMI_PILOT_DATASETS, n_folds=50)
    assert len(pilot_seeds) == 4 * 50 * 4
    assert len(set(pilot_seeds.values())) == 4 * 50 * 4

    # Synthetic rep seed uniqueness across S1 (8 settings x 30 reps) + S2 (2 modes x 30 reps)
    synth_seeds = []
    for d in fcmi.S1_D_GRID:
        for n in fcmi.S1_N_GRID:
            for r in range(fcmi.SYNTH_N_REPS):
                synth_seeds.append(fcmi.derive_synth_rep_seed("s1", r, f"d_{d}", f"n_{n}"))
    for mode in ("linear", "xor"):
        for r in range(fcmi.SYNTH_N_REPS):
            synth_seeds.append(fcmi.derive_synth_rep_seed(f"s2_{mode}", r, f"n_{fcmi.S2_N}"))
    assert len(synth_seeds) == len(set(synth_seeds))

    # Bitwise deterministic reproducibility across repeated calls
    X, y, _ = fcmi.generate_s1_dataset(n_samples=160, d_total=6, rep_idx=3)
    X_s = fcmi.minmax_scale_train_only(X)
    j_seed = fcmi.derive_fold_cmi_seed("repro", 0, "cmi_jitter")
    U = fcmi.generate_sentinel_columns(X_s.shape[0], seed=fcmi.derive_fold_cmi_seed("repro", 0, "cmi_sentinel"))

    r1 = fcmi.estimate_fold_cmi_scheme(X_s, y, scheme="Z1-MinPair", estimator="E1", k_cmi=5, jitter_seed=j_seed, sentinel_X=U)
    r2 = fcmi.estimate_fold_cmi_scheme(X_s, y, scheme="Z1-MinPair", estimator="E1", k_cmi=5, jitter_seed=j_seed, sentinel_X=U)
    assert np.array_equal(r1.cmi_raw, r2.cmi_raw)
    assert np.array_equal(r1.cmi_pos, r2.cmi_pos)
    assert np.array_equal(r1.argmin_partners, r2.argmin_partners)
    assert [e.cmi_raw for e in r1.sentinel_evals] == [e.cmi_raw for e in r2.sentinel_evals]


# ---------------------------------------------------------------------------
# Gate 4: S1 / S2 (incl. S2-XOR Oracle), Exact Paired Sign Test & Holm Family
# ---------------------------------------------------------------------------

def test_gate4_synthetic_truth_paired_sign_test_and_holm():
    # 1) Hand-verified one-sided exact paired sign test (v0.7 formal hypothesis P(D>0|D!=0) > 0.5)
    # 8 positive, 2 negative, 2 exact zeros -> n_eff = 10, exact binomial P(Bin(10, 0.5) >= 8) = (45 + 10 + 1)/1024 = 56/1024
    diffs_hand = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, -0.1, -0.2, 0.0, 0.0]
    st = fcmi.one_sided_exact_paired_sign_test(diffs_hand)
    assert st.n_reps == 12
    assert st.n_pos == 8 and st.n_neg == 2 and st.n_zero == 2 and st.n_eff == 10
    assert np.isclose(st.pos_rep_ratio_total, 8.0 / 12.0, atol=1e-12)
    assert np.isclose(st.pos_rep_ratio_eff, 8.0 / 10.0, atol=1e-12)
    assert np.isclose(st.p_raw, 56.0 / 1024.0, atol=1e-12)
    assert st.n_eff_is_zero is False
    assert np.isclose(st.median_d, float(np.median(diffs_hand)), atol=1e-12)

    # All-zero boundary: n_eff == 0 -> p_raw == 1.0, pos_rep_ratio_eff == NaN
    st_zero = fcmi.one_sided_exact_paired_sign_test([0.0, 0.0, 0.0, 0.0])
    assert st_zero.n_eff == 0 and st_zero.n_zero == 4 and st_zero.n_eff_is_zero is True
    assert st_zero.p_raw == 1.0 and np.isnan(st_zero.pos_rep_ratio_eff)

    # Hand-verified Holm-Bonferroni step-down adjustment
    # Raw p = [0.01, 0.04, 0.03, 0.20] -> sorted: 0.01(*4=0.04), 0.03(*3=0.09), 0.04(*2=0.08->max=0.09), 0.20(*1=0.20)
    adj = fcmi.holm_bonferroni_adjust([0.01, 0.04, 0.03, 0.20])
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.20], atol=1e-12)

    # 2) S1 redundancy collapse & Z1-MinPair argmin partner tracking
    X1, y1, _ = fcmi.generate_s1_dataset(n_samples=400, d_total=6, rep_idx=0)
    X1_s = fcmi.minmax_scale_train_only(X1)
    s1_seed = fcmi.derive_fold_cmi_seed("s1_g4", 0, "cmi_jitter")
    s1_mi = fcmi.estimate_fold_cmi_scheme(X1_s, y1, scheme="Z0-MI", estimator="E1", k_cmi=5, jitter_seed=s1_seed)
    s1_tc = fcmi.estimate_fold_cmi_scheme(X1_s, y1, scheme="Z1-TopCorr", estimator="E1", k_cmi=5, jitter_seed=s1_seed)
    s1_mp = fcmi.estimate_fold_cmi_scheme(X1_s, y1, scheme="Z1-MinPair", estimator="E1", k_cmi=5, jitter_seed=s1_seed)
    # Redundant X2 (index 1) must collapse sharply when conditioned on X1 (index 0)
    assert s1_tc.cond_indices[1] == (0,)
    assert s1_tc.cmi_raw[1] < s1_mi.cmi_raw[1] - 0.10
    assert s1_tc.cmi_pos[1] < 0.08
    # Z1-MinPair must identify X1 (0) as argmin partner for X2 (1)
    assert s1_mp.argmin_partners is not None and int(s1_mp.argmin_partners[1]) == 0

    # 3) S2-Linear complementarity (X3 retained above redundant X2 under Z1-TopCorr)
    X2l, y2l, _ = fcmi.generate_s2_dataset(mode="linear", rep_idx=0)
    X2l_s = fcmi.minmax_scale_train_only(X2l)
    s2l_tc = fcmi.estimate_fold_cmi_scheme(
        X2l_s, y2l, scheme="Z1-TopCorr", estimator="E1", k_cmi=5,
        jitter_seed=fcmi.derive_fold_cmi_seed("s2l_g4", 0, "cmi_jitter"),
    )
    assert s2l_tc.cond_indices[1] == (0,)
    assert s2l_tc.cmi_raw[2] > s2l_tc.cmi_raw[1]

    # 4) S2-XOR Oracle synergy detection + Holm family runner (10 quick reps to keep unit test fast)
    n_quick_reps = 10
    oracle_diffs = {f"{est}_p{param}": [] for est, param in fcmi.S2_XOR_ORACLE_HOLM_FAMILY}
    for r in range(n_quick_reps):
        X_xor, y_xor, meta = fcmi.generate_s2_dataset(mode="xor", rep_idx=r)
        X_xor_s = fcmi.minmax_scale_train_only(X_xor)
        j_seed = fcmi.derive_fold_cmi_seed("s2_xor_g4", r, "cmi_jitter")
        for est, param in fcmi.S2_XOR_ORACLE_HOLM_FAMILY:
            res = fcmi.estimate_fold_cmi_scheme(
                X_xor_s,
                y_xor,
                scheme="Oracle",
                estimator=est,
                k_cmi=param if est == "E1" else 5,
                n_bins=param if est == "E2" else 3,
                jitter_seed=j_seed,
                oracle_cond_map=meta["oracle_cond_map"],
            )
            oracle_diffs[f"{est}_p{param}"].append(fcmi.compute_s2_xor_oracle_paired_diff(res.cmi_raw))

    fam_rows = fcmi.run_sign_test_holm_family(
        "S2-XOR-Oracle",
        [(k, v) for k, v in oracle_diffs.items()],
    )
    assert len(fam_rows) == 5
    for row in fam_rows:
        assert row["family_size_m"] == 5
        assert row["n_pos"] == n_quick_reps
        assert row["significant_holm"] is True


# ---------------------------------------------------------------------------
# Gate 5: Rare-Class Clamping, Singleton-Class Audit & Zero-Radius Defense
# ---------------------------------------------------------------------------

def test_gate5_rare_class_singleton_audit_and_zero_radius_guard():
    # Class 0: 1 sample (singleton -> excluded), Class 1: 3 samples (k_eff=2 < 5 clamped), Class 2: 10 samples
    rng = np.random.default_rng(77)
    n = 14
    X = rng.normal(size=(n, 3))
    y = np.array([0] * 1 + [1] * 3 + [2] * 10, dtype=np.int64)

    est = fcmi.estimate_cmi_e1(X[:, 0], y, Z_train=X[:, 1:2], k_cmi=5, apply_jitter=False)
    assert est.n_total == 14
    assert est.n_valid == 13
    assert est.n_singleton_ignored == 1
    assert est.singleton_class_warning is True
    assert est.k_clamped_any is True
    assert est.per_class_k_effective == {0: 0, 1: 2, 2: 5}
    assert np.isclose(est.singleton_ignored_sample_pct, 100.0 / 14.0, atol=1e-12)
    assert np.isclose(est.effective_sample_coverage_pct, 1300.0 / 14.0, atol=1e-12)
    assert np.isfinite(est.cmi_raw) and np.isfinite(est.cmi_pos)

    # Zero-radius closed zero-ball guard (identical coordinates in (x, Z), jitter disabled)
    x_z = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    z_z = np.array([[0.5], [0.5], [0.5], [0.5], [0.5], [0.5], [0.5], [0.5]], dtype=np.float64)
    y_z = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    est_z = fcmi.estimate_cmi_e1(x_z, y_z, Z_train=z_z, k_cmi=3, apply_jitter=False)
    assert est_z.zero_radius_count == 8
    assert np.isfinite(est_z.cmi_raw) and np.isfinite(est_z.cmi_pos) and est_z.cmi_raw > 0.0

    # All-singleton degenerate case: returns 0.0 safely with 100% ignored, 0% coverage
    y_all_single = np.array([0, 1, 2, 3], dtype=np.int64)
    est_deg = fcmi.estimate_cmi_e1(np.arange(4.0), y_all_single, Z_train=None, k_cmi=3, apply_jitter=False)
    assert est_deg.n_valid == 0
    assert est_deg.singleton_ignored_sample_pct == 100.0
    assert est_deg.effective_sample_coverage_pct == 0.0
    assert est_deg.cmi_raw == 0.0 and est_deg.cmi_pos == 0.0


# ---------------------------------------------------------------------------
# Gate 6: Sentinel Strict One-Way Isolation & UpperHalfHit Hand Calculations
# ---------------------------------------------------------------------------

def test_gate6_sentinel_one_way_isolation_and_upper_half_hand_calc():
    # 1) Strict one-way isolation across Z0-MI, Z1-MinPair, Z1-TopCorr, ZFull
    X, y, _ = fcmi.generate_s1_dataset(n_samples=120, d_total=5, rep_idx=1)
    X_s = fcmi.minmax_scale_train_only(X)
    j_seed = fcmi.derive_fold_cmi_seed("iso_test", 0, "cmi_jitter")
    U_a = fcmi.generate_sentinel_columns(120, seed=111, n_sentinels=2)
    U_b = fcmi.generate_sentinel_columns(120, seed=222, n_sentinels=2) * 5.0 + 3.0

    for scheme in ("Z0-MI", "Z1-MinPair", "Z1-TopCorr", "ZFull"):
        base = fcmi.estimate_fold_cmi_scheme(X_s, y, scheme=scheme, estimator="E1", k_cmi=5, jitter_seed=j_seed, sentinel_X=None)
        with_a = fcmi.estimate_fold_cmi_scheme(X_s, y, scheme=scheme, estimator="E1", k_cmi=5, jitter_seed=j_seed, sentinel_X=U_a)
        with_b = fcmi.estimate_fold_cmi_scheme(X_s, y, scheme=scheme, estimator="E1", k_cmi=5, jitter_seed=j_seed, sentinel_X=U_b)
        assert np.array_equal(base.cmi_raw, with_a.cmi_raw)
        assert np.array_equal(base.cmi_raw, with_b.cmi_raw)
        assert base.cond_indices == with_a.cond_indices == with_b.cond_indices
        assert len(with_a.sentinel_evals) == 2

    # 2) Hand-calculated UpperHalfHit cases (Iris P = 5 -> P/2 = 2.5)
    # Case A: No ties -> real=[0.50, 0.40, 0.20, 0.10], sentinel=0.30 (rank 3 -> miss)
    ev_miss = fcmi.evaluate_sentinel_upper_half([0.50, 0.40, 0.20, 0.10], 0.30, 0.30, sentinel_idx=0)
    assert ev_miss.pool_size == 5
    assert ev_miss.rank_avg == 3.0
    assert np.isclose(ev_miss.rank_pos, 0.60, atol=1e-12)
    assert ev_miss.upper_half_hit is False
    assert ev_miss.actual_selected_count == 2
    assert np.isclose(ev_miss.actual_selected_ratio, 0.40, atol=1e-12)
    assert ev_miss.boundary_tie_count == 0

    # Case B: No ties -> sentinel=0.45 (rank 2 <= 2.5 -> hit), still 40% actual pool coverage!
    ev_hit = fcmi.evaluate_sentinel_upper_half([0.50, 0.40, 0.20, 0.10], 0.45, 0.45, sentinel_idx=1)
    assert ev_hit.rank_avg == 2.0
    assert ev_hit.upper_half_hit is True
    assert ev_hit.actual_selected_count == 2
    assert np.isclose(ev_hit.actual_selected_ratio, 0.40, atol=1e-12)
    assert ev_hit.boundary_tie_count == 0

    # Case C: Boundary tie INCLUDED (P=5, ranks 2 & 3 tied at 0.30 -> r_avg=2.5 <= 2.5, boundary_tie_count=2)
    ev_tie_in = fcmi.evaluate_sentinel_upper_half([0.50, 0.30, 0.10, 0.05], 0.30, 0.30, sentinel_idx=0)
    assert ev_tie_in.rank_avg == 2.5
    assert ev_tie_in.upper_half_hit is True
    assert ev_tie_in.actual_selected_count == 3
    assert np.isclose(ev_tie_in.actual_selected_ratio, 0.60, atol=1e-12)
    assert ev_tie_in.boundary_tie_count == 2

    # Case D: Boundary tie EXCLUDED (P=5, ranks 2,3,4 tied at 0.30 -> r_avg=3.0 > 2.5, boundary_tie_count=3)
    ev_tie_out = fcmi.evaluate_sentinel_upper_half([0.50, 0.30, 0.30, 0.05], 0.30, 0.30, sentinel_idx=0)
    assert ev_tie_out.rank_avg == 3.0
    assert ev_tie_out.upper_half_hit is False
    assert ev_tie_out.actual_selected_count == 1
    assert np.isclose(ev_tie_out.actual_selected_ratio, 0.20, atol=1e-12)
    assert ev_tie_out.boundary_tie_count == 3

    # 3) Event-level vs Fold-level summary aggregation
    # Fold 0: [miss, hit] -> fold has hit; Fold 1: [miss, miss] -> fold has no hit
    # Event rate = 1/4 = 25%, Fold rate = 1/2 = 50%
    summ = fcmi.summarize_sentinel_events([[ev_miss, ev_hit], [ev_miss, ev_miss]])
    assert summ["n_folds"] == 2.0 and summ["n_sentinel_events"] == 4.0
    assert np.isclose(summ["sentinel_event_upper_half_pct"], 25.0, atol=1e-12)
    assert np.isclose(summ["any_sentinel_fold_upper_half_pct"], 50.0, atol=1e-12)
    assert np.isclose(summ["actual_selected_ratio_mean"], 0.40, atol=1e-12)


# ---------------------------------------------------------------------------
# Gate 7: Estimator E2 Quantile Deduplication, Skip Reasons & Dual Weighting
# ---------------------------------------------------------------------------

def test_gate7_e2_quantile_dedup_bin_skip_and_dual_weighting():
    rng = np.random.default_rng(303)
    # 1) Full coverage case (100% valid bins): renorm == orig_denom exactly
    n = 120
    z_clean = np.linspace(0.0, 1.0, n)
    y_clean = (rng.random(n) > 0.5).astype(np.int64)
    x_clean = y_clean.astype(np.float64) + 0.3 * rng.normal(size=n)
    e2_full = fcmi.estimate_cmi_e2_binned(x_clean, y_clean, z_clean, n_bins=3, k_mi=3, apply_jitter=False)
    assert e2_full.n_bins_created == 3 and e2_full.n_bins_valid == 3 and e2_full.n_bins_skipped == 0
    assert np.isclose(e2_full.effective_sample_coverage_pct, 100.0, atol=1e-12)
    assert np.isclose(e2_full.cmi_raw_renorm, e2_full.cmi_raw_orig_denom, atol=1e-12)
    assert np.isclose(e2_full.cmi_pos_renorm, e2_full.cmi_pos_orig_denom, atol=1e-12)

    # 2) Duplicate values in z + single-class bin -> deduplicated bins, explicit skip_reason,
    #    and exact ratio cmi_orig_denom == (n_valid / n_total) * cmi_renorm
    # Bin 0 (z == 0.0, 20 samples): all class 0 (single_class_bin -> skipped!)
    # Bin 1 (z == 1.0, 40 samples): mixed classes 0 & 1 (valid!)
    z_dup = np.array([0.0] * 20 + [1.0] * 40, dtype=np.float64)
    y_dup = np.array([0] * 20 + [0] * 20 + [1] * 20, dtype=np.int64)
    x_dup = np.concatenate([
        rng.normal(0.0, 0.2, size=20),
        rng.normal(0.0, 0.2, size=20),
        rng.normal(2.0, 0.2, size=20),
    ])
    e2_skip = fcmi.estimate_cmi_e2_binned(x_dup, y_dup, z_dup, n_bins=4, k_mi=3, apply_jitter=False)
    assert e2_skip.n_bins_created == 2  # deduplicated from B=4 down to 2 distinct values
    assert e2_skip.n_bins_valid == 1 and e2_skip.n_bins_skipped == 1
    assert np.isclose(e2_skip.bin_skip_rate_pct, 50.0, atol=1e-12)
    assert e2_skip.n_valid_bin_samples == 40
    assert np.isclose(e2_skip.effective_sample_coverage_pct, 4000.0 / 60.0, atol=1e-12)
    skipped_reasons = [ba.skip_reason for ba in e2_skip.bin_audits if not ba.is_valid]
    assert skipped_reasons == ["single_class_bin"]
    assert np.isclose(e2_skip.cmi_raw_orig_denom, (40.0 / 60.0) * e2_skip.cmi_raw_renorm, atol=1e-12)
    assert np.isclose(e2_skip.cmi_pos_orig_denom, (40.0 / 60.0) * e2_skip.cmi_pos_renorm, atol=1e-12)

    # 3) Restrict E2 strictly to |Z| == 1
    with pytest.raises(ValueError):
        fcmi.estimate_cmi_e2_binned(x_clean, y_clean, np.column_stack([z_clean, z_clean]), n_bins=3)
    with pytest.raises(ValueError):
        fcmi.estimate_fold_cmi_scheme(
            np.column_stack([x_clean, z_clean, z_clean]), y_clean, scheme="Z2-TopCorr", estimator="E2", jitter_seed=1
        )


# ---------------------------------------------------------------------------
# Gate 8: Read-Only Code Isolation AST Gate (No src/sni, No SNI Classifier)
# ---------------------------------------------------------------------------

def test_gate8_readonly_isolation_ast_gate():
    assert fcmi.CMI_PILOT_DATASETS == ("iris", "breast_cancer", "vehicle", "sonar")

    mod_path = Path(fcmi.__file__).resolve()
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))

    forbidden_func_prefixes = ("predict_", "classify_", "vote_", "extract_shell", "compute_shell")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("sni"), f"Forbidden import from src/sni: {alias.name}"
                assert "baselines" not in alias.name, f"feature_cmi should not import baselines: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("sni"), f"Forbidden import from src/sni: {mod}"
            for alias in node.names:
                assert alias.name != "baselines", "feature_cmi must stay isolated from SNI baselines"
        elif isinstance(node, ast.FunctionDef):
            for pref in forbidden_func_prefixes:
                assert not node.name.startswith(pref), (
                    f"CMI pilot module must NOT define SNI prediction/voting function: {node.name}"
                )