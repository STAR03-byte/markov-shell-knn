"""
Step 2.2A 真实数据集成、Step 2.1 基线一致性门禁与 Heart 诊断冒烟测试（2 项，规范 v1.4 第 5.2 节）。
若本地尚未生成 data/phase2/ 冻结快照，则自动优雅跳过。
"""

from pathlib import Path

import numpy as np
import pytest

from msni import baselines
from msni.datasets import load_verified_dataset
from msni.dimcap import DEFAULT_SHELL_TOL, SNIDimCapClassifier, extract_shell_slots
from msni.heart_diagnostics import (
    POOLED_STAT_NOTE,
    load_heart_feature_groups,
    run_heart_diagnostics,
)
from msni.preprocessing import FoldPreprocessor
from msni.splits import iter_folds, load_verified_splits

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "phase2"


def _require_phase2_data():
    if not (DATA_DIR / "manifest.json").exists():
        pytest.skip("Frozen Phase 2 data snapshot not found under data/phase2/.")


def test_real_iris_wine_heart_dimcap_and_step21_parity():
    """
    在冻结的真实 Iris、Wine、Heart 数据集首折上运行 SNIDimCapClassifier 与 Step 2.1 基线 (K=5, 10)：
    1. 唯一壳不变与全部计数恒等式成立；
    2. 概率合法（和为 1、区间 [0, 1]、无 NaN/Inf）；
    3. tol_exp = tol_base = 0.0 下，extract_shell_slots 派生的 SNI-Multi 与 Step 2.1 基线 100% 一致。
    """
    _require_phase2_data()
    assert DEFAULT_SHELL_TOL == 0.0

    for key in ("iris", "wine", "heart"):
        ds = load_verified_dataset(key, DATA_DIR)
        splits, _ = load_verified_splits(key, DATA_DIR)
        n_classes = len(ds.class_names)

        # 取第 1 折
        _, _, _, tr_idx, te_idx = next(iter_folds(splits, repeats_limit=1))
        prep = FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)
        X_tr = prep.fit_transform(ds.X[tr_idx])
        X_te = prep.transform(ds.X[te_idx])
        y_tr = ds.y[tr_idx]
        d_eff = X_tr.shape[1]

        precomp_10 = baselines.find_exact_k_neighbors(X_tr, X_te, k=10, metric="euclidean")
        global_counts = np.bincount(y_tr, minlength=n_classes)

        for k in (5, 10):
            base_preds, base_diag = baselines.evaluate_baselines_on_fold(
                X_tr,
                y_tr,
                X_te,
                n_classes=n_classes,
                k=k,
                distance_metric="euclidean",
                include_dw_knn=True,
                precomputed_neighbors=precomp_10,
            )
            shell_res = extract_shell_slots(
                X_tr,
                X_te,
                k=k,
                distance_metric="euclidean",
                tol=DEFAULT_SHELL_TOL,
                precomputed_neighbors=precomp_10,
            )
            clf_dc = SNIDimCapClassifier(k=k, distance_metric="euclidean", tol=DEFAULT_SHELL_TOL)
            clf_dc.fit(X_tr, y_tr, n_classes=n_classes)
            proba_dc, pred_dc, diag_dc = clf_dc.predict_proba_and_diag(
                X_te, precomputed_neighbors=precomp_10
            )

            # 1) 唯一壳与计数恒等式
            assert np.array_equal(shell_res.dimcap_counts > 0, shell_res.multi_counts > 0)
            assert np.array_equal(diag_dc["s_uniq"], base_diag["s_uniq"])
            assert np.array_equal(diag_dc["s_slots_multi"], base_diag["s_slots"])
            assert np.array_equal(
                diag_dc["s_slots_multi"] + diag_dc["miss_sides"],
                np.full(X_te.shape[0], 2 * d_eff, dtype=np.int64),
            )
            assert np.array_equal(
                diag_dc["s_slots_multi"] - diag_dc["s_votes_dimcap"],
                diag_dc["double_slot_dims"],
            )

            # 2) DimCap 概率合法性
            assert proba_dc.shape == (X_te.shape[0], n_classes)
            assert np.all(np.isfinite(proba_dc))
            assert np.all((proba_dc >= -1e-15) & (proba_dc <= 1.0 + 1e-15))
            assert np.allclose(np.sum(proba_dc, axis=1), 1.0, atol=1e-12)
            assert pred_dc.shape == (X_te.shape[0],)

            # 3) tol=0.0 下由 extract_shell_slots 派生的 SNI-Multi 与 Step 2.1 100% 数值一致
            cand_y = y_tr[shell_res.cand_indices]
            pred_m_from_slots, proba_m_from_slots = baselines._predict_from_weights(
                shell_res.multi_counts.astype(np.float64),
                shell_res.multi_counts > 0,
                cand_y,
                shell_res.cand_dists,
                n_classes,
                global_counts,
            )
            pred_m_base, proba_m_base = base_preds["SNI-Multi"]
            assert np.array_equal(pred_m_from_slots, pred_m_base)
            assert np.allclose(proba_m_from_slots, proba_m_base, rtol=0.0, atol=1e-12)


def test_real_heart_manifest_and_diag_smoke():
    """
    1. 读取真实 data/phase2/manifest.json 断言 Heart 精确拆分为 5 连续 + 8 离散 (3 二元 + 3 名义 + 2 有序)；
    2. 以 repeats_limit=1 分别冒烟跑通 A-0 基线模式 (include_dimcap=False) 与 A-1 对照模式 (include_dimcap=True)。
    """
    _require_phase2_data()

    groups = load_heart_feature_groups(DATA_DIR / "manifest.json")
    assert len(groups["continuous"]) == 5
    assert len(groups["discrete"]) == 8
    assert len(groups["binary"]) == 3
    assert len(groups["nominal"]) == 3
    assert len(groups["ordinal"]) == 2
    assert len(groups["all"]) == 13

    expected_tables = {
        "agreement_error_overlap",
        "feature_group_zero_diff",
        "per_feature_zero_diff",
        "vote_share_and_shell_comp",
        "per_class_metrics",
        "confusion_matrices",
    }

    # A-0 基线模式（不含 SNI-DimCap）
    res_a0 = run_heart_diagnostics(
        DATA_DIR,
        k_values=(5, 10),
        repeats_limit=1,
        tol=DEFAULT_SHELL_TOL,
        include_dimcap=False,
    )
    assert set(res_a0.keys()) == expected_tables
    for name, rows in res_a0.items():
        assert len(rows) > 0, f"A-0 table '{name}' must be non-empty"
    a0_algos = {r["algo"] for r in res_a0["per_class_metrics"]}
    assert a0_algos == {"1-NN", "kNN", "DW-kNN", "SNI-Multi", "SNI-Set"}
    assert len(res_a0["per_feature_zero_diff"]) == 2 * 13

    # A-1 对照模式（含 SNI-DimCap）
    res_a1 = run_heart_diagnostics(
        DATA_DIR,
        k_values=(5, 10),
        repeats_limit=1,
        tol=DEFAULT_SHELL_TOL,
        include_dimcap=True,
    )
    a1_algos = {r["algo"] for r in res_a1["per_class_metrics"]}
    assert a1_algos == {"1-NN", "kNN", "DW-kNN", "SNI-Multi", "SNI-Set", "SNI-DimCap"}
    for row in res_a1["vote_share_and_shell_comp"]:
        assert row["pooled_stat_note"] == POOLED_STAT_NOTE
        assert row["pooled_n_oof"] == 270
        assert 0 <= row["pooled_n_valid_non_empty"] <= 270
        assert np.isclose(
            row["pooled_empty_shell_pct"],
            100.0 * (270 - row["pooled_n_valid_non_empty"]) / 270.0,
            atol=1e-9,
        )