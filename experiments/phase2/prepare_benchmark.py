"""
Phase 2 Step 2.1 数据与划分固化脚本：
1. 下载并固化全部 9 个日常分类数据集 -> data/phase2/datasets/*.npz & manifest.json (含 SHA-256)
2. 生成并固化 5×10 折分层交叉验证划分 (seed=2026) -> data/phase2/splits/*.npz & splits_manifest.json (含 SHA-256)
3. 逐一重新加载执行 SHA-256 校验并打印完整摘要表。
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from msni.datasets import (
    DAILY_DATASET_KEYS,
    load_verified_dataset,
    prepare_all_phase2_datasets,
)
from msni.splits import load_verified_splits, prepare_all_phase2_splits


def main():
    parser = argparse.ArgumentParser(description="Prepare and freeze Phase 2 Step 2.1 benchmark data & splits")
    parser.add_argument("--force", action="store_true", help="强制重新生成数据与划分快照")
    args = parser.parse_args()

    phase2_dir = ROOT / "data" / "phase2"
    print("=== [1/3] 准备并固化 9 个日常分类数据集 ===")
    prepare_all_phase2_datasets(phase2_dir, dataset_keys=DAILY_DATASET_KEYS, force_rebuild=args.force)

    print("=== [2/3] 生成并固化 5×10 折分层 CV 划分 (seed=2026) ===")
    prepare_all_phase2_splits(
        phase2_dir,
        dataset_keys=DAILY_DATASET_KEYS,
        n_splits=5,
        n_repeats=10,
        random_state=2026,
        force_rebuild=args.force,
    )

    print("\n=== [3/3] 反向重加载 SHA-256 双重校验汇总 ===")
    print(
        f"{'Key':<14} | {'Shape':<10} | {'Cls':>3} | {'NaNs':>4} | {'MinFoldCls':>10} | "
        f"{'Data_SHA256(12)':<15} | {'Split_SHA256(12)':<16} | {'Group'}"
    )
    print("-" * 116)
    for key in DAILY_DATASET_KEYS:
        ds = load_verified_dataset(key, phase2_dir)
        _, smeta = load_verified_splits(key, phase2_dir, n_splits=5, n_repeats=10, random_state=2026)
        print(
            f"{key:<14} | {f'{ds.X.shape[0]}x{ds.X.shape[1]}':<10} | {len(ds.class_names):>3} | "
            f"{int(ds.metadata['nan_count_total']):>4} | {smeta['min_class_count_in_any_test_fold']:>10} | "
            f"{ds.metadata['file_sha256'][:12]:<15} | {smeta['file_sha256'][:16]:<16} | {ds.attribute_group}"
        )

    print(f"\n[校验通过] Manifest: {phase2_dir / 'manifest.json'}")
    print(f"[校验通过] Splits:   {phase2_dir / 'splits' / 'splits_manifest.json'}")


if __name__ == "__main__":
    main()