"""
Phase 2 Step 2.1: 全局共享冻结分层交叉验证划分与 SHA-256 校验。
- 主协议锁定: RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=2026) -> 共 50 折。
- 预留可选接口: n_splits=10, n_repeats=5 (仅限除 Glass 外的 8 个样本充足数据集)。
- 存储格式: fold_assignment (n_repeats, n_samples) int16 矩阵，无 pickle，严格保证每轮完整互斥划分。
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold

from msni.datasets import DAILY_DATASET_KEYS, load_verified_dataset, sha256_file


def sha256_int_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.int16).tobytes()).hexdigest()


def build_fold_assignment(
    y: np.ndarray,
    n_splits: int = 5,
    n_repeats: int = 10,
    random_state: int = 2026,
) -> np.ndarray:
    """
    生成形状为 (n_repeats, n_samples) 的测试折编号矩阵 fold_assignment。
    fold_assignment[r, i] = f 表示在第 r 次重复中，样本 i 属于第 f 折测试集。
    """
    y = np.asarray(y, dtype=np.int64)
    n_samples = y.shape[0]
    min_class_count = int(np.min(np.bincount(y)))
    if min_class_count < n_splits:
        raise ValueError(
            f"Smallest class has {min_class_count} samples < n_splits={n_splits}; "
            "stratified split would omit classes in some folds."
        )

    rskf = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state
    )
    fold_assignment = np.full((n_repeats, n_samples), -1, dtype=np.int16)

    for global_fold_idx, (_, test_idx) in enumerate(rskf.split(np.zeros((n_samples, 1)), y)):
        rep_idx = global_fold_idx // n_splits
        fold_idx = global_fold_idx % n_splits
        fold_assignment[rep_idx, test_idx] = fold_idx

    if np.any(fold_assignment < 0):
        raise RuntimeError("Incomplete fold assignment detected.")
    return fold_assignment


def prepare_all_phase2_splits(
    phase2_data_dir: Path,
    dataset_keys: Tuple[str, ...] = DAILY_DATASET_KEYS,
    n_splits: int = 5,
    n_repeats: int = 10,
    random_state: int = 2026,
    force_rebuild: bool = False,
) -> Dict[str, Any]:
    """为全部数据集生成并固化冻结 CV 划分，写出 splits_manifest.json。"""
    splits_dir = phase2_data_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    split_tag = f"rskf_{n_splits}x{n_repeats}_seed{random_state}"
    manifest_path = splits_dir / (
        "splits_manifest.json"
        if (n_splits == 5 and n_repeats == 10 and random_state == 2026)
        else f"splits_manifest_{split_tag}.json"
    )

    entries: Dict[str, Any] = {}
    for key in dataset_keys:
        ds = load_verified_dataset(key, phase2_data_dir)
        npz_name = f"{key}_{split_tag}.npz"
        npz_path = splits_dir / npz_name

        if force_rebuild or not npz_path.exists():
            fold_assignment = build_fold_assignment(
                ds.y, n_splits=n_splits, n_repeats=n_repeats, random_state=random_state
            )
            np.savez_compressed(npz_path, fold_assignment=fold_assignment)
        else:
            fold_assignment = np.load(npz_path, allow_pickle=False)["fold_assignment"].astype(np.int16)

        # 验证每一折都包含全部类别（对 Glass 尤其关键）
        n_classes = len(ds.class_names)
        min_test_class_count = int(ds.X.shape[0])
        for r in range(n_repeats):
            for f in range(n_splits):
                te_y = ds.y[fold_assignment[r] == f]
                counts = np.bincount(te_y, minlength=n_classes)
                min_test_class_count = min(min_test_class_count, int(np.min(counts)))

        entries[key] = {
            "dataset_key": key,
            "dataset_arrays_sha256": ds.metadata["arrays_sha256"],
            "n_samples": int(ds.X.shape[0]),
            "n_splits": int(n_splits),
            "n_repeats": int(n_repeats),
            "total_folds": int(n_splits * n_repeats),
            "random_state": int(random_state),
            "min_class_count_in_any_test_fold": min_test_class_count,
            "file_relpath": npz_name,
            "file_sha256": sha256_file(npz_path),
            "assignment_sha256": sha256_int_array(fold_assignment),
        }

    manifest = {
        "protocol_version": "v2.1",
        "split_tag": split_tag,
        "n_splits": int(n_splits),
        "n_repeats": int(n_repeats),
        "random_state": int(random_state),
        "splits": entries,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def load_verified_splits(
    key: str,
    phase2_data_dir: Path,
    n_splits: int = 5,
    n_repeats: int = 10,
    random_state: int = 2026,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """加载冻结划分文件并强制核验文件与矩阵 SHA-256。"""
    splits_dir = phase2_data_dir / "splits"
    split_tag = f"rskf_{n_splits}x{n_repeats}_seed{random_state}"
    manifest_path = splits_dir / (
        "splits_manifest.json"
        if (n_splits == 5 and n_repeats == 10 and random_state == 2026)
        else f"splits_manifest_{split_tag}.json"
    )
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run experiments/phase2/prepare_benchmark.py first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if key not in manifest["splits"]:
        raise KeyError(f"Split for '{key}' not found in {manifest_path}.")

    meta = manifest["splits"][key]
    npz_path = splits_dir / meta["file_relpath"]
    if not npz_path.exists():
        raise FileNotFoundError(f"Split file missing: {npz_path}")

    actual_file_sha = sha256_file(npz_path)
    if actual_file_sha != meta["file_sha256"]:
        raise ValueError(
            f"SHA-256 mismatch on split file {npz_path}: "
            f"expected {meta['file_sha256']}, got {actual_file_sha}"
        )

    fold_assignment = np.load(npz_path, allow_pickle=False)["fold_assignment"].astype(np.int16)
    actual_assign_sha = sha256_int_array(fold_assignment)
    if actual_assign_sha != meta["assignment_sha256"]:
        raise ValueError(
            f"Assignment SHA-256 mismatch on split '{key}': "
            f"expected {meta['assignment_sha256']}, got {actual_assign_sha}"
        )
    return fold_assignment, meta


def iter_folds(
    fold_assignment: np.ndarray,
    repeats_limit: int = None,
) -> Iterator[Tuple[int, int, int, np.ndarray, np.ndarray]]:
    """按顺序产出 (global_fold_id, repeat_idx, fold_idx, train_idx, test_idx)。"""
    n_repeats, _ = fold_assignment.shape
    n_splits = int(np.max(fold_assignment)) + 1
    max_reps = n_repeats if repeats_limit is None else min(repeats_limit, n_repeats)

    for r in range(max_reps):
        for f in range(n_splits):
            test_mask = fold_assignment[r] == f
            test_idx = np.where(test_mask)[0]
            train_idx = np.where(~test_mask)[0]
            yield r * n_splits + f, r, f, train_idx, test_idx