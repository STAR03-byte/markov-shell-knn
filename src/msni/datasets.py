"""
Phase 2 Step 2.1: 9 个日常分类数据集的固定版本加载、语义标注、缓存与 SHA-256 校验。
- Pima Diabetes: 静态将 5 个生理非零列中的 0.0 替换为 NaN（绝不提前填补）。
- Heart (Statlog): 逐列记录真实混合属性语义类型，单独标记为 mixed_attribute。
- 所有标签统一经排序 LabelEncoder 映射为 0..C-1。
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml, load_breast_cancer, load_iris, load_wine
from sklearn.preprocessing import LabelEncoder

DAILY_DATASET_KEYS: Tuple[str, ...] = (
    "iris",
    "wine",
    "breast_cancer",
    "ionosphere",
    "sonar",
    "glass",
    "vehicle",
    "pima",
    "heart",
)

# Pima Diabetes 5 个生理非零特征列索引（标准 UCI 8 列顺序）
PIMA_ZERO_MISSING_COLS: Tuple[int, ...] = (1, 2, 3, 4, 5)
PIMA_CANONICAL_NAMES: Tuple[str, ...] = (
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
)
PIMA_EXPECTED_ZERO_COUNTS: Dict[str, int] = {
    "Glucose": 5,
    "BloodPressure": 35,
    "SkinThickness": 227,
    "Insulin": 374,
    "BMI": 11,
}

# Heart (Statlog) 13 列真实属性语义类型
HEART_ATTRIBUTE_SCHEMA: Tuple[Tuple[str, str], ...] = (
    ("age", "continuous"),
    ("sex", "binary"),
    ("chest", "nominal_4"),
    ("resting_blood_pressure", "continuous"),
    ("serum_cholestoral", "continuous"),
    ("fasting_blood_sugar", "binary"),
    ("resting_electrocardiographic_results", "nominal_3"),
    ("maximum_heart_rate_achieved", "continuous"),
    ("exercise_induced_angina", "binary"),
    ("oldpeak", "continuous"),
    ("slope", "ordinal_3"),
    ("number_of_major_vessels", "ordinal_count_0_3"),
    ("thal", "nominal_3"),
)


@dataclass
class Phase2Dataset:
    key: str
    display_name: str
    X: np.ndarray
    y: np.ndarray
    feature_names: List[str]
    class_names: List[str]
    attribute_group: str
    metadata: Dict[str, Any]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_arrays(X: np.ndarray, y: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(X, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(y, dtype=np.int64).tobytes())
    return h.hexdigest()


def _df_to_float_matrix(df: pd.DataFrame) -> np.ndarray:
    cols = []
    for col in df.columns:
        s = df[col]
        if isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object:
            s = pd.to_numeric(s.astype(str), errors="raise")
        else:
            s = pd.to_numeric(s, errors="raise")
        cols.append(s.to_numpy(dtype=np.float64))
    return np.column_stack(cols)


def _encode_target(y_raw: Any) -> Tuple[np.ndarray, List[str]]:
    y_str = np.asarray(y_raw).astype(str)
    le = LabelEncoder()
    y_enc = le.fit_transform(y_str).astype(np.int64)
    return y_enc, [str(c) for c in le.classes_]


def _fetch_raw_dataset(key: str) -> Tuple[str, np.ndarray, np.ndarray, List[str], List[str], Dict[str, Any]]:
    if key == "iris":
        b = load_iris()
        X = np.asarray(b.data, dtype=np.float64)
        y = np.asarray(b.target, dtype=np.int64)
        return (
            "Iris",
            X,
            y,
            list(b.feature_names),
            [str(c) for c in b.target_names],
            {
                "source": "sklearn.datasets.load_iris",
                "openml_data_id": None,
                "attribute_group": "pure_continuous",
                "feature_types": {name: "continuous" for name in b.feature_names},
                "missing_handling": "none",
            },
        )

    if key == "wine":
        b = load_wine()
        X = np.asarray(b.data, dtype=np.float64)
        y = np.asarray(b.target, dtype=np.int64)
        return (
            "Wine",
            X,
            y,
            list(b.feature_names),
            [str(c) for c in b.target_names],
            {
                "source": "sklearn.datasets.load_wine",
                "openml_data_id": None,
                "attribute_group": "pure_continuous",
                "feature_types": {name: "continuous" for name in b.feature_names},
                "missing_handling": "none",
            },
        )

    if key == "breast_cancer":
        b = load_breast_cancer()
        X = np.asarray(b.data, dtype=np.float64)
        y = np.asarray(b.target, dtype=np.int64)
        return (
            "Breast Cancer",
            X,
            y,
            list(b.feature_names),
            [str(c) for c in b.target_names],
            {
                "source": "sklearn.datasets.load_breast_cancer",
                "openml_data_id": None,
                "attribute_group": "pure_continuous",
                "feature_types": {name: "continuous" for name in b.feature_names},
                "missing_handling": "none",
            },
        )

    if key == "ionosphere":
        b = fetch_openml(data_id=59, as_frame=True, parser="liac-arff")
        X = _df_to_float_matrix(b.data)
        y, class_names = _encode_target(b.target)
        fnames = [str(c) for c in b.data.columns]
        if X.shape != (351, 34):
            raise RuntimeError(f"Unexpected Ionosphere shape: {X.shape}")
        zero_var_cols = [int(i) for i in range(X.shape[1]) if np.ptp(X[:, i]) == 0.0]
        return (
            "Ionosphere",
            X,
            y,
            fnames,
            class_names,
            {
                "source": "OpenML data_id=59 (UCI Ionosphere)",
                "openml_data_id": 59,
                "attribute_group": "pure_continuous_with_constant_col",
                "feature_types": {name: "continuous" for name in fnames},
                "missing_handling": (
                    "no NaN; zero-variance columns detected and dropped strictly inside each "
                    f"training fold (full-dataset constant column indices observed: {zero_var_cols})"
                ),
            },
        )

    if key == "sonar":
        b = fetch_openml(data_id=40, as_frame=True, parser="liac-arff")
        X = _df_to_float_matrix(b.data)
        y, class_names = _encode_target(b.target)
        fnames = [str(c) for c in b.data.columns]
        if X.shape != (208, 60):
            raise RuntimeError(f"Unexpected Sonar shape: {X.shape}")
        return (
            "Sonar",
            X,
            y,
            fnames,
            class_names,
            {
                "source": "OpenML data_id=40 (UCI Sonar)",
                "openml_data_id": 40,
                "attribute_group": "pure_continuous",
                "feature_types": {name: "continuous" for name in fnames},
                "missing_handling": "none",
            },
        )

    if key == "glass":
        b = fetch_openml(data_id=41, as_frame=True, parser="liac-arff")
        X = _df_to_float_matrix(b.data)
        y, class_names = _encode_target(b.target)
        fnames = [str(c) for c in b.data.columns]
        if X.shape != (214, 9) or len(class_names) != 6:
            raise RuntimeError(f"Unexpected Glass shape/classes: {X.shape}, {len(class_names)}")
        return (
            "Glass",
            X,
            y,
            fnames,
            class_names,
            {
                "source": "OpenML data_id=41 (UCI Glass Identification)",
                "openml_data_id": 41,
                "attribute_group": "pure_continuous_multiclass_imbalanced",
                "feature_types": {name: "continuous" for name in fnames},
                "missing_handling": "none",
            },
        )

    if key == "vehicle":
        b = fetch_openml(data_id=54, as_frame=True, parser="liac-arff")
        X = _df_to_float_matrix(b.data)
        y, class_names = _encode_target(b.target)
        fnames = [str(c) for c in b.data.columns]
        if X.shape != (846, 18) or len(class_names) != 4:
            raise RuntimeError(f"Unexpected Vehicle shape/classes: {X.shape}, {len(class_names)}")
        return (
            "Vehicle",
            X,
            y,
            fnames,
            class_names,
            {
                "source": "OpenML data_id=54 (UCI Statlog Vehicle)",
                "openml_data_id": 54,
                "attribute_group": "pure_numeric_multiclass",
                "feature_types": {name: "numeric" for name in fnames},
                "missing_handling": "none",
            },
        )

    if key == "pima":
        b = fetch_openml(data_id=37, as_frame=True, parser="liac-arff")
        X = _df_to_float_matrix(b.data)
        y, class_names = _encode_target(b.target)
        raw_fnames = [str(c) for c in b.data.columns]
        if X.shape != (768, 8):
            raise RuntimeError(f"Unexpected Pima shape: {X.shape}")

        # 仅静态标记特殊零值为 NaN；填补必须在每一折的训练集内部执行
        zero_counts = {}
        for idx in PIMA_ZERO_MISSING_COLS:
            cname = PIMA_CANONICAL_NAMES[idx]
            mask = X[:, idx] == 0.0
            zero_counts[cname] = int(np.sum(mask))
            X[mask, idx] = np.nan

        if zero_counts != PIMA_EXPECTED_ZERO_COUNTS:
            raise RuntimeError(
                f"Pima zero-value counts mismatch: got {zero_counts}, expected {PIMA_EXPECTED_ZERO_COUNTS}"
            )

        return (
            "Pima Diabetes",
            X,
            y,
            list(PIMA_CANONICAL_NAMES),
            class_names,
            {
                "source": "OpenML data_id=37 (UCI Pima Indians Diabetes)",
                "openml_data_id": 37,
                "raw_feature_names": raw_fnames,
                "attribute_group": "pure_numeric_with_zero_as_missing",
                "feature_types": {name: "numeric" for name in PIMA_CANONICAL_NAMES},
                "zero_as_missing_cols": list(PIMA_ZERO_MISSING_COLS),
                "zero_as_missing_counts": zero_counts,
                "missing_handling": (
                    "Static 0.0 -> NaN on cols [1,2,3,4,5] (Glucose, BloodPressure, "
                    "SkinThickness, Insulin, BMI); imputed strictly by training-fold nanmedian inside each fold."
                ),
            },
        )

    if key == "heart":
        b = fetch_openml(data_id=53, as_frame=True, parser="liac-arff")
        X = _df_to_float_matrix(b.data)
        y, class_names = _encode_target(b.target)
        raw_fnames = [str(c) for c in b.data.columns]
        if X.shape != (270, 13):
            raise RuntimeError(f"Unexpected Heart (Statlog) shape: {X.shape}")
        fnames = [name for name, _ in HEART_ATTRIBUTE_SCHEMA]
        ftypes = {name: ftype for name, ftype in HEART_ATTRIBUTE_SCHEMA}
        return (
            "Heart (Statlog)",
            X,
            y,
            fnames,
            class_names,
            {
                "source": "OpenML data_id=53 (UCI Statlog Heart)",
                "openml_data_id": 53,
                "raw_feature_names": raw_fnames,
                "attribute_group": "mixed_attribute",
                "feature_types": ftypes,
                "mixed_attribute_note": (
                    "Contains 5 continuous, 3 binary, 3 nominal, and 2 ordinal/count attributes. "
                    "Tagged separately from pure-numeric datasets; Euclidean distance on numeric "
                    "codes in Track B is an experimental treatment and does not assume nominal codes "
                    "carry intrinsic continuous metric semantics."
                ),
                "missing_handling": "none",
            },
        )

    raise ValueError(f"Unsupported Phase 2 dataset key: {key}")


def prepare_all_phase2_datasets(
    phase2_data_dir: Path,
    dataset_keys: Tuple[str, ...] = DAILY_DATASET_KEYS,
    force_rebuild: bool = False,
) -> Dict[str, Any]:
    """拉取/规范化全部 9 个日常数据集，固化 .npz 并写出含 SHA-256 的 manifest.json。"""
    datasets_dir = phase2_data_dir / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = phase2_data_dir / "manifest.json"

    existing_manifest: Dict[str, Any] = {}
    if manifest_path.exists() and not force_rebuild:
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    entries: Dict[str, Any] = {}
    for key in dataset_keys:
        npz_path = datasets_dir / f"{key}.npz"
        if (
            not force_rebuild
            and npz_path.exists()
            and key in existing_manifest.get("datasets", {})
        ):
            rec = existing_manifest["datasets"][key]
            actual_file_sha = sha256_file(npz_path)
            if actual_file_sha == rec["file_sha256"]:
                entries[key] = rec
                continue

        display_name, X, y, feature_names, class_names, meta = _fetch_raw_dataset(key)
        np.savez_compressed(npz_path, X=X, y=y)

        counts = np.bincount(y, minlength=len(class_names))
        class_dist = {
            f"{idx}:{cname}": int(counts[idx]) for idx, cname in enumerate(class_names)
        }
        entry = {
            "key": key,
            "display_name": display_name,
            "n_samples": int(X.shape[0]),
            "n_features_raw": int(X.shape[1]),
            "n_classes": int(len(class_names)),
            "class_names": class_names,
            "class_distribution": class_dist,
            "feature_names": feature_names,
            "nan_count_total": int(np.isnan(X).sum()),
            "file_relpath": f"datasets/{key}.npz",
            "file_sha256": sha256_file(npz_path),
            "arrays_sha256": sha256_arrays(X, y),
            **meta,
        }
        entries[key] = entry

    manifest = {
        "protocol_version": "v2.1",
        "dataset_order": list(dataset_keys),
        "datasets": entries,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def load_verified_dataset(key: str, phase2_data_dir: Path) -> Phase2Dataset:
    """加载已固化的数据集并强制执行文件与数组双重 SHA-256 校验。"""
    manifest_path = phase2_data_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run experiments/phase2/prepare_benchmark.py first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if key not in manifest["datasets"]:
        raise KeyError(f"Dataset '{key}' not found in {manifest_path}.")

    meta = manifest["datasets"][key]
    npz_path = phase2_data_dir / meta["file_relpath"]
    if not npz_path.exists():
        raise FileNotFoundError(f"Dataset snapshot missing: {npz_path}")

    actual_file_sha = sha256_file(npz_path)
    if actual_file_sha != meta["file_sha256"]:
        raise ValueError(
            f"SHA-256 mismatch on dataset file {npz_path}: "
            f"expected {meta['file_sha256']}, got {actual_file_sha}"
        )

    loaded = np.load(npz_path, allow_pickle=False)
    X = loaded["X"].astype(np.float64)
    y = loaded["y"].astype(np.int64)

    actual_arr_sha = sha256_arrays(X, y)
    if actual_arr_sha != meta["arrays_sha256"]:
        raise ValueError(
            f"Array SHA-256 mismatch on dataset '{key}': "
            f"expected {meta['arrays_sha256']}, got {actual_arr_sha}"
        )

    return Phase2Dataset(
        key=key,
        display_name=meta["display_name"],
        X=X,
        y=y,
        feature_names=list(meta["feature_names"]),
        class_names=list(meta["class_names"]),
        attribute_group=meta["attribute_group"],
        metadata=meta,
    )