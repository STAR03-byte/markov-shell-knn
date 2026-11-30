"""
原论文 Table 2 分类数据集统一加载器（Iris, Wine, Letter Recognition）。
Letter 数据集首次下载后自动缓存至 data/raw/letter.npz（受 .gitignore 忽略）。
"""

from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml, load_iris, load_wine
from sklearn.preprocessing import LabelEncoder

UCI_LETTER_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "letter-recognition/letter-recognition.data"
)


def load_classification_dataset(
    name: str,
    data_dir: Path,
) -> Tuple[str, np.ndarray, np.ndarray]:
    key = name.strip().lower()
    if key == "iris":
        X, y = load_iris(return_X_y=True)
        return "Iris", X.astype(float), y.astype(int)
    if key == "wine":
        X, y = load_wine(return_X_y=True)
        return "Wine", X.astype(float), y.astype(int)
    if key == "letter":
        return _load_letter(data_dir)
    raise ValueError(f"Unsupported classification dataset: {name}")


def _load_letter(data_dir: Path) -> Tuple[str, np.ndarray, np.ndarray]:
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_path = raw_dir / "letter.npz"

    if cache_path.exists():
        cached = np.load(cache_path)
        return "Letter", cached["X"].astype(float), cached["y"].astype(int)

    # 通道 1: OpenML
    try:
        print("[数据加载] 正在从 OpenML 下载 Letter Recognition (20000x16)...")
        bunch = fetch_openml(name="letter", version=1, as_frame=False, parser="auto")
        X = np.asarray(bunch.data, dtype=float)
        y = LabelEncoder().fit_transform(np.asarray(bunch.target).astype(str))
    except Exception as e_openml:
        # 通道 2: UCI 官网直连兜底
        print(f"[数据加载] OpenML 不可用 ({e_openml})，切换 UCI 直连下载...")
        df = pd.read_csv(UCI_LETTER_URL, header=None)
        y = LabelEncoder().fit_transform(df.iloc[:, 0].astype(str).to_numpy())
        X = df.iloc[:, 1:].to_numpy(dtype=float)

    if X.shape != (20000, 16) or len(np.unique(y)) != 26:
        raise RuntimeError(f"Unexpected Letter shape: X={X.shape}, classes={len(np.unique(y))}")

    np.savez_compressed(cache_path, X=X, y=y)
    print(f"[数据加载] Letter 已缓存至 {cache_path} (shape={X.shape}, classes=26)")
    return "Letter", X, y