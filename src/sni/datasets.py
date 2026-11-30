"""
原论文 Table 1 全部 9 个数据集统一加载器：
- 分类 (Table 2): Iris, Wine, Letter
- 回归 (Fig. 4): Stock, Delta, Bodyfat, Abalone, Housing, Auto-mpg
统一使用 parser="liac-arff" 规避新版 pandas 的 ARFF 整数分类列解析 Bug。
首次从 OpenML/UCI 下载后自动缓存至 data/raw/<name>.npz，后续运行离线秒开。
"""

from dataclasses import dataclass
import io
import json
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import List, Tuple
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml, load_iris, load_wine
from sklearn.preprocessing import LabelEncoder

UCI_LETTER_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "letter-recognition/letter-recognition.data"
)
UCI_ABALONE_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "abalone/abalone.data"
)
UCI_AUTOMPG_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "auto-mpg/auto-mpg.data"
)


@dataclass
class RegressionDataset:
    name: str
    X: np.ndarray
    y: np.ndarray
    cont_cols: List[int]
    bin_cols: List[int]
    cat_cols: List[int]
    schema_note: str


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

    try:
        print("[数据加载] 正在从 OpenML 下载 Letter Recognition (20000x16)...")
        bunch = fetch_openml(name="letter", version=1, as_frame=False, parser="liac-arff")
        X = np.asarray(bunch.data, dtype=float)
        y = LabelEncoder().fit_transform(np.asarray(bunch.target).astype(str))
    except Exception as e_openml:
        print(f"[数据加载] OpenML 不可用 ({e_openml})，切换 UCI 直连下载...")
        df = pd.read_csv(UCI_LETTER_URL, header=None)
        y = LabelEncoder().fit_transform(df.iloc[:, 0].astype(str).to_numpy())
        X = df.iloc[:, 1:].to_numpy(dtype=float)

    np.savez_compressed(cache_path, X=X, y=y)
    return "Letter", X, y


def _encode_discrete_column(series: pd.Series) -> np.ndarray:
    codes, _ = pd.factorize(series.astype(str), sort=True)
    return codes.astype(float)


def _pack_delta(arr: np.ndarray) -> RegressionDataset:
    arr = np.asarray(arr, dtype=float)
    if arr.ndim != 2 or arr.shape != (7129, 6):
        raise RuntimeError(f"Unexpected Delta regression shape: {arr.shape}, expected (7129, 6)")
    X, y = arr[:, :5], arr[:, 5]
    return RegressionDataset(
        name="Delta",
        X=X,
        y=y,
        cont_cols=list(range(5)),
        bin_cols=[],
        cat_cols=[],
        schema_note=f"n={X.shape[0]}, Continuous(5), Target=Sa (range={np.ptp(y):.6f})",
    )


def _load_delta(raw_dir: Path) -> RegressionDataset:
    # 通道 0: 支持本地手动放入 data/raw/delta_ailerons.data 兜底
    local_file = raw_dir / "delta_ailerons.data"
    if local_file.exists():
        first_line = local_file.read_text(encoding="utf-8").splitlines()[0]
        delim = "," if "," in first_line else None
        return _pack_delta(np.loadtxt(local_file, delimiter=delim))

    # 通道 1: 查询 OpenML API 寻找真正的回归版 (NumberOfClasses == 0)
    try:
        print("[数据加载] 正在查询 OpenML 回归版 delta_ailerons...")
        api_url = "https://www.openml.org/api/v1/json/data/list/data_name/delta_ailerons"
        with urllib.request.urlopen(api_url, timeout=15) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
        for item in meta.get("data", {}).get("dataset", []):
            quals = {q["name"]: q["value"] for q in item.get("quality", [])}
            if float(quals.get("NumberOfClasses", -1)) == 0.0:
                did = int(item["did"])
                print(f"[数据加载] 命中 OpenML 回归版 delta_ailerons (id={did})，正在下载...")
                bunch = fetch_openml(data_id=did, as_frame=True, parser="liac-arff")
                X = bunch.data.apply(pd.to_numeric).to_numpy(dtype=float)
                y = pd.to_numeric(bunch.target).to_numpy(dtype=float)
                return _pack_delta(np.column_stack([X, y]))
    except Exception as e:
        print(f"[数据加载] OpenML 回归版未命中 ({e})，切换 Luis Torgo 官方原版归档...")

    # 通道 2: Luis Torgo 官方回归数据归档 (WEKA delta_ailerons 原始出处)
    try:
        torgo_url = "https://www.dcc.fc.up.pt/~ltorgo/Regression/delta_ailerons.tgz"
        print(f"[数据加载] 正在下载 Luis Torgo 原版 Delta ({torgo_url})...")
        with urllib.request.urlopen(torgo_url, timeout=25) as resp:
            raw_bytes = resp.read()
        with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:gz") as tf:
            member = next(m for m in tf.getmembers() if m.name.endswith(".data"))
            text = tf.extractfile(member).read().decode("utf-8")
        return _pack_delta(np.loadtxt(io.StringIO(text)))
    except Exception as e:
        print(f"[数据加载] Luis Torgo 源不可用 ({e})，切换 KEEL 回归镜像...")

    # 通道 3: KEEL 回归数据集镜像 (delta_ail.zip)
    try:
        keel_url = "https://sci2s.ugr.es/keel/dataset/data/regression/delta_ail.zip"
        print(f"[数据加载] 正在下载 KEEL 镜像 Delta ({keel_url})...")
        with urllib.request.urlopen(keel_url, timeout=25) as resp:
            raw_bytes = resp.read()
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            fname = next(n for n in zf.namelist() if n.endswith(".dat"))
            lines = [
                ln.strip()
                for ln in zf.read(fname).decode("utf-8", errors="ignore").splitlines()
                if ln.strip() and not ln.strip().startswith("@")
            ]
        return _pack_delta(np.loadtxt(io.StringIO("\n".join(lines)), delimiter=","))
    except Exception as e:
        raise RuntimeError(
            f"Delta 全部在线源均不可达 ({e})。可先运行 --datasets stock bodyfat abalone housing auto-mpg，"
            f"或手动下载 delta_ailerons.data 放入 {local_file}。"
        )
    

def load_regression_dataset(name: str, data_dir: Path) -> RegressionDataset:
    key = name.strip().lower().replace("_", "-")
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_path = raw_dir / f"reg_{key}.npz"

    if cache_path.exists():
        c = np.load(cache_path, allow_pickle=False)
        return RegressionDataset(
            name=str(c["name"].item()),
            X=c["X"].astype(float),
            y=c["y"].astype(float),
            cont_cols=c["cont_cols"].astype(int).tolist(),
            bin_cols=c["bin_cols"].astype(int).tolist(),
            cat_cols=c["cat_cols"].astype(int).tolist(),
            schema_note=str(c["schema_note"].item()),
        )

    if key == "stock":
        print("[数据加载] 正在从 OpenML 下载 Stock (id=223)...")
        bunch = fetch_openml(data_id=223, as_frame=True, parser="liac-arff")
        X = bunch.data.to_numpy(dtype=float)
        y = pd.to_numeric(bunch.target).to_numpy(dtype=float)
        ds = RegressionDataset(
            name="Stock",
            X=X,
            y=y,
            cont_cols=list(range(X.shape[1])),
            bin_cols=[],
            cat_cols=[],
            schema_note=f"n={X.shape[0]}, Continuous({X.shape[1]})",
        )

    elif key == "delta":
        ds = _load_delta(raw_dir)

    elif key == "bodyfat":
        print("[数据加载] 正在从 OpenML 下载 Bodyfat (id=560)...")
        bunch = fetch_openml(data_id=560, as_frame=True, parser="liac-arff")
        df_X = bunch.data.copy()
        y = pd.to_numeric(bunch.target).to_numpy(dtype=float)
        note = ""
        density_cols = [c for c in df_X.columns if c.strip().lower() == "density"]
        if df_X.shape[1] == 14 and density_cols:
            df_X = df_X.drop(columns=density_cols)
            note = " (已剔除 Density 列对齐 Table 1 的 13 个体测属性)"
        X = df_X.apply(pd.to_numeric).to_numpy(dtype=float)
        ds = RegressionDataset(
            name="BodyFat",
            X=X,
            y=y,
            cont_cols=list(range(X.shape[1])),
            bin_cols=[],
            cat_cols=[],
            schema_note=f"n={X.shape[0]}, Continuous({X.shape[1]}){note}",
        )

    elif key == "abalone":
        try:
            print("[数据加载] 正在从 OpenML 下载 Abalone (id=44956)...")
            bunch = fetch_openml(data_id=44956, as_frame=True, parser="liac-arff")
            df_X = bunch.data.copy()
            y = pd.to_numeric(bunch.target).to_numpy(dtype=float)
        except Exception:
            print("[数据加载] OpenML 不可用，切换 UCI 直连下载 Abalone...")
            df_all = pd.read_csv(UCI_ABALONE_URL, header=None)
            df_X = df_all.iloc[:, :-1].copy()
            y = pd.to_numeric(df_all.iloc[:, -1]).to_numpy(dtype=float)
        sex_col = _encode_discrete_column(df_X.iloc[:, 0])
        cont_mat = df_X.iloc[:, 1:].apply(pd.to_numeric).to_numpy(dtype=float)
        X = np.column_stack([sex_col, cont_mat])
        ds = RegressionDataset(
            name="Abalone",
            X=X,
            y=y,
            cont_cols=list(range(1, X.shape[1])),
            bin_cols=[],
            cat_cols=[0],
            schema_note=f"n={X.shape[0]}, Categorical(1:Sex), Continuous({X.shape[1]-1}), Target=Rings",
        )

    elif key == "housing":
        print("[数据加载] 正在从 OpenML 下载 Housing / Boston (id=531)...")
        bunch = fetch_openml(data_id=531, as_frame=True, parser="liac-arff")
        df_X = bunch.data.copy()
        y = pd.to_numeric(bunch.target).to_numpy(dtype=float)
        bin_cols, cont_cols, cols_arr = [], [], []
        for idx, col in enumerate(df_X.columns):
            if col.strip().upper() == "CHAS":
                cols_arr.append(_encode_discrete_column(df_X[col]))
                bin_cols.append(idx)
            else:
                cols_arr.append(pd.to_numeric(df_X[col]).to_numpy(dtype=float))
                cont_cols.append(idx)
        X = np.column_stack(cols_arr)
        ds = RegressionDataset(
            name="Housing",
            X=X,
            y=y,
            cont_cols=cont_cols,
            bin_cols=bin_cols,
            cat_cols=[],
            schema_note=f"n={X.shape[0]}, Binary({len(bin_cols)}:CHAS), Continuous({len(cont_cols)})",
        )

    elif key in ("auto-mpg", "autompg"):
        cont_names = {"displacement", "horsepower", "weight", "acceleration"}
        try:
            print("[数据加载] 正在从 OpenML 下载 Auto-mpg (id=196)...")
            bunch = fetch_openml(data_id=196, as_frame=True, parser="liac-arff")
            df_X = bunch.data.copy()
            y_ser = pd.to_numeric(bunch.target, errors="coerce")
            df_clean = df_X.copy()
            for c in df_clean.columns:
                if c.strip().lower() in cont_names:
                    df_clean[c] = pd.to_numeric(df_clean[c], errors="coerce")
            valid_mask = (~df_clean.isna().any(axis=1)) & (~y_ser.isna())
            df_clean = df_clean.loc[valid_mask].reset_index(drop=True)
            y = y_ser.loc[valid_mask].to_numpy(dtype=float)
        except Exception:
            print("[数据加载] OpenML 不可用，切换 UCI 直连下载 Auto-mpg...")
            col_names = [
                "mpg", "cylinders", "displacement", "horsepower",
                "weight", "acceleration", "model", "origin", "car_name",
            ]
            df_raw = pd.read_csv(
                UCI_AUTOMPG_URL, sep=r"\s+", names=col_names, na_values="?"
            ).drop(columns=["car_name"])
            df_raw = df_raw.dropna().reset_index(drop=True)
            y = df_raw["mpg"].to_numpy(dtype=float)
            df_clean = df_raw.drop(columns=["mpg"])

        cont_cols, cat_cols, cols_arr = [], [], []
        for idx, col in enumerate(df_clean.columns):
            if col.strip().lower() in cont_names:
                cols_arr.append(pd.to_numeric(df_clean[col]).to_numpy(dtype=float))
                cont_cols.append(idx)
            else:
                cols_arr.append(_encode_discrete_column(df_clean[col]))
                cat_cols.append(idx)
        X = np.column_stack(cols_arr)
        ds = RegressionDataset(
            name="Auto-mpg",
            X=X,
            y=y,
            cont_cols=cont_cols,
            bin_cols=[],
            cat_cols=cat_cols,
            schema_note=f"n={X.shape[0]}, Continuous({len(cont_cols)}), Categorical({len(cat_cols)})",
        )
    else:
        raise ValueError(f"Unsupported regression dataset: {name}")

    np.savez_compressed(
        cache_path,
        name=np.array(ds.name),
        X=ds.X,
        y=ds.y,
        cont_cols=np.array(ds.cont_cols, dtype=int),
        bin_cols=np.array(ds.bin_cols, dtype=int),
        cat_cols=np.array(ds.cat_cols, dtype=int),
        schema_note=np.array(ds.schema_note),
    )
    print(f"[数据加载] {ds.name} 已缓存至 {cache_path} | {ds.schema_note}")
    return ds