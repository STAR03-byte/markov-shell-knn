import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sni.datasets import load_regression_dataset
from sni.mixed_distance import MixedSNIScaler
from sni.mixed_sni import (
    MixedOriginalKNNI,
    MixedOriginalSNI,
    find_mixed_k_neighbors_batch,
    select_s_mixed_loocv,
)


def quick_eval(label, X, y, cont_cols, cat_cols, metric, repeats=20, rate=0.10):
    rng = np.random.default_rng(42)
    n = X.shape[0]
    n_miss = int(round(n * rate))
    sni_r, knn_r = [], []
    for rep in range(repeats):
        perm = rng.permutation(n)
        te, tr = perm[:n_miss], perm[n_miss:]
        sc = MixedSNIScaler(cont_cols=cont_cols, mode="minmax_01")
        X_tr, X_te = sc.fit_transform(X[tr]), sc.transform(X[te])
        y_tr, y_te = y[tr], y[te]
        s_opt = select_s_mixed_loocv(
            X_tr, y_tr, range(1, 31), cont_cols=cont_cols, cat_cols=cat_cols,
            cont_metric=metric, max_eval_samples=1000, seed=42 + rep
        )
        nbrs = find_mixed_k_neighbors_batch(
            X_tr, X_te, k=s_opt, cont_cols=cont_cols, cat_cols=cat_cols, cont_metric=metric
        )
        pk = MixedOriginalKNNI(k=s_opt, cont_cols=cont_cols, cat_cols=cat_cols, cont_metric=metric).fit(X_tr, y_tr).predict_batch(X_te, nbrs)
        ps = MixedOriginalSNI(s=s_opt, cont_cols=cont_cols, cat_cols=cat_cols, cont_metric=metric).fit(X_tr, y_tr).predict_batch(X_te, nbrs)
        knn_r.append(np.sqrt(np.mean((y_te - pk) ** 2)))
        sni_r.append(np.sqrt(np.mean((y_te - ps) ** 2)))
    print(f"{label:<46} | SNI={np.mean(sni_r):.5f} | kNNI={np.mean(knn_r):.5f} | Diff={np.mean(knn_r)-np.mean(sni_r):+.5f}")


def main():
    print("=== 1. BodyFat 诊断 (10% missing, 20 repeats; 原论文 ~2.86 vs 2.92) ===")
    bunch = fetch_openml(data_id=560, as_frame=True, parser="liac-arff")
    df_X = bunch.data.apply(pd.to_numeric)
    y = pd.to_numeric(bunch.target).to_numpy(dtype=float)
    X_with_dens = df_X.to_numpy(dtype=float)
    X_no_dens = df_X.drop(columns=[c for c in df_X.columns if c.lower() == "density"]).to_numpy(dtype=float)

    for metric in ("euclidean", "centered_euclidean"):
        quick_eval(f"BodyFat [含Density, 14列] ({metric})", X_with_dens, y, list(range(X_with_dens.shape[1])), [], metric)
        quick_eval(f"BodyFat [去Density, 13列] ({metric})", X_no_dens, y, list(range(X_no_dens.shape[1])), [], metric)

    print("\n=== 2. Abalone 诊断 (10% missing, 10 repeats; 原论文 ~0.0171 vs 0.0202) ===")
    ds = load_regression_dataset("abalone", ROOT / "data")
    # 测试 Rings 在 euclidean 下的表现
    quick_eval("Abalone [Target=Rings] (euclidean)", ds.X, ds.y, ds.cont_cols, ds.cat_cols, "euclidean", repeats=10)
    # 测试如果将体尺列(如 col=2 Diameter 或 col=3 Height)设为缺失目标时的量级
    full = np.column_stack([ds.X, ds.y])  # col0=Sex, col1=Length, col2=Diameter, col3=Height, ..., col8=Rings
    for t_col, t_name in [(1, "Length"), (2, "Diameter"), (3, "Height")]:
        other_cont = [c for c in range(1, full.shape[1]) if c != t_col]
        X_sub = np.column_stack([full[:, 0], full[:, other_cont]])
        y_sub = full[:, t_col]
        quick_eval(f"Abalone [Target={t_name}] (euclidean)", X_sub, y_sub, list(range(1, X_sub.shape[1])), [0], "euclidean", repeats=10)


if __name__ == "__main__":
    main()