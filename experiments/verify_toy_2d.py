import sys
from pathlib import Path
import numpy as np

# 将 src 加入模块搜索路径
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sni.shell_neighbor import OriginalSNI


def main():
    names = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]
    X_train = np.array([
        [4.2, 4.6],  # P1, y=0
        [6.0, 5.5],  # P2, y=1
        [3.5, 6.0],  # P3, y=1
        [6.5, 4.5],  # P4, y=1
        [5.5, 2.5],  # P5, y=1
        [2.0, 2.0],  # P6, y=0
        [8.0, 8.0],  # P7, y=0
        [9.0, 5.0],  # P8, y=0
    ])
    y_train = np.array([0, 1, 1, 1, 1, 0, 0, 0])

    queries = [
        ("T_A (触发重复选点 + 平票两级打破)", np.array([5.0, 5.0])),
        ("T_B (触发单侧缺失 + 坐标相等边界)", np.array([1.5, 2.5])),
    ]

    for title, x_q in queries:
        print("=" * 64)
        print(f"测试点 {title}: x = {x_q.tolist()}, s = 5")
        print("=" * 64)
        for dedup in (False, True):
            model = OriginalSNI(s=5, task="classification", deduplicate=dedup).fit(X_train, y_train)
            pred, info = model.predict_one(x_q)
            if not dedup:
                cand_str = [f"{names[i]}(d={d:.3f})" for i, d in zip(info["cand_indices"], info["cand_dists"])]
                print("1. 候选集 N_T (前5近邻):", ", ".join(cand_str))
                print("2. 各维左右近邻 (Definition 1):")
                for dim, (l_i, r_i) in enumerate(info["per_dim_shell"], start=1):
                    l_name = names[l_i] if l_i is not None else "None (缺失)"
                    r_name = names[r_i] if r_i is not None else "None (缺失)"
                    print(f"   - 维度 X_{dim}: 左近邻 = {l_name:<12} | 右近邻 = {r_name}")
                slots_str = [f"{names[i]}(y={y_train[i]})" for i in info["selected_slots"]]
                print("3. 选中槽位 (含重复):", slots_str)
                print("4. 重复计数:", {names[k]: v for k, v in info["repeat_counts"].items()})
                print(f"5. 缺失侧数: {info['missing_sides']} / {info['total_sides']}")
            mode_label = "去重投票 (deduplicate=True)" if dedup else "保留重复槽位投票 (deduplicate=False，忠于原文)"
            print(f"   -> [{mode_label}] 预测类别 = {pred}")
        print()


if __name__ == "__main__":
    main()