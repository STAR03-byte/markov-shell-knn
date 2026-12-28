# Markov-Shell-KNN

本科毕业论文《马尔科夫式 KNN 分类与推理》完整实验与代码仓库。

---

## 一、课题定位与核心架构（区分「分类」与「推理」两大任务）

本项目以 Zhang (2011) 壳近邻方法（SNI）与 Zhang (2020) 代价敏感 KNN 为基线，围绕“借鉴马尔科夫只跟直亲节点相关的局部屏蔽思想精选核心近邻”（不构造动态马尔科夫链或状态转移矩阵）展开，将核心方法划分为**分类**与**推理**两个独立评测任务：

1. **阶段一：原始 SNI (Zhang, 2011) 纯净复现（只读封存，Tag: `v1.0-phase1-reproduction`）**
   - 完整复现 Table 2 全 3 分类集（`Iris`, `Wine`, `Letter`）与 Fig. 4 全 6 回归插补集（`Stock`, `Delta`, `BodyFat`, `Abalone`, `Housing`, `Auto-mpg`）；`src/sni/` 永久保持只读零改动。
2. **任务一 · 分类任务（Classification）：`LCC-Shell` 局部凸组合重构选壳（阶段一核心定型）**
   - 冻结模块：`src/msni/lcc_shell.py`（固定默认参数 $\gamma=0.01,\;\eta=10^{-4},\;\tau=10^{-3},\;\mathrm{max\_iter}=2000$）。
   - 核心机制：用高维严格凸单纯形二次规划替代原版 1D 逐维切分，将外围间接点权重精确压为 `0`，把中高维膨胀壳自适应压缩至 `3.86–7.11` 个核心支持顶点并输出连续重构权重。
   - 实证结果：
     - **扩展 9 数据集 5×10 折 CV（Track B 标准欧氏）**：F2（8 纯数值集）相对原版 `SNI-Multi` 均值 `+1.49%`（Holm 4 胜 0 负，`Sonar +14.51%`, `Vehicle +7.24%`），跨数据集 Friedman 排第 1（$K=30$ Acc $p=0.0079$）；相对等规模近邻 `SM-kNN-LCC` 均值 `+2.50%`（Holm 5 胜 0 负）。
     - **原论文 Zhang (2011) 缺失率协议全 9 集对决（Tag: `v1.1-zhang2011-showdown-archived`）**：零调参 $K=20$ 下，Table 2 分类 3 集 **12/12 全胜** `SNI(2011)` 与 `SNI(Orig)`（含 2 万样本 `Letter` 四档全冠），Fig. 4 回归 6 集 **20/24 胜**（`Stock/Housing/Auto-mpg` RMSE 降 `12.2%–15.7%`）。
3. **任务二 · 推理任务（Inference）：Kish-ESS 弱先验概率校准 + 代价敏感最小期望风险决策（阶段二 & 阶段三）**
   - **概率估计校准（`src/msni/prob_calibration.py`）**：针对紧凑小壳（$n_{\mathrm{eff}} \approx 2.7\text{–}4.3$）过平滑机制，定型 `LCC-W_Lap0.25`（基于 Kish-ESS 的均匀 Dirichlet 弱收缩，$m=0.25$，实际收缩比 `5.49%–8.47%`）。消除 `2.97%` 零概率悬崖并严格保序（Acc 保持 `85.58%`），将 F2 `Log-Loss` 由 `0.6691` 降至 `0.4013`、`Brier` 由 `0.2160` 改善至 `0.2149`（Top-label ECE 由 `0.0636` 略升至 `0.0676`，整体概率指标折中改善）；对同平滑 `SNI-Multi_Prior0.25` 三项指标均 Holm 零退化（4/0、5/0、3/0）。
   - **代价敏感决策推理（`src/msni/cost_sensitive.py`）**：对标 Zhang (2020) 最小期望误分类代价框架，完成 9 数据集 × 50 折 × $r \in \{2,5,10\}$ 实证验证（全 9 模型 $r=1$ 零偏差门禁通过，1,279,440 次决策 0 误差）。`r=2/5` 下 `LCC-CS_Lap0.25`（`0.1837 / 0.2567`）优于各外部基线且 Holm 零显著退化（与 `LCC-CS_Raw` 的 `0.1828 / 0.2563` 统计中性），`Sonar` `r=5` 降代价 `29%–31%`。注：`DW-kNN-CS_Lap0.25` 为本文构建的欧氏逆距离参照，非原典 `Distance-CS-KNN` 复现。
4. **独立探索与负结果消融归档（完整留痕、止损闭环）**
   - 包含 `SNI-DimCap`（2.2A-1）、逆距离衰减（2.2A-2）、边缘 MI（2.2B-1A）、CMI 可行性预研（2.2B-1B）、链式逐维过滤（2.2C）、Gabriel/RNG 几何屏蔽（2.3）、单侧缺失只读诊断（2.4）以及核心邻居局部二阶矩赋权预研（2026-12-28，裁决 `NO-GO`，证实原生凸重构权重在分类与概率指标上均优于无监督局部协方差核替换）。

---

## 二、仓库目录结构

```text
markov-shell-knn/
├── src/
│   ├── sni/                               # [永久只读] 阶段一 Zhang (2011) 原始 SNI 复现
│   └── msni/                              # 阶段二/三核心算法与归档探索模块（保持扁平包导入）
├── experiments/
│   ├── phase1/                            # 阶段一原论文 Table 2 / Fig. 4 复现脚本 (5)
│   └── phase2/
│       ├── *.py                           # 论文主线核心实验与审计脚本 (10)
│       ├── plotting/                      # 论文出版级图表与 CSV 绘图脚本 (3)
│       └── archive_exploratory/           # 前期消融与二阶矩预研归档脚本 (14)
├── tests/
│   ├── phase1/                            # 阶段一核心成壳单元测试 (9 passed)
│   └── phase2/                            # 协议、防泄漏、门禁与数值对拍测试 (107 passed)
├── docs/
│   ├── core/                              # 论文主线冻结规范与核心实验报告 (9)
│   ├── archive_exploratory/               # 探索支线规范与负结果归档报告 (15)
│   ├── figures/                           # 论文 8 张高清图表 (PDF+PNG) 及 FIGURE_INDEX.md
│   ├── phase1_experiment_notes.md         # 阶段一复现研究总笔记
│   ├── phase2_experiment_notes.md         # 阶段二/三全流程研究总笔记
│   └── auto_run_log.md                    # 机器自动追加的带 Git Commit 流水账
├── data/                                  # raw/ + phase2/ (SHA-256 校验与 5x10 固化划分)
└── results/                               # phase1/ + phase2/ 本地结果落盘 (.gitignore 忽略)
```

### `src/msni/` 模块分类索引（主线核心 vs. 探索归档）

| 类别 | 模块文件 | 职责说明 |
| :--- | :--- | :--- |
| **公共评测基础设施** | `datasets.py`, `splits.py`, `preprocessing.py`, `metrics.py`, `baselines.py`, `stats.py` | 9 基准加载、5×10 折划分、折内零泄漏预处理、指标、冻结基线、NB 校正 $t$ 检验与 Holm/Friedman 统计 |
| **论文主线核心算法** | `lcc_shell.py`, `prob_calibration.py`, `cost_sensitive.py` | **阶段一** `LCC-Shell` 选壳与重构权重、**阶段二** `Lap0.25` 概率校准、**阶段三**代价敏感决策 |
| **探索与消融归档** | `heart_diagnostics.py`, `dimcap.py`, `distance_decay.py`, `feature_mi.py`, `feature_cmi.py`, `chained_filter.py`, `geom_shield.py`, `missing_side_diag.py`, `shell_selection_pilot.py` | 历史单变量消融、诊断与原型对比模块（保留供测试与论文消融复现） |

---

## 三、常用验证与复现命令

```bash
source .venv/bin/activate

# 1. 全量自动化单元测试与数值门禁（116 passed）
PYTHONPATH=src pytest -q

# 2. 核心主线实验复现
python experiments/phase2/run_step2_1_baselines.py
python experiments/phase2/run_shell_selection_full9.py
python experiments/phase2/verify_lcc_shell_formal.py
python experiments/phase2/run_stage2b_weak_prior.py
python experiments/phase2/run_stage3_cost_sensitive.py
python experiments/phase2/run_zhang2011_original_protocol_showdown.py --workers 4 --mid-trials 1000

# 3. 论文出版级图表一键重新生成（从本地结果 CSV 只读生成）
python experiments/phase2/plotting/generate_thesis_figures.py
python experiments/phase2/plotting/plot_paper_style_from_csv.py
```

---

## 四、关键里程碑 Git Tags

| Tag | 对应里程碑 |
| :--- | :--- |
| `v1.0-phase1-reproduction` | 阶段一 Zhang (2011) 原始 SNI 纯净复现封存 |
| `v2.2b1a-mi-archived` / `v2.2b1b-cmi-pilot-archived` / `v2.2c-chained-proto-archived` / `v2.3-geom-shield-archived` / `v2.4-missing-side-diag-archived` | 阶段二各探索支线独立消融与诊断归档 |
| `v2.5-lcc-shell-pilot-breakthrough` | `LCC-Shell` 全 9 数据集首破 Holm 与 Friedman 第 1 |
| `v1.0-thesis-experiments-complete` | 阶段一/二/三全主线核心实验定型收官 |
| `v1.1-zhang2011-showdown-archived` | 原论文 Zhang (2011) 全 9 集缺失率协议正面对决归档 |