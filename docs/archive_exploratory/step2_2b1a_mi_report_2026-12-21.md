# Step 2.2B-1A：边缘互信息（MI）稳定性与原生槽位加权 SNI 独立消融实验报告与归档（2026-12-21）

- **实验规范版本**：`docs/step2_2b1a_mi_spec_v0.3_final.md`（三轮终审冻结定稿版）
- **所属主线**：阶段二 · 特征依赖独立消融主线 `Step 2.2B` 第一独立子步（`B-1A: MI`）
- **代码基线与运行环境**：`STAR03-byte/markov-shell-knn` | Python `3.12.3` | NumPy `2.5.5` | SciPy `1.18.1` | scikit-learn `1.9.1`
- **门禁与工程验收**：
  - 新增模块与脚本：`src/msni/feature_mi.py`、`tests/phase2/test_step2_2b1a_mi.py`、`experiments/phase2/run_step2_2b1a_mi.py`、`experiments/phase2/summarize_step2_2b1a_mi.py`；
  - 自动化测试门禁：`pytest -v` **60/60 全部通过**（原 51 项 + 新增 9 项门禁测试）；
  - 只读隔离红线：`src/sni/` 与 Step 2.1 冻结模块（`baselines.py` / `datasets.py` / `splits.py` / `preprocessing.py` / `metrics.py`）零改动；
  - 范围边界：**严格 F2-only**（8 个纯数值数据集），`Heart (Statlog)` 明确排除不运行；
  - 确定性种子与产物落盘：8 数据集 × 50 折 × 4 标签 SHA-256 子种子 100% 唯一；总运行耗时 **241.372s**；全部 **10/10 规范产物**落盘于 `results/phase2/step2_2b1a_mi/`，并已自动追加至 `docs/auto_run_log.md`。

---

## 一、实验配置与方法学门禁核验

1. **零泄漏流水线**：每折仅在训练折拟合冻结 `FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)`，并在训练折 $(X_{\text{tr}}^{(g)}, y_{\text{tr}}^{(g)})$ 上调用 `mutual_info_classif(discrete_features=False, n_neighbors=k_mi)`（主配置 $k_{\text{MI}}=3$，敏感性 $k_{\text{MI}}=5$），再经唯一零超参线性归一化 $\widetilde{w}_a^{(g)} = \hat{I}_a^{(g)} / \sum_b \hat{I}_b^{(g)}$ 投射至冻结的 SNI 原生左右槽位投票权重 $w_r^{\text{MI}}(x_q) = \sum_a \widetilde{w}_a c_{r,a}(x_q)$。
2. **7 模型对照矩阵**：`{kNN, DW-kNN, SNI-Multi, SNI-Set, SNI-Multi-MI, SNI-Multi-PermMI, SNI-Multi-RandW}`，覆盖 8 个纯数值数据集 × 4 个 $K \in \{5, 10, 20, 30\}$ × 5×10 折（50 折）。
3. **方法学门禁结果**：
   - **PermMI 零退化**：全部 8 个数据集 × 50 折均落入 `sampled_20_unique`（`PermMI_UniqueWeightVectors = 20.0`，`AllEqualDeg = 0%`，`Exhaustive = 0%`，`SamplingCapped = 0%`），32 项 `perm_attribution_status` 全部为 **`consistent`**（`0` 项 `inconclusive`）；
   - **零回退与空壳审计**：全基准 `EmptyShell% = 0.00%`、`ZeroWeightShellFallback% = 0.00%`、`AllZeroMIFold% = 0.0%`；
   - **逐类 `k_effective` 与稀有类局部性审计**：全基准 `k_clamped_fold_pct = 0.0%`（$k_{\text{MI}}=3$ 与 $5$ 均未触发内部截断）；`glass`（最小训练类 7 样本，$k_{\text{MI}}/n_{\min} = 42.86\%$）准确触发 `rare_class_locality_warning = True`，且其首折 5 组抖动种子微扰检验 `Spearman = 0.9100 (min=0.8333)`（对比 `iris = 1.0000`）；
   - **敏感性一致率（$k_{\text{MI}}=5$ vs $k_{\text{MI}}=3$）**：Accuracy **93.8% (30/32)**、Macro-F1 **96.9% (31/32)**、Brier **96.9% (31/32)**、Log-Loss **100.0% (32/32)**。

---

## 二、特征级 MI 稳定性与权重集中度（`k_MI = 3`, 50 折）

| Dataset | $d_{\text{eff}}$ | Spearman (min) | Kendall | Top50J | Top25J | ENF (ENF/$d$) | MaxW | ZeroW% | $H_{\text{norm}}$ | Gini | $k_3$ vs $k_5$ | Warn |
| :--- | ---: | :---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `iris` | 4 | 0.902 (0.80) | 0.837 | 1.000 | — | 3.3 (0.82) | 0.365 | 0.0 | 0.914 | 0.247 | 0.972 | no |
| `wine` | 13 | 0.966 (0.89) | 0.885 | 1.000 | — | 10.4 (0.80) | 0.141 | 0.2 | 0.946 | 0.282 | 0.980 | no |
| `breast_cancer` | 30 | 0.982 (0.95) | 0.907 | 1.000 | 0.825 | 19.3 (0.64) | 0.073 | 2.7 | 0.908 | 0.421 | 0.991 | no |
| `ionosphere` | 33 | 0.829 (0.65) | 0.646 | 0.712 | 0.630 | 31.6 (0.96) | 0.044 | 0.0 | 0.994 | 0.118 | 0.904 | no |
| `sonar` | 60 | 0.567 (0.30) | 0.428 | 0.534 | 0.407 | 28.1 (0.47) | 0.077 | 25.9 | 0.858 | 0.560 | 0.712 | no |
| `glass` | 9 | 0.854 (0.48) | 0.728 | 0.749 | — | 7.6 (0.85) | 0.169 | 0.7 | 0.946 | 0.230 | 0.887 | **YES** |
| `vehicle` | 18 | 0.944 (0.85) | 0.830 | 0.780 | — | 13.7 (0.76) | 0.109 | 0.4 | 0.943 | 0.315 | 0.969 | no |
| `pima` | 8 | 0.796 (0.17) | 0.674 | 0.696 | — | 4.7 (0.59) | 0.332 | 11.5 | 0.811 | 0.455 | 0.886 | no |

---

## 三、核心统计检验结果（4 独立 Holm 族 $m=32/32/32/96$ + 参考 `p_holm_all192`）

### 1. 主确认指标（Accuracy）与支持指标（Macro-F1）
- 在 `F2-Primary-vs-Multi (m=32)`、`F2-Dependency-vs-PermMI (m=32)` 与 `F2-Control-vs-RandW (m=32)` 三个核心族上，**Accuracy 与 Macro-F1 均为 0 项 Holm 显著（且 0 项 `p_raw < 0.05`）**；
- `F2-Aux-vs-External (m=96)` 出现 Accuracy 12 项、Macro-F1 14 项 Holm 显著改善（0 项退化），均继承自冻结基底 `SNI-Multi` 在 `ionosphere / glass / sonar` 上对 `kNN / DW-kNN / SNI-Set` 的几何优势，不能归功于 MI 加权；
- 辅助跨数据集 Friedman-Holm（`n_ds=8`）：全部 4 个 $K$ 的 Iman-Davenport 均不显著（$p \in [0.1336, 0.5152]$）；`SNI-Multi` 平均秩（`2.81 / 2.88 / 2.88 / 2.62`）在各 $K$ 均优于或并列优于 `SNI-Multi-MI`（`3.94 / 3.25 / 2.88 / 2.81`）。

**代表 Accuracy 表现与 PermMI 经验分布位置快照（$K=10 / 20 / 30$）**：
- `sonar` ($d=60$)：`vs Multi` `+2.07% / +2.60% / +2.55%`，`vs PermMI` `+1.89% / +2.18% / +3.26%`（`OOFBeat=100%, Z=+4.23 / +4.46 / +7.43`，全核心三族最小 `p_raw = 0.0746`）；
- `wine` ($d=13$)：`vs Multi` `-0.05% / +0.28% / +0.06%`，`vs PermMI` `+0.34% / +0.75% / +0.84%`（$K=20,30$ `OOFBeat=100%, Z=+3.30 / +3.62`）；
- `vehicle` ($d=18$)：全 $K$ `vs Multi` `-0.61% ~ -1.12%`，且**全面劣于同分布随机置换 `PermMI`**（`-0.56% ~ -1.11%`，全 $K$ `OOFBeat=0.0%, Z=-3.93 ~ -5.55`）；
- `pima` ($d=8$)：全 $K$ `vs Multi` `-0.77% ~ -1.76%`（`ESS` 从 `6.61` 压缩至 `5.07`），但 `vs PermMI` 仅 `+0.00% ~ +0.07%`（`Z ≈ 0`）。

### 2. 概率校准指标（Brier Score & Log-Loss，越小越好）——显著双向分化

| 指标 | 独立检验族 ($m=32$) | Holm 显著改善（$p_{\text{Holm}}<0.05$） | Holm 显著退化（$p_{\text{Holm}}<0.05$） |
| :--- | :--- | :--- | :--- |
| **Brier** | `F2-Primary-vs-Multi` | **2 项**：`ionosphere K=30` (`-0.0027, pH=0.0180`)、`sonar K=30` (`-0.0197, pH=0.0464`) | **5 项**：**`vehicle` 全部 4 个 $K$**（`K=10: +0.0164, pH=0.0002, pH192=0.0011`；`K=30/20/5: pH=0.0051/0.0058/0.0111`）及 **`pima K=30`**（`+0.0214, pH=0.0488`） |
| **Brier** | `F2-Dependency-vs-PermMI` | **3 项**：`ionosphere K=30` (`pH=0.0069, pH192=0.0328, Z=-10.85`)、`sonar K=30` (`pH=0.0122, Z=-14.02`)、`ionosphere K=20` (`pH=0.0355`) | **1 项**：**`vehicle K=10`**（`+0.0111, pH=0.0434, Pct=0%, Z=+10.55`；其余 $K$ 均 `p_raw<=0.012, Z>+10.5`） |
| **Brier** | `F2-Control-vs-RandW` | **2 项**：`ionosphere K=30` (`pH=0.0305`)、`sonar K=30` (`pH=0.0307`) | **0 项**（`vehicle K=10` 临界 `pH=0.0530`） |
| **Log-Loss** | `F2-Primary-vs-Multi` | **2 项**：`sonar K=30` (`-0.0238, pH=0.0260`)、`ionosphere K=30` (`-0.0042, pH=0.0308`) | **2 项**：`vehicle K=10` (`+0.0310, pH=0.0079, pH192=0.0422`)、`vehicle K=20` (`+0.0308, pH=0.0117`) |
| **Log-Loss** | `F2-Dependency-vs-PermMI` | **2 项**：`sonar K=30` (`-0.0281, pH=0.0093, pH192=0.0487, Z=-14.41`)、`ionosphere K=30` (`-0.0047, pH=0.0225, Z=-9.01`) | **0 项** |
| **Log-Loss** | `F2-Control-vs-RandW` | **1 项**：`sonar K=30` (`-0.0248, pH=0.0173, Z=-21.44`) | **0 项** |

---

## 四、三类机制诊断、客观裁决与下一步衔接

1. **高维稀疏含噪场景（`sonar`, `ionosphere`）——特征–权重对应确有正向价值**：`sonar`（25.9% 零权噪声维）在 $K=30$ 的 Brier 与 Log-Loss 上相对 `Multi / PermMI / RandW` 三族全部 Holm 显著改善，且 Accuracy 名义提升 `+2.07% ~ +2.60%`（`Fix%` 约 `Break%` 两倍），说明压制噪声维在原生槽位投票通道中可行。
2. **强共线几何冗余场景（`vehicle`）——边缘 MI 系统性反噬反例**：`vehicle` 虽具极高跨折 MI 稳定性（`Spear=0.944`），却在全部 4 个 $K$ 上出现 Brier 相对 `SNI-Multi` 显著退化，甚至在 `K=10` 的 Brier 上显著输给随机置换 `PermMI`（`pH=0.0434, Z=+10.55`），Accuracy 亦全面负向（`Pct=0%, Z=-3.93 ~ -5.55`）。根因在于边缘互信息 $I(X_a; Y)$ 无法识别特征间共线冗余，将高权重重复叠加到同一簇高度相关的几何轮廓特征上，压低了条件互补特征权重。
3. **高集中低维场景（`pima`）——ESS 压缩引发方差惩罚**：`pima` 单特征权重高达 `0.332`（`Glucose`），压缩有效投票样本量（`ESS: 6.61 → 5.07`），导致相对 `SNI-Multi` 退化（`K=30` Brier `pH=0.0488`），但相对同权重分布的 `PermMI` 几乎无差（`Z≈0`），清晰剥离出权重集中度方差副作用。
4. **客观裁决与归档定位**：
   - 按 v0.3 Final 第五节严格规则，因 `Log-Loss` 在 `F2-Dependency-vs-PermMI` 上 `HolmImp=2, HolmDeg=0`（all `consistent`），脚本自动裁决为 **`DIRECTIONAL_OR_CALIBRATION_SIGNAL`**；
   - **完整科学口径（禁止过度宣称）**：边缘 MI 线性原生槽位加权未在主确认指标 Accuracy 上提供统计显著增益，且在概率校准上呈显著双向结构分化，**不作为通用默认模块**，客观归档为边缘特征依赖基线参照；上述“高维降噪有效 vs 共线冗余反噬”的清晰证据链，直接衔接下一步 **Step 2.2B-1B（CMI 条件互信息）** 与 **Step 2.2B-2（mRMR 去冗余）**。