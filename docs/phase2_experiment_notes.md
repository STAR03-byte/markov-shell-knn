# 阶段二实验记录与迭代分析笔记（Phase 2）

> **GitHub 仓库**：`STAR03-byte/markov-shell-knn`  
> **阶段一封存标签**：`v1.0-phase1-reproduction`（`src/sni/` 永久只读封存，严禁修改）  
> **协议文档**：`docs/phase2_protocol_v2.1.md`  
> **研究原则**：实验驱动、小步消融、不预设最终公式、不因单次准确率偶然上升就保留模块、严格零数据泄漏、严格区分几何局部性与概率图马尔科夫性质。

---

## Step 2.1：双轨基准评测台与 5×10 折基线实验（2026-12-04 完成）

### 1. 工程隔离、协议测试与 SHA-256 固化验收
- **代码隔离**：`git status --short src/sni/` 为空，确认阶段一代码零修改。
- **自动化测试**：`pytest -v` 全部 **16 项通过（`16 passed in 1.58s`）**（阶段一 9 项 + 阶段二协议 7 项，验证折内零泄漏填补/零方差剔除、SHA-256 防篡改、索引级壳计数、变维逐样本壳恒等式、DW-kNN 零距保护、Nadeau & Bengio 50 折校正系数 `0.27`）。
- **9 个日常数据集与 5×10 折分层划分（`seed=2026`）SHA-256 双重校验通过**：

| 数据集 Key | 形状 | 类别数 | 静态 NaN | MinFoldCls | Data SHA-256 (前12位) | Split SHA-256 (前12位) | 属性分组标记 |
| :--- | :---: | :-: | :-: | :-: | :---: | :---: | :--- |
| `iris` | 150×4 | 3 | 0 | 10 | `3016a2717ce4` | `faa51378ca0f` | `pure_continuous` |
| `wine` | 178×13 | 3 | 0 | 9 | `adc597add63e` | `0ca9efb5627f` | `pure_continuous` |
| `breast_cancer` | 569×30 | 2 | 0 | 42 | `2402285ebb21` | `fb3366025308` | `pure_continuous` |
| `ionosphere` | 351×34 | 2 | 0 | 25 | `c40be8815c2a` | `50e6238139b9` | `pure_continuous_with_constant_col`（全部 50 折稳定剔除列 `[1]`，`d_eff=33`） |
| `sonar` | 208×60 | 2 | 0 | 19 | `3faf40e7909e` | `a9736f9349d2` | `pure_continuous` |
| `glass` | 214×9 | 6 | 0 | 1 | `6f577cb68840` | `315c3edc905c` | `pure_continuous_multiclass_imbalanced`（每折全 6 类覆盖） |
| `vehicle` | 846×18 | 4 | 0 | 39 | `50a29adddc28` | `6c5991c88535` | `pure_numeric_multiclass` |
| `pima` | 768×8 | 2 | 652 | 53 | `f309626a8aa8` | `9c461c9a7413` | `pure_numeric_with_zero_as_missing`（折内训练中位数填补） |
| `heart` | 270×13 | 2 | 0 | 24 | `6d37433ee28c` | `bcd92b2727f8` | `mixed_attribute`（单独报告） |

---

### 2. Track B（现代公平分类评测主线：`minmax_01 + euclidean`，10 次重复 OOF 均值）

#### （1）8 个纯数值/连续数据集（Accuracy %）
| 数据集 ($d_{\text{eff}}$) | $K$ | kNN | DW-kNN | SNI-Multi | SNI-Set | 壳诊断 (`|S_u| / |S_s| / Miss%`) |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: |
| **Iris** (4) | 5 / 10 / 20 / 30 | **96.13** / **95.87** / **95.80** / 95.87 | 95.87 / 95.80 / 95.73 / **96.00** | 94.13 / 94.73 / 94.53 / 94.27 | 95.27 / 95.00 / 94.33 / 93.93 | `2.98→3.38` / `7.53→7.92` / `5.88%→0.97%` |
| **Wine** (13) | 5 / 10 / 20 / 30 | 96.12 / **97.08** / **97.36** / 96.85 | 96.24 / 96.29 / 97.30 / 96.85 | **97.25** / 96.69 / 97.02 / 96.85 | 96.12 / **97.08** / 97.30 / 96.69 | `4.97→14.60` / `22.92→25.53` / `11.85%→1.80%` |
| **Breast Cancer** (30) | 5 / 10 / 20 / 30 | 96.78 / 96.68 / 96.01 / 95.54 | 96.78 / 97.19 / 96.45 / 95.96 | **96.87** / **97.33** / **97.08** / **96.73** | 96.78 / 96.70 / 96.17 / 95.78 | `5.00→24.85` / `52.80→59.16` / `12.01%→1.40%` |
| **Ionosphere** (33) | 5 / 10 / 20 / 30 | 84.84 / 83.11 / 79.43 / 75.95 | 85.07 / 84.33 / 82.42 / 78.95 | **89.09** / **89.26** / **89.03** / **89.40** | 83.90 / 83.50 / 81.65 / 81.74 | `4.82→20.61` / `54.86→62.91` / `16.88%→4.68%` |
| **Sonar** (60) | 5 / 10 / 20 / 30 | 80.87 / 70.34 / 70.14 / 69.42 | 82.12 / 75.87 / 72.88 / 73.32 | **83.12** / **77.55** / **74.47** / **75.14** | 80.87 / 70.34 / 70.05 / 70.34 | `5.00→29.13` / `101.50→117.02` / `15.42%→2.48%` |
| **Glass** (9, 6 类) | 5 / 10 / 20 / 30 | 66.21 / 62.52 / 62.43 / 60.70 | **71.07** / 67.85 / 65.79 / 63.88 | 70.93 / **72.24** / **74.81** / **75.37** | 67.15 / 66.92 / 69.58 / 69.25 | `4.50→9.60` / `16.11→17.60` / `10.50%→2.22%` |
| **Vehicle** (18, 4 类) | 5 / 10 / 20 / 30 | 70.11 / 68.40 / 67.52 / 65.95 | 70.85 / 69.27 / 68.49 / 67.06 | **70.97** / **70.66** / **70.34** / **69.63** | 70.40 / 69.43 / 68.90 / 67.72 | `4.89→11.74` / `33.80→35.81` / `6.12%→0.52%` |
| **Pima** (8, 零缺失) | 5 / 10 / 20 / 30 | 74.90 / 74.75 / **76.26** / **76.54** | **74.93** / 75.21 / 76.24 / 76.38 | 72.68 / 73.75 / 74.32 / 74.84 | 74.74 / **75.22** / 75.69 / 75.91 | `4.63→8.70` / `14.78→15.85` / `7.60%→0.96%` |

#### （2）混合属性数据集单独报告：`Heart (Statlog)`（数值编码实验性欧氏处理，13 维含 8 个离散/二元/有序特征）
| $K$ | kNN (Acc / LogLoss) | DW-kNN (Acc / LogLoss) | SNI-Multi (Acc / LogLoss) | SNI-Set (Acc / LogLoss) | 壳诊断 (`|S_u| / |S_s| / Miss%`) |
| :-: | :---: | :---: | :---: | :---: | :---: |
| 5 | **80.26%** / 0.9602 | 80.11% / **0.9582** | 75.52% / 1.0805 | 79.81% / 0.9971 | `4.39 / 24.45 / 5.94%` |
| 10 | **81.19%** / 0.5605 | 80.96% / **0.5567** | 75.63% / 0.7879 | 80.85% / 0.7001 | `6.15 / 25.21 / 3.02%` |
| 20 | **82.70%** / 0.4265 | 82.22% / **0.4210** | 75.81% / 0.6683 | 82.22% / 0.5794 | `7.22 / 25.66 / 1.31%` |
| 30 | **83.48%** / 0.4195 | 83.00% / **0.4133** | 75.89% / 0.6499 | 80.30% / 0.5763 | `7.38 / 25.78 / 0.83%` |

#### （3）Track A（原论文参数设定对照线：`paper_zscore_range + centered_euclidean`，非缺失值插值复现）
- `centered_euclidean` 显著削弱了 `kNN` 在 `Iris` (`85.7~87.5%`)、`Breast Cancer` (`90.2~93.6%`)、`Ionosphere` (`68.1~82.8%`) 上的表现；但在 `Pima` 与 `Heart` 上，`SNI-Multi` 依然全面落后于去重版 `SNI-Set`（`Heart` 同样卡死在 `75.4% ~ 75.8%`），印证双轨隔离的必要性。

---

### 3. Step 2.1 四大实证诊断（客观事实，直接指导 Step 2.2–2.4）
1. **裸重复计票（`SNI-Multi`）的两极分化与 `diff == 0` 垄断效应**：在高维连续与多类不平衡数据（`Breast Cancer`、`Ionosphere`、`Sonar`、`Glass`、`Vehicle`）上重数加权带来显著优势；但在低维噪声重叠数据（`Iris`、`Pima`）上反而不如 `SNI-Set` / `kNN`；在含 8 个离散特征的 `Heart` 上更暴跌 `-4.7% ~ -7.6%` 且随 $K$ 变化纹丝不动，推测因大量 `diff == 0` 精确重合导致 1-NN 垄断双槽退化为高方差近似 1-NN。
2. **高维连续数据中去重壳膨胀与大 $K$ 退化**：在 `Sonar` (60 维)、`Breast Cancer` (30 维)、`Ionosphere` (33 维) 中因 $2d_{\text{eff}} \gg K$，几乎全部候选点进入 `S_uniq`（`Sonar` $K=30$ 时 `|S_u| = 29.13`），`SNI-Set` 退化为 `kNN`；且 `Sonar` 上 `SNI-Multi` 随 $K=5\to 20$ 仍下跌 `-8.65%`。
3. **中高维小 $K$ 下的单侧边界缺失显著**：$K=5$ 时，`Ionosphere` (`16.88%`)、`Sonar` (`15.42%`)、`Breast Cancer` (`12.01%`)、`Wine` (`11.85%`)、`Glass` (`10.50%`) 单侧缺失率均超 10%。
4. **未平滑小壳导致的后验概率过度自信（`Log-Loss` 劣势）**：在 `Iris`、`Glass`、`Pima`、`Heart` 上，由于唯一壳点数 `|S_u|` 较小且未平滑，易输出精确 `0` 概率触发重罚（例如 `Glass` $K=20$ 时 `SNI-Multi` 准确率领先 `DW-kNN` `+9.02%`，但 `Log-Loss` 反差于 `DW-kNN`：`1.1297 vs 0.9913`）。

---

### 4. 下一步（Step 2.2 切入点）
- 先针对模块 C 开展严格的单变量原子消融：排查 `diff == 0` 槽位去偏、样本级距离衰减，以及严格区分并折内零泄漏对比 **MI / CMI / mRMR / IAMB 马尔科夫毯** 四类特征依赖方法。

---

## Step 2.2A 前置筹备、规范 v1.4 定稿与只读审计归档（2026-12-13）

- **仓库整理（commit `a6a947a`，已推送至 `origin/main`）**：阶段一脚本、测试与结果已收纳至 `experiments/phase1/`、`tests/phase1/`、`results/phase1/`，`docs/experiment_notes.md` 更名为 `docs/phase1_experiment_notes.md`；`src/sni/` 零改动，`pytest -v` 16/16 全绿。
- **规范定稿（v1.4 审阅通过）**：
  - 明确执行顺序：先跑 Step 2.2A-0（基于 Step 2.1 基线的 Heart 细粒度诊断），再跑 Step 2.2A-1（`SNI-DimCap` 独立消融 + Heart 对照诊断）；本阶段不叠加逆距离衰减，不提前进入 2.2A-2 或 2.2B（MI/CMI/mRMR/IAMB）。
  - 容差测试拆分为正容差 7 点数学测试、零容差 3 点数学测试与 Step 2.1 基线一致性测试（仅在 `tol_exp = tol_base` 时比对）；空壳票权占比严格记 `NaN` 且逐样本计算后汇总。
  - 主确认性指标锁定 `Accuracy`，主比较 `SNI-DimCap vs SNI-Multi` 区分 F2-Primary（8 纯数值 × 4 K，$m=32$）与 F3-Primary（Heart × 4 K，$m=4$），跨场景联合结论合并 36 项做 Holm 校正；辅助比较合并校正（$m=96/12$）；多数据集事后检验标注为基于正态近似的 Bonferroni-Dunn 型控制算法比较（辅助低功效分析）。
- **只读基线核查与 9 数据集 50 折微差带审计（门禁 PASS）**：
  - 核查 `src/msni/baselines.py::compute_shell_slots_by_index` 确认为严格零容差（`tol_base = 0.0`），锁定 `DEFAULT_SHELL_TOL = 0.0`；
  - 全部 9 个数据集 × 5×10 折 × $K=30$ 扫描结果：`0 < |diff| <= 1e-12` 全部为 **0**（最小正差 `5.000e-06`），容差对齐零冲突。

---

### Step 2.2A-0 与 Step 2.2A-1 完整实验归档（2026-12-13）

- **工程与门禁验收**：
  - 新增 `src/msni/dimcap.py`、`src/msni/heart_diagnostics.py`、`src/msni/stats.py`（增量扩展），以及 `tests/phase2/test_step2_2a_dimcap.py`（12 项确定性单元测试）与 `tests/phase2/test_step2_2a_integration.py`（2 项真实数据集成与基线一致性门禁）；
  - 全量 `pytest -v` **30/30 通过**；`src/sni/` 与 Step 2.1 既有基线文件保持零改动。
- **Step 2.2A-0（Heart 细粒度基线诊断）核心发现**：
  - `SNI-Multi` 与 `1-NN` 预测一致率高达 **99.48% ~ 99.78%**，错误样本 Jaccard 重合率 **97.98% ~ 99.09%**；
  - 8 个离散特征双槽命中率达 **97.36% ($K=5$) → 99.90% ($K=30$)**（3 个二元特征近 100%），5 个连续特征双槽命中率为 **20.42% → 52.70%**；
  - `SNI-Multi` 在非空壳样本（`EmptyShell% = 0.00%`）上的逐样本最大票权均值达 **69.57% → 59.95%**，单点票权 **>50%** 的样本比例达 **97.63% → 85.44%**，最高票点包含 `1-NN` 的比例高达 **99.96±0.12%**，但唯一壳本身包含多类有效信息（`SNI-Set` 在相同唯一壳上 $K=20$ 达 **82.22%**）。
- **Step 2.2A-1（`SNI-DimCap` 独立消融，9 数据集 × 4 $K$ × 5×10 折）三维度结论与裁决**：
  1. **性能有效性**：主确认性指标 `Accuracy` 在 **F2-Primary（$m=32$）** 与 **F3-Primary（$m=4$）** 下全部 $p_{\text{Holm}} = 1.0000$（Heart 仅 $+0.22\% \sim +0.48\%$，纯数值上未观察到统计显著退化）；次要指标中 `Heart` 的 `Brier`（$-0.0215 \sim -0.0287, p_{\text{Holm}} \le 0.004$）与 `Log-Loss`（$-0.0318 \sim -0.0428, p_{\text{Holm}} \le 0.002$）显著改善，但 `Ionosphere` 的 `Brier` 与 `Log-Loss` 显著退化（$p_{\text{Holm}} \le 0.004$）。
  2. **机制有效性**：`SNI-DimCap` 按预期将 Heart 总票数由 `24.5~25.8` 降至 `15.2~15.6`，并将单点票权 `>50%` 比例由 `92.7%` 降至 `63.3%`（$K=10$）；但由于跨维平局仍使 `1-NN` 独占 `99.96%` 样本的最高票且中位票权仍超 `53%`，硬预测变动率仅 `1.11% ~ 1.41%`。
  3. **裁决与下一步**：当前实验未能提供足够证据支持 `SNI-DimCap` 改善分类性能，**客观淘汰 `SNI-DimCap` 作为通用分类改进模块**（不据此严格证伪双槽因果假设，完整保留机制诊断数据），按计划独立进入 **Step 2.2A-2（样本级逆距离衰减独立消融）**。

---

### Step 2.2A-2 样本级逆距离衰减（`*-Dist`）独立消融实验归档（2026-12-13）

- **工程与门禁验收**：
  - 冻结规范文档：`docs/step2_2a2_spec_v1.3_final.md`（三轮审阅通过，已同步双端留档）；
  - 新增模块与脚本：`src/msni/distance_decay.py`、`tests/phase2/test_step2_2a2_distance_decay.py`（10 项测试 D1–D10）、`experiments/phase2/run_step2_2a2_distance_decay.py`；
  - 全量 `pytest -v` **40/40 通过**；`src/sni/` 与 `src/msni/baselines.py` 保持零改动；全量 9 数据集 × 4 $K$ × 5×10 折实验耗时 `59.04s`，7 张结果 CSV 与 `run_meta.json` 已落盘至 `results/phase2/step2_2a2_distance_decay/`，并自动记入 `docs/auto_run_log.md`。
- **完整实证结论（F2 与 F3 完整报告）**：
  1. **主确认性指标 `Accuracy`**：在 `F2-Confirmatory-2Var`（$m=64$，纯数值）、`F3-Confirmatory-2Var`（$m=8$，Heart）及跨场景联合 `F2+F3-Combined-2Var`（$m=72$）下均未通过 Holm 校正（`min p_Holm = 0.27`；`Sonar` 上 `SNI-Set-Dist` $K=10$ `+5.53%`, `SNI-Multi-Dist` $K=20$ `+5.63%` 仅名义改善；`Heart` 上 `SNI-Multi-Dist` 仍卡在 `75.48% ~ 75.52%`）。
  2. **概率校准（支持性指标）**：`SNI-Set-Dist` 在 `Wine`、`Breast Cancer`、`Ionosphere`、`Sonar`、`Glass`（$K=30$ `dLogLoss=-0.0799, p_72<0.001`）与 `Vehicle` 上极显著改善 `Brier` 与 `Log-Loss`（$p_{72} \le 0.03$），且不损害 `Pima`/`Heart`；`SNI-Multi-Dist` 则在 `Pima` 与 `Heart` 上显著恶化校准（$p_{72} \le 0.03$）。
  3. **机制诊断**：全部数据集平均壳距离严格收缩（$\bar{d}_{w^{(1)}} \le \bar{d}_{w^{(0)}}$）；`SNI-Multi-Dist` 在连续数据上存在 `0.6% ~ 20.2%` 样本 $\text{ESS}_1 > \text{ESS}_0$ 反向增加，但在 `Heart` 上因 `1-NN` 兼有最高重数与最近距离导致最大票权均值升至 `72.9%`（双重放大“马太效应”）。
- **客观裁决与下一步**：当前实验未能提供足够证据支持单独引入样本级逆距离衰减改善主分类准确率，不将其固化为通用默认分类基底；完整保留校准与机制发现，原计划进入 Step 2.2B（后经师兄讨论优先插队开展独立原型探索 Step 2.2C-Proto）。

---

## Step 2.2C-Proto：链式逐维过滤独立探索原型与归档（2026-12-20 完成）

- **冻结规范与报告**：`docs/step2_2c_proto_spec_v0.4.md`、`docs/step2_2c_proto_report_2026-12-20.md`（云端同步：`12_Step2.2C-Proto链式逐维过滤原型实验结果与归档（2026-12-20）.md`）。
- **工程与门禁验收**：
  - 新增 `src/msni/chained_filter.py`、`tests/phase2/test_step2_2c_chained_proto.py`（11 项门禁测试，含标量-向量化 100% 一致性校验）、`experiments/phase2/run_step2_2c_chained_proto.py`；
  - 全量 `pytest -v` **51/51 通过**；`src/sni/` 与 Step 2.1 冻结模块零改动；9 组 `SHA-256` 派生子种子（`base_seed=2026`）无碰撞校验通过；
  - 运行环境 `Python 3.12.3 / NumPy 2.5.5`，全量耗时 `465.61s`；6 张 CSV 与 `run_meta.json` 落盘于 `results/phase2/step2_2c_chained_proto/`，已自动记入 `docs/auto_run_log.md`。
- **核心实证结论（F2 8 纯数值数据集，2,352 项配对比较）**：
  1. **Chained vs. SizeMatched-kNN（按重复配对 $\Delta_r$）**：全网格仅 **229 / 2,352（9.74%）** 胜出，**2,114 / 2,352（89.88%）** 落败；6 个变体在 `Accuracy`（`-2.22% ~ -3.11%`）、`Macro-F1`（`-2.55% ~ -3.27%`）、`Brier`（`+0.0343 ~ +0.0446`）与 `Log-Loss`（`+0.1346 ~ +0.2225`）上一致劣于等规模 `Top_m(S_0)`；60 维 `sonar` 0/294 全败（均值 `-8.31%`）。
  2. **结构动力学与顺序敏感性**：`fixed_half` 平均仅执行 `2.29` 维即提前停机（`98.21%`），跨 7 组无序排列平均翻转率 `14.21% ~ 14.65%`；`dim_adaptive` 走完全维但伴随 `38.83%` 向上取整平台步与 `78.66%` 的 `UniMissStep%`，平均翻转率仍达 `9.29% ~ 9.92%`，全部 8 个数据集样本级 `Jaccard_Min = 0.0000`。
- **Heart 低成本边界观察（单配置：`K=20, k_min=5, nearest_1d, tie_cut, fixed_half, orig`，独立表）**：
  - `Acc = 80.30±0.74%`，`Agree1NN = 82.04±1.64%`，与等规模 `SizeMatched-kNN`（`80.26±1.13%`）配对差值 `+0.04±1.28%`，落后于 `kNN(K=20)=82.70%` 与 `SNI-Set(K=20)=82.22%`；仅记为适用边界事实，不与 F2 混合统计，不投入额外工程调优。
- **客观裁决与下一步**：正式归档无监督链式逐维过滤，不将其晋升为确认性主线模块；下一步正式切入 **Step 2.2B（纯数值 F2 核心的折内零泄漏特征依赖独立消融：`MI → CMI → mRMR → IAMB`）**。

---

## Step 2.2B-1A：边缘互信息（MI）稳定性与原生槽位加权 SNI 独立消融（2026-12-21 完成）

- **冻结规范与报告**：`docs/step2_2b1a_mi_spec_v0.3_final.md`、`docs/step2_2b1a_mi_report_2026-12-21.md`（云端同步：`13_Step2.2B-1A规范最终冻结版v0.3（2026-12-21）.md`、`14_Step2.2B-1A实验结果与客观裁决归档（2026-12-21）.md`）。
- **工程与门禁验收**：
  - 新增 `src/msni/feature_mi.py`、`tests/phase2/test_step2_2b1a_mi.py`（9 项门禁测试）、`experiments/phase2/run_step2_2b1a_mi.py` 与只读全景审计脚本 `experiments/phase2/summarize_step2_2b1a_mi.py`；
  - 全量 `pytest -v` **60/60 通过**；`src/sni/` 与 Step 2.1 冻结模块零改动；`Heart (Statlog)` 严格排除不运行；
  - 运行环境 `Python 3.12.3 / NumPy 2.5.5 / SciPy 1.18.1 / scikit-learn 1.9.1`，总耗时 `241.37s`；10/10 规范产物落盘于 `results/phase2/step2_2b1a_mi/`，已自动记入 `docs/auto_run_log.md`。
  - 方法学审计：8 数据集 × 50 折 `PermMI` 全部为 `sampled_20_unique`（`U=20.0, Deg=0%, Exh=0%, Cap=0%`），32 项 `perm_attribution_status` 全为 `consistent`；全基准 `EmptyShell% = 0.00%`、`ZeroWeightShellFallback% = 0.00%`、`k_clamped_fold_pct = 0.0%`；`glass`（`min_cls=7, k/n=42.86%`）准确触发 `rare_class_locality_warning=True`（首折 5 种子微扰 `Spear=0.9100`）；`k_MI=5 vs 3` 方向一致率达 `93.8% ~ 100.0%`。
- **核心实证结论（F2 8 纯数值数据集，4 独立 Holm 族 $m=32/32/32/96$ + `p_holm_all192`）**：
  1. **主确认指标 `Accuracy` 与 `Macro-F1`**：在 `vs SNI-Multi / PermMI / RandW` 三个核心族（各 $m=32$）上均为 **0 项 Holm 显著（且 0 项 `p_raw < 0.05`）**；辅助 Friedman-Holm 不显著（$p \in [0.134, 0.515]$），`SNI-Multi` 平均秩仍为最优/并列最优。
  2. **概率校准（`Brier` & `Log-Loss`）呈显著双向结构分化**：
     - **高维含噪改善（`sonar`, `ionosphere`）**：`sonar K=30` 与 `ionosphere K=30` 的 `Brier` 相对 `Multi / PermMI / RandW` 三族全部 Holm 显著改善（`pH <= 0.046`，`ionosphere K=30 vs PermMI` 过 `pH192=0.0328`）；`Log-Loss` 在 `sonar K=30`（三族全过，`vs PermMI` 过 `pH192=0.0487`）与 `ionosphere K=30`（`vs Multi / PermMI`）亦 Holm 显著改善；`sonar` Accuracy 名义提升 `+2.07% ~ +2.60%`（`vs PermMI` `+1.89% ~ +3.26%, Pct=100%, Z=+4.23 ~ +7.43`）。
     - **强共线冗余反噬（`vehicle`）**：`vehicle` 虽 MI 排序极稳（`Spear=0.944`），但相对 `SNI-Multi` 在全部 4 个 $K$ 上 `Brier` Holm 显著退化（`pH=0.0002 ~ 0.0111`），`K=10/20` `Log-Loss` 显著退化，且 **`K=10` `Brier` 显著劣于同分布随机置换 `PermMI`**（`+0.0111, pH=0.0434, Pct=0%, Z=+10.55`），Accuracy 亦全面落后于 `PermMI`（`Pct=0%, Z=-3.93 ~ -5.55`），实证边缘 MI 将权重重复叠加至共线冗余团簇的缺陷。
     - **权重过集中方差惩罚（`pima`）**：`pima`（`MaxW=0.332, ENF/d=0.59`）相对 `SNI-Multi` 出现 Accuracy 下降 `-0.77% ~ -1.76%` 与 `K=30` `Brier` Holm 显著退化（`+0.0214, pH=0.0488`），但相对 `PermMI` 几乎无差（`Z≈0`），清晰归因为 `ESS` 压缩（`6.61 → 5.07`）带来的方差损失。
- **客观裁决与下一步**：脚本按规则由 `Log-Loss vs PermMI`（`2 Imp / 0 Deg`）触发 `DIRECTIONAL_OR_CALIBRATION_SIGNAL`，但基于 Accuracy 零显著与校准双向分化，**不将边缘 MI 线性加权作为通用默认模块**，客观归档为边缘特征依赖基线参照；下一步结合 GPT 联合复盘推进 **Step 2.2B-1B（CMI 条件互信息）** 与 **Step 2.2B-2（mRMR 去冗余）**。
---

## Step 2.2B-1B：CMI 估计器可行性与可靠性预实验归档（2026-12-26 完成）

* **冻结规范与报告**：`docs/step2_2b1b_cmi_pilot_spec_v0.7.md`、`docs/step2_2b1b_cmi_v0.7_implementation_notes.md`、`docs/step2_2b1b_cmi_pilot_report_2026-12-26.md`（云端同步：`18_Step2.2B-1B_CMI可行性预实验结果与客观裁决归档（2026-12-26）.md`）。
* **工程与门禁验收**：
  * 新增模块与脚本：`src/msni/feature_cmi.py`、`tests/phase2/test_step2_2b1b_cmi_pilot.py`、`experiments/phase2/run_step2_2b1b_cmi_pilot.py`、`experiments/phase2/summarize_step2_2b1b_cmi_pilot.py`；
  * 全量 `pytest -v` **78/78 passed, 0 warnings**（含 8/8 新增 CMI 门禁）；`src/sni/` 与 Step 2.1 冻结模块零改动；严守红线未接入 SNI 分类公式、未宣称发现马尔科夫毯；
  * 环境 `Python 3.12.3 / NumPy 2.5.5 / SciPy 1.18.1 / sklearn 1.9.1`，4 进程总耗时 `191.97s`，9/9 产物落盘于 `results/phase2/step2_2b1b_cmi_pilot/` 并已写入 `docs/auto_run_log.md`；全部 4 个真实数据集 E1 有效样本覆盖率 `100.0%`。
* **核心实证结论**：
  1. **合成真值（30 次独立重复，单侧精确配对符号检验 $H_1: P(D>0\mid D\neq 0)>0.5$ + Holm）**：S2-XOR Oracle（`m=5`）5/5 显著（全部 30/30 正向，$p_{\text{Holm}}=4.66\times 10^{-9}$，E1 `median_d=+0.34`）、S2-Linear（`m=9`）9/9 显著、S1 冗余坍缩（`m=7×8`）56/56 显著；证明估计器 E1 在低条件维下检出冗余、线性互补与非线性异或协同的能力可靠。
  2. **高维有限样本极限**：`ZFull`（$I(X_j;Y\mid X_{-j})$）在 S1 $d=60$ 信号近乎湮没（`+0.016/+0.017`），在 `breast_cancer`（$|Z|=29$）已全面失稳（`Spear=0.568, k3v5=0.685, EvtUH%=37.0%`）；在 `sonar`（$d=60, n_{\text{tr}}\approx 166$）上所有 CMI 方案稳定性均劣于 `Z0-MI`（`0.363~0.556` vs `0.650`），`Z2-TopCorr` 哨兵误入达 `39.0%`。
  3. **负参照淘汰**：`Z1-MinPair` 存在严重向下选择偏差（`breast_cancer` 59.7%、`sonar` 86.3% 归零，触发 90%/100% 跨界零并列，`SelRatio` 压至 `0.388/0.134`），属偏差伪通过；E2 粗分箱在 `iris` 跳箱 `40.7%~50.0%`（双分母差 2 倍），在 `BC/vehicle/sonar` 与 E1 排序 `Spearman` 仅 `0.415~0.581`。
  4. **深层机理——静态并行 CMI 的“对称互消效应”**：`Z2-TopCorr` 虽形式通过 `iris/BC/vehicle` 全部 4 项门禁，但静态并行计算 $I(A;Y\mid B)$ 与 $I(B;Y\mid A)$ 会使强共线主信号簇（如 `breast_cancer` 的 `worst radius/area/perimeter`、`vehicle` 的 `PR.AXIS_RECTANGULARITY/ELONGATEDNESS`）集体对称抵消、跌至垫底。
* **客观裁决与下一步**：
  * **正式收官归档 Step 2.2B-1B**：确认 E1（$k=5, |Z|\le 2$）在充足样本中低维下可靠，但不将静态并行 CMI 扩至全 8 数据集或直接转为 SNI 特征权重；
  * 研究线 B 下一步转向 **Step 2.2B-2（基于 E1 低维受控条件集的序贯马尔科夫毯发现 / IAMB 预研）**；同时研究线 A 并行启动已冻结的 **Step 2.4（原始 SNI 单侧壳缺失只读诊断）**。

---

## Step 2.4：原始 SNI 单侧壳缺失独立只读诊断归档（2026-12-27 完成）

* **冻结规范与报告**：`docs/step2_4_missing_side_diag_spec_v0.6.md`、`docs/step2_4_v0.6_implementation_notes.md`、`docs/step2_4_missing_side_diag_report_2026-12-27.md`（云端同步：`20_Step2.4_原始SNI单侧壳缺失只读诊断结果与客观裁决归档（2026-12-27）.md`）。
* **工程与门禁验收**：
  * 新增模块与脚本：`src/msni/missing_side_diag.py`、`tests/phase2/test_step2_4_missing_side_diag.py`、`experiments/phase2/run_step2_4_missing_side_diag.py`、`experiments/phase2/summarize_step2_4_missing_side_diag.py`；
  * 全量 `pytest -v` **85/85 passed, 0 warnings**（含 7/7 新增 Step 2.4 门禁）；`src/sni/` 与 Step 2.1 冻结模块零改动；严守纯只读红线，零 GG/RNG、零补壳算法；
  * 环境 `Python 3.12.3 / NumPy 2.5.5 / SciPy 1.18.1 / sklearn 1.9.1`，4 进程总耗时 `31.72s`，10/10 产物落盘于 `results/phase2/step2_4_missing_side_diag/` 并已写入 `docs/auto_run_log.md`；`TwoSidedMissDim%` 全程 `0.000000%`，$K=5$ 零分母率 `0.0%`。
* **核心实证结论**：
  1. **分布与结构分离**：$K=5$ 时 F2 `MissSide%` 为 `5.88% ~ 16.88%`，高维跨特征 `Gini` 极低（`sonar/wine 0.06`, `breast_cancer 0.09`），$K \to 20$ 骤降至 `0.83% ~ 6.44%`；边界堆积率 `r(bnd)` 与单侧缺失强负相关（`glass -0.92`, `iris -0.80`, `ionosphere -0.73`）；单侧缺失与小唯一壳完全正交（`sonar` 缺失 `15.42%` 但 `|S_uniq|=5.00, SmallShell%=0%`）。
  2. **观察性相对差值 DiD 检验（非因果，Nadeau & Bengio + Holm `m=32 / m=64`）**：全 F2 384 项主检验中额外 SNI 劣势 `p_raw < 0.05` 为 **0/384**，`Holm(32)` 与 `Holm(64)` 显著额外劣势均为 **0**；20 项 `Holm(32)` 显著单元格均位于 `ionosphere HasMiss_vs_NoMiss` 且方向相反（SNI 优势扩大）；独立 F3 `Heart`（`Holm m=4`）**0** 项显著。
  3. **混杂控制（偏 Spearman，$K=5$）**：控制 `dbar_K` 与 `(dbar_K, |S_uniq|)` 后，SNI-Multi 原始损失相关大幅衰减，相对损失 `(SNI-Multi - DW-kNN)` 在绝大多数数据集接近零或为负。
  4. **只读反事实探针（主推断：查询样本级聚类聚合，严格落实 $O_\tau=\varnothing$ 记 `NaN`）**：虽然 $K=5$ 下 `LocalOnlyMiss% = 91.8%~100%` 且 $O_{1.5}$ 可用率 `67.1%~96.1%`，但 **0/8** 个 F2 数据集的外围多数票匹配率达到占据侧水平（`sonar 80.9% vs 57.7%`, `glass 68.8% vs 51.8%`, `vehicle 73.1% vs 57.8%`, `wine 96.0% vs 79.4%`）；$K=20$ 与 F3 `Heart` 同样外围远距低纯度。
* **客观裁决与下一步**：
  * **明确落入「情形 C」**：未见额外相对劣势关联且外围候选远距低纯度，**正式纯诊断收官归档并关闭单侧外围补壳支线**；
  * 至此 **研究线 A（Step 2.3 + Step 2.4）全面收官**；下一步集中推进 **研究线 B · Step 2.2B-2（序贯马尔科夫毯 / IAMB）** 与 **Step 2.5 / 阶段三（概率校准平滑 + 代价敏感决策推理层）**。

---

## 核心选点突破：样本级壳选点验证（JointSNI vs LCC-Shell，2026-12-27 全量 9 数据集完成）

* **研究定位与扣题说明**：严格遵循导师“不做动态过程、不建状态转移矩阵，以马尔科夫‘只跟直亲节点相关’局部屏蔽思想指导选壳”的约束，将原始 SNI 高维失效的 1D 轴向屏蔽升级为多维样本空间局部凸包络屏蔽（云端已归档 `21_`、`22_`、`23_`）。
* **工程与门禁验收**：
  * 新增模块与脚本：`src/msni/shell_selection_pilot.py`、`tests/phase2/test_shell_selection_pilot.py`（6/6 通过，严格断言 `JointSNI(lam=0.0)` 与冻结 `SNI-Multi` 逐点一致，以及 `LCC-Shell` 2D 抛物面提升精确零外点屏蔽与坐标缩放不变性）、`experiments/phase2/run_shell_selection_pilot.py`、`experiments/phase2/run_shell_selection_full9.py`、`experiments/phase2/summarize_shell_selection_full9.py`；
  * `src/sni/` 与 Step 2.1 冻结模块绝对零改动；全量 9 数据集 × 50 折 × 4 K 耗时 `66.34s`，5/5 产物落盘于 `results/phase2/shell_selection_full9/` 并已自动记入 `docs/auto_run_log.md`。
* **核心实证突破（F2 8 纯数值数据集，Holm-Bonferroni m=32）**：
  1. **`LCC-W_g0.01` 首次同时打穿主指标 Accuracy、Brier 与反混杂对照**：
     * vs 原始冻结 `SNI-Multi`：Accuracy 均值 `+1.49%`，**Holm(32) 4 项显著改善 / 0 项退化**（`sonar K=20/30: +14.80% / +14.51%`, `vehicle K=20/30: +5.97% / +7.24%`）；Brier **5 项显著改善 / 0 项退化**；
     * vs 等规模欧氏反混杂对照 `SM-kNN-LCC`：Accuracy 均值 `+2.50%`，**Holm(32) 5 项显著改善 / 0 项退化**；Brier **7 项显著改善 / 0 项退化**；且在 8/8 数据集上 `LCC-Shell` 平均壳距离大于 `SM-kNN-LCC` 却大幅反超，铁证优势来自多方位凸包络直亲选点而非缩 K 混杂；
     * vs `DW-kNN`：Accuracy **7/0** 显著；vs `kNN`：Accuracy **8/1** 显著（唯一退化为 `pima K=20`）。
  2. **跨数据集 Friedman 检验首次显著过检**：`K=20/30` 下 Accuracy Friedman `p = 0.0226 / 0.0079`（`LCC-W_g0.01` 均位列 **第 1 平均秩 2.88 / 2.38**）；Brier `p = 0.0147 / 0.0030`（`LCC-W_g0.05` 均位列 **第 1 平均秩 2.75 / 2.75**）。
  3. **壳结构自适应压缩与大 K 鲁棒性**：`K=20` 时将中高维壳规模从 `10.9 ~ 19.9` 精准压缩至 `3.86 ~ 7.11` 个直亲顶点（`Jaccard vs Orig = 0.28 ~ 0.36`），6/8 数据集随 K 增大单调或稳定提升。
  4. **对比候选 B（`JointSNI`）与独立 F3 `Heart`**：`JointSNI(0.35)` 在 Accuracy 上 vs `SNI-Multi` 为 `0/0` Holm 显著，保留为轴向对照基线；`Heart` 上 `LCC-Set` 在全 4 个 K 将 `SNI-Multi` 拉升 `+3.4% ~ +5.6%`（`78.9% ~ 81.4%`）且全 K 胜过 `SM-kNN-LCC`。
* **诚实边界与下一步收口**：
  * 现存两处清晰边界：① 紧致小壳未平滑导致 `Log-Loss` 在多类/高噪集上偏高；② `pima`（高重叠）与 `heart`（离散主导）上裸权重 `w_j` 偏集中于 1-NN（`LCC-Set` 优于 `LCC-W`），`glass` 含 15.5% 精确零值特征原轴向匹配占优。
  * 下一步：验证「亚线性阻尼 $w_j^\beta$ + 贝叶斯先验概率平滑 $\alpha$」完成主算法正式定型，随即进入 **Step 2.5 / 阶段三（代价敏感 KNN 分类与推理）**。
