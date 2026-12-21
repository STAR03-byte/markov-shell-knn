# Step 2.2B-1A：基于边缘互信息（MI）的特征相关性分析与壳投票加权独立消融规范（v0.3 Final 定稿版）

- **文档版本**：v0.3 Final（第三轮终审定稿版，逐项落实 GPT 终审修订意见；**正式冻结，可进入编码与单元测试阶段**）
- **所属阶段**：阶段二 · 特征依赖消融主线 `Step 2.2B` 的独立第一子步（`B-1A: MI`）
- **核心任务**：验证训练折内估计的边缘互信息（MI），能否通过 **SNI 原生槽位特征加权** 改善壳投票质量，以及这种变化是否真正来自**特征与权重之间的正确对应关系**（而非权重稀疏化、集中化或方差增大副作用）。
- **前置归档状态**：
  - Phase 1 原始 SNI 复现（`v1.0-phase1-reproduction`）：永久只读封存；
  - Step 2.1 双轨基准评测台（`commit 650b0ae`）：永久只读封存；
  - Step 2.2A（Heart 基线诊断 / `SNI-DimCap` / `*-Dist` 逆距离衰减，40 tests）：已完成并归档；
  - Step 2.2C-Proto（无监督链式逐维过滤，51 tests，2,352 项配对比较）：正式止损归档为 `Completed — Exploratory Negative Result`（标签 `v2.2c-chained-proto-archived`）。
- **代码隔离红线**：`src/sni/` 与 Step 2.1 冻结模块（`datasets.py` / `splits.py` / `preprocessing.py` / `metrics.py` / `baselines.py`）绝对只读、零修改。

---

## 一、研究目标、独立闭环与严格理论边界

回到课题核心问题：**在保持 SNI 局部几何成壳机制完全冻结的前提下，利用训练折内估计的特征–类别统计依赖信息，能否有效识别并提升更有分类价值的壳邻居投票贡献？**

### 1. 三个研究层次与四阶段独立闭环

本规范严格区分不同信息论对象与算法层次，严禁概念混称或串联成默认叠加流程：

| 子阶段 | 数学/算法对象 | 核心问题 | 研究定位 |
| :--- | :---: | :--- | :--- |
| **`B-1A`（本规范）** | 边缘互信息 $I(X_a; Y)$ | 单个特征 $X_a$ 与类别 $Y$ 是否存在统计相关？ | **独立闭环**：估计稳定性 → 槽位投票投射 → 对照实验 → 统计裁决 |
| **`B-1B`（后续）** | 条件互信息 $I(X_a; Y \mid Z)$ | 给定低维条件变量 $Z$ 后，是否仍有额外增量信息？ | 待 `B-1A` 完成后单独定稿（不把 MI 默认当 CMI 输入） |
| **`B-2`（后续）** | mRMR 排序/选择 | 如何在相关性与特征冗余间权衡？ | 独立闭环（不提前写入本规范） |
| **`B-3`（后续）** | IAMB 马尔科夫毯发现 $\widehat{\mathrm{MB}}(Y)$ | 如何发现特征级马尔科夫毯并检验与 SNI 的结合？ | 独立闭环（注意特征级毯不等于样本级查询毯） |

### 2. 五项强制边界与克制声明

1. **概念命名红线**：$I(X_a; Y)$ 严格称为“**边缘互信息（MI）**”，绝不称为“马尔科夫毯权重”，也不与 CMI、mRMR 或 IAMB 混称。
2. **MI 的局部性理论边界**：边缘 MI 是**训练折层面的全局特征–类别统计依赖度量**，并不保证某高 MI 特征在**每一个具体查询样本 $x_q$ 的局部邻域内**都具有更高的判别价值（例如非线性异质决策边界区域）。因此，不能将全局特征权重先验等效为“局部最优权重”，必须由真实样本级壳投票消融验证。
3. **严格单变量隔离**：本阶段**不叠加** Step 2.2A 的 `DimCap` 或 `*-Dist` 逆距离衰减；**不改变**候选近邻集合 $S_0$、欧氏距离函数与逐维左右壳槽位选择；**不引入**自定义局部相似度核与距离 + 投票双通道。
4. **条件触发备选项暂缓**：有监督 MI 排序链式过滤极小规模对照（`iris / sonar / vehicle`，`orig` vs `MI-desc` vs `MI-asc`，配 `SizeMatched-kNN`）不纳入本规范；仅在 `B-1A` 完成后，若 MI 展现出明确分类价值再单独评估是否触发。
5. **不扩充权重平滑变体**：本轮保持唯一的零超参线性归一化，先诊断权重分布与 Kish ENF；仅当后续实验发现“权重过度集中且伴随性能退化”时，再单独设计平滑/阻尼实验。

---

## 二、实验范围与零泄漏协议

### 1. 数据集范围：严格 F2-only（8 个纯数值数据集，不运行 Heart）

严格复用 Step 2.1 冻结的数据文件、版本、`SHA-256` 校验清单及 `RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=2026)` 分层交叉验证划分（共 50 折）：

- **主评测数据集（F2 · 8 个纯数值数据集）**：`iris`、`wine`、`breast_cancer`、`ionosphere`（50 折恒剔除常量列 `[1]`，$d_{\text{eff}}=33$）、`sonar`、`glass`、`vehicle`、`pima`（折内训练中位数填补 652 个零缺失）。
- **明确排除 `Heart (Statlog)`**：本阶段**完全不运行 `Heart`**——`Heart` 不参与主实验、不参与主统计检验、不参与主结论。理由：当前 MI 估计器配置针对**连续特征与离散标签**，而 `Heart` 含有二元、名义与有序混合属性，强行按连续变量送入 kNN-MI 估计会引入无度量语义扰动；本阶段也不为 `Heart` 额外引入混合型 MI 估计体系。

### 2. 零数据泄漏强制流水线（逐折独立）

对每一折 $(r, f)$（全局折编号 $g \in \{0, \dots, 49\}$）：

1. 仅在训练折 $X_{\text{tr}}^{(g)}$ 上拟合冻结的 `FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)`，得到预处理后的 $(X_{\text{tr}}^{(g)}, X_{\text{te}}^{(g)})$ 与有效维数 $d_{\text{eff}}$；
2. **仅使用训练折预处理结果与训练标签 $(X_{\text{tr}}^{(g)}, y_{\text{tr}}^{(g)})$** 计算全部 $d_{\text{eff}}$ 个特征的边缘互信息向量 $\hat{I}^{(g)} = (\hat{I}_1^{(g)}, \dots, \hat{I}_{d_{\text{eff}}}^{(g)})$；
3. **严禁**在全数据集上预计算 MI，**严禁**测试折特征 $X_{\text{te}}^{(g)}$ 或测试标签 $y_{\text{te}}^{(g)}$ 参与 MI 估计、权重归一化或对照权重生成。

---

## 三、MI 估计方法、小类别样本量与逐类 `k_effective` 追溯

### 1. 连续特征–离散标签 MI 估计器（Ross kNN 混合估计器）

采用 Ross (2014) 连续–离散互信息估计器（调用固定环境下的 `sklearn.feature_selection.mutual_info_classif`）：

- **变量类型锁定**：显式传入 `discrete_features=False`（禁止隐式自动推断）。
- **内部预处理与随机抖动说明**：经核查 `scikit-learn` 内部实现（`_estimate_mi`），该估计器会先按列执行无均值中心化缩放，再向连续特征添加数量级为 $10^{-10} \cdot \max(1, \overline{|x|})$ 的高斯微扰以消除等值平局。因此：
  - 虽理论 MI 具单调变换不变性，但有限样本近邻估计仍受预处理与抖动种子影响，必须保持折内预处理与固定确定性 `random_state`；
  - 按 `(dataset_name, global_fold_id)` 经 `SHA-256` 派生唯一 32 位种子（禁用 Python 内置 `hash()`）：
    $$\mathrm{seed}_{\text{mi}}(ds, g) = \Big(2026 + \mathrm{int}\big(\mathrm{SHA256}(\text{"<ds>\_mi\_fold\_<g>"}.\mathrm{encode}(\text{"utf-8"})).\mathrm{hexdigest}()[:8],\; 16\big)\Big) \bmod 2^{32}$$
  - 在敏感性诊断中额外抽检不同抖动种子下的 MI 排名相关度（验证 $10^{-10}$ 微扰不会扭曲真实排序）。
- **非负截断与环境记录**：内部实现将有限样本负估计值截断为 `0.0`（单位：nats）；`run_meta.json` 必须记录 `python_version`、`numpy_version`、`scipy_version`、`scikit_learn_version`，并将完全复现性限定在固定软件环境与版本下。

### 2. 训练折最小类别样本量、`n_neighbors = 3 / 5` 统一方案与逐类 `k_effective` 记录（v0.3 补充）

结合 Step 2.1 `MinFoldCls` 审计记录及各数据集标准类别规模（编码时从冻结 `data/phase2/` 与 50 折划分文件实时统计并断言实际 `min_train_class_count`）：

| 数据集 | 样本 × $d_{\text{eff}}$ | 类别数 | 已知 `MinFoldCls` (测试折) | 推算单训练折最小类样本数 $n_{\min,\text{tr}}$ | $k_{\text{MI}}=3$ 占 $n_{\min,\text{tr}}$ 比例 | $k_{\text{MI}}=5$ 占 $n_{\min,\text{tr}}$ 比例 | 局部性风险评估 |
| :--- | :---: | :-: | :-: | :-: | :-: | :-: | :--- |
| `iris` | 150 × 4 | 3 | 10 | 40 | 7.5% | 12.5% | 低 |
| `wine` | 178 × 13 | 3 | 9 | ~38–39 | ~7.7%–7.9% | ~12.8%–13.2% | 低 |
| `breast_cancer` | 569 × 30 | 2 | 42 | ~169–170 | ~1.8% | ~3.0% | 极低 |
| `ionosphere` | 351 × 33 | 2 | 25 | ~100–101 | ~3.0% | ~5.0% | 极低 |
| `sonar` | 208 × 60 | 2 | 19 | ~77–78 | ~3.9% | ~6.4% | 极低 |
| **`glass`** | **214 × 9** | **6** | **1** | **~7–8**（标准 UCI 最小类 9） | **~37.5%–42.9%** | **~62.5%–71.4%** | **显著（稀有类近邻占比偏高）** |
| `vehicle` | 846 × 18 | 4 | 39 | ~159–160 | ~1.9% | ~3.1% | 极低 |
| `pima` | 768 × 8 | 2 | 53 | ~214–215 | ~1.4% | ~2.3% | 极低 |

**经终审锁定的统一参数与逐类截断追溯规则**：
1. **统一参数不设特例**：全 8 个纯数值数据集统一锁定 **`n_neighbors = 3`** 为主配置、**`n_neighbors = 5`** 为敏感性检查配置，**不对 `glass` 单独调整参数**，亦严禁事后在 $k_{\text{MI}} \in \{3, 5\}$ 中按数据集择优。
2. **逐类别实际 `k_effective` 全程追溯（v0.3 新增）**：对照 `sklearn.feature_selection._mutual_info._compute_mi_cd` 的内部实现，对每一折中每个类别 $c \in \{0, \dots, C-1\}$（训练折样本数 $n_{\text{tr}}^{(g)}(c)$），精确计算并记录其实际生效的近邻数：
   $$k_{\text{eff}}^{(g)}(c) = \begin{cases} \min\!\big(n_{\text{neighbors}},\; n_{\text{tr}}^{(g)}(c) - 1\big), & n_{\text{tr}}^{(g)}(c) > 1 \\ 0 \text{（该类单点被 } \texttt{\_compute\_mi\_cd} \text{ 忽略）}, & n_{\text{tr}}^{(g)}(c) \le 1 \end{cases}$$
   在 `mi_per_fold_raw.csv` 中逐折记录结构化字段 `per_class_train_counts`（各类样本数）、`per_class_k_effective`（各类实际生效 $k_{\text{eff}}^{(g)}(c)$）、`min_train_class_count`、`k_effective_min`、`k_clamped_any`（该折是否存在任意类触发 $k_{\text{eff}}^{(g)}(c) < n_{\text{neighbors}}$）及 `k_over_min_class_pct`；并在 `mi_feature_stability_summary.csv` 与 `run_meta.json` 中汇总 `k_clamped_fold_pct`、逐类 `k_effective` 范围及 **`rare_class_locality_warning`** 告警标记（触发条件：`k_over_min_class_pct > 20%`，如 `glass`），确保 `sklearn` 内部截断行为与稀有类局部性拉伸风险完全可追溯。

### 3. 权重归一化（唯一规则）与全零退化处理

给定第 $g$ 折非负 MI 向量 $\hat{I}^{(g)} = (\hat{I}_1^{(g)}, \dots, \hat{I}_{d_{\text{eff}}}^{(g)})$，本轮仅采用**唯一的零超参线性比例归一化**：

$$\widetilde{w}_a^{(g)} = \begin{cases} \dfrac{\hat{I}_a^{(g)}}{\sum_{b=1}^{d_{\text{eff}}} \hat{I}_b^{(g)}}, & \displaystyle\sum_{b=1}^{d_{\text{eff}}} \hat{I}_b^{(g)} > 0 \\[10pt] \dfrac{1}{d_{\text{eff}}}, & \displaystyle\sum_{b=1}^{d_{\text{eff}}} \hat{I}_b^{(g)} = 0 \quad \text{（回退均匀权重，记入 } \texttt{AllZeroMIFold\%}\text{）} \end{cases}$$

### 4. 特征级 MI 诊断指标（先审计特征信号与权重集中度）

对 8 个 F2 数据集及 $k_{\text{MI}} \in \{3, 5\}$，完整落盘 `50 折 × d_eff` 原始 MI 矩阵与折内排名矩阵，并汇总以下四类特征级指标：

1. **逐特征分布**：每维跨 50 折 `MI_mean`、`MI_std`、`MI_min`、`MI_max`、`ZeroMI_Fold%`、`Rank_mean ± Rank_std`；
2. **跨折排序稳定性**：全部 $\binom{50}{2} = 1,225$ 对训练折间的平均 **Spearman $\bar{\rho}_S$** 与 **Kendall $\bar{\tau}_K$**（附最小值与标准差）；Top-50% 特征集合跨折平均 Jaccard（$d_{\text{eff}} \ge 30$ 的 `breast_cancer / ionosphere / sonar` 额外报告 Top-25% Jaccard）；
3. **权重分布与集中度诊断（全公式闭环）**：
   - **Kish 有效特征数（ENF）**：$d_{\text{eff,w}}^{(g)} = \dfrac{1}{\sum_{a=1}^{d_{\text{eff}}} (\widetilde{w}_a^{(g)})^2} \in [1, d_{\text{eff}}]$，及相对比例 $\text{ENF\_Ratio}^{(g)} = d_{\text{eff,w}}^{(g)} / d_{\text{eff}}$；
   - **单特征最大权重占比**：`MaxWeightShare` $= \max_a \widetilde{w}_a^{(g)}$（汇报均值与最大值）；
   - **零权特征比例**：`ZeroWeightFeat%` $= 100 \times \frac{1}{d_{\text{eff}}}\sum_a \mathbb{I}[\widetilde{w}_a^{(g)} = 0]$；
   - **归一化香农熵**：$H_{\text{norm}}^{(g)} = -\dfrac{1}{\ln d_{\text{eff}}}\sum_{a:\, \widetilde{w}_a^{(g)} > 0} \widetilde{w}_a^{(g)} \ln \widetilde{w}_a^{(g)} \in [0, 1]$（`1.0` 为完全均匀，`0.0` 为单维独占；F2 全部 $d_{\text{eff}} \ge 4 > 1$，$\ln d_{\text{eff}} > 0$ 恒成立）；
   - **权重基尼系数**：$G^{(g)} = \dfrac{\sum_{a=1}^{d_{\text{eff}}} \sum_{b=1}^{d_{\text{eff}}} |\widetilde{w}_a^{(g)} - \widetilde{w}_b^{(g)}|}{2\, d_{\text{eff}} \sum_{a=1}^{d_{\text{eff}}} \widetilde{w}_a^{(g)}} \in [0, 1 - 1/d_{\text{eff}}]$（`0.0` 为完全均匀，越高越集中）；
4. **估计器敏感性**：同一折下 `n_neighbors=3` 与 `n_neighbors=5` 的平均 Spearman $\bar{\rho}_{3,5}$、最大权重绝对差；另抽检 `iris` 与 `glass` 首折 5 个不同抖动种子下的 MI 排名 Spearman（验证微扰鲁棒性）。

---

## 四、特征级权重到样本级壳投票的投射机制（几何冻结，仅投票通道）

### 1. 严格冻结几何成壳结构

对每个测试样本 $x_q$ 与候选规模 $K \in \{5, 10, 20, 30\}$：
- 候选近邻集合 $S_0 = N_K(x_q)$ 完全复用冻结的 `baselines.find_exact_k_neighbors(X_tr, X_te, k=K, metric="euclidean")`；
- 逐维左右壳槽位 $(j_a^-, j_a^+)$ 严格沿用 Step 2.1 Track B 的精确零容差规则（`tol = 0.0`），记候选位置 $r \in \{1, \dots, K_{\text{eff}}\}$ 在第 $a$ 维上的槽位贡献为：
  $$c_{r,a}(x_q) = \mathbb{I}[r = j_a^-(x_q)] + \mathbb{I}[r = j_a^+(x_q)] \in \{0, 1, 2\}$$
  满足 $\sum_{a=1}^{d_{\text{eff}}} c_{r,a}(x_q) \equiv c_r^{\text{multi}}(x_q)$（与冻结 `baselines.compute_shell_slots_by_index` 严格一致）。

### 2. 主投射公式：SNI 原生槽位特征加权（`SNI-Multi-MI`）

$$w_r^{\text{MI}}(x_q) = \sum_{a=1}^{d_{\text{eff}}} \widetilde{w}_a^{(g)} \cdot c_{r,a}(x_q)$$

保留全部五项强制约束：不改变候选近邻集合 $S_0$、不改变逐维左右槽位选择、不改变 SNI 几何成壳过程、不引入距离衰减或自定义局部核、且当 $\widetilde{w}_a \equiv 1/d_{\text{eff}}$ 时归一化投票概率与预测结果与冻结 `SNI-Multi` 逐位完全等价。

### 3. 三分支投票与兜底规则（与 Step 2.1 / 2.2A-2 完全对齐）

记活跃壳集合 $S_{\text{uniq}}(x_q) = \{r \mid c_r^{\text{multi}}(x_q) > 0\}$，原始总槽位加权和 $W_{\text{tot}}(x_q) = \sum_{r \in S_{\text{uniq}}(x_q)} w_r^{\text{MI}}(x_q)$：

- **分支 A（正常活跃壳：$S_{\text{uniq}}(x_q) \neq \varnothing$ 且 $W_{\text{tot}}(x_q) > 0$）**：以 `w_r = w_r^{MI}(x_q)`、`active_mask = (w_r > 0)` 直接调用冻结 `baselines._predict_from_weights` 计算归一化后验概率与确定性平票打破预测。*(若个别入壳邻居因仅落在 $\widetilde{w}_a=0$ 维度上而导致 $w_r^{\text{MI}}(x_q)=0$，则该点不参与投票且不参与平票最近距离决胜。)*
- **分支 B（零权活跃壳兜底：$S_{\text{uniq}}(x_q) \neq \varnothing$ 且 $W_{\text{tot}}(x_q) = 0$）**：当样本全部入壳槽位均落在 $\widetilde{w}_a=0$ 维度时，回退至**未加权 `SNI-Multi`**（即实际使用投票权重 $w_r^{\text{used}} = c_r^{\text{multi}}(x_q)$），并单独记录触发率 `ZeroWeightShellFallback%`。
- **分支 C（空壳兜底：$S_{\text{uniq}}(x_q) = \varnothing$）**：沿用 Step 2.1 `_predict_from_weights` 规则回退至 1-NN 独热概率，并记录 `EmptyShell%`。

### 4. 投票动力学诊断：严格统一 `ESS` 定义并区分 `MaxVoteShare`

对于任意非空且总投票权重为正的样本（分支 A 使用 $w_r^{\text{MI}}$；分支 B 使用实际回退权重 $c_r^{\text{multi}}$；基线 `SNI-Multi` 使用 $c_r^{\text{multi}}$），定义归一化样本投票权重：

$$p_r(x_q) = \frac{w_r^{\text{used}}(x_q)}{\sum_{i \in S_{\text{uniq}}(x_q)} w_i^{\text{used}}(x_q)}, \qquad \sum_{r \in S_{\text{uniq}}(x_q)} p_r(x_q) = 1$$

据此定义两个互补但**语义严格不同**的投票结构指标：

1. **有效投票样本量（Effective Sample Size, `ESS`）**：
   $$\mathrm{ESS}(x_q) = \frac{1}{\sum_{r \in S_{\text{uniq}}(x_q)} p_r(x_q)^2} \in \big[1,\; |S_{\text{uniq}}(x_q)|\big]$$
   *(代数上严格等价于 Step 2.2A-2 的 Kish 公式 $(\sum w_r)^2 / \sum w_r^2$；个别 $w_r^{\text{used}}=0$ 的邻居有 $p_r=0$，对分母贡献为 0，故 $\mathrm{ESS}(x_q) \le |\{r \in S_{\text{uniq}} \mid w_r^{\text{used}} > 0\}| \le |S_{\text{uniq}}|$。)*
2. **最大单点票权占比（`MaxVoteShare`）**：
   $$\mathrm{MaxVoteShare}(x_q) = \max_{r \in S_{\text{uniq}}(x_q)} p_r(x_q) \in \left[\frac{1}{|S_{\text{uniq}}(x_q)|},\; 1\right]$$
   - **语义区分**：票权分布 `[0.5, 0.5]` 与 `[0.5, 0.1, 0.1, 0.1, 0.1, 0.1]` 具有相同的 `MaxVoteShare = 0.50`，但 `ESS` 分别为 **`2.00`** 与 **`3.33`**——前者衡量**单点极端集中度**，后者衡量**总体等效投票邻居数**。

**边界一致性与汇报口径**：
- **分支 C（空壳）**：`ESS_0`、`ESS_1`、`MaxVoteShare_0`、`MaxVoteShare_1` **全部严格记为 `NaN`**；
- **分支 B（零权活跃壳回退）**：`ESS_1`、`MaxVoteShare_1` 基于实际回退投票权重 $c_r^{\text{multi}}$ 计算（此时 $\mathrm{ESS}_1 = \mathrm{ESS}_0$），**同时强制单独输出 `ZeroWeightShellFallback%` 与仅限分支 A（非回退样本）的 `ESS_1_nonfallback` 均值**；
- **逐样本先算后汇总**：汇报 `ESS_0`、`ESS_1`、`ΔESS = ESS_1 - ESS_0`、`ESS_1 > ESS_0` 占比、`MaxVoteShare`（mean / median / p90）以及 `Flip_vs_Multi%`（拆分为错改对 `Fix%` 与对改错 `Break%`）。

---

## 五、7 模型对照矩阵、`PermMI` 四状态分类、随机轨迹构造与统计检验

### 1. 同折全量对照模型（共 7 个模型，共享同一 50 折、同一 $S_0$ 与壳槽位）

| 序号 | 模型名称 | 特征权重来源 | 对照角色与检验的问题 |
| :-: | :--- | :--- | :--- |
| 1 | **`SNI-Multi-MI`** | 折内训练集估计的归一化 MI 权重 $\widetilde{w}^{\text{MI}}$（主配置 `n_neighbors=3`） | 主实验模型：检验边缘 MI 原生槽位加权是否提升投票质量 |
| 2 | **`SNI-Multi`** | 均匀权重 $\widetilde{w}_a \equiv 1/d_{\text{eff}}$（冻结 Step 2.1） | 主结构基线：检验相对“特征等权”的原始 SNI 是否改善 |
| 3 | **`SNI-Multi-PermMI`** | 对同折 $\widetilde{w}^{\text{MI}}$ 实施 **$M=20$ 规模的去重非恒等随机置换对照**（锁定权重多重集与 Kish ENF） | 核心归因防伪对照：检验收益是否来自正确的特征–权重对应关系 |
| 4 | **`SNI-Multi-RandW`** | 每折生成 **$M=20$ 组**独立 `Uniform(0, 1)` 归一化随机特征权重（不含标签） | 辅助随机基线对照 |
| 5 | **`SNI-Set`** | 冻结 Step 2.1 去重等权唯一壳基线 | 外部强基线对照 |
| 6 | **`kNN`** | 冻结 Step 2.1 等权 $K$ 近邻基线 | 外部强基线对照 |
| 7 | **`DW-kNN`** | 冻结 Step 2.1 逆距离加权 $K$ 近邻基线 | 外部强基线对照 |

### 2. 随机对照抽样规模 $M = 20$ 与 `PermMI` 精确四状态分类（v0.3 核心修订）

**确定性子种子公式**（禁用 Python 内置 `hash()`）：
$$\mathrm{seed}_{\text{ctrl}}(ds, g, \text{tag}) = \Big(2026 + \mathrm{int}\big(\mathrm{SHA256}(\text{"<ds>\_<tag>\_fold\_<g>"}.\mathrm{encode}(\text{"utf-8"})).\mathrm{hexdigest}()[:8],\; 16\big)\Big) \bmod 2^{32}$$
其中 `tag ∈ {"perm_mi", "perm_mi_traj", "rand_w"}`（编码时断言同一数据集下 50 折的 `mi`、`perm_mi`、`perm_mi_traj`、`rand_w` 子种子两两唯一）。

**`PermMI` 实际权重向量唯一性与四状态精确分类（修正 v0.2 语义混淆）**：
设第 $g$ 折归一化权重向量 $\widetilde{w}^{(g)}$ 的多重集全排列总数为 $N_{\text{uniq}} = \dfrac{d_{\text{eff}}!}{\prod_{v} c_v!}$（其中 $c_v$ 为各不同取值的出现频次），则**严格互异且不等于原向量 $\widetilde{w}^{(g)}$ 的理论可用非恒等权重向量总数**为 $U_{\max} = N_{\text{uniq}} - 1$。算法基于实际权重元组 `tuple(w_perm.tolist())` 判定唯一性，并严格划分为以下四种互斥状态（记本折实际收集到的唯一非恒等权重向量数为 $U_g$）：

| 状态标记 `perm_status` | 触发条件 | 语义定位 | 确定性执行规则与 $U_g$ 定义 |
| :--- | :--- | :--- | :--- |
| **`all_equal_degenerate`** | $N_{\text{uniq}} = 1$（即 $U_{\max} = 0$，所有权重相等，含全零回退均匀） | **真正退化对照**（置换无任何区分能力） | 记 `PermMI_UniqueWeightVectors` $U_g = 0$；主配对检验数组仅保留原权重占位以维持 50 折对齐，并**强制触发非退化折敏感性分析**；不构造有效置换轨迹（相关分布位置指标记 `NaN`） |
| **`exhaustive_finite_enum`** | $1 \le U_{\max} < 20$（低维或含平局导致全部非恒等唯一向量不足 20 个） | **有效的精确有限对照**（**不属于退化折**） | 使用确定性多重集唯一排列生成器**完整枚举**全部 $U_g = U_{\max}$ 个互异且非恒等的权重向量；折内主配对对照基准取这 $U_g$ 个唯一向量的**精确有限均值**（零抽样误差、零重复偏置） |
| **`sampled_20_unique`** | $U_{\max} \ge 20$ 且成功收集满 20 个唯一非恒等向量（若 $N_{\text{uniq}} \le 120$ 直接精确枚举后无放回随机抽取 20 个；若 $N_{\text{uniq}} > 120$ 执行基于权重元组的去重拒绝采样，`max_attempts = 2000`） | **正常有效置换对照** | 精确产出 $U_g = 20$ 个互不相同且不等于原向量的权重向量 |
| **`sampling_capped_unique`** | $U_{\max} \ge 20$ 且 $N_{\text{uniq}} > 120$，但在 `max_attempts = 2000` 内仅收集到 $1 \le U_g < 20$ 个唯一非恒等向量 | **不完整对照**（非全等退化，但未达 20 组抽样目标） | 保留实际收集到的 $U_g$ 个唯一向量并显式标记为不完整对照，严禁静默填充重复向量 |

**强制独立汇报字段（替代 v0.2 笼统的 `PermMI_DegenerateFold%`）**：
在 `f2_voting_diagnostics.csv` 与 `mi_feature_stability_summary.csv` 中必须分别记录：
- `PermMI_UniqueWeightVectors`（逐折有效非恒等唯一向量数 $U_g$ 的均值 / 最小值 / 最大值）；
- `PermMI_AllEqualDegenerateFold%`（`all_equal_degenerate` 折占比）；
- `PermMI_ExhaustiveFiniteEnumFold%`（`exhaustive_finite_enum` 折占比）；
- `PermMI_SamplingCappedFold%`（`sampling_capped_unique` 折占比）。

*(注：对于 `RandW`，每折通过连续 `Uniform(0, 1)` 归一化独立生成 $M = 20$ 组随机权重向量，不涉及有限多重集退化。)*

### 3. 主配对聚合、非退化折敏感性分析与随机轨迹构造规则（v0.3 核心修订）

#### （1）主 50 折配对检验聚合与非退化折敏感性分析（不设 20% 任意硬阈值）
- **主配对检验（全 50 折）**：对每一折 $g \in \{0, \dots, 49\}$，当 $U_g \ge 1$ 时计算该折全部 $U_g$ 个唯一非恒等置换向量的**折内精确有限均值** $\bar{S}_{\text{ctrl}}^{(g)} = \frac{1}{U_g}\sum_{u=1}^{U_g} S_{\text{ctrl}, u}^{(g)}$（`all_equal_degenerate` 折暂以原权重占位保持 50 折对齐）；再以 50 对 $(S_{\text{MI}}^{(g)}, \bar{S}_{\text{ctrl}}^{(g)})$ 执行 Nadeau & Bengio 校正配对 $t$ 检验（方差校正系数 `0.27`，$df = 49$）。
- **非退化折敏感性分析（针对真正退化折 `all_equal_degenerate`）**：
  - **不设定 20% 等任意硬阈值**；
  - 只要某数据集出现 `PermMI_AllEqualDegenerateFold% > 0%`（即存在任意 $U_g = 0$ 的真正退化折），系统强制额外执行一次**非退化折敏感性分析**：剔除全部 `all_equal_degenerate` 折后，在剩余 $n_{\text{valid}}$ 个有效折（包含 `sampled_20_unique`、`exhaustive_finite_enum` 与 `sampling_capped_unique`）上重新执行配对 $t$ 检验（使用对应折数的 Nadeau & Bengio 校正方差系数 $\frac{1}{n_{\text{valid}}} + \frac{1}{4}$，$df = n_{\text{valid}} - 1$，并做同族 Holm 校正）；
  - **一致性裁决规则**：若 $n_{\text{valid}} < 2$，或全 50 折主配对检验与非退化折敏感性分析在统计显著性（$p_{\text{Holm}} < 0.05$）或效应方向上**结论不一致**，则必须将该 `(dataset, K)` 对应的 `PermMI` 归因结论显式标记为 **`inconclusive`**。

#### （2）随机对照轨迹构造规则（仅用于分布位置诊断，严禁以精确均值冒充随机抽样）
为在不引发伪重复的前提下揭示随机对照波动范围与 `SNI-Multi-MI` 在随机分布中的相对位置，本规范明确区分**主配对检验（用折内精确有限均值）**与**20 条随机对照轨迹（仅用于分布位置诊断）**，并严格执行以下构造规则：

1. **当 $U_g \ge 20$（`sampled_20_unique`，以及 `RandW` 的 20 组抽样）**：直接将该折的 20 个不同随机权重向量按序一对一分配给 20 条随机轨迹 $m \in \{0, \dots, 19\}$；
2. **当 $1 \le U_g < 20$（`exhaustive_finite_enum` 或 `sampling_capped_unique`）**：使用该折独立派生的确定性种子 $\mathrm{seed}_{\text{ctrl}}(ds, g, \text{"perm\_mi\_traj"})$，从该折完整收集到的 $U_g$ 个唯一非恒等置换集合中执行**有放回抽样（sampling with replacement）**，独立抽取 20 次以构造该折对应的 20 条随机轨迹（严禁填入该折精确均值）；
3. **当 $U_g = 0$（`all_equal_degenerate`）**：**不构造有效置换轨迹**——该折的折内分布位置指标（`WithinFoldCtrlStd`、`Fold_MI_BeatDrawRate%`）严格记为 **`NaN`**；同时，若某数据集存在任意 `all_equal_degenerate` 折（无法无偏构造完整 50 折 OOF 轨迹），则该数据集的整表 OOF 轨迹分布指标（`Ctrl_OOF_DrawMean`、`Ctrl_OOF_DrawStd`、`MI_BeatDrawRate%`、`MI_vs_Ctrl_Percentile`、`MI_vs_Ctrl_ZScore`）均严格记为 **`NaN`**（同时单独汇报仅在 $U_g \ge 1$ 折上汇总的 `WithinFoldCtrlStd_mean/max`、`Fold_MI_BeatDrawRate%` 与 `n_valid_traj_folds`）。

**四项不可逾越的轨迹纪律**：
- 主配对检验始终使用折内精确有限均值（与随机轨迹解耦）；
- 随机轨迹仅用于分布位置诊断，不替代配对假设检验；
- 绝不将 20 条随机轨迹计入交叉验证统计样本量（样本量始终为 50 折）；
- 绝不将折内精确均值伪装为随机抽样结果填入轨迹。

**分布位置诊断输出项**：
1. 全部唯一抽样明细 `f2_random_draws_detail.csv`（记录每折每个实际评估唯一抽样的 `accuracy / macro_f1 / brier / log_loss`、`perm_status`、`n_unique_weight_vectors`）；
2. 折内波动与胜率：`WithinFoldCtrlStd_mean`、`WithinFoldCtrlStd_max`、`Fold_MI_BeatDrawRate%`、`n_valid_traj_folds`（在 $U_g \ge 1$ 折上计算）；
3. 全 50 折 20 条轨迹 OOF 分布位置（当 `PermMI_AllEqualDegenerateFold% == 0%` 时有效，否则 `NaN`）：
   - `Ctrl_OOF_DrawMean`、`Ctrl_OOF_DrawStd`（20 条轨迹各自完整 10 重复 OOF 均值的均值与标准差）；
   - `MI_BeatDrawRate%`（`SNI-Multi-MI` 严格优于多少比例的 20 条随机轨迹，步长 5%）；
   - `MI_vs_Ctrl_Percentile` $= \frac{\#\{m: S_{\text{ctrl},m} < S_{\text{MI}}\} + 0.5\,\#\{m: S_{\text{ctrl},m} = S_{\text{MI}}\}}{20} \times 100\%$（对于越小越好的 `Brier / Log-Loss`，将 `<` 替换为 `>`）；
   - `MI_vs_Ctrl_ZScore` $= (S_{\text{MI}} - \text{mean}) / \text{std}$（`std == 0` 时记 `NaN`）。

### 4. 评测指标、四个独立 Holm 检验族与严格裁决条件

沿用 Step 2.1 `metrics.py` 与 `stats.py` 精确定义，覆盖 `Accuracy`（主确认性指标）以及 `Macro-F1`、`Brier Score`、`Log-Loss`（支持性指标，10 次重复 `Mean ± Std`）。

**四个预先指定 Holm-Bonferroni 检验族（单指标内，双侧 Nadeau & Bengio 50 折校正 $t$ 检验，$\alpha = 0.05$，维持不变）**：
- `SNI-Multi-MI` 对照其余 6 个模型 × 8 数据集 × 4 $K$，共 **192 项**配对比较，按研究问题划分为 4 个独立检验族作为主要裁决依据：
  1. **`F2-Primary-vs-Multi`（$m = 32$）**：`SNI-Multi-MI` vs `SNI-Multi`（8 数据集 × 4 $K$）；
  2. **`F2-Dependency-vs-PermMI`（$m = 32$）**：`SNI-Multi-MI` vs `SNI-Multi-PermMI`（8 数据集 × 4 $K$，配合非退化折敏感性分析）；
  3. **`F2-Control-vs-RandW`（$m = 32$）**：`SNI-Multi-MI` vs `SNI-Multi-RandW`（8 数据集 × 4 $K$）；
  4. **`F2-Aux-vs-External`（$m = 96$）**：`SNI-Multi-MI` vs `{SNI-Set, kNN, DW-kNN}` 合并校正；
- **跨全部比较的保守参考列**：`p_holm_all192`（合并全部 192 项的联合 Holm 校正，仅作稳健性附注参考，不替代四独立族主裁决）；
- **辅助跨数据集检验**：各固定 $K$ 下 8 纯数值数据集的 Friedman + Iman-Davenport + 正态近似 Bonferroni-Dunn-Holm 排名比较（标注 `auxiliary_low_power_n_datasets_8`）。

**事前锁定的裁决条件（强制使用 Holm 校正后 $p$ 值，禁用 `p_raw` 判定统计显著退化）**：
1. **“统计显著退化”的唯一正式定义**：在对应预先指定 Holm 检验族中，出现配对差值不利于 `SNI-Multi-MI`（`Accuracy / Macro-F1` 的 `delta < 0`，或 `Brier / Log-Loss` 的 `delta > 0`）**且**该族 Holm 校正后 **$p_{\text{Holm}} < 0.05$**。*(仅满足 `p_raw < 0.05` 而 `p_holm >= 0.05` 的情形仅作为描述性预警备注，绝不称为统计显著退化。)*
2. **强有效信号**（同时满足以下三条）：
   - `F2-Primary-vs-Multi`（$m=32$）的 `Accuracy` 出现至少 1 项 Holm 显著正向改善（$p_{\text{Holm}} < 0.05$），且**该族内全部 32 项均无 Holm 显著退化**；
   - `F2-Dependency-vs-PermMI`（$m=32$）的 `Accuracy` 出现 Holm 显著正向改善（$p_{\text{Holm}} < 0.05$）且**非退化折敏感性分析一致（未被标记为 `inconclusive`）**，且**该族内全部 32 项均无 Holm 显著退化**；*(若宣称全面战胜外部基线，还须确认 `F2-Aux-vs-External` $m=96$ 无 Holm 显著退化。)*
   - 敏感性设定 `n_neighbors=5` 的效果方向与主设定 `n_neighbors=3` 基本一致。
3. **定向 / 校准有效信号**：未达上述 `Accuracy` 强有效标准，但在 `F2-Dependency-vs-PermMI`（$m=32$，且未被标记为 `inconclusive`）上通过 `Accuracy` 或校准指标（`Brier` / `Log-Loss`）Holm 显著改善且对应族无 Holm 显著退化，则归档为“定向/校准有效参照”，衔接 `B-1B (CMI)`。
4. **无足够证据**：若相对 `SNI-Multi` 与 `PermMI` 均未达到上述标准（或 `PermMI` 归因被标记为 `inconclusive`），则客观记录为“当前实验未能提供足够证据支持边缘 MI 线性原生槽位加权改善分类性能”，保留全部权重分布、稳定性与诊断数据，作为推进 `B-1B (CMI)` 与 `B-2 (mRMR)` 的基线依据。

---

## 六、隔离代码布局与测试门禁规划（正式进入编码）

### 1. 新增文件布局（零触碰冻结目录）

- `src/msni/feature_mi.py`：
  - 折内零泄漏 MI 估计封装（`estimate_fold_mi`，含逐类样本数与实际 `per_class_k_effective` 追溯）；
  - 确定性 `SHA-256` 子种子派生、`PermMI` 四状态精确生成（含多重集精确唯一枚举与 $1 \le U_g < 20$ 有放回轨迹抽样）及 `RandW` 生成；
  - 逐维槽位计数提取与原生槽位加权投票引擎（`extract_per_dim_slot_counts`、`predict_slot_weighted_sni`，含分支 A/B/C）；
  - 特征级稳定性与集中度指标（Spearman、Kendall、Top-$k$ Jaccard、Kish ENF、归一化熵、Gini）、样本级 `ESS` / `MaxVoteShare` 诊断，以及非退化折敏感性分析与分布位置汇总。
- `tests/phase2/test_step2_2b1a_mi.py`：全套 9 项确定性合成与真实数据门禁测试。
- `experiments/phase2/run_step2_2b1a_mi.py`：F2 8 数据集 5×10 折运行脚本（`n_neighbors=3` 主实验 + `n_neighbors=5` 敏感性实验，支持 `--log`）。
- `results/phase2/step2_2b1a_mi/`（共 10 个输出文件，全面覆盖所有指标与明细）：
  1. `mi_per_fold_raw.csv`（50 折 × $d_{\text{eff}}$ 原始 MI、排名、`per_class_train_counts`、`per_class_k_effective`、`min_train_class_count`、`k_effective_min`、`k_clamped_any`、`k_over_min_class_pct`）
  2. `mi_feature_stability_summary.csv`（跨折 Spearman/Kendall/Top-$k$ Jaccard、Kish ENF、`MaxWeightShare`、`ZeroWeightFeat%`、归一化熵、Gini、`k_clamped_fold_pct`、逐类 `k_effective` 范围、`rare_class_locality_warning`、`PermMI_UniqueWeightVectors`、`PermMI_AllEqualDegenerateFold%`、`PermMI_ExhaustiveFiniteEnumFold%`、`PermMI_SamplingCappedFold%`、`k_mi=3 vs 5` 一致性）
  3. `f2_folds_r10_full.csv`（7 模型 × 8 数据集 × 4 $K$ × 50 折明细）
  4. `f2_oof_repeats_r10_full.csv`（7 模型 × 8 数据集 × 4 $K$ × 10 重复明细）
  5. `f2_summary_r10_full.csv`（7 模型 10 次重复 `Mean ± Std` 汇总）
  6. `f2_random_draws_detail.csv`（`PermMI` 与 `RandW` 全部实际评估唯一抽样的逐折明细、`perm_status`、`n_unique_weight_vectors`）
  7. `f2_paired_tests_primary_and_controls.csv`（4 个独立 Holm 族 $m=32/32/32/96$ + 参考列 `p_holm_all192` + `non_degenerate_sensitivity_p_holm` / `perm_attribution_status` [`consistent` / `inconclusive`] + `WithinFoldCtrlStd` / `Fold_MI_BeatDrawRate%` / `n_valid_traj_folds` / `Ctrl_OOF_DrawMean±Std` / `MI_BeatDrawRate%` / `MI_vs_Ctrl_Percentile` / `MI_vs_Ctrl_ZScore`）
  8. `f2_voting_diagnostics.csv`（`ESS_0`, `ESS_1`, `ESS_1_nonfallback`, `ΔESS`, `MaxVoteShare`, `Flip_vs_Multi%` [Fix/Break], `ZeroWeightShellFallback%`, `EmptyShell%`, `AllZeroMIFold%`, `PermMI_UniqueWeightVectors`, `PermMI_AllEqualDegenerateFold%`, `PermMI_ExhaustiveFiniteEnumFold%`, `PermMI_SamplingCappedFold%`）
  9. `f2_sensitivity_kmi5.csv`（`n_neighbors=5` 敏感性对照表）
  10. `run_meta.json`（Python/NumPy/SciPy/sklearn 版本、SHA-256、逐类 `k_effective` 审计摘要与种子配方）

### 2. 精确合成数据生成机制（DGP）与 9 项单元测试门禁清单

**门禁 4 合成数据生成机制（锁定不变，同时服务后续 CMI / mRMR 验证）**：
- 样本量 $n = 400$（5 折分层交叉验证，`StratifiedKFold(n_splits=5, shuffle=True, random_state=202605)`），固定种子 `seed = 202605`：
  - $X_1 \sim \mathcal{N}(0, 1)$（主信息特征，构成真实唯一马尔科夫毯 $\mathrm{MB}(Y) = \{X_1\}$）；
  - $X_2 = \rho X_1 + \sqrt{1 - \rho^2}\,\varepsilon_2$（$\rho = 0.85$，$\varepsilon_2 \sim \mathcal{N}(0, 1)$ 独立于 $X_1$，与标签相关且与 $X_1$ 高度冗余）；
  - $X_3, X_4 \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1)$（与标签及 $(X_1, X_2)$ 统计独立的纯噪声特征）；
  - 标签机制：$Y^* = \mathbb{I}[X_1 > 0]$，以独立翻转噪声率 $\eta = 0.10$ 生成 $Y = (Y^* + \text{flip}) \bmod 2$（理论 $I(X_1; Y) \approx 0.3681\text{ nats}$）。
- **确定性通过判据**：折内 `minmax_01` + `mutual_info_classif(discrete_features=False, n_neighbors=3)` 在全部 5 折上必须满足：① 每折 $\hat{I}(X_1; Y) > \hat{I}(X_2; Y) > \max(\hat{I}(X_3; Y), \hat{I}(X_4; Y))$ 且 $\min(\hat{I}_1, \hat{I}_2) - \max(\hat{I}_3, \hat{I}_4) > 0.08\text{ nats}$；② 噪声特征均值 $< 0.06\text{ nats}$；③ 10 对训练折间 Spearman $\bar{\rho}_S \ge 0.80$ 且最小值 $\ge 0.60$。

**全部 9 项必备单元测试门禁清单（编码时强制 100% 通过）**：
1. **均匀权重恒等门禁**：$\widetilde{w}_a \equiv 1/d_{\text{eff}}$ 时，`predict_slot_weighted_sni` 在合成数据与冻结 `iris / wine / ionosphere` 首折上与 `baselines.evaluate_baselines_on_fold` 的 `SNI-Multi` 预测及概率 `atol=1e-12` 100% 一致。
2. **手算槽位加权精确验证**：验证单维双槽（$c_{r,a}=2$）与单槽（$c_{r,a}=1$）乘以不等权 $\widetilde{w}_a$ 后的投票反转与后验概率。
3. **零泄漏与签名审计**：断言 `estimate_fold_mi` 仅接收 `(X_train, y_train)`，篡改测试集特征/标签对任何特征 MI 零影响。
4. **精确 DGP 合成信号–冗余–噪声分离与稳定性测试**：执行上述锁定 DGP 判据。
5. **退化边界、零权活跃壳兜底与 `ESS / MaxVoteShare` 测试**：验证全零 MI 回退均匀权重（`AllZeroMIFold=1`）、活跃壳全落于零权维时回退未加权 `SNI-Multi`（`ZeroWeightShellFallback=1`、`ESS_1 = ESS_0` 且 `ESS_1_nonfallback = NaN`）、空壳时 `ESS / MaxVoteShare` 全为 `NaN`、以及 `[0.5, 0.5]` vs `[0.5, 0.1×5]` 的 `ESS = 2.00 vs 3.33` 验证。
6. **集中度指标恒等式测试**：验证均匀权重下 `ENF = d`、`H_norm = 1.0`、`Gini = 0.0`；单维独热 `[1, 0, 0, 0]` 下 `ENF = 1.0`、`H_norm = 0.0`、`Gini = 0.75`。
7. **`PermMI` 四状态分类、有放回随机轨迹构造与 `RandW` 门禁（v0.3 更新）**：
   - 验证常规情形触发 `sampled_20_unique`（$U_g = 20$，精确保留多重集与 ENF 误差 $<10^{-12}$）；
   - 验证 Iris 类 4 维带 1 对平局（`[0.4, 0.4, 0.2, 0.0]`）触发 `exhaustive_finite_enum`（$U_g = 11$，完整枚举 11 个唯一非恒等向量，且**不计入** `all_equal_degenerate`），同时验证 20 条轨迹由这 11 个向量的**有放回抽样**构造（每个轨迹值均精确等于某唯一向量得分，而非填入折内精确均值）；
   - 验证全相等权重触发 `all_equal_degenerate`（$U_g = 0$），且轨迹分布位置指标严格为 `NaN`；
   - 验证 `sampling_capped_unique` 触发路径（小 `max_attempts` 注入测试）及 `RandW` 20 组确定性复现。
8. **统计分布位置、非退化折敏感性分析与逐类 `k_effective` 追溯测试（v0.3 更新）**：
   - 验证 `MI_vs_Ctrl_Percentile`（含 Accuracy 越大越好与 Brier/Log-Loss 越小越好双方向）、`MI_vs_Ctrl_ZScore`（含 `std=0 → NaN`）、`MI_BeatDrawRate%` 恒等式；
   - 验证当主 50 折分析与非退化折敏感性分析结论不一致时，`perm_attribution_status` 精确标记为 `inconclusive`；
   - 验证各类别 `per_class_k_effective` 精确追踪（含 `count - 1 < n_neighbors` 内部截断合成用例及冻结 `glass` 首折 `rare_class_locality_warning` 触发）。
9. **只读隔离门禁**：AST 静态审计确认 `feature_mi.py` 不导入 `src/sni/`，且 `src/sni/` 与 Step 2.1 冻结模块零改动，原 51 项测试全绿无回归。
