# Step 2.4：原始 SNI 单侧壳缺失独立诊断方案（v0.6 · 终审版）

## 附：v0.5 → v0.6 修改对照表

| 序号 | 修改项 | v0.5 原表述 / 遗留问题 | v0.6 终审修订内容 | 涉及章节 |
| :---: | :--- | :--- | :--- | :---: |
| **1** | 补充 $O_\tau = \varnothing$ 空候选集合的多数票与平局标记边界 | 未显式规定当距离受限外围候选集 $O_\tau$ 为空时，多数票匹配率、有效多数票比例和平局比例的标记规则及恒等式适用前提。 | 明确当 $O_\tau = \varnothing$ 时，**`BoundedOutsideAllCandMatch%`、`BoundedOutsideMajorityMatch%`、`BoundedOutsideValidMajorityRate%`、`BoundedOutsideMajorityTie%` 全部严格记为 `NaN`**，并单独报告无有效候选集合数量（事件级 **`EventEmptyOtauCount`** 与查询级 **`QueryEmptyOtauCount`**）；明确 **`ValidMajorityRate% + MajorityTie% == 100%` 仅在非空候选集合（$O_\tau \neq \varnothing$）范围内成立**（若非空但全部平局，则匹配率记 `NaN`）。 | 第三节模块 4(2)(4)、第五节门禁 2 & 3 |

*(保留项核验：v0.5 前期三项核心修订均完整保留，仍为纯只读诊断，不实现补壳算法，不触碰 `src/sni/` 与 Step 2.1 冻结模块。)*

---

## 协议元信息
- **文档版本**：v0.6（终审冻结版；本阶段为**纯只读机制诊断**，绝不设计或实现任何补壳/填补算法，不使用 GG/RNG）
- **所属研究线**：阶段二 · 研究线 A（样本空间局部结构）第二独立步 · 前期诊断阶段（与研究线 B 的 Step 2.2B-1B 独立并行）
- **核心定位**：严格基于原始冻结 SNI，系统查明单侧壳缺失的分布结构、混杂边界、相对劣势关联与外围潜在信息价值，客观判断是否存在值得补偿的机制问题
- **前置背景**：Step 2.1 实证显示原始 SNI 在小 $K=5$ 下单侧缺失率在中高维可达 `10.5% ~ 16.9%`；Step 2.3 已明确淘汰 RNG 且不将 GG 固化为通用前置模块，故 Step 2.4 严格回归原始 SNI 的属性单侧边界缺失问题。
- **代码隔离红线**：`src/sni/` 与 Step 2.1 冻结模块（`datasets.py` / `splits.py` / `preprocessing.py` / `metrics.py` / `baselines.py`）绝对只读、零修改。

---

## 一、诊断目标、核心问题与防误判红线

### 1. 五个待回答的核心诊断问题
本诊断**不以降低 `MissSide%` 为目标**，在提出任何补偿方案之前客观回答：
1. **原始 SNI 单侧缺失的跨维度分布**：跨数据集（F2 8 纯数值 + 独立 F3 Heart）、跨 $K \in \{5, 10, 20, 30\}$、跨查询样本及跨特征（结合偏度、边界堆积率、唯一值比例），查明缺失属于全域高维稀疏效应还是少数偏态/边界特征主导。
2. **三类结构概念的数据分离**：严格区分 ① 单侧缺失维、② 双侧缺失维、③ 壳槽位/唯一壳规模不足（$|S_{\text{slots}}|$、$|S_{\text{uniq}}|$、`ESS`）。
3. **单侧缺失与四大性能指标的关联**：量化缺失强度与 `Accuracy`、`Macro-F1`、`Brier`、`Log-Loss` 的分层关系。
4. **控制自然边界难度后的额外相对劣势关联（非因果观察性分析）**：对比同折 `kNN / DW-kNN` 差值并控制局部近邻距离 $\bar{d}_K(x_q)$ 与壳规模 $|S_{\text{uniq}}|$，判断 SNI 在高缺失样本上是否表现出超出一般近邻分类器的额外相对劣势关联（严格限定为观察性关联与混杂控制，不作随机化因果宣称）。
5. **缺失侧 $S_0$ 之外的潜在信息价值（纯只读反事实探针）**：仅扫描 $\mathcal{D}_{\text{tr}} \setminus S_0$ 对比占据侧集合与缺失侧最近/距离受限外围集合纯度（严格区分“潜在信息价值”与“补点必然提分”）。

### 2. 四项强制诊断红线
1. **严格基于原始冻结 SNI，零 GG/RNG**：仅分析冻结 Step 2.1 Track B（`minmax_01 + euclidean`，`tol = 0.0`）上的 `SNI-Multi` 与 `SNI-Set`，以同折 `kNN / DW-kNN` 为难度参照。
2. **绝不预设“缺失 = 缺陷”**：若缺失样本难度与 `kNN / DW-kNN` 同步或外围候选遥远/低纯度，则如实归档为局部边界自然属性。
3. **严格区分 F2 与 F3（Heart）**：F2（8 纯数值数据集）为主诊断范围；`Heart (Statlog)` 作为 F3 混合属性独立表单独输出，不与 F2 合并统计。
4. **严格零泄漏**：全部特征统计、距离控制与只读反事实探针严格限定于每折训练折 $\mathcal{D}_{\text{tr}}^{(g)}$ 内部（测试标签 $y_q$ 仅用于事后性能与匹配率审计）。

---

## 二、精确结构定义：单侧缺失、双侧缺失与槽位/规模不足分离

完整沿用冻结 Step 2.1 `baselines.py::compute_shell_slots_by_index` 的非严格比较规则（左 `diffs <= 0.0`、右 `diffs >= 0.0`，`diffs = x_{ja} - x_{qa}`），对每维 $a \in \{1, \dots, d_{\text{eff}}\}$ 划分四种互斥状态：

| 维度状态 | 冻结实现判定条件 | 贡献槽位数 | 缺失侧数 | 语义说明 |
| :--- | :--- | :---: | :---: | :--- |
| **双侧占据（`BothOccupied`）** | $\exists j \in S_0: \text{diff}_{ja} \le 0$ 且 $\exists j' \in S_0: \text{diff}_{j'a} \ge 0$ | `2` | `0` | 两侧均有壳邻居（含零差值双槽） |
| **左缺右有（`LeftOnlyMiss`）** | $\forall j \in S_0: \text{diff}_{ja} > 0$ | `1` | `1` | **单侧缺失**（查询点位于局部候选左外侧） |
| **右缺左有（`RightOnlyMiss`）** | $\forall j \in S_0: \text{diff}_{ja} < 0$ | `1` | `1` | **单侧缺失**（查询点位于局部候选右外侧） |
| **双侧均缺（`TwoSidedMiss`）** | 左右均无候选 | `0` | `2` | 冻结非严格规则下 $S_0 \neq \varnothing$ 时理论恒为 `0`（完整性断言）；另附只读参考 `StrictTwoSidedEqualDim%` 统计全候选恰等于查询值的维度占比 |

逐查询样本满足槽位守恒恒等式 $|S_{\text{slots}}(x_q)| + \text{MissSides}(x_q) \equiv 2 d_{\text{eff}}$，正交输出：
1. **单侧缺失度量**：单侧缺失维数 $M_1(x_q)$、缺失侧占比 $\text{MissSide\%}(x_q) = \frac{M_1(x_q) + 2 M_2(x_q)}{2 d_{\text{eff}}} \times 100\%$、`AnyMissSample%`；
2. **双侧缺失核验量**：`TwoSidedMissDim%`（预期恒 `0.00%`）与只读参考 `StrictTwoSidedEqualDim%`；
3. **壳槽位与规模不足度量**：$|S_{\text{slots}}(x_q)|$、唯一壳规模 $|S_{\text{uniq}}(x_q)|$、覆盖率 $|S_{\text{uniq}}| / K_{\text{eff}}$、小壳占比 `SmallUniqueShell%`（$|S_{\text{uniq}}| \le 3$）及有效票数 `ESS_Multi`、`ESS_Set`。

---

## 三、四维深度只读诊断框架（v0.6 锁定 $O_\tau = \varnothing$ 边界）

### 模块 1：单侧缺失全景分布与特征边缘形态剖析
- 对 F2 8 数据集（+ 独立 F3 Heart）× $K \in \{5, 10, 20, 30\}$ × 50 折（10 次 OOF）：
  - 样本级汇报 `MissSide%` 的 `Mean / Std / Median / P90 / Max`、`AnyMissSample%` 及与 $|S_{\text{uniq}}|$、`SmallUniqueShell%`、`ESS` 的对照；
  - 特征级（`f2_missing_feature_profile.csv`）汇报单特征缺失率、跨特征缺失集中度（Gini / Top-3 占比）及 3 项训练折边缘分布描述量（跨 50 折平均）：`feat_skew_mean`（样本偏度）、`feat_boundary_mass_pct`（`minmax_01` 精确落于 `0.0` 或 `1.0` 占比）、`feat_unique_ratio`（唯一值数/样本数）。

### 模块 2：单侧缺失与四大性能指标的分层关联
基于无泄漏几何特征构造分层：二元分层 `NoMiss`（$M_1 = 0$）vs. `HasMiss`（$M_1 \ge 1$），以及缺失强度三分层 `M1 = 0` / `LowMiss`（$0 < M_1 \le \text{median}_{>0}$） / `HighMiss`（$M_1 > \text{median}_{>0}$）。各层同步汇报 `SNI-Multi`、`SNI-Set`、`kNN`、`DW-kNN` 的 `Accuracy`、`Macro-F1`（10 次重复分层 OOF 的 `Mean ± Std`，缺类记 `NaN` 并汇报有效重复数）、`Brier`、`Log-Loss`（$\epsilon = 10^{-6}$），以及逐样本 `Spearman(miss_side_pct, error_01 / brier / log_loss)`。

### 模块 3：相对性能差异与混杂控制观察性分析（非因果边界声明）
本模块属于**相对性能差异与混杂控制观察性分析，不构成随机化干预下的因果识别**；结论严格表述为“额外相对劣势关联”或“控制局部距离与壳规模后仍存在关联”，绝不宣称因果导致分类损失。
1. **相对 `kNN / DW-kNN` 差值检验**：逐查询样本计算 SNI 相对 `kNN / DW-kNN` 的指标差值 $\Delta_{\text{Acc}}, \Delta_{\text{Brier}}, \Delta_{\text{LogLoss}}$，在两层均非空的有效折上以 Nadeau & Bengio 校正配对 $t$ 检验比较 `HasMiss` vs. `NoMiss`（及 `HighMiss` vs. `LowMiss`）的折均相对差值变化，汇报有效折数与单指标内族内 Holm-Bonferroni 校正值；
2. **局部密度与壳规模偏相关控制**：分别控制平均候选距离 $\bar{d}_K(x_q)$ 及联合控制 $(\bar{d}_K(x_q), |S_{\text{uniq}}(x_q)|)$ 计算偏 Spearman 相关，并在 $\bar{d}_K(x_q)$ 近/中/远三分位层内比较 `NoMiss` vs. `HasMiss`。

### 模块 4：只读反事实信息价值探针（v0.6 完善 $O_\tau = \varnothing$ 多数票与平局标记边界）
针对每折训练折 $\mathcal{D}_{\text{tr}}^{(g)}$ 中实际发生的单侧缺失事件 $e = (x_q, a, s)$（$s \in \{\text{left}, \text{right}\}$ 为缺失侧，$\bar{s}$ 为占据侧），执行纯只读检索（绝不补点、不改动预测）：

#### （1）全局边界缺失 vs. 局部候选缺失拆分
- **`GlobalExtremeMiss`**：完整训练折 $\mathcal{D}_{\text{tr}}^{(g)}$ 中维 $a$ 的缺失侧 $s$ 不存在任何样本；
- **`LocalOnlyMiss`**：$S_0$ 内该侧为空，但 $\mathcal{D}_{\text{tr}}^{(g)} \setminus S_0$ 中存在同侧样本。

#### （2）占据侧与缺失侧的对称定义、严格多数票拆分与 $O_\tau = \varnothing$ 边界规则（v0.6 核心修订）
对任意候选样本集合 $C$，采用**无隐藏平局破局的透明多数票口径**：统计 $C$ 中各类别出现频次，若存在唯一最高频类别，则记为**有效多数票（`ValidMajority`）**并检验该唯一胜出类是否等于 $y_q$（`MajorityMatch`）；若存在 $\ge 2$ 个类别并列最高频，则记为**多数票平局（`MajorityTie`）**，不强行用任意规则伪造预测标签。

1. **占据侧（$S_0$ 内相对侧 $\bar{s}$ 全体候选集合 $P(x_q, a, \bar{s}) \subseteq S_0$，单侧缺失事件下必非空）**：
   - **`PresentSideAllCandMatch%`**：$P$ 中全部候选标签等于 $y_q$ 的平均匹配率；
   - **`PresentSideValidMajorityRate%`** 与 **`PresentSideMajorityTie%`**：在非空集合 $P$ 上恒满足 `PresentSideValidMajorityRate% + PresentSideMajorityTie% == 100%`；
   - **`PresentSideMajorityMatch%`**：在 $P$ 构成有效多数票（无平局）的事件中，唯一胜出类等于 $y_q$ 的比例（若有效多数票数为 `0` 则记 `NaN`）；
   - **`PresentSideShellNeighborMatch%`**（单个占据侧壳邻居 $x_{\text{in}}$ 匹配率，仅作单点参照）与 **`S0ShellMajorityMatch%`**（原始 `SNI-Multi` 整体预测正确率）。
2. **缺失侧（仅针对 `LocalOnlyMiss` 事件，扫描 $\mathcal{D}_{\text{tr}}^{(g)} \setminus S_0$ 同侧样本）**：
   - **无距离限制最近单维外围样本 $x_{\text{out}}(x_q, a, s)$**：单维差值 $|x_{ja} - x_{qa}|$ 最小者（平局按全局欧氏距离与训练索引确定性破局），记录 **`OutsideNearestLabelMatch%`**；
   - **距离受限外围候选集合 $O_\tau(x_q, a, s)$**（固定半径倍数 $\tau \in \{1.5, 2.0\}$，非调参超参）：
     $$O_\tau(x_q, a, s) = \Big\{x_j \in \mathcal{D}_{\text{tr}}^{(g)} \setminus S_0 \;\Big|\; x_j \text{ 位于维 } a \text{ 的缺失侧 } s \text{ 且 } d(x_q, x_j) \le \tau \cdot d_{(K)}(x_q)\Big\}$$
   - **强制 $O_\tau = \varnothing$ 空候选集合标记与恒等式边界规则（v0.6 新增锁定）**：
     - **当 $O_\tau(x_q, a, s) = \varnothing$（无有效候选集合）时**：以下四项指标在该事件及对应全空聚合单元上**全部严格记为 `NaN`**：`BoundedOutsideAllCandMatch%`、`BoundedOutsideMajorityMatch%`、`BoundedOutsideValidMajorityRate%`、`BoundedOutsideMajorityTie%`；
     - **强制单独报告无有效候选集合的数量与可用率**：同步输出 **`NonEmptyOtauCount`**、**`EmptyOtauCount`**（事件级 `EventEmptyOtauCount` 与查询级 `QueryEmptyOtauCount`）以及 **`BoundedOutsideAvail%`**；
     - **恒等式严格适用范围**：**仅在非空候选集合（$O_\tau \neq \varnothing$）统计范围内**，严格满足 `BoundedOutsideValidMajorityRate% + BoundedOutsideMajorityTie% == 100%`；
     - **非空全平局边界保护**：若某聚合单元内 `NonEmptyOtauCount > 0` 但全部非空 $O_\tau$ 均为平局，则 `BoundedOutsideMajorityMatch%` 同样严格记为 **`NaN`**；
   - **误分类样本定向探针（`ErrorRescueMatch%`）**：仅在原始 `SNI-Multi` 预测错误样本上汇报 `OutsideNearest` 与非空有效多数票 `BoundedOutsideMajority` 给出正确标签 $y_q$ 的比例（无非空有效多数票时记 `NaN`）。

#### （3）距离比定义与严格零分母保护规则（严禁加 $\epsilon$）
对 `LocalOnlyMiss` 事件定义 $r_{dK} = d(x_q, x_{\text{out}})/d_{(K)}(x_q)$、$r_{d\text{In}} = d(x_q, x_{\text{out}})/d(x_q, x_{\text{in}})$、$r_{1\text{D}} = |x_{\text{out},a} - x_{qa}|/|x_{\text{in},a} - x_{qa}|$。当分母精确为 `0.0` 时对应比值**严格记为 `NaN`**，严禁添加任意 $\epsilon$，并强制独立汇报 `ZeroDenom_dK%`、`ZeroDenom_dIn%`、`ZeroDenom_1D%`。

#### （4）查询样本级聚类主推断 vs. 描述性事件级汇总
1. **主要推断单位：查询样本级聚类聚合（Query-Clustered Primary Inference）**：对每一存在 `LocalOnlyMiss` 的查询样本 $x_q$ 先在其内部所有缺失维度上等权聚合，再跨查询样本汇总；对于 $O_\tau$ 条件指标仅对其 $O_\tau \neq \varnothing$ 的非空事件取均值，全空查询样本记入 **`QueryEmptyOtauCount`** 且对应指标记 `NaN`。
2. **描述性事件级统计（Descriptive Only）**：单独落盘（`f2_counterfactual_probe_event_desc.csv`），明确标注“未去聚类、仅作描述性规模参考，不作独立显著性推断”，同步输出 `EventEmptyOtauCount`。

#### （5）反事实解释边界
即使反事实探针显示外围 $O_\tau$ 距离适中且标签纯度较高，也**仅表明缺失侧外围存在潜在信息价值（potential information value），绝不能直接证明补点入壳必能提升分类性能**。

---

## 四、诊断结论分级与后续行动 Go / No-Go 门禁

严格依据**查询样本级主要推断结果**与**非因果观察性关联证据**落入以下三类之一：
1. **情形 A（存在明确额外相对劣势关联且外围具潜在信息价值 $\to$ 值得立项设计 Step 2.4 补偿协议）**；
2. **情形 B（残余关联集中于小壳概率指标，外围纯度偏低 $\to$ 不做补点，交由概率校准/平滑阶段）**；
3. **情形 C（未见额外相对劣势关联或缺失多为全局边界/远距低纯度 $\to$ 纯诊断收官归档）**：正式关闭单侧补点支线，集中精力推进研究线 B（CMI / IAMB）与决策层（Step 2.5）。

---

## 五、隔离代码布局与测试门禁规划
- **新增诊断模块**：`src/msni/missing_side_diag.py`（纯只读诊断引擎，严禁修改 `src/sni/` 与任何 Step 2.1 冻结模块，严禁引入 GG/RNG）。
- **新增测试**：`tests/phase2/test_step2_4_missing_side_diag.py`（7 项核心门禁）。
- **新增脚本与独立输出目录**：`experiments/phase2/run_step2_4_missing_side_diag.py`、`summarize_step2_4_missing_side_diag.py`；产物落盘至 `results/phase2/step2_4_missing_side_diag/`。