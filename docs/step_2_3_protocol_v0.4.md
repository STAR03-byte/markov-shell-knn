# Step 2.3：基于 Gabriel Graph / RNG 的样本级局部几何直亲筛选独立消融实验规范（v0.4 · 最终冻结版）

- **文档版本**：v0.4（逐项落实三轮审阅 3 项细节修订；**待最终确认后正式冻结并转入编码与实验阶段，不再继续扩展协议**）
- **所属研究线**：阶段二 · 研究线 A（样本空间几何局部邻接）第一核心步（Step 2.3）
- **研究定位**：**受马尔科夫局部性思想启发的样本空间几何直亲筛选方法**（独立单变量消融）
- **前置归档状态**：
  - Phase 1 原始 SNI 复现（`v1.0-phase1-reproduction`）：永久只读封存；
  - Step 2.1 双轨基准评测台（`commit 650b0ae`）：永久只读封存；
  - Step 2.2A（Heart 基线诊断 / `SNI-DimCap` / `*-Dist`，40 tests）：已完成并归档；
  - Step 2.2C-Proto（无监督链式逐维过滤，51 tests）：已完成并止损归档（`v2.2c-chained-proto-archived`）；
  - Step 2.2B-1A（边缘 MI 独立消融，60 tests）：已完成并归档为边缘特征加权参照（`v2.2b1a-mi-archived`）。
- **代码隔离红线**：`src/sni/` 与 Step 2.1 冻结模块（`datasets.py` / `splits.py` / `preprocessing.py` / `metrics.py` / `baselines.py`）绝对只读、零修改。

---

## 一、研究定位、核心问题与严格概念边界

### 1. 研究定位与问题溯源
Step 2.1 基线实验暴露了原始 SNI 在样本选择阶段的局限性：
1. 在高维连续数据（如 `sonar`、`ionosphere`、`breast_cancer`）及大候选规模（$K=20, 30$）下，大量外围远点进入初始候选集 $S_0 = N_K(x_q)$ 并参与成壳或抢占壳槽位，导致 `SNI-Set` 壳规模急剧膨胀（如 `sonar` $K=30$ 时 $|S_{\text{uniq}}|=29.13$，几乎退化为普通 `kNN`），`SNI-Multi` 亦在 `sonar` 上随 $K=5 \to 20$ 下跌 `-8.65%`；
2. Step 2.2C-Proto 的无监督链式逐维过滤负结果**并不意味着 Step 2.3 不可行**——二者机制存在本质差异：Step 2.2C 是沿特征顺序逐维串行、不可逆地硬淘汰候选，容易因单维波动误杀全局近邻并引发严重顺序敏感性；而 Step 2.3 是在**完整多维欧氏空间**中联合判断几何遮挡关系，不依赖任何特征遍历顺序，因此必须独立进行客观验证。

据此，Step 2.3 明确聚焦以下核心科学问题：
> **在初始 $K$ 近邻候选集 $S_0 = N_K(x_q)$ 上，依据 Gabriel Graph（GG）或 Relative Neighborhood Graph（RNG）的局部几何遮挡关系识别并剔除外围间接候选，得到直亲候选集 $N_{\text{geo}}(x_q)$ 后再执行冻结的 SNI 成壳与分类，能否改善分类准确率、大 $K$ 鲁棒性或后验概率估计质量？并且，若存在性能变化，其真实来源究竟是“几何遮挡筛选质量”、“几何直亲集上的二次成壳”，还是仅仅源于“参与投票的候选集合规模缩小”？**

### 2. 五项强制概念与实验红线
1. **严格概念边界（动机关联、数学绝不混同）**：
   - Step 2.3 定位为**受马尔科夫局部性思想启发的样本空间几何直亲筛选方法**；
   - **GG / RNG** 刻画的是**多维欧氏空间中的局部几何邻接与遮挡关系（geometric proximity / occlusion shielding）**；
   - **马尔科夫毯（Markov Blanket）** 刻画的是**概率图模型中基于条件独立性的统计结构**；
   - 二者仅在“剔除间接外围干扰、保留局部直接邻接”的研究动机上存在启发联系，**严禁**在文档、代码或论文中将 $N_{\text{GG}}(x_q)$ 或 $N_{\text{RNG}}(x_q)$ 直接称为“马尔科夫毯”，亦**严禁**宣称几何遮挡已经实现了严格的概率马尔科夫性质。
2. **严格单变量独立消融**：本阶段**不叠加** Step 2.2A 的 `DimCap` 或样本级逆距离衰减（`*-Dist`）、**不叠加** Step 2.2B 的 MI/CMI/IAMB 特征权重、**不提前引入** Step 2.4 的单侧缺失补壳机制，亦不修改原始 SNI 规则来适配新方法；一切基于冻结的 Step 2.1 Track B（`minmax_01 + euclidean`，`tol = 0.0`）独立验证。
3. **强制剥离两类混杂因素（完整保留 12 模型矩阵）**：
   - 混杂 1（**候选规模缩小效应**）：必须保留逐样本等规模对照 **`SizeMatched-kNN(GG)`** 与 **`SizeMatched-kNN(RNG)`**（$S_{\text{matched}} = \operatorname{Top}_{|N_{\text{geo}}(x_q)|}(S_0)$），用以区分“几何筛选本身的质量”与“投票邻居数量减少”；
   - 混杂 2（**纯几何筛选 vs. 几何筛选 + SNI 成壳**）：必须同时评估 **`GG-kNN` / `RNG-kNN`** 与 **`GG-SNI-{Multi,Set}` / `RNG-SNI-{Multi,Set}`**，拆解几何屏蔽与二次成壳各自的边际作用。
4. **不预设 GG 与 RNG 优劣，直面维数效应风险**：实验前不写死 GG 或 RNG 哪一个更优，亦不预设其一定优于原版 SNI；同时正视低维过度剪枝（引发高方差或 `Log-Loss` 恶化）与高维夹角趋近 $90^\circ$ 导致的零剪枝退化风险，将跨维剪枝动力学与分类指标置于同等审计地位。
5. **先冻结协议、再编码运行**：本协议经审阅冻结后，编码与实验过程中严禁边跑实验边修改主要几何判据、容差（$\varepsilon_{\text{geo}} = 10^{-12}$）或统计裁决规则。

---

## 二、实验范围与零泄漏协议

严格沿用 Step 2.1 冻结的数据文件、SHA-256 校验清单、`RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=2026)`（50 折）及 `FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)` 折内零泄漏预处理：

- **主确认评测集（F2 · 8 个纯数值数据集）**：`iris` ($d=4$)、`wine` ($d=13$)、`breast_cancer` ($d=30$)、`ionosphere` ($d_{\text{eff}}=33$，50 折恒剔除常量列 `[1]`)、`sonar` ($d=60$)、`glass` ($d=9$)、`vehicle` ($d=18$)、`pima` ($d=8$，折内训练中位数填补零缺失)。
- **混合属性补充分析集（F3 · `Heart (Statlog)`，完整 4 档 $K$ 独立运行）**：
  - 保留 `Heart` 完整的 $K \in \{5, 10, 20, 30\}$ 独立实验结果，但**严格限定为 F3 混合属性补充分析**；
  - **绝不**与 F2 的 8 个纯数值数据集合并汇总，**绝不**纳入 F2 任何统计检验族；
  - 显式保留其连续/离散（二元、名义、有序）属性混合以及整数编码欧氏距离的度量局限说明；主要用于观察几何筛选在混合属性数据上的行为特征，**不据此直接得出普遍性结论**。
- **候选规模档位**：$K \in \{5, 10, 20, 30\}$（有效候选规模记为 $K_{\text{eff}} = \min(K, n_{\text{train}})$，所有预测均在严格零泄漏前提下仅依赖训练折坐标与标签，几何筛选本身完全不使用测试标签，且测试样本间零交互）。

---

## 三、局部动态几何直亲筛选的严格数学定义与理论性质

### 1. 局部候选集与平方欧氏距离记号
对当前训练折 $\mathcal{D}_{\text{tr}} = \{(x_i, y_i)\}_{i=0}^{n_{\text{train}}-1} \subset \mathbb{R}^{d_{\text{eff}}} \times \{0,\dots,C-1\}$ 与任意测试查询样本 $x_q \in \mathbb{R}^{d_{\text{eff}}}$，先调用冻结的 `baselines.find_exact_k_neighbors(X_tr, X_te, k=K, metric="euclidean")` 得到有序初始候选集：
$$S_0 = N_K(x_q) = \big\{x_{(1)}, \dots, x_{(K_{\text{eff}})}\big\}, \qquad K_{\text{eff}} = \min(K, n_{\text{train}})$$
其中 $S_0$ 已按 `(d(x_q, x_j), train_idx)` 确定性升序排列。

全文统一采用**平方欧氏距离**作为几何遮挡判据的唯一计算量纲：
$$d^2(u, v) = \|u - v\|_2^2 = \sum_{a=1}^{d_{\text{eff}}} (u_a - v_a)^2$$
令 $\varepsilon_{\text{geo}} = 10^{-12}$（平方距离量纲）作为**固定数值稳定性容差**，用于避免浮点舍入误差将精确共球/共边界样本误判为严格内点。明确声明：**$\varepsilon_{\text{geo}} = 10^{-12}$ 是固定数值稳定性容差，而非待调优的算法超参数；跨数据集距离尺度审计仅用于核查是否存在异常数值影响，严禁根据实验结果调整 $\varepsilon_{\text{geo}}$**；全文禁止混用非平方距离 $d$ 与平方距离 $d^2$ 的容差量纲。

### 2. 统一平方距离量纲下的严格开域几何遮挡判据
在局部顶点集 $V(x_q) = \{x_q\} \cup S_0$ 中，针对每一条查询点关联候选边 $(x_q, x_j)$（$x_j \in S_0$），考察任意其他候选点 $x_m \in S_0 \setminus \{x_j\}$ 是否构成严格几何遮挡：

1. **Gabriel Graph（GG）局部直亲集 $N_{\text{GG}}(x_q)$（开直径球判据）**：
   $$\operatorname{Blocked}_{\text{GG}}(x_q, x_j, x_m) \iff d^2(x_q, x_m) + d^2(x_m, x_j) < d^2(x_q, x_j) - \varepsilon_{\text{geo}}$$
   $$N_{\text{GG}}(x_q) = \Big\{x_j \in S_0 \;\Big|\; \forall\, x_m \in S_0 \setminus \{x_j\},\; \neg\operatorname{Blocked}_{\text{GG}}(x_q, x_j, x_m)\Big\}$$
   （几何含义：$x_m$ 严格落入以线段 $\overline{x_q x_j}$ 为直径的开超球内部，即 $\angle x_q x_m x_j > 90^\circ$。）

2. **Relative Neighborhood Graph（RNG）局部直亲集 $N_{\text{RNG}}(x_q)$（开月牙 / 开双球交判据）**：
   $$\operatorname{Blocked}_{\text{RNG}}(x_q, x_j, x_m) \iff \max\!\big(d^2(x_q, x_m),\; d^2(x_m, x_j)\big) < d^2(x_q, x_j) - \varepsilon_{\text{geo}}$$
   $$N_{\text{RNG}}(x_q) = \Big\{x_j \in S_0 \;\Big|\; \forall\, x_m \in S_0 \setminus \{x_j\},\; \neg\operatorname{Blocked}_{\text{RNG}}(x_q, x_j, x_m)\Big\}$$
   （几何含义：$x_m$ 严格落入分别以 $x_q, x_j$ 为球心、以 $d(x_q, x_j)$ 为半径的两开超球之交内部。）

### 3. 理论基础：四条严格数学性质

#### 性质 1（核心理论结论）：对于查询点关联边的几何遮挡判定，局部 Top-$K$ 候选集具有精确等价性
**命题**：对任意查询样本 $x_q$ 与任意属于初始 Top-$K$ 候选集的样本 $x_j \in S_0$，在全训练集 $\mathcal{D}_{\text{tr}} \setminus \{x_j\}$ 中搜索查询点关联边 $(x_q, x_j)$ 的 GG 或 RNG 遮挡点，与仅在局部候选集 $S_0 \setminus \{x_j\}$ 中搜索**完全精确等价**（非近似）：
$$\exists\, x_m \in \mathcal{D}_{\text{tr}} \setminus \{x_j\}\;\text{使}\;\operatorname{Blocked}_{\text{geo}}(x_q, x_j, x_m) \iff \exists\, x_m \in S_0 \setminus \{x_j\}\;\text{使}\;\operatorname{Blocked}_{\text{geo}}(x_q, x_j, x_m)$$
（其中 $\text{geo} \in \{\text{GG}, \text{RNG}\}$。）

**证明**：
- **充分性（$\Leftarrow$）**：显然成立，因为 $S_0 \subseteq \mathcal{D}_{\text{tr}}$。
- **必要性（$\Rightarrow$）**：假设存在某训练样本 $x_m \in \mathcal{D}_{\text{tr}} \setminus \{x_j\}$ 遮挡边 $(x_q, x_j)$：
  - 若为 GG，由 $d^2(x_m, x_j) \ge 0$ 与 $\varepsilon_{\text{geo}} \ge 0$ 得：
    $$d^2(x_q, x_m) \le d^2(x_q, x_m) + d^2(x_m, x_j) < d^2(x_q, x_j) - \varepsilon_{\text{geo}} \le d^2(x_q, x_j)$$
  - 若为 RNG，由遮挡定义直接得：
    $$d^2(x_q, x_m) \le \max\!\big(d^2(x_q, x_m),\; d^2(x_m, x_j)\big) < d^2(x_q, x_j) - \varepsilon_{\text{geo}} \le d^2(x_q, x_j)$$
  - 两种情形均推出严格不等式 $d(x_q, x_m) < d(x_q, x_j)$。由于 $x_j \in S_0 = N_K(x_q)$，记 $S_0$ 中第 $K_{\text{eff}}$ 近邻的距离为 $d_{(K_{\text{eff}})}$，则 $d(x_q, x_j) \le d_{(K_{\text{eff}})}$，从而 $d(x_q, x_m) < d_{(K_{\text{eff}})}$。即使在第 $K_{\text{eff}}$ 近邻边界存在距离并列，严格小于 $d_{(K_{\text{eff}})}$ 的点 $x_m$ 也**必然**已经入选 $S_0$（否则与 $S_0$ 为距离最小的 $K_{\text{eff}}$ 个样本矛盾）。故 $x_m \in S_0 \setminus \{x_j\}$。证毕。

**严格表述边界**：上述精确等价性仅针对**从查询点 $x_q$ 出发指向 $x_j \in S_0$ 的查询点关联边 $(x_q, x_j)$ 的遮挡判定**。它**不意味着**在 $V(x_q) = \{x_q\} \cup S_0$ 上构造的完整局部图等于完整训练集构造的全局 GG/RNG 在 $V(x_q)$ 上的诱导子图（例如两候选点之间的边 $(x_a, x_b)$ 可能被 $S_0$ 之外的训练点遮挡；且 $S_0$ 之外也可能存在与 $x_q$ 相连的远距全局 GG/RNG 边）。本阶段算法仅评估查询点关联边 $(x_q, x_j)$（$x_j \in S_0$），因此局部计算既无近似失真，又将单样本复杂度严格控制在 $O(K_{\text{eff}}^2)$。

#### 性质 2：统一平方距离容差下的严格嵌套包含性
由于 $d^2(x_q, x_m) \ge 0$ 且 $d^2(x_m, x_j) \ge 0$，若 $d^2(x_q, x_m) + d^2(x_m, x_j) < d^2(x_q, x_j) - \varepsilon_{\text{geo}}$，则必同时满足 $d^2(x_q, x_m) < d^2(x_q, x_j) - \varepsilon_{\text{geo}}$ 与 $d^2(x_m, x_j) < d^2(x_q, x_j) - \varepsilon_{\text{geo}}$，即 $\max(d^2(x_q, x_m), d^2(x_m, x_j)) < d^2(x_q, x_j) - \varepsilon_{\text{geo}}$。因此在统一平方距离容差下（包含 $\varepsilon_{\text{geo}} = 10^{-12}$ 数值实现），GG 遮挡条件严格蕴含 RNG 遮挡条件，恒成立：
$$N_{\text{RNG}}(x_q) \subseteq N_{\text{GG}}(x_q) \subseteq S_0$$

#### 性质 3：最近邻必存活与严格非空性
记 $d_{\min}^2 = \min_{x \in S_0} d^2(x_q, x)$。对任意达到最小距离的最近邻 $x^* \in S_0$ 及任意 $x_m \in S_0 \setminus \{x^*\}$，总有 $d^2(x_q, x_m) \ge d_{\min}^2 = d^2(x_q, x^*) > d^2(x_q, x^*) - \varepsilon_{\text{geo}}$，故 $x^*$ 永不可能被任何点遮挡。对任意非空 $S_0$ 恒成立：
$$1 \le |N_{\text{RNG}}(x_q)| \le |N_{\text{GG}}(x_q)| \le K_{\text{eff}}$$
几何筛选在数学上保证候选集合本身严格非空，无需引入人为硬保底人数 $k_{\min}$。

#### 性质 4：重合样本与零距离样本安全（无相互湮灭）
- 若训练集中存在两个特征完全重合的样本 $x_j = x_m$，则 $d^2(x_q, x_m) = d^2(x_q, x_j)$ 且 $d^2(x_m, x_j) = 0$，既不满足 GG 遮挡条件也不满足 RNG 遮挡条件，二者不会相互删除；
- 若存在与查询点完全重合的零距离样本 $x_m = x_q$（$d^2(x_q, x_m) = 0$），则 $d^2(x_m, x_j) = d^2(x_q, x_j)$，于是 $d^2(x_q, x_m) + d^2(x_m, x_j) = d^2(x_q, x_j)$ 且 $\max(0, d^2(x_q, x_j)) = d^2(x_q, x_j)$，均不满足严格小于 $d^2(x_q, x_j) - \varepsilon_{\text{geo}}$，因此不会误删其他邻居，同时 $x_m$ 自身必然存活。

### 4. 与 SNI 成壳及投票的耦合方式（零新增超参，v0.4 对齐冻结实现的槽位数下界说明）
设 $N_{\text{geo}}(x_q) \in \{N_{\text{GG}}(x_q), N_{\text{RNG}}(x_q)\}$，并严格保持其在 $S_0$ 中的原始升序 `(d(x_q, x_j), train_idx)` 排列：

1. **纯几何筛选直接投票（`GG-kNN`、`RNG-kNN`）**：对 $N_{\text{geo}}(x_q)$ 中全部存活样本赋予等权 $w_j = 1$，复用冻结 `baselines._predict_from_weights` 输出未平滑后验概率与确定性平票打破预测。
2. **几何直亲屏蔽 + SNI 二次成壳（`GG-SNI-Multi`、`GG-SNI-Set`、`RNG-SNI-Multi`、`RNG-SNI-Set`）**：
   - 将候选集合 $S_0$ 替换为 $N_{\text{geo}}(x_q)$，在其上严格沿用冻结 Step 2.1 `baselines.py::compute_shell_slots_by_index` 的非严格比较规则（`tol = 0.0`：左侧条件 `diffs <= 0.0`、右侧条件 `diffs >= 0.0`、相同词典序平局打破，**不修改 Step 2.1 冻结实现**）逐维提取左右壳槽位 $c_j^{\text{multi,geo}}(x_q)$ 与去重壳掩码 $c_j^{\text{set,geo}}(x_q) = \mathbb{I}[c_j^{\text{multi,geo}}(x_q) > 0]$，分别通过 `baselines._predict_from_weights` 输出分类预测与概率。
   - **冻结实现下的总槽位数下界、单侧缺失与防御性空壳回退说明（v0.4 修订）**：
     - 结合冻结 `baselines.py::compute_shell_slots_by_index` 对零差值采用非严格比较（`diffs <= 0.0` 与 `diffs >= 0.0`）的实际行为，只要几何筛选后的候选集合 $N_{\text{geo}}(x_q)$ 非空（由性质 3 恒有 $|N_{\text{geo}}(x_q)| \ge 1$），对任意有限实值有效维度 $a \in \{1, \dots, d_{\text{eff}}\}$，至少有一侧存在壳邻居：
       - 若全部候选值均严格大于查询值（$x_{ja} > x_{qa}$），则右侧非空（左侧缺失）；
       - 若全部候选值均严格小于查询值（$x_{ja} < x_{qa}$），则左侧非空（右侧缺失）；
       - 若全部候选值均等于查询值（$x_{ja} = x_{qa}$），则左右两侧均纳入这些候选（双侧非空）；
       - 若候选值分布于查询值两侧，则两侧均非空。
     - 因此，在**当前冻结 Step 2.1 非严格比较实现**下，总槽位数严格满足理论下界：
       $$|S_{\text{slots}}(x_q)| \ge d_{\text{eff}}$$
       并恒满足槽位统计恒等式：
       $$|S_{\text{slots}}(x_q)| + \text{MissSides}(x_q) \equiv 2\, d_{\text{eff}}$$
     - **明确区分单侧缺失与全维空壳**：每个有效维度“至少有一侧非空”**并不代表**每个维度左右两侧都非空——单侧缺失（`MissSides > 0`）仍会正常发生，且几何剪枝缩小候选集后单侧缺失率可能上升，需完整记录 `MissSide%`。
     - **防御性空壳回退与异常核查机制**：实现中仍完整保留原始 SNI 的空壳回退分支（调用冻结 `baselines._predict_from_weights` 在空壳或总票权为 0 时回退至 1-NN，独立汇报 `EmptyShell%`，空壳样本的 `ESS` 与 `MaxVoteShare` 记为 `NaN`），将其明确定位为**防御性机制**。在当前冻结实现下，非空候选集合**不应**出现 `EmptyShell`（预期 `EmptyShell% == 0.00%`）；若真实实验中出现任意 `EmptyShell > 0`，必须立即触发核查，检查实现是否偏离冻结逻辑或输入是否存在数据结构异常（如 `NaN` 值或 $d_{\text{eff}} = 0$）。
3. **逐样本等规模对照（`SizeMatched-kNN(GG)`、`SizeMatched-kNN(RNG)`）**：对每个测试样本 $x_q$ 令 $m_{\text{geo}}(x_q) = |N_{\text{geo}}(x_q)|$，从冻结有序 $S_0$ 中直接截取前 $m_{\text{geo}}(x_q)$ 个欧氏最近邻 $S_{\text{matched}} = \operatorname{Top}_{m_{\text{geo}}}(S_0)$，以相同等权投票与平票规则预测。

---

## 四、12 模型对照矩阵、诊断指标定义与六族统计检验方案

### 1. 同折 12 模型完整对照矩阵（完整保留，不增删）

| 模型类别 | 模型名称 | 参与投票集合与权重 | 核心验证问题 |
| :--- | :--- | :--- | :--- |
| **冻结基线 (4)** | `kNN`, `DW-kNN`, `SNI-Multi`, `SNI-Set` | Step 2.1 冻结实现 | 原始性能与壳结构基准 |
| **几何筛选 + SNI (4)** | `GG-SNI-Multi`, `GG-SNI-Set`, `RNG-SNI-Multi`, `RNG-SNI-Set` | 在 $N_{\text{GG}}$ / $N_{\text{RNG}}$ 上执行冻结 SNI 成壳 | **确认性主问题**：几何直亲筛选 + SNI 能否改善原版 SNI？ |
| **纯几何筛选 (2)** | `GG-kNN`, `RNG-kNN` | 直接对 $N_{\text{GG}}$ / $N_{\text{RNG}}$ 等权投票 | **机制拆解**：变化来自纯几何屏蔽还是二次成壳增量？ |
| **等规模对照 (2)** | `SizeMatched-kNN(GG)`, `SizeMatched-kNN(RNG)` | $\operatorname{Top}_{|N_{\text{GG}}|}(S_0)$、$\operatorname{Top}_{|N_{\text{RNG}}|}(S_0)$ 等权投票 | **混杂排查**：几何遮挡筛选是否优于同等规模的简单距离截断？ |

### 2. 精确诊断指标定义（逐测试样本先算后汇总，不额外扩张指标）
对每个 `(dataset, K)` 及 `geo ∈ {GG, RNG}`，在每折/全 OOF 测试样本（样本数 $n_{\text{test}}$，有效候选规模 $K_{\text{eff}} = \min(K, n_{\text{train}})$）上精确定义并汇报：

1. **剪枝规模与保留率分布**：$|N_{\text{geo}}(x_q)|$ 的 `Mean / Std / Min / Q1 / Median / Q3 / Max`；逐样本保留率 $\rho_{\text{geo}}(x_q) = \dfrac{|N_{\text{geo}}(x_q)|}{K_{\text{eff}}} \in \left[\dfrac{1}{K_{\text{eff}}}, 1\right]$。
2. **两极退化探测指标（统一使用 $K_{\text{eff}}$ 并区分结构塌陷与预测一致）**：
   - **无剪枝样本占比（`NoPruning%`）**：
     $$\text{NoPruning\%} = \frac{\#\big\{x_q : |N_{\text{geo}}(x_q)| = K_{\text{eff}}\big\}}{n_{\text{test}}} \times 100\%$$
   - **单点留存样本占比（`CollapseTo1NN%`）**：
     $$\text{CollapseTo1NN\%} = \frac{\#\big\{x_q : |N_{\text{geo}}(x_q)| = 1\big\}}{n_{\text{test}}} \times 100\%$$
     *(重要区分：`CollapseTo1NN%` 仅度量“几何筛选后恰好只剩 1 个候选样本”的集合结构事件，**不等同于**模型最终预测与 `1-NN` 相同的比例 `Agree_1NN%`——当 $|N_{\text{geo}}(x_q)| > 1$ 时模型预测仍可与 `1-NN` 相同，且若存在并列最小距离点 $|N_{\text{geo}}(x_q)| \ge 2$ 时全员皆为 1-NN。二者语义独立，必须分列汇报。)*
   - **GG/RNG 集合重合率（`GG_eq_RNG%`）**：$\dfrac{\#\{x_q : N_{\text{GG}}(x_q) = N_{\text{RNG}}(x_q)\}}{n_{\text{test}}} \times 100\%$。
3. **成壳结构与投票动力学**：屏蔽前后唯一壳规模 $|S_{\text{uniq}}|$、总槽位数 $|S_{\text{slots}}|$、单侧边界缺失率 `MissSide%`（满足 $|S_{\text{slots}}| + \text{MissSides} \equiv 2 d_{\text{eff}}$，直接为 Step 2.4 提供联动依据）、防御性空壳率 `EmptyShell%`（当前冻结实现下预期为 `0.00%`）、有效投票样本数 `ESS`、最大票权 `MaxVoteShare`、以及 `Agree_1NN%`（单独汇报，并与 `CollapseTo1NN%` 区分）。
4. **硬预测变动分解**：相对对应原版 SNI（`SNI-Multi` 或 `SNI-Set`）的 `Flip%`、`Fix%`（错改对）与 `Break%`（对改错）。
5. **跨数据集平方距离尺度与容差审计（固定容差原则）**：在 `run_meta.json`（及预检审计输出）中记录各数据集 Track B 下候选对的最小非零平方距离 $d_{\min, >0}^2$、最大平方距离 $d_{\max}^2$，以及落入边界微带 $|(d^2_{qm} + d^2_{mj}) - d^2_{qj}| \le 10^{-9}$（GG）与 $|\max(d^2_{qm}, d^2_{mj}) - d^2_{qj}| \le 10^{-9}$（RNG）的候选对比例，以确认固定容差 $\varepsilon_{\text{geo}} = 10^{-12}$ 在不同特征维数（$d \in [4, 60]$）与距离尺度下不造成异常剪枝偏移；**明确锁定不根据实验结果调整 $\varepsilon_{\text{geo}}$**。
6. **计算开销**：记录单数据集平均几何图构建与全流程耗时。

### 3. 评测指标、六个预先指定独立 Holm 检验族与确认性/支持性解释边界（v0.4 修订）

#### （1）主次指标分层与次要指标 Holm 校正范围
- **唯一主要确认性指标**：**`Accuracy`**（10 次重复完整 OOF `Mean ± Std`；50 折 Nadeau & Bengio 校正配对 $t$ 检验）。**`Accuracy` 独立承担主要确认性裁决。**
- **三个次要支持性指标**：**`Macro-F1`**、**`Brier Score`**（多分类总和定义，范围 $[0, 2]$）、**`Log-Loss`**（统一截断 $\epsilon = 10^{-6}$ 后重归一化）。
- **指标内独立 Holm 校正范围与跨指标边界**：
  1. **按 `(指标, 检验族)` 独立执行 Holm 校正**：四种指标（`Accuracy`、`Macro-F1`、`Brier`、`Log-Loss`）**各自独立形成校正范围**，在六个预先指定检验族内部**按指标分别执行** Holm-Bonferroni 步降校正（例如在 `F2-Primary-GG` 内，四个指标各自按 $m=64$ 独立计算 `p_holm_family`，并各自按 $m=128$ 独立计算 `p_holm_primary128`）；
  2. **跨指标不控制整体 FWER**：四种指标之间**不合并**校正，即本协议**不控制跨多个指标的整体 FWER**；
  3. **次要指标严格限定为支持性解释**：`Macro-F1`、`Brier`、`Log-Loss` 的指标内 Holm 显著结果**仅用于支持性解释**（如类别不平衡稳健性、后验概率校准表现与阶段三代价敏感推理的机制参考），**绝不改变、替代或推翻 `Accuracy` 的主要确认性结论**。

#### （2）六个预先指定独立 Holm-Bonferroni 检验族（指标内分别校正，Nadeau & Bengio 50 折校正双侧 $t$ 检验，`corr = 0.27, df = 49`，$\alpha = 0.05$）

| 序号 | 检验族名称 | 单指标内覆盖范围与族规模 $m$ | 分析层级（确认性 vs. 支持性） | 具体配对比较 |
| :---: | :--- | :---: | :---: | :--- |
| **1** | **`F2-Primary-GG`** | 8 纯数值 × 4 $K$ × 2 基底（**$m = 64$**） | **主要确认性分析（仅当实验前预先指定 GG 为唯一确认性对象）** | `GG-SNI-Multi vs SNI-Multi` (32) + `GG-SNI-Set vs SNI-Set` (32) |
| **2** | **`F2-Primary-RNG`** | 8 纯数值 × 4 $K$ × 2 基底（**$m = 64$**） | **主要确认性分析（仅当实验前预先指定 RNG 为唯一确认性对象）** | `RNG-SNI-Multi vs SNI-Multi` (32) + `RNG-SNI-Set vs SNI-Set` (32) |
| **3** | **`F2-Mechanism-ShellOnGeom`** | 8 纯数值 × 4 $K$ × 4 对（**$m = 128$**） | **支持性 · 机制解释** | `{GG-SNI-Multi, GG-SNI-Set} vs GG-kNN` (64) + `{RNG-SNI-Multi, RNG-SNI-Set} vs RNG-kNN` (64) |
| **4** | **`F2-Confound-GeomVsSizeMatched`** | 8 纯数值 × 4 $K$ × 2 对（**$m = 64$**） | **支持性 · 混杂排查** | `GG-kNN vs SizeMatched-kNN(GG)` (32) + `RNG-kNN vs SizeMatched-kNN(RNG)` (32) |
| **5** | **`F2-Aux-vs-External`** | 8 纯数值 × 4 $K$ × 8 对（**$m = 256$**） | **支持性 · 外部基线对照** | `{GG, RNG} × {SNI-Multi, SNI-Set}` vs `{kNN, DW-kNN}` |
| **6** | **`F3-Heart-Separate`** | Heart × 4 $K$ × 4 对（**$m = 16$**） | **补充分析 · 混合属性专项** | `Heart` 上 `{GG, RNG} × {SNI-Multi, SNI-Set}` vs 匹配原版 SNI 基底 |

*(同步在每个指标内附报 **`p_holm_primary128`**：合并 `F2-Primary-GG` 与 `F2-Primary-RNG` 共 128 项比较的联合 Holm 校正值；另在各固定 $K$ 下对 8 纯数值数据集执行辅助 Friedman + Iman-Davenport + 正态近似 Bonferroni-Dunn-Holm 跨数据集检验，显式标注 `auxiliary_low_power_n_datasets_8`。)*

#### （3）六项强制统计解释边界（含单方法声明的预先指定前提，v0.4 修订）
1. **族内 FWER 控制**：每个 `(指标, 检验族)` 内部使用 Holm-Bonferroni 步降校正控制该单元内的 FWER（$\alpha = 0.05$）；
2. **跨族与跨指标 FWER 边界**：六个检验族之间、以及四个指标之间**均不自动控制整体 FWER**；
3. **确认性结论唯一指标**：仅 **`Accuracy`** 在 Primary 族上承担主要确认性结论；次要指标（`Macro-F1` / `Brier` / `Log-Loss`）仅作支持性解释；
4. **两个 Primary 族与单方法确认性声明的预先指定前提（v0.4 明确锁定，杜绝选择偏差）**：
   - **单方法 64 项族的严格前提**：只有在**实验结果产生之前**，已经明确预先指定 GG（或 RNG）作为**唯一确认性研究对象**时，才允许依据对应的 64 项检验族（`F2-Primary-GG` 或 `F2-Primary-RNG`）进行单方法确认性声明；
   - **双候选实验下的强制 128 项合并校正**：若 GG 与 RNG **同时作为候选方法参与实验**（本阶段 Step 2.3 未在实验前预设 GG 与 RNG 哪一个更优），并在观察实验结果后从中选择表现更好的一个，或者宣称 GG/RNG 方法族整体有效，则**必须**使用合并 128 项比较的 **`p_holm_primary128`（$m = 128$）**；**严禁**在观察结果后将胜出方法事后重新包装为“预先指定的单一方法”以套用 64 项口径；
5. **严禁跨族挑显著**：`Mechanism`、`Confound`、`Auxiliary` 与 `Heart (F3)` 四个检验族严格限定用于机制解释、混杂排查、外部对照与混合属性补充观察；严禁从支持性/补充检验族中挑选个别显著结果，进而宣称整体假设获得全面验证；
6. **固定容差不回调**：$\varepsilon_{\text{geo}} = 10^{-12}$ 一经冻结即全程锁定，不依据实验结果微调。

#### （4）事前锁定的客观裁决规则与结论适用范围分级（v0.4 修订）
1. **“统计显著退化”唯一正式定义**：在对应独立 Holm 校正范围内，配对差值不利于待评模型（`Accuracy / Macro-F1` 的 $\Delta < 0$，或 `Brier / Log-Loss` 的 $\Delta > 0$）且 $p_{\text{Holm}} < 0.05$。（仅满足 $p_{\text{raw}} < 0.05$ 者仅作描述性观察备注。）
2. **确认性有效信号判定（Strong Confirmatory Signal，仅基于主指标 `Accuracy`）**：
   - **检验口径选择规则（严格受限于上述预先指定前提）**：
     - **口径 2a · 预先指定单一方法的 64 项口径**：**仅当**实验结果产生前已预先指定 GG（或 RNG）为唯一确认性对象时，方可使用对应 `F2-Primary-GG`（$m=64$）或 `F2-Primary-RNG`（$m=64$）：要求 `Accuracy` 上至少 1 项 Holm 显著正向改善、该族 64 项**零 Holm 显著退化**，且在 `F2-Confound-GeomVsSizeMatched` 中对应几何方法未出现系统性显著劣于 `SizeMatched-kNN` 的混杂反证；
     - **口径 2b · 双候选方法族整体 / 结果后择优的 128 项口径（Step 2.3 实际默认确认口径）**：因本实验同时评估 GG 与 RNG 且未预先指定唯一胜出者，若宣称 GG/RNG 方法族整体有效或根据实验结果择优推荐其中一种方法，**必须**在合并 128 项口径 **`p_holm_primary128`** 的 `Accuracy` 上至少 1 项正向改善（$p_{\text{Holm,128}} < 0.05$），且在合并 128 项口径下所宣称方法（及整体方法族）**零 Holm 显著退化**，同时通过 `F2-Confound-GeomVsSizeMatched` 混杂排查（排除纯缩圈假象）。
   - **三层级结论适用范围解释规则（v0.4 新增，严禁以偏概全）**：即使满足上述确认性信号判定标准，**绝不能仅凭单个显著单元格就把整个 GG 或 RNG 方法认定为通用有效改进**，必须严格依据显著结果的空间分布将结论限定于以下三个层级之一：
     1. **层级 1 · 局部有效信号（Local Effective Signal）**：仅在某一个数据集、单一 $K$ 值或单一 SNI 基底上出现 Holm 显著改善；结论只能严格表述为“该特定实验条件下存在有效信号”，不得外推为跨数据集或跨尺度通用改进；
     2. **层级 2 · 条件性优势（Conditional Advantage）**：在部分数据集（例如特定低中维场景）或特定 $K$ 范围（例如大 $K \in \{20, 30\}$）内呈现显著改善，但优势具有明显场景依赖性（例如高维因 `NoPruning%` 接近 100% 退化为无剪枝）；结论须显式绑定生效条件与边界；
     3. **层级 3 · 跨场景稳定优势（Cross-Scenario Stable Advantage）**：在**多个数据集、多个 $K$ 档位**上呈现方向一致的改善，并有相应 Holm 显著统计证据支持且无显著退化与混杂反证，方可讨论该方法具有较稳定的跨场景优势。
3. **支持性 / 场景 / 校准信号（Supportive Conditional / Calibration Signal）**：
   - 未达上述 `Accuracy` 确认性信号标准，但出现以下情形之一：① 在特定大 $K \in \{20, 30\}$ 下呈现清晰方向性趋势但受高维零剪枝限制；② 在次要支持性指标（`Macro-F1`、`Brier`、`Log-Loss`）各自的指标内 Primary 族（及双候选评估时的 `p_holm_primary128`）上出现 Holm 显著改善且无全面退化；
   - 须明确界定生效维度区间并同样遵循上述场景边界克制原则，**严格按支持性发现归档，不改变 `Accuracy` 的主要确认性结论**。
4. **无足够证据（Insufficient Evidence / Negative Result）**：
   - 若在 `Accuracy` 的适用 Primary 确认口径（Step 2.3 双候选默认采用 `p_holm_primary128`）上均无 Holm 显著改善（或伴随显著退化），或性能变化被 `SizeMatched-kNN` 证实完全源于规模缩减甚至劣于等规模距离截断；
   - 客观记录为“当前实验未能提供足够证据支持局部 GG/RNG 几何直亲筛选改善 SNI 通用分类准确率”，完整保留跨维 `NoPruning%`、`CollapseTo1NN%`、`MissSide%` 联动与次要指标诊断数据，衔接 Step 2.4。

---

## 五、隔离代码布局与测试门禁规划（协议冻结后实施）

### 1. 文件与产物布局（严守只读隔离红线）
- **新增核心模块**：`src/msni/geom_shield.py`
  - `extract_gabriel_and_rng_masks(...)`：统一平方距离量纲（$\varepsilon_{\text{geo}} = 10^{-12}$）的局部 GG / RNG 掩码提取（同时提供显式三重循环标量参考实现与批量向量化实现）；
  - `audit_squared_distance_scale(...)`：各数据集平方距离量纲范围与边界容差微带审计工具；
  - `evaluate_geom_shield_on_fold(...)`：同折复用预计算 $K=30$ 冻结近邻，一次性产出 `GG/RNG-kNN`、`GG/RNG-SNI-{Multi,Set}`、`SizeMatched-kNN({GG,RNG})` 及完整逐样本诊断量（保留冻结非严格比较成壳行为与防御性空壳回退机制）。
- **新增测试门禁**：`tests/phase2/test_step2_3_geom_shield.py`（10 项确定性单元测试与集成/隔离门禁，全量 `pytest -v` 预期达到 `60 + 10 = 70 passed`）。
- **新增运行与只读审计脚本**：
  - `experiments/phase2/run_step2_3_geom_shield.py`（支持 `--log` 自动记录至 `docs/auto_run_log.md`）；
  - `experiments/phase2/summarize_step2_3_geom_shield.py`（只读读取全部产物，打印完整审计表、防御性 `EmptyShell%` 异常检查，以及严格区分三层级适用范围与 `Primary128` 择优口径的客观裁决）。
- **独立输出目录**：`results/phase2/step2_3_geom_shield/`（共 8 个结构化输出文件）：
  1. `f2_folds_r10_full.csv`（F2 8 数据集 × 12 模型 × 4 $K$ × 50 折明细）
  2. `f2_oof_repeats_r10_full.csv`（F2 10 次重复 OOF 明细）
  3. `f2_summary_r10_full.csv`（F2 12 模型 10 次重复 `Mean ± Std` 汇总）
  4. `f2_paired_tests.csv`（4 指标 × F2 五个检验族的 Nadeau & Bengio 检验 + 指标内 `p_holm_family` + 指标内 `p_holm_primary128` + 95% CI）
  5. `f2_geom_diagnostics.csv`（$|N_{\text{geo}}|$ 分布、$\rho_{\text{geo}}$、`NoPruning%`、`CollapseTo1NN%`、`GG_eq_RNG%`、`Agree_1NN%`、$|S_{\text{uniq}}|$、$|S_{\text{slots}}|$、`MissSide%`、`EmptyShell%`、`ESS`、`MaxVoteShare`、`Flip/Fix/Break%`）
  6. `f3_heart_summary_and_tests.csv`（Heart 独立 4 档 $K$ 汇总与 4 指标 `F3-Heart-Separate` 检验结果）
  7. `f3_heart_diagnostics.csv`（Heart 独立几何与 `Agree_1NN%` / `CollapseTo1NN%` / `EmptyShell%` 诊断）
  8. `run_meta.json`（Python/NumPy/SciPy/sklearn 版本、SHA-256、$\varepsilon_{\text{geo}}$ 锁定值、跨数据集平方距离尺度审计摘要与各数据集耗时）

### 2. 必备单元测试门禁清单（10 项，编码时强制 100% 通过）
1. **2D 几何解析手算精确验证**：构造显式覆盖钝角（$\angle qmj > 90^\circ$，GG/RNG 均遮挡）、月牙内锐角（$60^\circ < \angle qmj < 90^\circ$，GG 保留、RNG 遮挡）、精确直角共球（$\angle qmj = 90^\circ$，开域下 GG 保留）与共线夹点（均遮挡）的 2D 合成案例，精确断言 GG 与 RNG 掩码。
2. **局部 Top-$K$ 精确等价性门禁（验证性质 1）**：在多组随机合成数据与含第 $K$ 近邻距离并列的边界数据上，分别在完整训练集 $\mathcal{D}_{\text{tr}}$ 与局部 Top-$K$ 集合 $S_0$ 上判定 $x_j \in S_0$ 的查询点关联边遮挡状态，断言二者 **100% 逐位一致**。
3. **三条数学性质恒等门禁**：断言 ① 统一平方容差下 $N_{\text{RNG}}(x_q) \subseteq N_{\text{GG}}(x_q) \subseteq S_0$；② 所有 1-NN 必存活且 $|N_{\text{RNG}}| \ge 1$；③ 重合训练样本 $x_j = x_m$ 及零距离样本 $x_m = x_q$ 不发生相互湮灭或错误删除。
4. **无剪枝精确退化恒等门禁**：在满足 $|N_{\text{GG}}| = |N_{\text{RNG}}| = K_{\text{eff}}$ 的正交合成点集上，断言 `GG/RNG-kNN == kNN`、`GG/RNG-SNI-Multi == SNI-Multi`、`GG/RNG-SNI-Set == SNI-Set`（`atol=1e-12`）。
5. **标量参考实现 vs. 批量向量化实现 100% 等价门禁**：在合成数据与冻结真实数据（`iris`、`sonar`、`heart` 首折）上验证向量化实现与三重循环定义完全一致。
6. **平方距离容差边界与跨尺度稳定性门禁**：在精确共球与共月牙边界附近构造平方距离微扰 $\Delta d^2 \in \{-10^{-8}, -10^{-11}, -10^{-14}, 0, +10^{-14}, +10^{-8}\}$ 验证 $\varepsilon_{\text{geo}} = 10^{-12}$ 判定无歧义；并在冻结数据集首折上运行平方距离尺度审计，验证不同维度下无异常数值坍塌。
7. **`SizeMatched-kNN` 与诊断口径门禁**：验证逐样本长度精确等于 $|N_{\text{geo}}|$、无剪枝时恒等冻结 `kNN`、篡改测试标签对几何筛选零影响；验证 $K > n_{\text{train}}$ 时 `NoPruning%` 以 $K_{\text{eff}}$ 为分母正确统计，且构造案例验证 `CollapseTo1NN%` 与 `Agree_1NN%` 明确分离。
8. **冻结非严格成壳下界校验与防御性空壳回退合成门禁（v0.4 修订）**：
   - 构造查询样本与全部筛选后候选样本在指定特征维上取值完全相等（如均为 `0.5`）的合成用例，验证在冻结 Step 2.1 非严格比较（`diffs <= 0.0` / `diffs >= 0.0`）下，该维左右两侧均非空、满足 $|S_{\text{slots}}| \ge d_{\text{eff}}$ 且 $|S_{\text{slots}}| + \text{MissSides} \equiv 2 d_{\text{eff}}$，同时验证单侧缺失维（全大于或全小于查询值）正常产生 `MissSides += 1` 且 `EmptyShell% == 0.0%`；
   - **防御性分支覆盖测试（显式注明非正常实验预期可达状态）**：显式构造人工零槽位/空壳输入直接送入预测与诊断包装层，验证防御性空壳回退分支能确定性回退至 1-NN 独热概率、准确计入 `EmptyShell%` 并将空壳样本的 `ESS` 与 `MaxVoteShare` 严格记为 `NaN`，全程无报错。
9. **真实冻结数据集成冒烟测试**：验证 `iris`、`sonar`、`heart` 首折上全 12 模型概率合法（和为 1、无 NaN/Inf）、$|S_{\text{slots}}| \ge d_{\text{eff}}$、$|S_{\text{slots}}| + \text{MissSides} \equiv 2 d_{\text{eff}}$ 且 `EmptyShell% == 0.0%`（若非零则失败报警）。
10. **只读隔离与零回归门禁**：AST 静态检查确认 `geom_shield.py` 不导入 `src/sni/`，`src/sni/` 与 Step 2.1 冻结模块零改动，既有 60 项测试全部通过。
