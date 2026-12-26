# 样本级直亲壳选点验证实验方案（v1.0 · `JointSNI` vs. `LCC-Shell`）

## 协议元信息
- **文档版本**：v1.0（2026-12-27）
- **所属阶段**：阶段二 · 核心算法选点机制突破与定型验证
- **前置归档状态**：
  - Phase 1 原始 SNI 纯净复现（`v1.0-phase1-reproduction`）：永久只读封存；
  - Step 2.1 双轨基准评测台（`commit 650b0ae`）：永久只读封存；
  - 前序已排除/归档机制：Step 2.2A（`Heart` 诊断 / `DimCap` / `*-Dist`）、Step 2.2B-1A（边缘 `MI`）、Step 2.2B-1B（静态并行 `CMI` 对称互消）、Step 2.2C（链式逐维硬过滤）、Step 2.3（`GG/RNG` 无监督几何图）、Step 2.4（原始 SNI 单侧壳缺失只读诊断 · 情形 C）。
- **代码隔离红线**：`src/sni/` 与 Step 2.1 冻结模块（`datasets.py` / `splits.py` / `preprocessing.py` / `metrics.py` / `baselines.py`）绝对只读、零修改。

---

## 一、研究背景、核心问题与理论扣题边界

### 1. 核心科学问题
前序诊断已经锁定原始 SNI 在**壳近邻选点阶段**的三大真实病根：
1. **高维壳膨胀与大 $K$ 退化**：逐维独立选取左右近邻导致总槽位数为 $2d$，中高维（如 `sonar` $d=60$）下外围远点仅靠单维投影接近即可混入壳中（$K=20$ 时 $|S_{\text{uniq}}| = 19.89/20$），屏蔽机制失效；
2. **单维选点忽视全局局部性**：仅按 $|x_{ja} - x_{qa}|$ 选点，容易选入全局偏远的“假直亲”；
3. **离散重合平局下的 1-NN 独裁**：在混合属性数据（如 `heart`）上，离散特征 `diff == 0` 时仅将槽位授予 1-NN，导致 `SNI-Multi` 退化为 1-NN（`Agree_1NN% = 99.6%`）。

### 2. 与毕业论文题目《马尔科夫式 KNN 分类与推理》的严格边界
遵循导师明确约束（**不构造动态过程，不建立状态转移矩阵 $P$，仅以马尔科夫“只跟直亲节点相关”的局部屏蔽思想指导壳层最近邻选点**）：
- 原始 SNI 在每条 1D 属性轴上仅取紧邻左右端点 $(x_a^-, x_a^+)$，属于一维坐标链上的局部屏蔽，但高维下失效；
- 本实验直接检验两种**真正改变壳成员 $S(x_q)$ 的样本级直亲选点机制**：
  - **候选 B（`JointSNI` & `TieSplitSNI`）**：保留 SNI 轴向左右槽位骨架，引入尺度归一化联合局部选点代价 $J_a(x_j)$ 与离散平局共享；定位为**轴向局部选点改进参照**；
  - **候选 D1（`LCC-Shell`：Delaunay 抛物面提升局部凸重构壳）**：将 1D 轴向夹逼推广为多维空间局部凸包络屏蔽——通过稀疏单纯形重构将躲在内层直亲壳层背后的外围间接点权重严格置零（$w_j = 0$），实现真正的**样本级多维直亲屏蔽**。
- **严谨声明**：`LCC-Shell` 是受马尔科夫局部屏蔽思想启发的几何稀疏重构选壳机制，不宣称构造了动态马尔科夫链，亦不将 $w_j = 0$ 直接等同于样本标签的概率条件独立定理。

---

## 二、两种样本级壳选点候选机制的数学定义

给定测试样本 $x_q \in \mathbb{R}^{d_{\text{eff}}}$ 与冻结 Track B（`minmax_01 + euclidean`）初筛得到的有序 $K$ 近邻候选集 $N_K(x_q) = \{x_{(1)}, \dots, x_{(K_{\text{eff}})}\}$：

### 1. 候选 B：归一化联合局部距离选点（`JointSNI`）与平局均分（`TieSplitSNI`）
在当前候选集 $N_K(x_q)$ 内分别对单维坐标差与全局欧氏距离做尺度归一化：
$$\tilde{\delta}_{ja} = \frac{|x_{ja} - x_{qa}|}{\max_{m \in N_K} |x_{ma} - x_{qa}|}, \qquad \tilde{d}_j = \frac{d(x_q, x_j)}{\max_{m \in N_K} d(x_q, x_m)}$$
（分母为 $0$ 时对应归一化项置 $0$）。每条轴 $a$ 的左/右壳近邻按联合局部代价选取：
$$J_a(x_j) = (1 - \lambda)\,\tilde{\delta}_{ja} + \lambda\,\tilde{d}_j, \qquad \lambda \in \{0.0, 0.20, 0.35, 0.50\}$$
- **逐点等价硬约束**：当 $\lambda = 0.0$ 且 `tie_split = False` 时，强制逐点断言槽位计数、预测标签与后验概率与冻结 Step 2.1 `SNI-Multi` / `SNI-Set` **100% 逐位一致**；
- **`TieSplitSNI` 变体**（$\lambda \in \{0.0, 0.35\}$）：在单轴单侧达到最小代价（容差 $10^{-12}$）的所有并列候选点之间**均分该槽位的 $1.0$ 票**，用于独立检验打破离散 1-NN 垄断的效果。

### 2. 候选 D1：Delaunay 抛物面提升局部凸重构壳（`LCC-Shell`）
在单位单纯形 $\Delta^{K_{\text{eff}}-1} = \{w \in \mathbb{R}^{K_{\text{eff}}} \mid w_j \ge 0,\; \sum_j w_j = 1\}$ 上求解无量纲局部凸重构二次规划：
$$\min_{w \in \Delta^{K_{\text{eff}}-1}} \; \frac{1}{2}\left\|x_q - \sum_{j \in N_K(x_q)} w_j x_j\right\|_2^2 + \gamma \sum_{j \in N_K(x_q)} w_j \|x_j - x_q\|_2^2 + \frac{\varepsilon_{\text{tie}}}{2}\|w\|_2^2$$
其中：
- **抛物面提升项 $\gamma \sum_j w_j d_j^2$**（$\gamma \in \{0.01, 0.05, 0.15\}$，严格无量纲，坐标整体缩放不变）：依据局部坐标编码（LCC）/ Delaunay 抛物面提升性质，保证被内层直亲壳层几何遮挡的外围样本在最优解中**精确获得 $w_j = 0$**；
- **对称平局微正则 $\varepsilon_{\text{tie}} = 10^{-4} \cdot \mathrm{tr}(G) / K_{\text{eff}}$**：仅用于保证完全重合或对称等距点自动均分权重，不破坏外围零屏蔽；
- **零距离保护**：若存在 $d(x_q, x_j) = 0$ 的精确重合训练样本，直接在其上赋予均匀权重，其余置零；
- **活跃直亲壳定义**：$S_{\text{LCC}}(x_q) = \{x_j \in N_K(x_q) \mid w_j > \tau\}$（$\tau = 10^{-3}$，空集兜底取最大权重项）；
- **三路解耦变体（严防缩 $K$ 混杂）**：
  1. **`LCC-W`**：在 $S_{\text{LCC}}(x_q)$ 上按活跃重构权重 $w_j$ 投票；
  2. **`LCC-Set`**：在 $S_{\text{LCC}}(x_q)$ 上等权投票（纯粹隔离**选点质量**，剥离权重影响）；
  3. **`SM-kNN-LCC`**：逐样本等规模反混杂对照，取 $N_K(x_q)$ 中欧氏距离最近的 $|S_{\text{LCC}}(x_q)|$ 个样本等权投票。

---

## 三、实验范围、统计检验与验证门禁

1. **两步验证流程**：
   - **第一步（4 数据集快速试水）**：`iris`（4D 低维）、`sonar`（60D 高维大 $K$ 痛点）、`vehicle`（18D 强共线痛点）、`heart`（13D 混合离散痛点）；
   - **第二步（全量 9 冻结数据集验证）**：F2（8 纯数值：`iris`, `wine`, `breast_cancer`, `ionosphere`, `sonar`, `glass`, `vehicle`, `pima`）与严格隔离的 F3（`heart`），全部采用 Step 2.1 冻结的 5×10 = 50 折划分与 $K \in \{5, 10, 20, 30\}$。
2. **评价指标与统计检验**：
   - 分类与校准指标：`Accuracy`、`Macro-F1`（10 重复 OOF）、`Brier Score`、`Log-Loss`（$\epsilon = 10^{-6}$）；
   - 选点行为与壳结构诊断：`|S_uniq|`、`ESS`、`Jaccard vs Orig`、`MeanShellDist`、`Agree_1NN%`；
   - 显著性检验：50 折 Nadeau & Bengio 校正配对 $t$ 检验 + 单族 Holm-Bonferroni 校正（F2 $m=32$，F3 Heart $m=4$），辅以跨 F2（$N=8$）数据集的 Friedman 检验与平均秩。
3. **工程实现与 6 项单元测试门禁**：
   - 核心模块：`src/msni/shell_selection_pilot.py`；
   - 单元测试：`tests/phase2/test_shell_selection_pilot.py`（断言 $\lambda=0$ 逐点等价、$J_a$ 过滤假直亲、`TieSplit` 破独裁、`LCC-Shell` 2D 精确零外点屏蔽 / 缩放不变性 / FISTA 与 SLSQP 优化一致性、真实数据首折等价与 AST 隔离）；
   - 运行与审计脚本：`experiments/phase2/run_shell_selection_pilot.py`、`run_shell_selection_full9.py`、`summarize_shell_selection_full9.py`。