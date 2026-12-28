# Step 2.2C-Proto：链式逐维过滤原型实验规范（v0.4 定稿版）

* **文档版本**：v0.4（定稿版，基于 v0.3 落实 7 组排列确定性去重、`TieSkip%` 概念修正、`Chained - SizeMatched` 配对差值口径及数据集子种子唯一性检查）
* **所属阶段**：阶段二 · 独立探索原型线（`Step 2.2C-Proto`，优先于 `Step 2.2B` 执行，与 `Step 2.2B` 特征依赖线严格隔离、暂不融合）
* **代码基线**：`STAR03-byte/markov-shell-knn`（阶段一 `src/sni/` 永久只读封存；Step 2.1 既有冻结模块零改动；Step 2.2A 归档保持不动）
* **当前状态**：规范终审定稿（**本轮仅修订规范，暂未进入编码**）

---

## 一、研究定位与克制边界

本原型旨在将“链式逐维过滤（Chained Sequential Attribute Filtering）”形式化为可复现、可审计的独立候选筛选机制，并在纯数值分类任务上进行探索性诊断。规范严格遵守以下五项定位边界：

1. **算法实质定位**：链式逐维过滤是一种建立在初始 $K$ 近邻集合 $S_0 = N_K(x_q)$ 上的**递进式候选子集筛选机制**，每一步仅在上一层幸存集合中依据当前单一特征继续缩圈。
2. **与原始 SNI 的关系**：该机制**目前不等于完整替代**原始 SNI 的全维度壳构造过程；它仅检验“串行嵌套缩圈”能否从 $N_K(x_q)$ 中选出更有价值的局部近邻子集。
3. **与马尔科夫理论的边界**：候选集合满足嵌套关系 $S_0 \supseteq S_1 \supseteq \dots \supseteq S_T$ **不等于**已经建立严格的马尔科夫链，也**不等于**证明了样本或特征层面的马尔科夫条件独立性质。本阶段统一称为“链式逐维过滤”，不将其包装或命名为马尔科夫链算法。
4. **贡献判定原则与等规模剥离**：
   * 由于冻结基线 `SNI-Set` 已经具备壳近邻去重机制，本原型**不能仅以“减少重复选点”作为主要贡献**；
   * 由于链式过滤的最终集合大小 $|S_{\mathrm{final}}|$ 通常小于初始 $K$，若仅与固定 $K$ 的基线对比，无法区分性能变化究竟源于“候选集合筛选质量”还是源于“参与投票的邻居数量减少”。因此本规范强制引入 **`SizeMatched-kNN` 辅助等规模对照**，核心拷问：**在参与投票的样本数量完全相同（$m = |S_{\mathrm{final}}|$）的情况下，链式逐维过滤是否优于直接选择最近的 $m$ 个邻居？**
5. **探索性原型属性**：本轮实验仅用于摸底机制行为（顺序敏感性、每层缩圈动态、平局与单侧缺失触发率、初步性能与等规模对照表现），**不做正式确认性假设检验，也不因个别数据集或个别参数下准确率上升就认定算法有效**。

---

## 二、实验范围与隔离红线

### 1. 实验数据集范围：纯数值为核心，Heart 严格限定单配置边界观察

严格复用 Step 2.1 冻结的数据文件、版本、`SHA-256` 校验清单及 `RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=2026)` 分层交叉验证划分（共 50 折）。本轮明确区分**核心评测集**与**低成本边界观察用例**：

| 分组定位 | 数据集名称 | 样本 $\times$ 原始维 | 类别数 | 折内特殊处理（严格沿用 Step 2.1 冻结规则） | 本轮运行规模与统计口径 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **核心评测集（8 个纯数值 · F2）** | `iris` | $150 \times 4$ | 3 | 全连续，折内 `minmax_01` | 完整原型网格（6 变体 $\times$ 7 参数 $\times$ 7 排列），单独汇总统计 |
| **核心评测集（8 个纯数值 · F2）** | `wine` | $178 \times 13$ | 3 | 全连续，折内 `minmax_01` | 完整原型网格 |
| **核心评测集（8 个纯数值 · F2）** | `breast_cancer` | $569 \times 30$ | 2 | 全连续，折内 `minmax_01` | 完整原型网格 |
| **核心评测集（8 个纯数值 · F2）** | `ionosphere` | $351 \times 34$ | 2 | 折内剔除零方差常量列 `[1]`，有效维 $d_{\mathrm{eff}}=33$ | 完整原型网格 |
| **核心评测集（8 个纯数值 · F2）** | `sonar` | $208 \times 60$ | 2 | 全连续，折内 `minmax_01` | 完整原型网格 |
| **核心评测集（8 个纯数值 · F2）** | `glass` | $214 \times 9$ | 6 | $5 \times 10$ 折分层（每折全 6 类覆盖） | 完整原型网格 |
| **核心评测集（8 个纯数值 · F2）** | `vehicle` | $846 \times 18$ | 4 | 全数值，折内 `minmax_01` | 完整原型网格 |
| **核心评测集（8 个纯数值 · F2）** | `pima` | $768 \times 8$ | 2 | 5 个非零生理列零值转 NaN，严格折内训练中位数填补 | 完整原型网格 |
| **边界观察用例（混合属性 · 独立表）** | `heart` (Statlog) | $270 \times 13$ | 2 | 5 连续 + 3 二元 + 3 名义 + 2 有序，直接沿用数值编码管线 | **严格限定 1 组代表性配置**，绝不与 8 纯数值混合统计 |

**关于 `Heart` 低成本边界观察用例的五项强制约定**：

* **严格限制计算规模**：`Heart` **不运行**完整的 `6 个算法变体 × 7 组参数 × 7 组特征排列` 网格，**仅运行以下 1 组代表性配置**（复用冻结的 50 折划分）：
  * `K = 20`
  * `k_min = 5`
  * `selector = "nearest_1d"`
  * `tie_policy = "tie_cut"`
  * `schedule = "fixed_half"`
  * `feature_order = "orig"`
* **观察内容**：仅记录该单配置下的基本分类性能（Accuracy、Macro-F1、Brier、Log-Loss，附同折冻结基线与 `SizeMatched-kNN` 对照）、最终集合规模分布及 `Agree_1NN%`。
* **不开发混合属性专门机制**：不为 `Heart` 单独构建连续/二值/名义/有序混合距离体系，也不在原型中新增专门的混合属性处理模块。
* **独立存储与单独标记**：`Heart` 的输出表格独立命名并显式标注为 `exploratory_boundary_observation`，不计入 8 个纯数值数据集的任何汇总均值或排名统计，也不作为算法有效性的主要证据。
* **明确度量局限声明**：沿用现有预处理与数值编码运行 `Heart` 时，必须在报告中明确声明——名义属性的整数编码不具备真实的数值大小与欧氏距离意义，因此 `Heart` 上的结果只能反映原管线下的机械行为边界，**不能**解释为严格的属性语义相似性，也**不能**据此推导普遍性算法结论。

### 2. 协议与代码隔离红线

* **主协议 Track B**：统一采用 `minmax_01` + 标准欧氏距离（`euclidean`），精确零容差 `tol = 0.0`（与 `DEFAULT_SHELL_TOL = 0.0` 一致）。
* **零数据泄漏**：所有归一化、中位数填补、零方差列剔除均严格在当前训练折 `(X_tr, y_tr)` 上拟合后变换测试折；严禁使用训练标签 `y_tr` 或测试标签 `y_te` 进行任何特征排序、特征加权、超参选择或算法调整。
* **冻结目录只读**：严禁修改 `src/sni/` 及 Step 2.1 冻结模块（`datasets.py`、`splits.py`、`preprocessing.py`、`metrics.py`、`baselines.py`）。
* **新增文件范围**：所有新代码仅限写入 `src/msni/`、`experiments/phase2/`、`tests/phase2/` 及独立结果目录 `results/phase2/step2_2c_chained_proto/`。

---

## 三、算法形式化定义

### 1. 统一符号约定

* 当前折预处理后的训练集为 $\mathcal{D}_{\mathrm{tr}} = \{(x_j, y_j)\}_{j=0}^{N_{\mathrm{tr}}-1}$，其中 $x_j \in \mathbb{R}^{d_{\mathrm{eff}}}$ 为第 $j$ 个训练样本特征向量，$y_j \in \{0, \dots, C-1\}$ 为其离散类别标签，$j$ 为训练折内样本索引。
* 单个待测查询样本统一记为 $x_q \in \mathbb{R}^{d_{\mathrm{eff}}}$（全文不使用 $y$ 表示查询样本，$y$ 严格保留给类别标签）。
* 给定一个不含重复维度的特征遍历排列 $\pi = (a_1, a_2, \dots, a_{d_{\mathrm{eff}}})$，其中 $\{a_1, \dots, a_{d_{\mathrm{eff}}}\} = \{0, \dots, d_{\mathrm{eff}}-1\}$。

### 2. 初始状态与嵌套状态转移

* **初始候选集合 $S_0$**：直接复用冻结的 `baselines.find_exact_k_neighbors(X_tr, X_te, k=K, metric="euclidean")` 获取距离 $x_q$ 最近的 $K$ 个训练样本索引（平局按全局欧氏距离升序 $\to$ 训练索引 $j$ 升序确定性打破），记：
  $$S_0 = N_K(x_q), \qquad |S_0| = K$$
* **链式逐维状态转移**：在未满足停止条件前，第 $t$ 步（$t = 1, 2, \dots$）仅依据特征 $a_t$ 在上一层幸存集合 $S_{t-1}$ 中执行筛选：
  $$S_t = \mathcal{T}\big(S_{t-1},\; a_t,\; x_q,\; m_t\big) \subseteq S_{t-1}$$
  整个过程严格满足单调嵌套不变式：
  $$S_0 \supseteq S_1 \supseteq S_2 \supseteq \dots \supseteq S_T$$
  每一步不再回溯 $S_0$ 中已被淘汰的样本。

### 3. 单步属性差值与确定性全序

在第 $t$ 步面对特征 $a_t$ 时，对每个幸存候选样本 $j \in S_{t-1}$ 定义：

* 带符号单维差：$\Delta_{j, a_t} = x_{j, a_t} - x_{q, a_t}$
* 单维绝对距离：$\delta_{j, a_t} = |\Delta_{j, a_t}|$
* **确定性全序关键字（与 Step 2.1 词典序严格一致）**：
  $$\mathrm{key}_t(j) = \Big(\delta_{j, a_t},\; d_{\mathrm{global}}(x_j, x_q),\; j\Big)$$
  其中 $d_{\mathrm{global}}(x_j, x_q) = \|x_j - x_q\|_2$ 为折内标准欧氏距离，用于在前一项平局时提供完全确定性排序。

### 4. 候选容量缩圈调度 $m_t$

设目标最小容量为 $k_{\min} \ge 1$，且因进入第 $t$ 步时尚未停机，恒满足 $|S_{t-1}| > k_{\min}$。原型对比两种容量调度策略：

1. **`fixed_half`（固定比例砍半调度）**：
   $$m_t = \max\Big(k_{\min},\; \big\lceil 0.5 \cdot |S_{t-1}| \big\rceil\Big)$$
   由于 $|S_{t-1}| > k_{\min} \ge 3$（即 $|S_{t-1}| \ge 4$），每步恒满足 $k_{\min} \le m_t < |S_{t-1}|$。
2. **`dim_adaptive`（绝对目标曲线维度自适应调度）**：
   预先由 $(K, k_{\min}, d_{\mathrm{eff}})$ 唯一确定绝对目标容量曲线 $c_t$（$t = 1, \dots, d_{\mathrm{eff}}$）：
   $$c_t = \begin{cases} \max\Big(k_{\min},\; \big\lceil K \cdot (k_{\min}/K)^{t / d_{\mathrm{eff}}} \big\rceil\Big), & 1 \le t < d_{\mathrm{eff}} \\ k_{\min}, & t = d_{\mathrm{eff}} \end{cases}$$
   *(说明：在终步 $t = d_{\mathrm{eff}}$ 显式锚定 $c_{d_{\mathrm{eff}}} = k_{\min}$，避免浮点幂运算舍入误差导致终步目标漂移为 $k_{\min}+1$。)*

   第 $t$ 步的目标保留容量定义为：
   $$m_t = \min\big(|S_{t-1}|,\; c_t\big)$$

   **与 `tie_keep` 的交互规则（固定口径）**：严格采用上述**绝对目标容量曲线**，不因前一步 `tie_keep` 导致 $|S_{t-1}| > c_{t-1}$ 而重新计算后续容量曲线；第 $t$ 步仍然直接按照预定义的 $c_t$ 计算 $m_t = \min(|S_{t-1}|, c_t)$。

### 5. 单步筛选算子 $\mathcal{T}$ 与平局策略边界

本原型保留两种筛选算子与两种平局策略，但**严格限定平局策略的适用边界**：

| 组合编号 | 筛选算子 `selector` | 平局策略 `tie_policy` | 允许性 | 机制说明 |
| :---: | :--- | :--- | :---: | :--- |
| V1 | `nearest_1d` | `tie_cut` | 允许 | 单维最近截断至精确 $m_t$ 个 |
| V2 | `nearest_1d` | `tie_keep` | 允许 | 单维最近，保留第 $m_t$ 名边界上的全部等距平局 |
| V3 | `bilateral_balanced` | `tie_cut` | 允许 | 固定容量 $m_t$ 下零差值优先 + 左右平衡交替选取 |
| — | `bilateral_balanced` | `tie_keep` | **禁止** | 不为形式统一引入复杂的三区平局扩张逻辑 |

两种筛选算子的精确数学定义如下：

#### （1）`nearest_1d`（单维最近缩圈）

将 $S_{t-1}$ 按 $\mathrm{key}_t(j)$ 升序排列为 $(j_{(1)}, j_{(2)}, \dots, j_{(|S_{t-1}|)})$：

* **`tie_cut`**：直接截断取前 $m_t$ 个样本，即 $S_t = \{j_{(1)}, \dots, j_{(m_t)}\}$，严格满足 $|S_t| = m_t$。
* **`tie_keep`**：令第 $m_t$ 名样本的单维绝对距离为边界阈值 $\delta_t^* = \delta_{j_{(m_t)}, a_t}$，保留 $S_{t-1}$ 中所有单维距离不超过 $\delta_t^*$ 的样本：
  $$S_t = \big\{j \in S_{t-1} \;\big|\; \delta_{j, a_t} \le \delta_t^*\big\}$$
  满足 $m_t \le |S_t| \le |S_{t-1}|$。若 $S_{t-1}$ 中全部样本均满足 $\delta_{j, a_t} \le \delta_t^*$，即因边界平局扩张覆盖整个当前候选集合，导致 $|S_t| = |S_{t-1}|$，本步未发生实际收缩。

#### （2）`bilateral_balanced`（固定容量双侧平衡缩圈，仅 `tie_cut`）

在精确零容差 `tol = 0.0` 下，将 $S_{t-1}$ 划分为三个两两互斥的有序列表（各列表内部均按 $\mathrm{key}_t(j)$ 升序排列）：

* 零差值列表：$E_t = \{j \in S_{t-1} \mid \Delta_{j, a_t} = 0\}$
* 严格左侧列表：$L_t = \{j \in S_{t-1} \mid \Delta_{j, a_t} < 0\}$
* 严格右侧列表：$R_t = \{j \in S_{t-1} \mid \Delta_{j, a_t} > 0\}$

按以下确定性步骤精确选满 $m_t$ 个样本（恒满足 $|S_t| = m_t$）：

1. **零差值优先纳入**：从 $E_t$ 队首依次选取 $n_E = \min(|E_t|, m_t)$ 个样本，记剩余名额 $q_t = m_t - n_E$。
2. **双侧成对交替选取**：当 $q_t \ge 2$ 且 $L_t, R_t$ 均非空时，每轮从 $L_t$ 队首取 1 个、从 $R_t$ 队首取 1 个（共取 2 个），直至 $q_t < 2$ 或至少一侧耗尽。
3. **奇数单名额确定性决胜**：若上述循环结束后 $q_t = 1$ 且剩余的 $L_t, R_t$ 均非空，比较当前 $L_t$ 队首与 $R_t$ 队首的 $\mathrm{key}_t(\cdot)$，选取关键字更小者（完全确定性，不偏袒左或右）。
4. **单侧缺失/耗尽顺延补足**：若 $q_t > 0$ 且其中一侧为空（初始即空或交替过程中先耗尽），直接从另一侧剩余队首顺延补足全部 $q_t$ 个名额。

### 6. 停止条件、兜底机制与最终预测

* **停止条件**：
  * 若初始即满足 $|S_0| \le k_{\min}$，不执行筛选（$T = 0, S_{\mathrm{final}} = S_0$；本原型所选 7 组参数均满足 $K > k_{\min}$，此条款仅作为通用算法完备性定义及单元测试退化边界）。
  * 在执行完第 $t$ 步（$t \ge 1$）后，若满足 $|S_t| \le k_{\min}$ 或 $t = d_{\mathrm{eff}}$，则立即停止迭代，记录停机深度 $T = t$ 及最终候选集合 $S_{\mathrm{final}} = S_T$。
* **不引入额外复杂机制**：本原型（v0.4）**不增加**阈值型过滤、**不增加**自适应扩 $K$、**不增加**额外复杂回退规则。在 Top-$m_t$ 框架下恒有 $|S_{\mathrm{final}}| \ge k_{\min} \ge 1$，数学上保证非空。
* **最终投票与概率估计**：对最终唯一集合 $S_{\mathrm{final}}$ 中的每个样本赋予等权 $w_j = 1$（天然无重复计票），直接复用 Step 2.1 `baselines._predict_from_weights` 的确定性平票打破规则（训练折全局类频次 $\to$ $S_{\mathrm{final}}$ 内最近单点距离 $\to$ 类别索引升序）及未平滑后验概率 $\hat{p}_c(x_q) = \frac{1}{|S_{\mathrm{final}}|}\sum_{j \in S_{\mathrm{final}}} \mathbb{I}[y_j = c]$。

---

## 四、实验网格与对照设计

### 1. 算法配置矩阵（8 纯数值核心集共 6 个变体；Heart 仅 1 个代表性配置）

* **8 纯数值核心集（F2）**：由 3 组有效 `(selector, tie_policy)` $\times$ 2 组 `schedule` 构成：
  1. `nearest_1d + tie_cut + fixed_half`
  2. `nearest_1d + tie_cut + dim_adaptive`
  3. `nearest_1d + tie_keep + fixed_half`
  4. `nearest_1d + tie_keep + dim_adaptive`
  5. `bilateral_balanced + tie_cut + fixed_half`
  6. `bilateral_balanced + tie_cut + dim_adaptive`
* **Heart 边界观察用例**：仅运行配置 1（`nearest_1d + tie_cut + fixed_half`）在 `K=20, k_min=5, feature_order="orig"` 下的单点观察。

### 2. $(K, k_{\min})$ 参数组合（8 纯数值核心集共 7 组）

| 初始候选规模 $K$ | 目标最小容量 $k_{\min}$ | 组合数 | 说明 |
| :---: | :---: | :---: | :--- |
| `5` | `3` | 1 | **剔除 `(5, 5)`**，避免 $T=0$ 零步退化为普通 `5-NN` |
| `10` | `3`, `5` | 2 | 中小 $K$ 缩圈对照 |
| `20` | `3`, `5` | 2 | 中大 $K$ 缩圈对照 |
| `30` | `3`, `5` | 2 | 大 $K$ 高维缩圈对照 |

### 3. 特征顺序敏感性探针、`SHA-256` 稳定子种子与确定性去重规则

对 8 个纯数值核心集（及折内剔除零方差列后的 $d_{\mathrm{eff}}$ 维特征索引 $0, \dots, d_{\mathrm{eff}}-1$），在**完全不使用类别标签**的前提下固定生成 7 组**互不重复**的特征排列：`orig`、`rev` 以及 `perm_0 .. perm_4`。

#### （1）稳定子种子生成公式（严禁使用 Python 内置 `hash()`）

给定规范化数据集名称字符串 `dataset_name`（如 `"iris"`、`"sonar"` 等小写标准名，按 UTF-8 编码），采用 `hashlib.sha256` 计算 32 位确定性无符号整数子种子：

$$\mathrm{digest\_int}(\mathrm{dataset\_name}) = \mathrm{int}\Big(\mathrm{SHA256}\big(\mathrm{dataset\_name}.\mathrm{encode}(\text{"utf-8"})\big).\mathrm{hexdigest}()[:8],\; 16\Big)$$

$$\mathrm{seed}_{\mathrm{ds}} = \big(2026 + \mathrm{digest\_int}(\mathrm{dataset\_name})\big) \bmod 2^{32}$$

#### （2）7 组特征排列的确定性去重生成算法

1. **前置可行性校验**：要求 $d_{\mathrm{eff}}! \ge 7$（本轮 8 个纯数值核心集中最小有效维为 `iris` 的 $d_{\mathrm{eff}}=4$，$4!=24 \ge 7$，满足条件）。
2. **固定基准排列**：先固定 `orig` $= (0, 1, \dots, d_{\mathrm{eff}}-1)$ 与 `rev` $= (d_{\mathrm{eff}}-1, \dots, 1, 0)$，初始化已选集合 $\mathcal{U} = \{\mathrm{orig}, \mathrm{rev}\}$。
3. **确定性去重采样**：使用 `rng = np.random.default_rng(seed_ds)` 初始化独立随机数生成器，循环调用 `cand = tuple(rng.permutation(d_eff).tolist())`：
   * 若 `cand` 已存在于 $\mathcal{U}$ 中，则丢弃并继续下一次抽样；
   * 否则将其加入 $\mathcal{U}$ 并按顺序记为下一个 `perm_i`；
   * 直至获得 5 个互不重复且均不等于 `orig`、`rev` 的随机排列 `perm_0 .. perm_4`。
4. **强制唯一性断言**：生成结束后执行显式断言，确保最终实际唯一排列数严格等于 7（`assert len(set(perms.values())) == 7`）。

#### （3）稳定性与独立性声明（含本轮数据集子种子唯一性检查）

* 同一数据集跨进程、跨平台、跨运行生成完全一致的子种子与 7 组唯一排列；
* 不同数据集基于各自规范化名称独立派生确定性子种子（注：32 位截断哈希在理论上不能对任意字符串排除哈希碰撞，因此实验入口与单元测试必须对本轮实际数据集集合显式执行 `seed_ds` 唯一性检查，确保本轮各数据集子种子互不碰撞）；
* 同一数据集的 50 折与全部算法配置共享同一套 7 组唯一排列；
* 全过程不接触任何训练或测试类别标签。

### 4. 实验对照体系：冻结基线 + `SizeMatched-kNN` 辅助等规模对照

1. **四种冻结基线（主对照，保持不变）**：在完全相同的 50 折划分与相同 $K \in \{5, 10, 20, 30\}$ 下，直接对照 Step 2.1 冻结基线：`kNN`、`DW-kNN`、`SNI-Multi`、`SNI-Set`（`Heart` 边界观察额外对照 `1-NN` 预测一致率）。
2. **`SizeMatched-kNN` 辅助等规模对照（独立实现于新增代码，不修改 Step 2.1 冻结模块）**：
   * 对于当前配置、当前排列下每个测试样本 $x_q$，取链式逐维过滤输出最终集合的大小：
     $$m(x_q) = \big|S_{\mathrm{final}}(x_q)\big|$$
   * 直接从该样本的初始 $K$ 近邻集合 $S_0 = N_K(x_q)$ 中，按照全局欧氏距离升序（平局按训练索引升序，即直接切片已排序的 `S_0[:m]`）取前 $m(x_q)$ 个样本：
     $$S_{\mathrm{matched}}(x_q) = \operatorname{Top}_{m(x_q)}(S_0)$$
   * 对 $S_{\mathrm{matched}}(x_q)$ 施加与链式逐维过滤**完全相同的等权投票、平票打破规则及未平滑后验概率公式**进行预测。
   * **严格配对差值统计口径**：在同一数据集、同一算法配置（含同一特征排列）、同一折分、同一重复 $r \in \{1, \dots, 10\}$ 下，先计算两种方法的配对指标差值：
     $$\Delta_r = \mathrm{Metric}_{\mathrm{Chained}, r} - \mathrm{Metric}_{\mathrm{SizeMatched}, r}$$
     再对 10 次重复的 $\Delta_r$ 计算 `Mean ± Std` 汇报。**严禁**将两个方法各自的 10 次重复均值简单相减后，再将其当作配对差值统计（此规定仅用于明确描述性统计口径，不增加正式假设检验）。
   * 其余约束：逐样本匹配 $m(x_q)$；不使用测试标签；作为辅助对照不替代现有四种冻结基线；单独报告其 `Accuracy`、`Macro-F1`、`Brier Score` 与 `Log-Loss`。

---

## 五、诊断指标与严格配对统计口径

所有逐样本诊断量均**先对单个测试样本计算，再按折/全 OOF 汇总**；不同特征顺序之间的比较严格限定在**同一数据集、同一折、同一个测试样本 $x_q$** 上进行配对计算。

### 1. 候选规模与缩圈动力学指标

* **最终集合大小分布**（跨全部 OOF 测试样本汇总）：$|S_{\mathrm{final}}|$ 的 **`Min`、`Q1`、`Median`、`Q3`、`Max`**（附 `Mean` 作辅助参考）。
* **最终集合保留率**（逐样本计算后汇总均值与分位数）：
  $$\rho(x_q) = \frac{|S_{\mathrm{final}}(x_q)|}{K} \in \left[\frac{k_{\min}}{K},\; 1\right]$$
* **每层缩圈率**（对第 $t \in \{1, \dots, T(x_q)\}$ 个实际执行步逐样本计算）：
  $$R_t(x_q) = \frac{|S_{t-1}(x_q)| - |S_t(x_q)|}{|S_{t-1}(x_q)|} \in [0, 1]$$
  汇总输出：① 全执行步平均每层缩圈率 `MeanStepShrinkRate`；② 首步缩圈率均值 `MeanR1`；③ 按步深 $t$ 分组的缩圈剖面表。
* **停机深度指标**：`AvgStopDepth`、`StopDepthRatio`（逐样本 $T(x_q)/d_{\mathrm{eff}}$ 均值）、`EarlyStop%`（$T(x_q) < d_{\mathrm{eff}}$ 样本占比）。

### 2. 平局与单侧缺失专项诊断指标

* **`TieExpand%`**（仅 `nearest_1d + tie_keep` 有效，其余记 `NaN`）：全部已执行步中，因边界平局扩张导致 $|S_t| > m_t$ 的步数占比。
* **`TieSkip%`**（仅 `nearest_1d + tie_keep` 有效，其余记 `NaN`）：全部已执行步中，原本请求严格收缩（$m_t < |S_{t-1}|$），但**因边界平局扩张覆盖整个当前候选集合，导致本步未发生实际收缩**（$|S_t| = |S_{t-1}|$）的步数占比。（同时单独记录 `CeilingPlateau%`，即 `dim_adaptive` 向上取整导致的 $m_t = |S_{t-1}|$ 自然平台步占比，不与 `TieSkip%` 混淆。）
* **单侧缺失双指标**：
  * **`SideAbsent%`**：已执行步中，当前候选集 $S_{t-1}$ 至少有一侧为空（$|L_t| = 0 \lor |R_t| = 0$）的步数占比。
  * **`UniMissStep%`**（仅 `bilateral_balanced` 有效，`nearest_1d` 记 `NaN`）：已执行步中，算法实际需要左右交替/平衡选取（$q_t = m_t - |E_t| > 0$）但至少一侧不存在足够可用候选点、被迫顺延补足的步数占比：
    $$\mathrm{UniMissStep}_t = \mathbb{I}\Big[\, q_t > 0 \;\land\; \min\big(|L_t|,\; |R_t|\big) < \lceil q_t / 2 \rceil \,\Big]$$

### 3. 特征顺序敏感性指标（8 纯数值核心集，同一折同一样本严格配对）

对 21 对无序特征排列 $(\pi_u, \pi_v)$（$u < v$），在同一折、同一个测试样本 $x_q$ 上配对计算：

* **最终集合 Jaccard 相似度**：
  $$J_{u,v}(x_q) = \frac{\big|S_{\mathrm{final}}^{(\pi_u)}(x_q) \cap S_{\mathrm{final}}^{(\pi_v)}(x_q)\big|}{\big|S_{\mathrm{final}}^{(\pi_u)}(x_q) \cup S_{\mathrm{final}}^{(\pi_v)}(x_q)\big|} \in [0, 1]$$
  汇总汇报两层清晰口径：① 样本-配对级：`Jaccard_Mean`、`Jaccard_Min`、`Jaccard_Std`；② 排列对级：`PairJaccard_Mean`、`PairJaccard_Min`、`PairJaccard_Std`。
* **预测翻转率（Flip）**：
  $$\mathrm{Flip}_{u,v}(x_q) = \mathbb{I}\Big[\hat{y}^{(\pi_u)}(x_q) \neq \hat{y}^{(\pi_v)}(x_q)\Big]$$
  先对每对排列计算全 OOF 平均翻转率 $\overline{\mathrm{Flip}}_{u,v}$，再跨 21 对汇总汇报 **`Flip_Mean`** 与 **`Flip_Max`**。
* **性能顺序波动**：跨 7 组特征排列的 10 次重复均值 Accuracy 极差 `Acc_OrderRange` 与标准差 `Acc_OrderStd`。

### 4. 分类性能摸底指标（探索性对照）

沿用 Step 2.1 `metrics.py` 精确定义，按 10 次重复的 `Mean ± Std` 汇报：

* 链式逐维过滤自身的 `Accuracy`、`Macro-F1`、`Brier Score`、`Log-Loss`；
* 对应辅助对照 **`SizeMatched-kNN`** 的 `Accuracy`、`Macro-F1`、`Brier Score`、`Log-Loss`（单独成列/独立明细表汇报），以及严格按 10 次重复配对计算的差值 $\Delta_r = \mathrm{Metric}_{\mathrm{Chained}, r} - \mathrm{Metric}_{\mathrm{SizeMatched}, r}$ 的 `Mean ± Std`；
* 同折四种冻结基线（`kNN`、`DW-kNN`、`SNI-Multi`、`SNI-Set`）对照；
* `Heart` 单配置边界观察附加项：`Agree_1NN%`。

---

## 六、代码架构与测试门禁规划（定稿确认后实施）

### 1. 隔离文件布局

* `src/msni/chained_filter.py`：链式逐维过滤核心模块 + `SHA-256` 稳定去重特征排列生成函数 + `SizeMatched-kNN` 辅助等规模对照独立实现（不修改 `baselines.py`）。
* `tests/phase2/test_step2_2c_chained_proto.py`：确定性单元测试与隔离门禁。
* `experiments/phase2/run_step2_2c_chained_proto.py`：8 纯数值核心集（完整网格）+ `Heart`（单配置边界观察）原型运行脚本，写入元信息 `run_meta.json`。
* `results/phase2/step2_2c_chained_proto/`：独立输出目录，包含：
  * `core_f2_performance.csv`（8 纯数值：链式配置 + 同折冻结基线性能对照）
  * `core_f2_size_matched_comparison.csv`（8 纯数值：`SizeMatched-kNN` 独立指标与 10 次重复配对差值 $\Delta_r$ 的 `Mean ± Std` 对照表）
  * `core_f2_diagnostics.csv`（8 纯数值：规模五数分布、缩圈率、保留率、平局与单侧缺失汇总）
  * `core_f2_order_sensitivity.csv`（8 纯数值：21 对 Jaccard / Flip / Acc 顺序波动）
  * `core_f2_step_shrink_profile.csv`（8 纯数值：按步深 $t$ 的缩圈率剖面）
  * `boundary_heart_observation.csv`（`Heart` 单配置独立边界观察表，含 `SizeMatched-kNN`、配对 $\Delta_r$、冻结基线、`Agree_1NN%` 及度量局限声明字段）

### 2. 必备单元测试门禁清单（编码时强制 100% 通过）

1. **集合严格嵌套与索引合法性**：断言 $S_0 \supseteq S_1 \supseteq \dots \supseteq S_T$，每步元素无重复且非空，$|S_{\mathrm{final}}| \ge k_{\min}$。
2. **人工手算全配置精确验证**：构造小规模合成数据，逐一核对手算结果：`nearest_1d + tie_cut`、`nearest_1d + tie_keep`（含非全员相同但边界平局覆盖全集如 `[0, 1, 1, 1], m=2` 触发 `TieSkip` 的用例）、`bilateral_balanced + tie_cut`（含零差值填满、左右交替、奇数名额 $\mathrm{key}_t$ 决胜、单侧初始为空与交替中途耗尽）。
3. **非法配置防御性报错**：传入 `(bilateral_balanced, tie_keep)` 或非法参数（如 `k_min <= 0`、含重复维度的 $\pi$）时显式抛出 `ValueError`。
4. **`dim_adaptive` 与 `tie_keep` 绝对目标曲线验证**：验证终步 $c_{d_{\mathrm{eff}}} \equiv k_{\min}$ 无浮点漂移，且前步发生 `tie_keep` 扩张后，后续步严格使用原始绝对目标 $c_t$ 而不重算曲线。
5. **双指标单侧缺失精确验证**：验证当 $|E_t| \ge m_t$ 且 $|L_t|=0$ 时，`SideAbsent = 1` 而 `UniMissStep = 0`；验证当 $q_t > 0$ 且交替耗尽一侧时 `UniMissStep = 1`。
6. **`SizeMatched-kNN` 等规模对照与配对差值验证**：
   * 验证每个测试样本严格满足 $|S_{\mathrm{matched}}(x_q)| \equiv |S_{\mathrm{final}}(x_q)|$ 且 $S_{\mathrm{matched}}(x_q) = \operatorname{Top}_{m}(S_0)$；
   * 验证当 $m(x_q) \equiv m_0$ 为常数时，`SizeMatched-kNN` 与冻结 `kNN(K=m_0)` 预测结果及后验概率 100% 一致；
   * 验证当 `tie_keep` 导致不同样本拥有不同 $m(x_q)$ 时，逐样本精确匹配各自长度且绝不接触测试标签；
   * 验证 10 次重复配对差值 $\Delta_r = \mathrm{Metric}_{\mathrm{Chained}, r} - \mathrm{Metric}_{\mathrm{SizeMatched}, r}$ 的 `Mean ± Std` 计算逻辑（确保 `Std` 反映配对差值波动而非两均值相减）。
7. **`SHA-256` 稳定子种子与 7 组唯一排列验证**：
   * 验证同一 `dataset_name` 跨次调用生成完全一致的 `seed_ds` 与 7 组排列，不依赖 Python 内置 `hash()`，且零标签输入；
   * 对本轮实际 8 个纯数值数据集（及 `heart`）显式验证生成的 `seed_ds` 全部互不碰撞（唯一性检查）；
   * 重点覆盖 **`iris`（4 维）等低维数据集**，断言生成的 7 组排列（`orig`、`rev`、`perm_0 .. perm_4`）严格互不重复（唯一数 $= 7$）。
8. **退化边界与只读隔离门禁**：验证 $K \le k_{\min}$ 时 $T = 0$ 且与 `kNN` 100% 一致；验证 `R_t`、`rho`、同折同一样本配对 `Jaccard` / `Flip` 恒等式；验证 `Heart` 仅执行单配置；AST / 文件指纹门禁确认 `src/sni/` 与 Step 2.1 冻结模块零改动，且原 40 项 `pytest` 全绿无回归。

---

## 七、明确标记为「待验证」的开放事项（实验前不提前写死）

以下问题严禁在原型规范中预先下结论，必须等待 `Step 2.2C-Proto` 实证数据产出后再作客观判断：

1. **核心有效性及等规模净增益待验证**：在 8 个纯数值数据集上，链式逐维过滤是否真正在 Accuracy / Macro-F1 / Brier / Log-Loss 上优于四种冻结基线；**更关键地，在投票样本数完全相同的情况下，它是否优于 `SizeMatched-kNN`**。
2. **顺序敏感性严重程度待验证**：7 组无监督唯一特征排列下的 `Jaccard` 重合率与 `Flip` 翻转率究竟有多高；`dim_adaptive` 能否显著缓解顺序敏感性，以及是否因此产生“引入 Step 2.2B 特征依赖排序来指导链式顺序”的真实需求。
3. **算子与调度优劣待验证**：`nearest_1d` 与 `bilateral_balanced`、`fixed_half` 与 `dim_adaptive`、`tie_cut` 与 `tie_keep` 各自在不同维度上的实际机制得失。
4. **后续扩展必要性待验证**：是否需要为单侧缺失设计专门补偿、是否需要引入阈值型过滤或自适应初始 $K$，均待观察 `SideAbsent%`、`UniMissStep%` 与缩圈剖面后再决定。
5. **论文路线归属待验证**：链式逐维过滤最终是晋升为正式确认性实验的核心改进模块、作为与 Step 2.2B（MI / CMI / mRMR / IAMB）结合的候选底座，还是客观归档并回归纯特征依赖路线，完全以实验数据为依据。