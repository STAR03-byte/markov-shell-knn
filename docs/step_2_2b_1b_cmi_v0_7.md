# Step 2.2B-1B：CMI 估计器可行性与可靠性预实验方案（v0.7 · 终审定稿版）

## 附：v0.6 → v0.7 修改对照表

| 序号 | 修改项 | v0.6 原表述 / 遗留问题 | v0.7 终审修订内容 | 涉及章节 |
| :---: | :--- | :--- | :--- | :---: |
| **1** | 修正单侧精确配对符号检验的正式统计假设 | 将 $H_0: \mathrm{median}(D) \le 0$ 写作等价于 $P(D > 0 \mid D \neq 0) \le 0.5$；存在零差值时该等价关系一般不成立。 | 正式检验假设修改为 **$H_0: P(D > 0 \mid D \neq 0) \le 0.5$ vs. $H_1: P(D > 0 \mid D \neq 0) > 0.5$**（剔除零差值后直接检验非零差值中的正向符号概率）；保留全部统计输出字段，并明确 **`median(d)` 与 `IQR(d)` 仅作为描述性统计量**，不再称为该符号检验直接检验的参数。 | 第四节 1 |
| **2** | 明确 `SentinelEventUpperHalf% < 10%` 的定位 | 未显式将其与统计假阳性率区隔。 | 明确将 `SentinelEventUpperHalf% < 10%` 定位为**经验零校准准入门槛（empirical zero-calibration entry threshold）**，而非统计假阳性率（FPR）。 | 第四节 2、第四节 6 |
| **3** | 补充 E1 单点类别忽略样本比例与有效样本覆盖率 | 仅说明忽略单点类并记录告警，未强制要求输出具体比例字段。 | 明确要求 E1 同步报告忽略单点类别的样本比例 **`SingletonIgnoredSample%`（$1 - n_{\mathcal{V}}/n$）** 及有效样本覆盖率 **`EffectiveSampleCoverage%`（$n_{\mathcal{V}}/n$）**。 | 第三节 2、第四节 3、第五节门禁 5 |

*(保留项核验：未新增数据集、估计器、模型变体或实验阶段；仍仅研究估计器统计可靠性，不接入 SNI 分类公式，不宣称发现马尔科夫毯。)*

---

## 协议元信息
- **文档版本**：v0.7（终审定稿版；本预实验阶段**严禁**将 CMI 分数接入 SNI 距离或投票公式，确认冻结后即可进入编码）
- **所属研究线**：阶段二 · 研究线 B（特征空间条件统计依赖）第二独立步 · 阶段一（可行性预实验；与研究线 A 的 Step 2.4 独立并行，不重新引入 GG/RNG）
- **核心定位**：有监督特征级条件统计依赖（CMI）估计器的统计可靠性与有限样本边界诊断
- **前置归档状态**：Phase 1 原始 SNI（`v1.0-phase1-reproduction`）与 Step 2.1 双轨基准评测台（`commit 650b0ae`）永久只读封存；Step 2.2A、Step 2.2C-Proto、Step 2.2B-1A（`v2.2b1a-mi-archived`，实证发现 `sonar` 高维降噪正向而 `vehicle` 强共线反噬）、Step 2.3（`v2.3-geom-shield-archived`）已完成并归档。
- **代码隔离红线**：`src/sni/` 与 Step 2.1 冻结模块（`datasets.py` / `splits.py` / `preprocessing.py` / `metrics.py` / `baselines.py`）绝对只读、零修改。

---

## 一、研究目标、核心问题与严格概念边界

### 1. 研究目标与四个核心前置问题
Step 2.2B-1A 的实证表明，边缘互信息 $I(X_j; Y)$ 在强共线特征团簇（如 `vehicle`）上会重复叠加权重、压制条件互补特征；Step 2.3 进一步表明，无监督样本空间局部几何不足以替代有监督特征依赖分析。然而，在有限样本高维连续数据（尤其是 `sonar`：$n = 208$、每训练折 $n_{\text{tr}} \approx 166$、$d = 60$）上，条件互信息 $I(X_j; Y \mid Z)$ 尤其是全条件集 $I(X_j; Y \mid X_{-j})$ 极易遭遇维数灾难、偏差失控与跨折排序失稳。

本预实验刻意**不涉及任何 SNI 分类器改造**，在 2 组真值已知合成基准（每组 30 次独立数据生成重复）+ 4 个代表性冻结真实数据集上，系统回答：
1. **条件维数 $|Z|$ 的可靠性边界**：从 $|Z|=0$（边缘 MI）经低维条件集（$|Z| \in \{1, 2, 3\}$）到全条件集（$|Z|=d_{\text{eff}}-1$），CMI 估计在何种维数与样本量下保持可控偏差与稳定排序，又在何处失效？
2. **估计器与参数敏感性**：主候选类条件共享半径 kNN-CMI 估计器（E1）在不同 $k_{\text{CMI}} \in \{3, 5, 7\}$ 下的稳定性如何？在 $|Z|=1$ 上与分箱条件近似估计器（E2）作为跨估计器族参照时排序一致性如何？
3. **有限样本偏差、选择偏差与样本量影响**：通过 30 次独立合成重复校准、`Z1-MinPair` 向下选择偏差审计、真实数据哨兵纯噪声对比（与同折 MI 公平配对），以及训练折分层下采样（50% / 75% / 100%），系统量化偏差与波动。
4. **与边缘 MI 的实质差异（重点看 `vehicle`）**：统计可靠的低维 CMI 方案是否相对边缘 MI 产生可解释、可复现的排序重排，从而具备扩展至 F2 全 8 数据集的科学依据？

### 2. 六项强制概念与实验红线
1. **严格区分四类概念**：MI 为边缘统计关联 $I(X_j; Y)$；CMI 为给定条件集 $Z$ 的条件统计依赖 $I(X_j; Y \mid Z)$；mRMR 为相关–冗余启发式特征选择（暂缓）；IAMB 为基于条件独立性检验的马尔科夫毯发现算法（保留于 Step 2.2B-2）。**严禁**将任何 CMI 分数称为“马尔科夫毯权重”，亦**严禁**因 CMI 非零即宣称特征属于 $\mathrm{MB}(Y)$。
2. **不预设 $I(X_j; Y \mid X_{-j})$ 可靠**：全条件集 `ZFull`（$|Z|=d_{\text{eff}}-1$）显式定位为**高维压力对照项**，客观接受其在 `sonar`（$|Z|=59$）甚至 `breast_cancer`（$|Z|=29$）上可能严重失效。
3. **严禁接入 SNI 分类公式**：不实现 `SNI-Multi-CMI`，不输出任何分类准确率，不以分类指标反向挑选估计器或超参。
4. **严格折内零泄漏**：所有预处理（`FoldPreprocessor(norm_mode="minmax_01", drop_zero_variance=True)`）、条件集 $Z_j$ 选取、分箱切点与 CMI 估计全部严格限定于训练折内部，测试折特征与标签绝对零参与。
5. **同时留存未截断原始值与非负截断值**：同时记录原始未截断估计值 $\hat{I}_{\text{raw}}$（用于审计正/负系统偏差与配对符号检验）和非负截断值 $\hat{I}_+ = \max(0, \hat{I}_{\text{raw}})$（用于非负排序、哨兵上半区指示器与集中度预览）。
6. **后续双层架构保持开放假设**：未来“特征层条件依赖/马尔科夫毯 + 样本层局部成壳”的双层结构仅作远期开放假设，本协议不写死任何融合公式。

---

## 二、实验范围：2 组独立重复合成基准 + 4 个代表性真实数据集

### 1. 合成真值基准（Ground-Truth Calibration，$R_{\text{synth}} = 30$ 次独立数据生成重复）
S1 与 S2 均采用 **$R_{\text{synth}} = 30$ 个确定性独立数据生成种子**（由 SHA-256 按 `(benchmark_tag, rep_idx)` 派生，禁用 Python 内置 `hash()`）；对每次独立生成数据集 $r \in \{0, \dots, 29\}$，内部执行 5 折分层交叉验证（每折独立执行折内 `minmax_01` 与 CMI 估计），先求该次重复的 5 折均值，最终严格以 **$R_{\text{synth}} = 30$ 次独立生成重复作为主要统计推断单位**（绝不将 $30 \times 5 = 150$ 个折估计视作 150 个独立样本做假设检验）：

1. **合成基准 S1（冗余坍缩 + 高维噪声压力 + `Z1-MinPair` 向下选择偏差审计）**：
   - 核心 DGP：$X_1 \sim \mathcal{N}(0, 1)$，$X_2 = 0.85 X_1 + \sqrt{1-0.85^2}\varepsilon_2$（$\varepsilon_2 \sim \mathcal{N}(0, 1)$ 独立于 $X_1$），$Y^* = \mathbb{I}[X_1 > 0]$ 并以独立翻转率 $\eta = 0.10$ 生成 $Y$（理论 $I(X_1; Y) \approx 0.3681\text{ nats}$、$I(X_2; Y \mid X_1) = 0$）；
   - 高维噪声填充：$d_{\text{noise}} \in \{2, 16, 28, 58\}$ 列独立标准正态噪声（总维数 $d \in \{4, 18, 30, 60\}$），样本量 $n \in \{160, 400\}$，每组 `(d, n)` 执行 30 次独立生成重复；
   - 检验目标：① 冗余特征 $X_2$ 条件化于 $X_1$ 后的坍缩幅度；② 随 $d \to 60$ 纯噪声维的跨重复偏差与波动；③ 专门审计 `Z1-MinPair` 在主信号 $X_1$ 与噪声维上相对单固定噪声条件 $\hat{I}(X_1; Y \mid X_{\text{noise}})$ 的向下选择偏移 $\Delta_{\text{sel}}(d, n)$。
2. **合成基准 S2（共线冗余 vs. 条件互补分离测试，含 S2-XOR Oracle 独立重复统计）**：
   - $n = 400$、5 维连续特征、$R_{\text{synth}} = 30$ 次独立生成重复（每次内部 5 折分层 CV）：$X_1 \sim \mathcal{N}(0, 1)$，强共线副本 $X_2 = 0.90 X_1 + \sqrt{1-0.90^2}\varepsilon_2$，$X_3 \sim \mathcal{N}(0, 1)$ 独立于 $(X_1, X_2)$，$X_4, X_5 \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1)$ 为纯噪声；
   - **S2-Linear（线性互补）**：$Y^* = \mathbb{I}[X_1 + 0.8 X_3 > 0]$（$\eta = 0.10$），检验 CMI 能否压低冗余副本 $X_2$ 并保留/提升互补特征 $X_3$；
   - **S2-XOR（非线性纯条件互补 + Oracle 条件集检验）**：$Y^* = \mathbb{I}[X_1 \cdot X_3 > 0]$（$\eta = 0.10$；理论边缘 $I(X_1; Y) = I(X_3; Y) = 0$，条件 $I(X_1; Y \mid X_3) > 0, I(X_3; Y \mid X_1) > 0$）：
     - **S2-XOR Oracle 定位**：因 $X_1 \perp X_3$，基于相关性的 `Z1-TopCorr` 会将 $X_1$ 条件化于共线副本 $X_2$ 而非 $X_3$；为严格分离“估计器本身检出非线性协同的能力”与“相关性条件集选择器的盲区”，在 S2-XOR 上专门设立 **Oracle 条件集评估**：对信号维采用已知真实互补条件 $Z_{\text{oracle}}(X_1)=\{X_3\}, Z_{\text{oracle}}(X_3)=\{X_1\}$，对噪声维采用同维数固定条件 $Z_{\text{oracle}}(X_4)=\{X_5\}, Z_{\text{oracle}}(X_5)=\{X_4\}$（保持 $|Z|=1$ 严格对称且无选择偏差）；
     - 跨 30 次独立重复执行**单侧精确配对符号检验**与族内 **Holm-Bonferroni 校正**（详见第四节 1）；同时保留非 Oracle 方案（`Z1/Z2/Z3-TopCorr`、`Z1-MinPair`、`ZFull`）的描述性结果，透明呈现选择器行为差异。

### 2. 四个代表性真实数据集（严格复用 Step 2.1 冻结数据与 5×10 = 50 折划分）
不新增数据集，锁定 F2 中以下 4 个代表性数据集（完整运行 50 折以对齐 Step 2.2B-1A 基线，并在 Repeat 0 的 5 折上额外做 50% / 75% / 100% 分层下采样样本量敏感性分析）：

| 数据集 | 样本 × $d_{\text{eff}}$ | 类别数 | 单训练折 $n_{\text{tr}}$（最小类） | 预实验核心检验目的 | Step 2.2B-1A 边缘 MI 稳定性参照 |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **`iris`** | 150 × 4 | 3 | 120 (40) | 低维基础验证（$|X_{-j}| = 3$，全条件集尚可测试） | `Spear = 0.902` |
| **`breast_cancer`** | 569 × 30 | 2 | ~455 (169) | 相对充足样本下的较高维估计（低维 $Z$ vs. $|X_{-j}|=29$） | `Spear = 0.982` |
| **`vehicle`** | 846 × 18 | 4 | ~677 (159) | **核心反例剖析**：检验 CMI 是否拆解 MI 的强共线冗余团簇 | `Spear = 0.944` |
| **`sonar`** | 208 × 60 | 2 | ~166 (77) | **高维小样本压力极限**：检验 $|Z|$ 增长下的偏差与失稳边界 | `Spear = 0.567` |

---

## 三、CMI 估计方案设计：条件变量集合层级与两类估计器

### 1. 条件变量集合 $Z_j$ 的四档层级（全部严格在训练折内确定）

| 方案代号 | 条件集 $Z_j$ 定义（严格折内确定） | 条件维数 $|Z_j|$ | 统计含义与偏差边界 | 定位 |
| :--- | :--- | :---: | :--- | :--- |
| **`Z0-MI`** | $Z_j = \varnothing$，即边缘 $\hat{I}(X_j; Y)$ | `0` | 边缘统计关联基线（与同折哨兵特征公平配对对照） | 边缘对照基准 |
| **`Z1-MinPair`** | $s_j^{\min} = \min_{k \neq j} \hat{I}_{\text{raw}}(X_j; Y \mid X_k)$，同步记录 $k_j^* = \arg\min_{k \neq j} \hat{I}_{\text{raw}}(X_j; Y \mid X_k)$（平局取最小索引）及 $\max(0, s_j^{\min})$ | **恒为 `1`** | 属于 $d_{\text{eff}}-1$ 个候选上的**最小顺序统计量**，固有**向下选择偏差**（高维更显著）。**严禁将低分直接解释为发现真实冗余**，须结合 $k_j^*$ 与 S1 偏移审计联合解读。 | 低维候选 A（含选择偏差审计） |
| **`Z1/2/3-TopCorr`** | 训练折内与 $X_j$ 绝对 Spearman 相关最高的 $m \in \{1, 2, 3\}$ 个特征（平局按原始列索引升序打破；若 $d_{\text{eff}}-1 < m$ 取全部其余特征） | **`1`, `2`, `3`** | 给定最共线 $m$ 个伙伴特征后的剩余条件依赖；刻画 $|Z|=1 \to 2 \to 3$ 维数曲线 | 低维主候选 B |
| **`ZFull`** | $Z_j = X_{-j}$（全部其余 $d_{\text{eff}}-1$ 个特征） | **`3 / 17 / 29 / 59`** | 检验理论全条件量 $I(X_j; Y \mid X_{-j})$ 的高维有限样本失效边界 | 高维压力对照项（绝不预设可靠） |

*(注：S2-XOR Oracle 条件集仅用于合成基准 S2-XOR 的估计器能力验证，不作为真实数据候选规则。)*

### 2. 估计器 E1（主候选）：面向连续 $(X_j, Z)$ 与离散 $Y$ 的类条件共享半径 kNN-CMI 估计器
- **准确文献定位**：面向连续特征 $X_j \in \mathbb{R}$、连续条件向量 $Z \in \mathbb{R}^{|Z|}$ 与离散类别标签 $Y \in \{0, \dots, C-1\}$，结合 Ross (2014) 的类条件连续–离散采样结构与 KSG (2004) / Frenzel–Pompe (2007) 的共享 $L_\infty$ 半径微分熵体积抵消推导（与 Mesner–Shalizi 2020 混合变量同层邻域思想相通），不笼统归入某一单一全连续估计器。
- **数学推导与逐样本公式**：
  由链式法则 $I(X_j; Y \mid Z) = [h(X_j, Z) - h(Z)] - [h(X_j, Z \mid Y) - h(Z \mid Y)]$，在 Kozachenko–Leonenko 切比雪夫（$L_\infty$）近邻微分熵框架下，令有效样本集合 $\mathcal{V} = \{i \mid n_{y_i} \ge 2\}$（忽略样本数 $\le 1$ 的单点类并记录告警，$n_{\mathcal{V}} = |\mathcal{V}|$），$k_i = k_{\text{eff}}(y_i) = \min(k_{\text{CMI}}, n_{y_i} - 1)$。对每个 $i \in \mathcal{V}$，在同类联合空间 $(X_j, Z)$ 中取第 $k_i$ 近邻 $L_\infty$ 距离 $\rho_i$，采用共享半径 $\rho_i$ 局部密度近似后，四项中的体积常数、半径对数项与样本量常数精确代数抵消，得（单位：nats）：
  $$\hat{I}_{\text{raw}}(X_j; Y \mid Z) = \frac{1}{n_{\mathcal{V}}} \sum_{i \in \mathcal{V}} \Big[\psi(k_i) + \psi\big(m_z(i)\big) - \psi\big(m_{xz}(i)\big) - \psi\big(m_{zy}(i)\big)\Big], \qquad \hat{I}_+(X_j; Y \mid Z) = \max\!\big(0.0,\; \hat{I}_{\text{raw}}(X_j; Y \mid Z)\big)$$
- **锁定实现与边界规则**：
  1. **确定性连续微扰**：在折内 `minmax_01` 坐标上添加确定性微扰 $\xi \sim \mathcal{N}(0, 10^{-20})$（标准差 $10^{-10}$，由 SHA-256 按 `(dataset, global_fold, "cmi_jitter")` 派生 32 位种子），并抽检 5 组不同微扰种子的首折排名一致度；
  2. **统一 $L_\infty$ 度量与开球计数**：正常情形（$\rho_i > 0$）采用严格开球 `< rho_i` 统计不含自身的投影近邻数 $n_{xz}^<(i), n_{zy}^<(i), n_z^<(i)$，并统一令 $m_\bullet(i) = n_\bullet^<(i) + 1 \ge 1$（含自身计入，杜绝 $\psi(0)$）；
  3. **零半径退化保护**：若极端情形下出现 $\rho_i = 0$，切换为闭零球 $\le 0$（含自身计入），并记录 `ZeroRadiusCount`；
  4. **单点类别忽略与有效覆盖率必报字段（v0.7 补充）**：E1 每次调用必须同步输出忽略单点类别的样本比例 **`SingletonIgnoredSample%`（$\frac{n - n_{\mathcal{V}}}{n} \times 100\%$）** 与有效样本覆盖率 **`EffectiveSampleCoverage%`（$\frac{n_{\mathcal{V}}}{n} \times 100\%$）**，二者之和恒为 $100\%$；
  5. **$Z = \varnothing$ 数学精确退化**：当 $Z = \varnothing$ 且 $\rho_i > 0$ 时，$m_z(i) = n_{\mathcal{V}}$、$m_{zy}(i) = n_{y_i}$，公式精确退化为 Ross (2014) 原始估计式 $\psi(n_{\mathcal{V}}) + \frac{1}{n_{\mathcal{V}}}\sum_{i\in\mathcal{V}}[\psi(k_i) - \psi(n_{y_i}) - \psi(m_x(i))]$；
  6. **近邻档位**：固定评估 $k_{\text{CMI}} \in \{3, 5, 7\}$。

### 3. 估计器 E2（跨估计器族稳健性参照，仅限 $|Z|=1$）：折内等频分箱条件近似 CMI
- **目标量区分**：E1 的估计目标是连续条件互信息 $I(X_j; Y \mid Z)$；E2 的估计目标是折内等频分箱离散化后的近似条件互信息 $I(X_j; Y \mid \tilde{Z}_B)$（$B \in \{3, 4\}$，箱内调用独立 Ross-MI $k_{\text{MI}} = 3$ 按有效箱样本占比加权求和，跳过样本数不足或单类箱并记录跳过率与有效样本覆盖率）。E2 仅作不同估计器族的排序稳健性参照，**不要求与 E1 数学等价或数值相等**，亦不扩展至 $|Z| \ge 3$ 或 $X_{-j}$。

---

## 四、可靠性审计指标、精确统计检验与 Go / No-Go 门禁（v0.7 终审口径）

本预实验不汇报任何分类准确率，仅输出以下 **5 类统计可靠性诊断指标**：

### 1. 合成真值校准指标与单侧精确配对符号检验（v0.7 正式假设修正）
对 S1 与 S2，均以 $R_{\text{synth}} = 30$ 次独立数据生成重复（每次重复取其内部 5 折均值）作为唯一独立统计单位：
- **描述性跨重复汇总**（`Median [IQR]`、`Mean ± Std` 与 150 折整体分布）：
  - S1：冗余压制比 $\hat{I}_+(X_2; Y \mid Z)/\hat{I}_+(X_2; Y)$、纯噪声维 $\hat{I}_{\text{raw}}$ 与 $\hat{I}_+$ 随 $(d, n)$ 演变、`Z1-MinPair` 向下选择偏移 $\Delta_{\text{sel}}(d, n)$；
  - S2-Linear：$X_3$ 条件分值及相对冗余特征 $X_2$ 的排序反转比例；
  - S2-XOR（Oracle 与非 Oracle 分列）：对每次重复 $r \in \{0, \dots, 29\}$ 定义配对协同检出差值（基于未截断原始值 $\hat{I}_{\text{raw}}$，保留完整零附近符号信息）：
    $$d_r^{\text{XOR}} = \min\!\Big(\bar{\hat{I}}_{\text{raw}}^{(r)}(X_1; Y \mid X_3),\; \bar{\hat{I}}_{\text{raw}}^{(r)}(X_3; Y \mid X_1)\Big) - \max\!\Big(\bar{\hat{I}}_{\text{raw}}^{(r)}(X_4; Y \mid X_5),\; \bar{\hat{I}}_{\text{raw}}^{(r)}(X_5; Y \mid X_4)\Big)$$
    同步附报非负截断差值及相对边缘 MI 的增量 $\bar{\hat{I}}_{\text{oracle}}^{(r)} - \bar{\hat{I}}_{\text{MI}}^{(r)}$ 作为描述性对照。
- **单侧精确配对符号检验（One-Sided Exact Paired Sign Test，v0.7 锁定）**：
  - **正式检验假设（剔除零差值后直接检验非零差值中的正向符号概率，无需对称性假设）**：
    $$H_0: P(D > 0 \mid D \neq 0) \le 0.5 \qquad \text{vs.} \qquad H_1: P(D > 0 \mid D \neq 0) > 0.5$$
    *(注：`median(d)` 与 `IQR(d)` 仅作为样本分布的**描述性统计量**报告，不再称为该配对符号检验直接检验的目标参数。)*
  - **检验统计量与零差值边界规则**：
    统计 30 次独立重复中的正差值数 $n_+ = \sum_{r=0}^{29}\mathbb{I}[d_r > 0]$、负差值数 $n_- = \sum_{r=0}^{29}\mathbb{I}[d_r < 0]$、精确零差值数 $n_0 = \sum_{r=0}^{29}\mathbb{I}[d_r = 0]$ 及有效非零样本数 $n_{\text{eff}} = n_+ + n_- = 30 - n_0$：
    $$p_{\text{raw}} = \begin{cases} \displaystyle\sum_{k = n_+}^{n_{\text{eff}}} \binom{n_{\text{eff}}}{k} 0.5^{n_{\text{eff}}}, & n_{\text{eff}} > 0 \\[10pt] 1.0, & n_{\text{eff}} = 0 \text{（全零无证据拒绝 } H_0\text{，单独标示 } n_{\text{eff}}=0\text{）} \end{cases}$$
  - **强制输出字段**：逐配置输出 `n_pos` ($n_+$)、`n_neg` ($n_-$)、`n_zero` ($n_0$)、`n_eff`、`n_pos/30`、`n_pos/n_eff`、描述性统计量 `median(d)` 与 `IQR(d)`、精确二项 `p_raw` 与族内校正值 **`p_holm`**。
  - **S2-XOR Oracle 多重比较控制**：对 S2-XOR Oracle 全部 5 组预定义候选估计器配置（E1 的 $k_{\text{CMI}} \in \{3, 5, 7\}$ 与 E2 的 $B \in \{3, 4\}$，$m = 5$）的 $d_r^{\text{XOR}}$ 检验统一执行 **Holm-Bonferroni 步降校正**（$\alpha = 0.05$）；对 S1/S2-Linear 的同族补充符号检验亦按各自独立预定义检验族执行 Holm-Bonferroni 校正，严禁使用未校正 `p_raw` 作显著性宣称。

### 2. 真实数据哨兵纯噪声经验零校准与上半区排名指示器审计（v0.7 明确准入门槛定位）
- **生成、单向隔离与公平对照**：在每个真实数据集的每一训练折 $g \in \{0, \dots, 49\}$ 内，用确定性 SHA-256 种子生成 $L = 2$ 列独立标准正态哨兵特征 $U_1, U_2 \sim \mathcal{N}(0, 1)$（经同折 `minmax_01` 缩放）。严格单向隔离：$U_1, U_2$ 仅作为探针接受与真实特征相同的条件集选取与估计规则，**绝不**进入任何真实特征条件集 $Z_j$，亦**互不**进入彼此条件集；且**完全相同的 $U_1, U_2$ 列**同步在同折 `Z0-MI` 下评估，保证 CMI 与 MI 同折配对公平可比。
- **上半区排名指示器定义（`UpperHalfHit`）**：
  - 对每个哨兵 $U_\ell$（$\ell \in \{1, 2\}$），将其非负截断得分 $\hat{I}_+(U_\ell)$ **单独**与该折全部 $d_{\text{eff}}$ 个真实特征得分 $\{\hat{I}_+(X_1), \dots, \hat{I}_+(X_{d_{\text{eff}}})\}$ 合并为大小为 **$P = d_{\text{eff}} + 1$** 的排名池（避免 $U_1, U_2$ 互相竞争排名），按得分降序赋予平均秩 $r_{\text{avg}}(\cdot) \in [1, P]$（得分越大秩越小、最优秩为 $1$，并列取算术平均秩）。
  - 定义归一化排名位置与**上半区排名指示器**：
    $$\mathrm{RankPos}(U_\ell) = \frac{r_{\text{avg}}(U_\ell)}{P} = \frac{r_{\text{avg}}(U_\ell)}{d_{\text{eff}} + 1}, \qquad \mathrm{UpperHalfHit}(U_\ell) = \mathbb{I}\!\left[\mathrm{RankPos}(U_\ell) \le 0.5\right] \iff \mathbb{I}\!\left[r_{\text{avg}}(U_\ell) \le \frac{P}{2}\right]$$
  - **明确统计解释边界**：
    - 该指示器仅衡量哨兵是否落入排名池的**上半区（$r_{\text{avg}} \le P/2$）**，**并不保证实际入选比例恰好为 50%**；
    - 例如 `iris`（$d_{\text{eff}} = 4 \Rightarrow P = 5$），无并列时仅排名 1、2 满足 $r_{\text{avg}} / 5 \le 0.5$，实际入选数量为 `2`、实际入选比例为 `40.0%`；当存在跨越 $P/2$ 的得分并列时，同一并列组共享相同平均秩 $r_{\text{avg}}$ 而整体入选或整体排除，**严禁为了凑足 50% 引入任意或不明确的并列打破规则**；
    - 后续门禁中的 `SentinelEventUpperHalf% < 10%` 明确界定为**经验零校准准入门槛（empirical zero-calibration entry threshold）**，而非统计假设检验意义下的假阳性率（FPR）。
- **强制汇报口径与四项必报审计诊断字段**：
  1. **`SentinelEventUpperHalf%`（主口径，事件级）**：跨 50 折 × 2 哨兵共 100 个哨兵评估事件中 $\mathrm{UpperHalfHit}(U_\ell) = 1$ 的占比；
  2. **`AnySentinelFoldUpperHalf%`（辅助口径，折级）**：50 折中至少有 1 个哨兵满足 $\mathrm{UpperHalfHit}(U_\ell) = 1$ 的折占比；
  3. **四项强制池结构审计字段（每次哨兵评估记录并汇总均值 / 最小 / 最大）**：
     - **`pool_size`（$P = d_{\text{eff}} + 1$）**：排名池大小；
     - **`actual_selected_count`（$N_{\text{sel}}$）**：该排名池中实际满足 $r_{\text{avg}}(\cdot) \le P/2$ 的元素总数；
     - **`actual_selected_ratio`（$N_{\text{sel}} / P$）**：该排名池中实际入选比例（如 `iris` 无并列时明确显示 `0.400`）；
     - **`boundary_tie_count`（$N_{\text{tie\_bnd}}$）**：跨上半区边界 $P/2$ 的并列组规模——定义为在降序排名池中，若存在相同得分构成的并列组，其 1-基序位跨度 $[r_{\min}, r_{\max}]$ 满足 $r_{\min} \le P/2 < r_{\max}$，则记为该并列组的成员数（必 $\ge 2$）；否则记为 `0`（同步汇报边界并列发生事件占比 `BoundaryTieEvent%`）；
  4. **哨兵数值偏差基线**：同步汇报哨兵 $\hat{I}_{\text{raw}}(U)$ 均值 ± 标准差与 $\hat{I}_+(U)$ 均值 / P95。

### 3. 跨折排序稳定性与数值分布（完整 50 折，$\binom{50}{2} = 1,225$ 对）
- 跨 50 折平均 Spearman $\bar{\rho}_S$（附 std / min）、Kendall $\bar{\tau}_K$、特征集合 Top-50% Jaccard（注：此项为真实特征集合固定前 $\lceil d_{\text{eff}}/2 \rceil$ 名的跨折重合度，与哨兵上半区指示器独立区分；`breast_cancer / sonar` 另附 Top-25% Jaccard）；
- 负原始值占比 `NegRaw%`、非负归零占比 `ZeroCMI%`、`ZeroRadiusCount`、**`SingletonIgnoredSample%` 与 `EffectiveSampleCoverage%`（v0.7 补充）**、线性归一化集中度预览（`ENF/d`、`MaxW`、`Gini`，仅作分布诊断）；对 `Z1-MinPair` 额外输出 `top_argmin_partner` 及出现频次占比。

### 4. 参数敏感性、跨估计器族参照与样本量敏感性
- **参数敏感性**：同折 $k_{\text{CMI}} = 3$ vs. $5$、$5$ vs. $7$ 平均 Spearman $\bar{\rho}$，以及首折 5 组不同微扰种子排名一致度；
- **跨估计器族参照（仅 $|Z|=1$）**：E1 vs. E2（$B \in \{3, 4\}$）同折排序 Spearman；
- **样本量敏感性（Repeat 0 的 5 折）**：确定性分层下采样训练折至 **50% / 75% / 100%**，汇报相对 100% 全训练折的排序 Spearman 与哨兵底噪变化。

### 5. 与边缘 MI 的结构差异度（重点剖析 `vehicle`）
- 同折 `Spearman(MI, CMI)` 与 `Kendall(MI, CMI)`；输出 `vehicle` 与 `breast_cancer` 相对 `Z0-MI` 排名上升 Top-5（潜在条件互补）与下降 Top-5（潜在共线冗余）特征对照表。

### 6. 预实验放行 / 止损门禁（Go / No-Go Gates）
仅当至少存在一种 `(估计器, 条件集规则)` 同时满足以下 4 项准入条件，才考虑进入 F2 全 8 数据集扩展验证（严禁以分类准确率反向挑选）：
1. **合成真值门禁（30 次独立重复）**：S1（低中维）稳定压制冗余 $X_2$ 且噪声维偏差可控；S2-Linear 保留互补 $X_3$；S2-XOR Oracle 在单侧精确配对符号检验（$H_1: P(D > 0 \mid D \neq 0) > 0.5$）下经 Holm-Bonferroni 校正显著（$p_{\text{Holm}} < 0.05$ 且正向重复比例稳定）；对 `Z1-MinPair` 核查其向下选择偏差未在高维吞噬真实信号；
2. **经验零校准准入门槛（v0.7 明确定位，非统计假阳性率）**：在 `iris / breast_cancer / vehicle` 上，哨兵原始均值 $|\bar{\hat{I}}_{\text{raw}}(U)| \le 0.03\text{ nats}$ 且经验零校准准入门槛 **`SentinelEventUpperHalf%` $< 10\%$**（结合 `actual_selected_ratio` 解读，且不显著劣于同折 `Z0-MI` 哨兵表现）；`sonar` 单独透明量化并与同折 `Z0-MI` 公平对比；
3. **跨折与参数稳定性门禁**：在 `breast_cancer`、`vehicle`、`iris` 上，50 折平均 Spearman $\bar{\rho}_S \ge 0.70$，且 $k_{\text{CMI}}=3$ vs. $5$ 平均 Spearman $\ge 0.75$（`sonar` 单独透明汇报）；
4. **非退化结构差异门禁**：在 `vehicle` 等强共线数据上相对 `Z0-MI` 产生清晰、可复现的排序重排（既非 `Spearman > 0.99` 的雷同，亦非无序噪声抖动）。

---

## 五、隔离代码布局与测试门禁规划（协议冻结后实施）
- **新增模块**：`src/msni/feature_cmi.py`（纯估计与可靠性诊断模块，不含任何 SNI 预测/投票函数）。
- **新增测试**：`tests/phase2/test_step2_2b1b_cmi_pilot.py`（8 项门禁）：
  1. **$Z=\varnothing$ 数学精确退化门禁（阻断）**：E1($Z=\varnothing$) 与独立手写 Ross (2014) 原始估计公式在同微扰输入与同边界规则下精确一致（`atol = 1e-12`）；
  2. **`sklearn` 外部实现非阻断参照测试（非阻断参照）**：在合成与真实首折对比 E1($Z=\varnothing$) 与 `sklearn.feature_selection.mutual_info_classif`，仅记录并核查高排序一致性与合理数值偏差，定位为**非阻断外部参照**；
  3. **严格零泄漏与确定性复现门禁**：篡改测试集对任何 CMI 值零影响；SHA-256 子种子 100% 唯一且同环境可复现；
  4. **合成真值 S1 / S2（含 S2-XOR Oracle）、单侧精确配对符号检验与 Holm 校正门禁**：验证 S1 冗余坍缩、S2-XOR Oracle 检出、`Z1-MinPair` `argmin` 追踪，以及手算校验配对符号检验的 $n_+, n_-, n_0, n_{\text{eff}}$、`n_pos/30`、`n_pos/n_eff`、精确二项 $p_{\text{raw}}$、$n_{\text{eff}}=0 \Rightarrow p_{\text{raw}}=1.0$ 边界与 Holm 步降校正；
  5. **边界与退化保护门禁（v0.7 更新）**：验证稀有类 $k_{\text{eff}} = \min(k_{\text{CMI}}, n_c - 1)$ 截断、单点类忽略及 `SingletonIgnoredSample%` + `EffectiveSampleCoverage% == 100%`、以及 $\rho_i = 0$ 闭零球防御分支无 `NaN / Inf`；
  6. **哨兵单向隔离与上半区排名指示器手算门禁**：断言哨兵列对真实特征 CMI 与条件集零影响；手算验证 `iris` 规模（$P=5$ 无并列 $\Rightarrow N_{\text{sel}}=2, \text{ratio}=0.40, N_{\text{tie\_bnd}}=0$）及跨 $P/2$ 边界并列用例的 `UpperHalfHit`、`pool_size`、`actual_selected_count`、`actual_selected_ratio`、`boundary_tie_count` 全部精确；
  7. **E2 分箱对照边界门禁**：验证重复值去重分箱、空箱/单类箱跳过与有效样本覆盖率统计；
  8. **只读隔离 AST 门禁**：确认 `feature_cmi.py` 不导入 `src/sni/`，`src/sni/` 与 Step 2.1 冻结模块零改动，既有全量测试全部通过。
- **新增脚本与独立输出目录**：`experiments/phase2/run_step2_2b1b_cmi_pilot.py`、`summarize_step2_2b1b_cmi_pilot.py`；产物落盘至 `results/phase2/step2_2b1b_cmi_pilot/`（`synth_calibration_30reps.csv`、`synth_xor_oracle_sign_tests.csv`、`real_cmi_stability_summary.csv`、`real_sentinel_bias_summary.csv`、`real_sample_size_sensitivity.csv`、`real_mi_vs_cmi_rank_shifts.csv`、`real_z1_minpair_partners.csv`、`run_meta.json`）。