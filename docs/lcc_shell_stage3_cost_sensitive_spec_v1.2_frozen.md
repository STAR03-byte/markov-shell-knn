# 阶段三冻结实验规范：基于 `LCC-Shell` 的代价敏感 KNN 分类与推理（v1.2-Frozen）

> **归档路径**：`docs/lcc_shell_stage3_cost_sensitive_spec_v1.2_frozen.md`  
> **文档状态**：**正式冻结（v1.2-Frozen，2026-12-27）**——已完成全部 6 项终审修订、2 项执行前细节补全（全 9 模型 $r=1$ 门禁 + `MeanCost` 双汇总口径）及本地 `data/phase2/` 冻结元数据只读核验回填。  
> **已锁定边界**：
> - 接受阶段二 **`LCC-W_Lap0.25`** 作为阶段三唯一默认后验概率输出接口；
> - 正式参评模型固定为 **8 个**，外加 1 个独立训练折常数底线 **`Const-MinRisk`**（不参与主排序），不新增 `LCC-CS_Lap1` 或其他算法支线；
> - 保留 `LCC-CS_Raw` 与 `LCC-CS_Lap0.25` 的平滑消融；
> - 本阶段不复现 Zhang (2020) 原典 `Distance-CS-KNN`，仅保留本文构建的欧氏逆距离加权参照 `DW-kNN-CS_Lap0.25`；
> - 严格只读隔离 `src/sni/`、Step 2.1 冻结基线与所有历史归档实验结果。

---

## 一、研究目标与阶段二依赖溯源

### 1. 研究目标
本阶段将冻结的 `LCC-Shell` 局部后验概率估计 $\hat{P}_{\mathrm{LCC}}(c \mid x_q)$ 接入最小期望误分类代价决策框架（Bayes Minimum Risk），验证其在非对称决策任务中的实际价值，系统回答三个问题：
1. **代价降低有效性**：在预设非对称误分类代价矩阵下，相比 `Direct-CS-kNN`（原始频率版与每类 +1 Laplace 版）、本文构建的欧氏等权/逆距离参照模型及原始壳近邻代价敏感扩展（`SNI-CS`），`LCC-CS_Lap0.25` 能否取得更低的平均单样本误分类代价（`MeanCost`）？
2. **目标类保护与误报权衡**：在不同代价比例 $r \in \{2, 5, 10\}$ 下，`LCC-CS_Lap0.25` 在目标类召回率（`Target Recall`）、非目标类误报率（`Non-Target FPR`）与代价敏感准确率（`CS-Accuracy`）之间的权衡表现如何？
3. **阶段二概率平滑的下游消融价值与边界**：对比未平滑 `LCC-CS_Raw` 与平滑后的 `LCC-CS_Lap0.25`，检验消除 $p_{\mathrm{true}}=0$ 零概率悬崖对最小期望代价决策的实际影响；同时独立、诚实汇报 `Pima`、`Glass` 与隔离混合属性集 `Heart` 的边界表现。

### 2. 阶段二默认概率接口依赖溯源（精确数值与校准口径）
本阶段采用阶段二冻结的 **`LCC-W_Lap0.25`**（基于 Kish 有效样本量的均匀 Dirichlet 型收缩估计，$m = 0.25$）作为唯一默认后验概率输出接口：

$$\hat{P}_{\mathrm{LCC}}(c \mid x_q) = \frac{n_{\mathrm{eff}}(x_q)\,\hat{P}_{\mathrm{raw}}(c \mid x_q) + 0.25 / C}{n_{\mathrm{eff}}(x_q) + 0.25}, \qquad n_{\mathrm{eff}}(x_q) = \frac{\left(\sum_{j \in S} w_j\right)^2}{\sum_{j \in S} w_j^2}$$

其阶段二实验依据与精确收缩比例核对如下（详见勘误同步后的 `docs/lcc_shell_stage2_prob_report_2026-12-27.md`）：
- **阶段二 v1.0 过平滑诊断**：在 `LCC-Shell` 紧凑支持集的 Kish 有效样本量区间 $n_{\mathrm{eff}} \in [2.7,\; 4.3]$ 内，施加 $m = 1.0$ 的收缩比例为 $\rho = \frac{1.0}{n_{\mathrm{eff}} + 1.0} \in \mathbf{18.87\%\text{–}27.03\%}$，导致 F2 平均 `Brier` 由 `0.2160` 显著恶化至 `0.2347`（Holm `4/18`）、`Top-label ECE` 由 `0.0636` 升至 `0.1232`；
- **阶段二 b 尺度匹配定型（$m = 0.25$）**：按公式 $\rho = \frac{0.25}{n_{\mathrm{eff}} + 0.25}$，在 $n_{\mathrm{eff}} \in [2.7,\; 4.3]$ 区间内的实际收缩比例为 **`5.49%–8.47%`**（与普通 `kNN` 在 $K \in [15, 20]$、$m=1.0$ 下 `4.76%–6.25%` 的收缩量级接近）；
- **整体概率指标折中改善**：在 F2（32 格）上，`LCC-W_Lap0.25` 相对 `LCC-W_Raw` 将 `P0_All%` 由 `2.970%` 清零至 **`0.000%`**，保持严格保序（`Acc 85.58%`, `Macro-F1 83.88%` 零翻转），平均 `Log-Loss` 由 `0.6691` 显著降至 **`0.4013`**（`-0.2678`），平均 `Brier` 由 `0.2160` 略改善至 **`0.2149`**，平均 `Top-label ECE` 由 `0.0636` 略变为 **`0.0676`**（`+0.0040`，避免系统性校准恶化）。在统一 $m=0.25$ 公平对照下，`LCC-W_Lap0.25` 相对 `SNI-Multi_Prior0.25` 在 Accuracy（`+1.48%`, Holm `4/0`）、Brier（`-0.0131`, Holm `5/0`）与 Log-Loss（`-0.0115`, Holm `3/0`）上均无显著退化。

---

## 二、数学定义与模型无关的统一确定性平局规则

### 1. 最小期望误分类代价决策（Bayes Minimum Risk）
设分类任务包含 $C$ 个类别，误分类代价矩阵 $\mathbf{M} \in \mathbb{R}_{\ge 0}^{C \times C}$ 的元素 $M(i, c)$ 表示**样本真实类别为 $c$、被预测为类别 $i$ 时产生的误分类代价**，满足 $M(c, c) = 0$ 且 $M(i, c) > 0\;(i \neq c)$。给定任一模型输出的合法后验概率向量 $\hat{P}(\cdot \mid x_q)$（有限、非负、行和为 1），预测动作 $i \in \{0, \dots, C-1\}$ 的期望误分类代价及最优决策为：

$$R(i \mid x_q) = \sum_{c=0}^{C-1} \hat{P}(c \mid x_q)\, M(i, c), \qquad \hat{y}^*_{\mathrm{CS}}(x_q) = \arg\min_{i \in \{0, \dots, C-1\}} R(i \mid x_q)$$

### 2. 全模型统一三级确定性类别选择函数（适用于全部 9 个模型）
**不依赖模型特定的活跃邻域距离**，对 8 个正式参评模型与 `Const-MinRisk` 统一使用如下三级确定性规则：
1. **第 1 级（最小期望风险近似平局集合）**：计算 $R_{\min}(x_q) = \min_i R(i \mid x_q)$，收集近似平局集合
   $$\mathcal{T}(x_q) = \big\{i \in \{0, \dots, C-1\} \;\big|\; R(i \mid x_q) - R_{\min}(x_q) \le \tau_{\mathrm{tie}}\big\}, \qquad \tau_{\mathrm{tie}} = 10^{-12}$$
   若 $|\mathcal{T}(x_q)| = 1$，直接输出唯一类别；若 $|\mathcal{T}(x_q)| > 1$，将本次查询计入诊断计数器 **`n_near_ties`** 并进入第 2 级；
2. **第 2 级（训练折全局类频数）**：在 $\mathcal{T}(x_q)$ 中优先选择当前训练折类样本数 $n_i^{\mathrm{train},(f)}$ 最高者；若仍并列，进入第 3 级；
3. **第 3 级（最小类别编号）**：选择最小整数类别编号 `class_id`（升序确定性输出）。

### 3. 与 Step 2.1 既有规则的兼容说明及全 9 模型 $r = 1$ 逐样本门禁验证
- **兼容说明**：Step 2.1 冻结模块 `baselines._predict_from_weights`（及阶段二 `prob_calibration.predict_from_smoothed_proba`）在“训练折全局类频数”与“最小 `class_id`”之间包含基于活跃邻域的“最近单点欧氏距离”中间层。因该层不适用于无邻域集合的 `Const-MinRisk`，阶段三予以剥离，统一采用上述模型无关三级规则；
- **全 9 模型 $r = 1$ 逐样本门禁（强制实测，不预宣称）**：在 `tests/phase2/test_stage3_cost_sensitive.py` 中，构造采用同一三级平局规则的普通概率预测函数 `argmax_predict_unified`，在标准 0–1 代价矩阵（$r = 1$）下对**全部 9 个模型（8 个正式参评模型 + `Const-MinRisk`）**在真实冻结折数据上执行逐样本比对，实测断言 `bayes_minimum_risk_predict(..., M_01)` 与 `argmax_predict_unified` 100% 逐样本一致；同时记录 $r = 1$ 下统一三级规则与 Step 2.1 含近邻距离旧规则之间的逐样本差异次数，以及全部 `(dataset, K, r, model)` 的 `n_near_ties`。

---

## 三、文献核查状态与固定参评模型矩阵（8 个正式模型 + 1 个独立底线）

### 1. Zhang (2020) 文献核查状态与命名界定
- **`Direct-CS-KNN`**：结合公开文献与前期资料，显式区分基础经验频率版（`Direct-CS-kNN_Raw`：$K_c / K$）与经典每类 +1 Laplace 平滑增强版（`Direct-CS-kNN_Lap1pc`：$(K_c + 1)/(K + C)$）；
- **`Distance-CS-KNN` 核查状态与排除决策**：目前尚未获取 Zhang (2020)（*Neurocomputing*, 391: 234–242）原文 PDF 以核实 `Distance-CS-KNN` 的精确代价敏感距离公式。因此本阶段**不复现原典 `Distance-CS-KNN`**，仅保留本文构建的欧氏逆距离加权参照模型 **`DW-kNN-CS_Lap0.25`**，并在正文与实验表格中明确界定为“本文构建的欧氏逆距离加权代价敏感参照”，严禁标注为原典复现；
- **二分类 vs 多分类扩展界定**：Zhang (2020) 原文主要讨论二分类非对称代价问题；本文 4 个多分类数据集实验属于自主设计的扩展验证，结果表按**二分类主组（F2-Bin 4 个 + F3 `Heart`）**与**多分类扩展组（F2-Multi 4 个）**分组呈现（同步保留 F2 总体 8 数据集汇总）。

### 2. 固定参评模型清单（8 个正式参评模型 + 1 个独立决策底线）

| 类别 | 模型标识符 | 邻域与概率估计器精确定义 | 定位与 Friedman 参与状态 |
| :--- | :--- | :--- | :--- |
| **独立决策底线** | `Const-MinRisk` | 仅用当前训练折先验 $\hat{\pi}_c^{\mathrm{train},(f)}$，经统一三级规则输出折内最优常数动作 | 独立底线参照；**不参与** Friedman 排序；参与 $r=1$ 门禁 |
| **正式模型 1** | `Direct-CS-kNN_Raw` | 欧氏 $K$ 近邻原始经验频率 $K_c / K$ | `Direct-CS-KNN` 基础版；参与排序 |
| **正式模型 2** | `Direct-CS-kNN_Lap1pc` | 欧氏 $K$ 近邻每类 +1 Laplace 平滑 $(K_c + 1)/(K + C)$ | `Direct-CS-KNN` 平滑增强版；参与排序 |
| **正式模型 3** | `kNN-CS_Lap0.25` | 欧氏 $K$ 近邻 + Kish-ESS 均匀收缩（$m=0.25$） | 与主方法同平滑强度之等权 kNN 参照；参与排序 |
| **正式模型 4** | `DW-kNN-CS_Lap0.25` | 欧氏 $K$ 近邻逆距离 $1/d_j$ + Kish-ESS 均匀收缩（$m=0.25$） | **本文构建欧氏逆距离参照（非原典 `Distance-CS-KNN`）**；参与排序 |
| **正式模型 5** | `SNI-CS_Raw` | 原始 `SNI-Multi` 未平滑频率 | 原始壳近邻未平滑对照；参与排序 |
| **正式模型 6** | `SNI-CS_Lap0.25` | 原始 `SNI-Multi` + Kish-ESS 均匀收缩（$m=0.25$） | **核心原始壳方法公平平滑对照**；参与排序 |
| **正式模型 7** | `LCC-CS_Raw` | 冻结 `LCC-Shell` ($\gamma=0.01$) 未平滑原始概率 | 阶段二平滑消融对照；参与排序 |
| **正式模型 8（主方法）** | **`LCC-CS_Lap0.25`** | **冻结 `LCC-Shell` ($\gamma=0.01$) + 阶段二冻结 Kish-ESS 均匀收缩（$m=0.25$）** | **阶段三唯一默认主模型**；参与排序 |

---

## 四、固定非对称代价矩阵与已核验的目标类别映射（来自本地 `data/phase2/` 冻结元数据）

### 1. 代价矩阵构造与跨折不变性约束
- **预设代价比例**：正式实验固定 $r \in \{2, 5, 10\}$；$r = 1$（标准 0–1 矩阵）作为全 9 模型门禁校验点；
- **全集唯一固化**：每个数据集的目标类别 `target_class_id` 及代价矩阵 $\mathbf{M}^{(r)}$ 按下表永久固化，严禁在 50 个折之间动态更换；
- **二分类与多分类界定**：二分类目标类为**领域语义高风险类**（漏报 $r$、误报 $1$、判对 $0$）；多分类目标类界定为**预设关注类 / 稀缺少数类**（目标类漏判为任意其他类记代价 $r$，其余错判记 $1$，判对 $0$）。

### 2. 9 个冻结数据集目标类别实测锁定映射表（2026-12-27 本地只读核验）

| 分组 | 场景 | 数据集 | $N$ | $C$ | 冻结 `class_names`（按 `class_id` 升序） | 固化 `target_class_id` & 名称 | 目标类角色与预设依据 | 全局频数（占比） | 50 折测试集 `[min, max]` | 50 折训练集 `min` |
| :--- | :---: | :--- | :---: | :-: | :--- | :---: | :--- | :---: | :---: | :---: |
| 二分类主组 | F2 | `breast_cancer` | 569 | 2 | `0:'malignant'`, `1:'benign'` | **`0` (`'malignant'`)** | 领域高风险类（恶性肿瘤） | `212 (37.26%)` | `[42, 43]` | `169` |
| 二分类主组 | F2 | `ionosphere` | 351 | 2 | `0:'b'`, `1:'g'` | **`0` (`'b'`)** | 领域高风险类（异常回波 Bad） | `126 (35.90%)` | `[25, 26]` | `100` |
| 二分类主组 | F2 | `sonar` | 208 | 2 | `0:'Mine'`, `1:'Rock'` | **`0` (`'Mine'`)** | 领域高风险类（安全关键水雷类；注：非少数类） | `111 (53.37%)` | `[22, 23]` | `88` |
| 二分类主组 | F2 | `pima` | 768 | 2 | `0:'tested_negative'`, `1:'tested_positive'` | **`1` (`'tested_positive'`)** | 领域高风险类（糖尿病阳性） | `268 (34.90%)` | `[53, 54]` | `214` |
| 二分类隔离组 | F3 | `heart` | 270 | 2 | `0:'absent'`, `1:'present'` | **`1` (`'present'`)** | 领域高风险类（心脏病阳性） | `120 (44.44%)` | `[24, 24]` | `96` |
| 多分类扩展组 | F2 | `iris` | 150 | 3 | `0:'setosa'`, `1:'versicolor'`, `2:'virginica'` | **`2` (`'virginica'`)** | 预设关注类（三类等量，固定末类） | `50 (33.33%)` | `[10, 10]` | `40` |
| 多分类扩展组 | F2 | `wine` | 178 | 3 | `0:'class_0'`, `1:'class_1'`, `2:'class_2'` | **`2` (`'class_2'`)** | 预设关注类（全局稀缺少数类） | `48 (26.97%)` | `[9, 10]` | `38` |
| 多分类扩展组 | F2 | `glass` | 214 | 6 | `0:'build wind float'`, `1:'build wind non-float'`, `2:'containers'`, `3:'headlamps'`, `4:'tableware'`, `5:'vehic wind float'` | **`4` (`'tableware'`)** | 预设关注类（全局稀缺少数类） | `9 (4.21%)` | `[1, 2]` | `7` |
| 多分类扩展组 | F2 | `vehicle` | 846 | 4 | `0:'bus'`, `1:'opel'`, `2:'saab'`, `3:'van'` | **`3` (`'van'`)** | 预设关注类（全局稀缺少数类） | `199 (23.52%)` | `[39, 40]` | `159` |

- **重要核验确认**：
  1. 全部 9 个数据集 × 50 个分层测试折中，目标类最小测试折样本数均严格 $\ge 1$（最稀缺的 `glass` `tableware` 每测试折均有 `1–2` 个样本、训练折至少 `7` 个样本），**零 `NaN` 折**；
  2. `sonar` 的领域高风险类 `'Mine'`（`class_id=0`）占比 `53.37%`（并非少数类），`breast_cancer` 恶性肿瘤与 `ionosphere` 异常回波均编码为 `class_id=0`，本地只读核验彻底杜绝了硬编码误判。

---

## 五、评估指标双汇总口径与精确统计检验规范

### 1. 折级计算与跨折/OOF 双汇总口径（$N_{\mathrm{folds}} = 50 = 10\text{ repeats} \times 5\text{ folds}$）

| 指标 | 折级计算公式（第 $f$ 折测试集，样本量 $n_f$） | 汇总口径（明确区分两种口径） |
| :--- | :--- | :--- |
| **主指标 1：`MeanCost`（50 折等权折均值，$\downarrow$）** | $\mathrm{MeanCost}_f = \dfrac{1}{n_f}\sum_{q \in f} M(\hat{y}^*_{\mathrm{CS}}(x_q), y_q)$ | **口径 A（折等权）**：$\overline{\mathrm{MeanCost}}_{\mathrm{fold}} = \frac{1}{50}\sum_{f=1}^{50}\mathrm{MeanCost}_f \pm s_{\mathrm{fold}}$（`ddof=1`）；用于 Nadeau & Bengio 50 折配对检验 |
| **主指标 2：`MeanCost_OOF`（10-repeat 样本加权均值，$\downarrow$）** | 对第 $r \in \{0,\dots,9\}$ 次 repeat 汇集全部 5 折外折预测 $\hat{y}^{(r)}_{1:N}$，计算 $\mathrm{TotalCost}_r = \sum_{q=1}^N M(\hat{y}^{(r)}_q, y_q)$ 与 $\mathrm{MeanCost}_r^{\mathrm{OOF}} = \mathrm{TotalCost}_r / N$ | **口径 B（样本加权）**：$\overline{\mathrm{MeanCost}}_{\mathrm{OOF}} = \frac{1}{10}\sum_{r=0}^{9}\mathrm{MeanCost}_r^{\mathrm{OOF}} \pm s_{\mathrm{rep}}$（同步报告 10-repeat `TotalCost` 均值 $\pm$ 标准差），消除不等大测试折权重微差 |
| **辅指标 1：`Target Recall (%)`**（$\uparrow$） | $\mathrm{Recall}_f = \dfrac{\mathrm{TP}_f}{\mathrm{TP}_f + \mathrm{FN}_f} \times 100\%$ | 同步报告 50 折均值 $\pm$ 标准差，以及 10 次 repeat OOF 汇集召回率均值（对 `glass` 等小折测试样本尤为稳健） |
| **辅指标 2：`Non-Target FPR (%)`**（$\downarrow$） | $\mathrm{FPR}_f = \dfrac{\mathrm{FP}_f}{\mathrm{FP}_f + \mathrm{TN}_f} \times 100\%$ | 同步报告 50 折均值 $\pm$ 标准差，以及 10 次 repeat OOF 汇集 FPR 均值 |
| **辅指标 3：`CS-Accuracy (%)`**（$\uparrow$） | $\mathrm{Acc}_f = \dfrac{1}{n_f}\sum_{q \in f}\mathbb{I}[\hat{y}_q = y_q] \times 100\%$ | 50 折均值 $\pm$ 标准差 |
| **诊断项：`Near-Tie Rate`** | 第 $f$ 折发生 $|\mathcal{T}(x_q)| > 1$ 的查询次数 | 50 折总平局次数与占比（%） |

### 2. 训练折常数决策基线（`Const-MinRisk`，严格零泄漏）
在第 $f$ 折中，严格仅从当前**训练折**标签 $y_{\mathrm{train}}^{(f)}$ 统计类先验 $\hat{\pi}_c^{(f)} = n_c^{\mathrm{train},(f)} / n_{\mathrm{train}}^{(f)}$，将 $\hat{\pi}^{(f)}$ 输入与其余 8 模型完全相同的 `bayes_minimum_risk_predict`（含统一三级平局规则）得到折内最优常数动作 $i_{\mathrm{const}}^{(f)}$，并在当前测试折评估真实 `MeanCost`。

### 3. Nadeau & Bengio (2003) 校正配对 $t$ 检验精确公式（明确 $n_{\mathrm{test}}/n_{\mathrm{train}} = 1/4$）
对主指标 `MeanCost`（口径 A）的 $N_{\mathrm{folds}} = 50$ 个折级配对差值 $d_f = \mathrm{MeanCost}_f(\text{cand}) - \mathrm{MeanCost}_f(\text{ref})$，设均值 $\bar{d} = \frac{1}{50}\sum_{f=1}^{50} d_f$、无偏样本方差 $s_d^2 = \frac{1}{49}\sum_{f=1}^{50}(d_f - \bar{d})^2$。

在 5 折分层交叉验证（每折训练集 80%、测试集 20%）下，$n_{\mathrm{test}} / n_{\mathrm{train}} = 1 / (5 - 1) = \mathbf{1/4} = 0.25$（非 $1/5$），因此校正方差因子、校正标准误、双侧 $t$ 统计量与原始 $p$ 值（$df = 49$）为：

$$c_{\mathrm{NB}} = \frac{1}{50} + \frac{1}{4} = 0.27, \qquad \mathrm{SE}_{\mathrm{corr}} = \sqrt{0.27\,s_d^2}, \qquad t_{\mathrm{corr}} = \frac{\bar{d}}{\mathrm{SE}_{\mathrm{corr}}}, \qquad p_{\mathrm{raw}} = 2\Big(1 - F_{t,\,49}\big(|t_{\mathrm{corr}}|\big)\Big)$$

### 4. Holm-Bonferroni 比较族精确范围（严禁跨 $r$ 或跨 F2/F3 混族）
- **主检验族**：按固定 `(scene, cand_model, ref_model, r)` 独立成族——F2 每族 **$m = 32$**（8 数据集 × 4 $K$），F3 `heart` 每族 **$m = 4$**（1 数据集 × 4 $K$），$\alpha = 0.05$；
- **核心 5 对 × 3 档 $r$ = 15 个 F2 主族（及 15 个 F3 隔离族）**：
  1. `LCC-CS_Lap0.25` vs `Direct-CS-kNN_Raw`
  2. `LCC-CS_Lap0.25` vs `Direct-CS-kNN_Lap1pc`
  3. `LCC-CS_Lap0.25` vs `DW-kNN-CS_Lap0.25`
  4. `LCC-CS_Lap0.25` vs `SNI-CS_Lap0.25`
  5. `LCC-CS_Lap0.25` vs `LCC-CS_Raw`
- **子组拆解与跨 $r$ 严苛附录**：同步拆解报告 F2-二分类（$m=16$）与 F2-多分类（$m=16$）子组均值及胜负统计；附录报告跨 3 档 $r$ 联合严苛 Holm（F2 $m=96$、F3 $m=12$）。

### 5. Friedman 辅助探索性排序检验（明确 8 模型集合与跨 6 次多重校正）
- **参评模型集合**：严格限定为 **8 个正式参评模型**（`Const-MinRisk` 独立作底线，**不参与** Friedman 排序）；
- **独立分组执行**：在每个固定 $(K, r)$ 组合（$K \in \{20, 30\} \times r \in \{2, 5, 10\}$，共 **6 次**）上分别跨 F2（$N = 8$）计算 `MeanCost` 平均秩与 Friedman 检验，不混合不同 $r$ 或 $K$；
- **辅助探索性质与多重校正**：全部 6 次标注为**辅助探索性分析（$N=8$ 低功效）**；若作总体显著性推断，必须先对 6 个总体 $p$ 值统一执行 **Holm-Bonferroni 校正（$m=6, \alpha=0.05$）**。