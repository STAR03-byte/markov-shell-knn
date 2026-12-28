# 阶段二实验方案：`LCC-Shell` 概率输出平滑与校准定型规范（v1.0）

> **建议保存路径**：`docs/lcc_shell_stage2_prob_spec_v1.0.md`  
> **状态**：v1.0 方案定稿（待送审或确认后正式运行实验并落盘 `--log`）  
> **前置冻结依赖**：阶段一正式核心模块 `src/msni/lcc_shell.py`（$\gamma = 0.01,\; \eta = 10^{-4},\; \tau = 10^{-3},\; \mathrm{max\_iter} = 2000$）；严格只读隔离 `src/sni/` 与 Step 2.1 冻结模块。

---

## 一、研究动机与核心科学问题

在全量 9 数据集法医审计中，我们查明原始未平滑 `LCC-W` 存在两类关键概率现象：
1. **分类/Brier 改善与 Log-Loss 恶化的分化**：在 `Vehicle (K=20)`、`Ionosphere (K=20)` 上，`LCC-W` 的准确率与 Brier Score 均优于 `SNI-Multi`，但 `Log-Loss` 反而升高。逐样本证据表明，该现象由紧凑支持集（$|S| \approx 4\text{–}7$）下极少数全错样本打出精确 $P(y_{\mathrm{true}} \mid x_q) = 0$ 并触发截断重罚 $-\ln(10^{-6}) = 13.8155$ 主导（如 `Vehicle` `2.36%` 样本贡献 `39.6%` 总 Log-Loss，`Ionosphere` `3.73%` 样本贡献 `76.6%` 总 Log-Loss）。
2. **退化数据集的诚实监控需求**：在 `Pima`、`Glass` 及混合属性 `Heart` 上，`LCC-W` 原始准确率和概率指标均存在不同程度退化。阶段二评估必须同步报告 `Accuracy`、`Macro-F1`、`Brier`、`Log-Loss` 与 **`ECE`（期望校准误差）**，**绝不允许为了改善 `Log-Loss` 而掩盖任何分类准确率退化**。

**本阶段唯一目标**：在冻结的 `LCC-Shell` 选壳与重构权重框架上，引入零数据泄漏、无后验拟合参数的经典局部概率平滑（Laplace 均匀平滑 vs. 训练折先验 $m$-estimate 平滑），验证其对概率校准质量与零概率悬崖的改善效果，为阶段三代价敏感最小期望代价推理（Zhang, 2020）定型唯一标准后验概率输出接口 $\hat{P}_{\mathrm{LCC}}(c \mid x_q)$。

---

## 二、严格范围约束（红线清单）

| 约束维度 | 明确规定 |
| :--- | :--- |
| **选壳参数冻结** | `LCC-Shell` 固定 $\gamma=0.01, \eta=10^{-4}, \tau=10^{-3}, \mathrm{max\_iter}=2000$，**不重新搜索 $\gamma$**，不修改选壳逻辑 |
| **禁用后处理黑箱校准** | 本轮**不引入** Platt Scaling、Isotonic Regression、温度缩放（Temperature Scaling）或概率硬截断补丁，仅研究原理透明的局部贝叶斯/Laplace 计数平滑 |
| **零数据泄漏** | 先验概率 $\hat{\pi}_c = n_c^{\mathrm{train}} / n^{\mathrm{train}}$ 严格在每个训练折内部计算；预处理沿用冻结 `FoldPreprocessor(minmax_01)` 与 5×10 折划分（`Glass` 为 5×5 折？*注：严格复用 `data/phase2/` 已冻结划分文件，保持与全量 9 数据集一致*） |
| **严格公平对照** | 将**完全相同**的基于 Kish 有效样本量的先验平滑（`Prior1`）同步施加到基线模型 **`kNN`、`DW-kNN`、`SNI-Multi`**，同时报告“平滑 vs 原始”与“平滑 `LCC-Shell` vs 平滑基线”两套配对检验 |
| **模块隔离与自动留痕** | 核心模块 `src/msni/prob_calibration.py` 严禁导入 `src/sni/`；实验主脚本 `experiments/phase2/run_stage2_prob_calibration.py` 必须内置 `--log` 与 `--note` 参数接入 `log_experiment_run` 自动写入 `docs/auto_run_log.md` 与 `results/run_history.jsonl` |

---

## 三、数学定义：基于 Kish 有效样本量的局部概率平滑

对任意基于局部邻居权重 $w_j \ge 0$（活跃掩码 $j \in S(x_q)$）的近邻分类器，记原始归一化类别频率估计为 $\hat{P}_{\mathrm{raw}}(c \mid x_q)$，定义该查询点的 **Kish 有效样本量（Effective Sample Size, ESS）**：

$$n_{\mathrm{eff}}(x_q) = \frac{\left(\sum_{j \in S} w_j\right)^2}{\sum_{j \in S} w_j^2} \ge 1$$

- 对于等权 `kNN`，自动有 $n_{\mathrm{eff}}(x_q) = K$；
- 对于 `DW-kNN`、`SNI-Multi` 与 `LCC-W`，$n_{\mathrm{eff}}(x_q)$ 自然反映非均匀权重集中后的真实有效证据规模（权重越集中于单点，$n_{\mathrm{eff}}$ 越小，收缩至先验的保守程度越高）。

在此统一量纲下，考察以下 4 种无学习参数的平滑方案：

| 方案标识 | 数学公式 | 理论特性与设计意图 |
| :--- | :--- | :--- |
| **`Lap1`**（均匀总伪计数 $m=1$） | $\hat{P}(c \mid x_q) = \dfrac{n_{\mathrm{eff}} \hat{P}_{\mathrm{raw}}(c \mid x_q) + 1/C}{n_{\mathrm{eff}} + 1}$ | 严格保序（`argmax` 预测与原始 `LCC-W` 100% 一致，不改动任何分类决策边界），跨类别数 $C$ 保持总伪计数恒为 1 |
| **`Lap1pc`**（经典每类 +1 Laplace） | $\hat{P}(c \mid x_q) = \dfrac{n_{\mathrm{eff}} \hat{P}_{\mathrm{raw}}(c \mid x_q) + 1}{n_{\mathrm{eff}} + C}$ | 严格保序；经典教科书定义（总伪计数 $m=C$），用于检验多分类（如 6 类 `Glass`）下较强均匀收缩的过平滑风险 |
| **`Prior1`**（训练折先验 $m=1$） | $\hat{P}(c \mid x_q) = \dfrac{n_{\mathrm{eff}} \hat{P}_{\mathrm{raw}}(c \mid x_q) + 1 \cdot \hat{\pi}_c}{n_{\mathrm{eff}} + 1}$ | 经典 $m$-estimate / Dirichlet 后验均值估计；对类别不平衡数据集（`Pima`, `Glass`, `Ionosphere`）更符合贝叶斯先验，可能微调极少数边界平局样本预测（需如实审计准确率变化） |
| **`Prior2`**（训练折先验 $m=2$） | $\hat{P}(c \mid x_q) = \dfrac{n_{\mathrm{eff}} \hat{P}_{\mathrm{raw}}(c \mid x_q) + 2 \cdot \hat{\pi}_c}{n_{\mathrm{eff}} + 2}$ | 考察适度增强先验伪计数（$m=2$）对 `Pima` / `Glass` / `Vehicle` 概率校准与准确率的敏感性 |

---

## 四、评测矩阵、指标与统计检验方案

### 1. 数据集与模型对照矩阵（共 12 个模型，9 数据集 × 50 折 × 4 $K \in \{5, 10, 20, 30\}$）
- **场景隔离**：沿用冻结划分，主评测场景 **F2** 为 8 个纯数值数据集（`iris`, `wine`, `breast_cancer`, `ionosphere`, `sonar`, `glass`, `vehicle`, `pima`，每族 $m = 32$）；**F3** 为隔离混合属性数据集 `heart`（$m = 4$）。
- **12 个同台评估模型**：
  - 原始基线（3）：`kNN_Raw`、`DW-kNN_Raw`、`SNI-Multi_Raw`
  - 公平平滑基线（3）：`kNN_Prior1`、`DW-kNN_Prior1`、`SNI-Multi_Prior1`
  - `LCC-Shell` 原始（2）：`LCC-Set_Raw`、`LCC-W_Raw`
  - `LCC-Shell` 平滑候选（4）：`LCC-W_Lap1`、`LCC-W_Lap1pc`、`LCC-W_Prior1`、`LCC-W_Prior2`

### 2. 完整评估指标体系
| 指标 | 定义与口径 | 关注重点 |
| :--- | :--- | :--- |
| **`Accuracy (%)`** & **`Macro-F1 (%)`** | 50 折均值 ± 标准差（与 Step 2.1 一致） | 严防为修概率指标而掩盖分类退化；核查 `Prior1/Prior2` 对 `Pima`/`Glass`/`Heart` 的真实影响 |
| **`Brier Score`** | 多分类总和形式 $\frac{1}{n}\sum_i \sum_c (\hat{P}_{ic} - y_{ic})^2 \in [0, 2]$ | 综合衡量概率准确度与锐度 |
| **`Log-Loss`** | 截断 $\epsilon = 10^{-6}$ 并重归一化后的交叉熵 | 验证是否消除 `Vehicle` / `Ionosphere` 上的零概率重罚悬崖 |
| **`ECE (10-bin OOF)`** | 每个 repeat 汇集全部 5 折外折预测后按 10 等宽置信度分箱计算 $\sum_{b=1}^{10} \frac{|B_b|}{n}|\mathrm{acc}(B_b) - \mathrm{conf}(B_b)|$，再对 10 次 repeat 取均值 ± 标准差 | 避免小折样本量导致分箱估计方差过大，直接度量置信度校准误差 |
| **`P0_All%`** | 真实类预测概率 $\hat{P}(y_{\mathrm{true}} \mid x_q) \le 10^{-15}$ 的样本占比 | 确认平滑后严格降至 `0.000%` |

### 3. 统计检验与定型放行标准（Go / No-Go）
- **配对检验**：沿用 50 折 Nadeau & Bengio 修正配对 $t$ 检验 + 族内 Holm-Bonferroni 校正（F2 $m=32$，F3 $m=4$）；附 $K=20, 30$ 的跨 8 数据集 Friedman 平均秩（纳入平滑后的 `kNN_P1`、`DW_P1`、`SNI_P1` 同台对比）。
- **定型放行标准（选择唯一默认概率输出进入阶段三）**：
  1. `P0_All%` 在全部 9 数据集上严格归零；
  2. 相比 `LCC-W_Raw`，在 `Log-Loss` 与 `ECE` 上取得显著且普遍改善，同时不破坏 `Brier Score` 优势；
  3. 相对 `LCC-W_Raw` 的 `Accuracy` 与 `Macro-F1` 无显著退化（`Lap1` 天然零改变；若选 `Prior1`，需在 `Brier/LogLoss/ECE` 优于 `Lap1` 且 `Accuracy` 不劣于 `Lap1`）；
  4. 在公平的“平滑 vs 平滑”对照中，`LCC-Shell` 在 `Sonar`、`Vehicle`、`Ionosphere` 等优势集上保持分类与概率优势，并在论文中如实汇报 `Pima`、`Glass`、`Heart` 的边界表现。

---

## 五、交付清单与阶段三衔接接口

| 交付物 | 路径 | 说明 |
| :--- | :--- | :--- |
| 阶段二核心模块 | `src/msni/prob_calibration.py` | `compute_kish_ess`, `compute_training_prior`, `smooth_probabilities`, `predict_from_smoothed_proba`, `compute_ece`, `compute_zero_ptrue_rate` |
| 阶段二门禁测试 | `tests/phase2/test_stage2_prob_calibration.py` | 5 项数学、闭合解、保序、ECE 解析值与隔离测试 |
| 阶段二实验脚本 | `experiments/phase2/run_stage2_prob_calibration.py` | 支持 `--log --note`，自动落盘至 `results/phase2/lcc_shell_stage2_prob/` 并追加 `docs/auto_run_log.md` 与 `results/run_history.jsonl` |
| 阶段三衔接接口 | 固定输出 $\hat{P}_{\mathrm{LCC}}(c \mid x_q)$ | 直接输入阶段三最小期望误分类代价决策规则 $\hat{y}^* = \arg\min_i \sum_c \hat{P}_{\mathrm{LCC}}(c \mid x_q) C(i, c)$ |
