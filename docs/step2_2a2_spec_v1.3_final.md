# Step 2.2A-2 样本级逆距离衰减（`*-Dist`）独立消融规范（最终冻结版 v1.3）

* **状态**：**FINAL FROZEN（最终冻结定稿，三轮审阅全部通过，正式进入编码阶段）**
* **归档时间**：2026-12-13
* **仓库基线**：`STAR03-byte/markov-shell-knn`（`src/sni/` 永久只读；Step 2.1 既有模块零改动；Step 2.2A-0/A-1 已完成并入库）

---

## 一、研究定位与冻结实验边界
1. **核心科学问题**：
   * 在不改变候选集初筛 $N_K(y)$、不改变逐维左右成壳规则、不引入特征依赖权重（MI/CMI/mRMR/IAMB 留待 Step 2.2B）的前提下，独立检验对入壳近邻施加零超参的样本级逆距离衰减核 $1/d(y, x_r)$，能否抑制高维/大 $K$ 远端外围点抢槽并改善分类性能与后验概率校准。
2. **三个原子消融变体及其主次定位**：
   * **主要研究对象（Confirmatory Candidates）**：
     * `SNI-Multi-Dist`：基础重数 $m_r(y) = c_r^{\text{multi}}(y) > 0$ 结合逆距离衰减；
     * `SNI-Set-Dist`：基础重数 $m_r(y) = \mathbb{I}[c_r^{\text{multi}}(y) > 0] \in \{0, 1\}$ 结合逆距离衰减（等价于将 `DW-kNN` 限制在唯一壳 $S_{\text{uniq}}(y)$ 内）。
   * **交互观察对象（Exploratory Interaction Candidate）**：
     * `SNI-DimCap-Dist`：基础重数 $m_r(y) = c_r^{\text{dimcap}}(y) > 0$ 结合逆距离衰减（仅作机制交互观察，不与前两者合并作主确认性宣称）。
3. **冻结协议边界**：
   * 沿用 Step 2.1 Track B（`minmax_01` + `euclidean`，`DEFAULT_SHELL_TOL = tol_base = 0.0`，`RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=2026)`，$K \in \{5, 10, 20, 30\}$）；
   * 8 个纯数值数据集与混合属性 `Heart (Statlog)` 严格分表与独立检验；
   * 逆距离核固定为 $1/d$，不增加幂指数、核带宽或平滑超参；`src/sni/` 与 Step 2.1 既有核心文件绝对只读零修改。

---

## 二、数学定义（三分支零距离处理、ESS 前后对照与平均壳距离）

设待测样本 $y \in \mathbb{R}^{d_{\text{eff}}}$ 经 `extract_shell_slots(..., tol=0.0)` 抽取得到候选索引与升序距离 $\{(x_r, d_r)\}_{r=1}^{K_{\text{eff}}}$ 及基础重数 $m_r(y)$。定义活跃壳集合与活跃零距离集合：
$$S_{\text{uniq}}(y) = \{r \in \{1,\dots,K_{\text{eff}}\} \mid m_r(y) > 0\}, \qquad Z_0^{\text{shell}}(y) = \{r \in S_{\text{uniq}}(y) \mid d_r = 0\}$$
*(注：当候选集中存在多个特征完全重复的样本 $d_r = 0$ 时，`extract_shell_slots` 按最小 `train_index` 打破平局，可能仅使部分零距离样本进入左右槽位；唯有实际进入活跃壳的 $r \in Z_0^{\text{shell}}(y)$ 才参与分支 B 投票，未入壳的 $d_r = 0$ 样本权重严格为 $0$。)*

1. **三分支样本权重定义（避免除零异常并规定精确零距离处理规则）**：
   * **分支 A（正距离活跃壳：$S_{\text{uniq}}(y) \neq \varnothing$ 且 $Z_0^{\text{shell}}(y) = \varnothing$）**：
     $$w_r^{(1)}(y) = \begin{cases} \dfrac{m_r(y)}{d_r}, & r \in S_{\text{uniq}}(y) \\ 0, & r \notin S_{\text{uniq}}(y) \end{cases}$$
   * **分支 B（零距离活跃壳：$Z_0^{\text{shell}}(y) \neq \varnothing$）**：
     $$w_r^{(1)}(y) = \begin{cases} m_r(y), & r \in Z_0^{\text{shell}}(y) \\ 0, & r \notin Z_0^{\text{shell}}(y) \end{cases}$$
   * **分支 C（空壳兜底：$S_{\text{uniq}}(y) = \varnothing$）**：
     回退至当前训练折 `1-NN` 独热概率（与 Step 2.1 `_predict_from_weights` 一致），票权占比、$\text{ESS}$ 与平均壳距离均记为 `NaN`。

2. **加权前后有效样本量（Kish ESS 前后对照，允许双向变化）**：
   * 加权前基准（$w_r^{(0)} = m_r$）：
     $$\text{ESS}_0(y) = \frac{\left(\sum_{r \in S_{\text{uniq}}(y)} m_r\right)^2}{\sum_{r \in S_{\text{uniq}}(y)} m_r^2} \in [1,\; |S_{\text{uniq}}(y)|]$$
   * 加权后（$w_r^{(1)}$）：
     $$\text{ESS}_1(y) = \frac{\left(\sum_{r \in S_{\text{uniq}}(y)} w_r^{(1)}\right)^2}{\sum_{r \in S_{\text{uniq}}(y)} \left(w_r^{(1)}\right)^2} \in [1,\; |S_{\text{uniq}}(y)|]$$
   * 记录 $\Delta \text{ESS}(y) = \text{ESS}_1(y) - \text{ESS}_0(y)$ 与 $\text{ESS\_ratio}(y) = \text{ESS}_1(y) / \text{ESS}_0(y)$，客观观察逆距离衰减使有效样本量减少还是增加（例如高重数远距离样本与低重数近距离样本权重趋于均衡时 $\text{ESS}_1 > \text{ESS}_0$）。

3. **加权前后平均壳距离（$\bar{d}_{w^{(0)}} \longrightarrow \bar{d}_{w^{(1)}}$）**：
   * 加权前基础重数加权平均壳距离：
     $$\bar{d}_{w^{(0)}}(y) = \frac{\sum_{r \in S_{\text{uniq}}(y)} m_r d_r}{\sum_{r \in S_{\text{uniq}}(y)} m_r}$$
   * 加权后平均壳距离：
     $$\bar{d}_{w^{(1)}}(y) = \frac{\sum_{r \in S_{\text{uniq}}(y)} w_r^{(1)} d_r}{\sum_{r \in S_{\text{uniq}}(y)} w_r^{(1)}} = \begin{cases} \dfrac{\sum_{r \in S_{\text{uniq}}(y)} m_r}{\sum_{r \in S_{\text{uniq}}(y)} (m_r / d_r)}, & \text{分支 A (正距离活跃壳，加权调和平均)} \\ 0, & \text{分支 B (零距离活跃壳)} \end{cases}$$
   * 在正距离活跃壳条件下恒满足 $\bar{d}_{w^{(1)}}(y) \le \bar{d}_{w^{(0)}}(y)$（由加权算术–调和平均不等式保证）。

---

## 三、分层多重比较控制与场景报告规则（v1.3 定稿）

1. **主确认性指标**：`Accuracy`（Nadeau & Bengio 50 折校正 $t$ 检验 + 校正 95% CI）；`Macro-F1`、`Brier`、`Log-Loss` 仅作概率校准与类别平衡的支持性解释（禁止仅凭次要指标显著直接宣称分类性能改善）。
2. **检验族层级（固定单指标内）**：
   * **F2-Confirmatory-2Var（$m = 64$）**：`{SNI-Multi-Dist vs SNI-Multi, SNI-Set-Dist vs SNI-Set}` × 8 个纯数值数据集 × 4 个 $K$ 值；
   * **F3-Confirmatory-2Var（$m = 8$）**：`{SNI-Multi-Dist vs SNI-Multi, SNI-Set-Dist vs SNI-Set}` × 混合属性 `Heart` × 4 个 $K$ 值；
   * **F2+F3-Combined-2Var（$m = 72$）**：合并 F2（64）与 F3（8）共 72 项原始 $p$ 值的跨场景联合 Holm 校正族；
   * **探索性交互族（`SNI-DimCap-Dist vs SNI-DimCap`）**：`F2-DimCapDist`（$m=32$）、`F3-DimCapDist`（$m=4$）、`F2+F3-DimCapDist`（$m=36$）；
   * **强基线对照与多数据集排序**：同指标下对照 `DW-kNN` 与 `kNN`（F2 $m=64$，F3 $m=8$），并汇报 8 个纯数值数据集上的 Friedman + Iman-Davenport + 正态近似 Bonferroni-Dunn-Holm 排名（显式标注 `auxiliary_low_power_n_datasets_8`，不替代配对主裁决）。
3. **F2 / F3 完整报告与场景选择规则（v1.3 新增核心条款）**：
   * **完整报告强制要求**：`F2`（8 纯数值场景）与 `F3`（混合属性 Heart 场景）两个场景的检验结果必须完整公开报告，严禁只展示显著场景；
   * **预先指定分场景独立解释**：当 `F2` 与 `F3` 分别作为预先指定的独立研究问题进行阐述时，允许分别依据各自场景的 Holm 校正结果（`m=64` 或 `m=8`）作严格限定于对应场景的结论，不得外推至另一场景；
   * **事后场景选择强制联合校正**：若实验结束后才从两个场景中挑选一个作为重点结论，则必须采用合并后的 **F2+F3-Combined-2Var（$m = 72$）** Holm 校正结果，不得直接使用所选单场景的独立校正结果。
4. **保留 / 淘汰裁决与表述边界**：
   * **跨场景通用候选基底的确认性证据**：仅当某主变体通过 **F2+F3-Combined-2Var（$m=72$）** 的 Holm 校正且未观察到任何场景的统计显著退化时，方可认定其获得了作为**跨场景通用候选基底的确认性证据**（注意：这并不意味着在每一个单独数据集、每一个 $K$ 值上均有效）；
   * **场景限定保留**：在预先指定的单一场景（`F2` $m=64$ 或 `F3` $m=8$）取得 Holm 显著改善，且在另一场景未观察到统计显著退化，则严格限定在该场景内作为候选基线归档；
   * **淘汰**：若未达上述确认性标准或造成显著退化，则客观淘汰对应变体（表述限定为“当前实验未能提供足够证据支持其改善分类性能”，不做非劣效宣称），完整保留诊断数据并独立推进 **Step 2.2B（MI / CMI / mRMR / IAMB）**。

---

## 四、v1.2 → v1.3 最终修订对照表
| 序号 | 修订要点 | 修订所在章节 | 具体修改内容 |
| :---: | :--- | :--- | :--- |
| **1** | 补充 F2 / F3 完整报告与事后场景选择规则 | 第三节第 3 条 | 明确强制完整报告 F2 与 F3 结果；预先指定独立研究问题可按各自场景（`m=64` / `m=8`）作场景限定解释；事后挑选单一重点场景必须采用 `F2+F3-Combined-2Var (m=72)` 联合 Holm 校正。 |
| **2** | 修正跨场景确认性表述边界 | 第三节第 4 条 | 将“跨场景普遍有效性”修正为“跨场景通用候选基底的确认性证据”，并明确说明其不代表在每一个单独数据集或每一个 $K$ 值上均有效。 |
