# 阶段二实验探索协议（v2.1 正式冻结版）

> **更新日期**：2026-12-04  
> **GitHub 仓库**：`STAR03-byte/markov-shell-knn`（阶段一封存标签：`v1.0-phase1-reproduction`，`src/sni/` 永久只读，严禁修改）  
> **研究总原则**：实验驱动、小步消融、不预设最终公式、不因单次准确率偶然上升就保留模块、严格防止数据泄漏、严格区分几何局部性与概率图马尔科夫性质、绝不以模拟结果替代真实实验结果。

---

## 1. 双轨对照设定（与阶段一任务彻底隔离）

两条轨道强制共享同一份冻结的交叉验证划分，预处理、距离度量与结果目录完全分离：

| 配置项 | Track A：原论文参数设定对照线（Paper-configured Track） | Track B：现代公平分类评测主线（Modern Classification Track） |
| :--- | :--- | :--- |
| 定位声明 | **仅作为原论文归一化与距离参数设定下的分类对照实验，不得表述为 Zhang (2011) 原论文缺失值插值实验的完整复现** | 阶段二所有基线、消融实验与改进探索的主战评价基准 |
| 折内预处理顺序 | 缺失填补（训练折中位数）→ 折内零方差列检测与剔除 → Section 4.1 两步归一化（`paper_zscore_range`） | 缺失填补（训练折中位数）→ 折内零方差列检测与剔除 → Min-Max `[0, 1]` 归一化（`minmax_01`） |
| 距离度量 | Section 4.2.1 减样本均值修正欧氏距离（`centered_euclidean`） | 标准欧氏距离（`euclidean`） |
| 基准算法 | `kNN`、`SNI-Multi`、`SNI-Set` | `kNN`、`DW-kNN`（逆距离加权）、`SNI-Multi`、`SNI-Set` |
| 固定 $K$ 值 | `5, 10, 20, 30` | `5, 10, 20, 30` |

## 2. 9 个日常数据集 + Letter 扩展验证集与折内零泄漏规则

* **日常 9 数据集**：`Iris`、`Wine`、`Breast Cancer`、`Ionosphere`、`Sonar`、`Glass`、`Vehicle`、`Pima Diabetes`、`Heart (Statlog)`；`Letter` 保留为定型后最终扩展验证集。
* **`Ionosphere` 常量列处理（选项 A 锁定）**：严格仅依据当前训练折（缺失填补后）检测零方差特征列（`max - min <= 0`），同步从当前折 `X_train` 与 `X_test` 中删除，并逐折记录原始维数 `d_orig`、有效维数 `d_eff` 和被删除的特征索引 `dropped_cols`（`Ionosphere` 正常情况下 `d_eff = 33`，删除索引 `1`）。
* **`Pima Diabetes` 特殊零值缺失处理**：加载时仅将生理非零 5 列（`Glucose`、`BloodPressure`、`SkinThickness`、`Insulin`、`BMI`）中的 `0.0` 静态替换为 `NaN`；每折内严格仅用 `X_train` 的 `nanmedian` 同时填补 `X_train` 与 `X_test`，随后执行零方差检测与归一化拟合。
* **`Heart (Statlog)` 混合属性标注**：在 `data/phase2/manifest.json` 逐列记录 5 连续 + 3 二元 + 3 名义 + 2 有序/计数真实语义类型，并单独标记为混合属性数据集，不与前 8 个纯数值数据集混为一类解释；Track B 欧氏距离显式标注为“对数值编码的实验性处理”。
* **统一划分与 SHA-256 校验**：全部 9 数据集统一采用 `RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=2026)`（共 50 折，同时预留 8 个样本充足数据集的 10×5 接口）；数据快照与划分索引均记录 SHA-256 并在每次加载时强校验。

## 3. SNI-Multi / SNI-Set、概率输出与逐样本壳恒等式

* **训练样本索引级重复频次**：
  $$c_j(y) = \sum_{a=1}^{d_{\text{eff}}(y)} \left(\mathbb{I}[j = j_a^-(y)] + \mathbb{I}[j = j_a^+(y)]\right)$$
  `SNI-Multi`（保留重复槽位，`deduplicate=False`）为最贴合原论文线索的优先基线解释；`SNI-Set`（按训练样本索引去重，`deduplicate=True`）为去重对照基线。
* **逐样本壳结构恒等式（强断言验证）**：
  $$|S_{\text{slots}}(y)| + \text{MissSides}(y) = 2 \times d_{\text{eff}}(y)$$
  其中 `MissSides(y)` 为缺失侧数量，`MissSide%(y) = MissSides(y) / (2 * d_eff(y)) * 100%` 为缺失侧比例；跨折汇总时基于逐样本记录计算 `MissSide%` 均值，准确兼容不同折有效维数 `d_eff` 可能变化的情形。
* **概率输出与校准指标**：
  * `kNN`、`DW-kNN`（零距集合 $Z_0 \neq \emptyset$ 时在 $Z_0$ 上等权，否则 $w_j=1/d_j$）、`SNI-Multi`（按 $c_j/|S_{\text{slots}}|$）、`SNI-Set`（在 $S_{\text{uniq}}$ 上等权）；空壳回退至 1-NN。
  * **多分类 Brier Score**：$\frac{1}{M}\sum_{i=1}^{M}\sum_{c=0}^{C-1}(\hat{p}_{i,c}-o_{i,c})^2 \in [0,2]$（未截断，仅限同数据集横向比较）。
  * **多分类 Log-Loss**：全模型统一截断至 $[\epsilon, 1-\epsilon]$（$\epsilon=10^{-6}$）并按行重归一化后计算负对数似然。

## 4. 汇报口径与统计检验规范

* **主汇报口径**：保留全部 50 折明细；每次重复 $r \in \{1,\dots,10\}$ 合并全体 $N$ 个 OOF 预测计算指标，汇报 10 次重复的 `Mean ± Std`。
* **单数据集内统计比较**：采用 **Nadeau & Bengio (2003) 校正重采样 t 检验**，基于 50 个配对折级差值，方差校正系数为 $\frac{1}{50} + \frac{1}{4} = 0.27$，自由度 $\text{df} = 49$；明确其为近似校正方法，不将 50 折视为独立观测，严禁将 50 折直接输入普通 Wilcoxon 符号秩检验。
* **多数据集总体比较**：以数据集为单位执行 Win/Tie/Loss、Average Rank、Friedman 检验及事后比较，并区分纯数值 8 数据集与含 Heart 全 9 数据集。