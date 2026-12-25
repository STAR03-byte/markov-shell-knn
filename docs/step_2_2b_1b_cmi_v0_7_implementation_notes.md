# Step 2.2B-1B CMI v0.7（冻结）编码前实施补充说明

本说明不改动 `docs/step2_2b1b_cmi_pilot_spec_v0.7.md` 的实验范围、数据集、估计器、门禁与目录结构，仅在冻结后、编码前锁定以下 3 项具体数学/工程定义与 1 处措辞修正。

---

## 一、E1 精确近邻计数集合与 $Z = \varnothing$ 退化一致性

设训练折样本总数为 $n$，经折内 `minmax_01` 与确定性微扰 $\xi \sim \mathcal{N}(0, 10^{-20})$ 后得到 $(\tilde{X}_j, \tilde{Z})$。定义**有效样本集合**（剔除样本数 $\le 1$ 的单点类别）：
$$\mathcal{V} = \big\{l \in \{1, \dots, n\} \;\big|\; n_{y_l} \ge 2\big\}, \qquad n_{\mathcal{V}} = |\mathcal{V}|$$

对每个 $i \in \mathcal{V}$，令 $k_i = \min(k_{\text{CMI}}, n_{y_i} - 1)$，$\rho_i \ge 0$ 为样本 $i$ 在同类有效样本集合 $\{l \in \mathcal{V} \setminus \{i\} \mid y_l = y_i\}$ 中的第 $k_i$ 小 $L_\infty$ 联合距离。

### 1. 三个投影计数集合的精确定义（全部严格限定于 $\mathcal{V} \setminus \{i\}$）

| 计数符号 | 正常情形（$\rho_i > 0$，严格开球 `< \rho_i`） | 零半径保护情形（$\rho_i = 0$，闭零球 `\le 0`） | 含自身计入量（统一 $+1$） |
| :--- | :--- | :--- | :---: |
| **$n_{xz}^{<}(i)$** | $\#\big\{l \in \mathcal{V} \setminus \{i\} \;\big|\; \|(\tilde{x}_{l,j}, \tilde{z}_l) - (\tilde{x}_{i,j}, \tilde{z}_i)\|_\infty < \rho_i\big\}$ | $\#\big\{l \in \mathcal{V} \setminus \{i\} \;\big|\; \|(\tilde{x}_{l,j}, \tilde{z}_l) - (\tilde{x}_{i,j}, \tilde{z}_i)\|_\infty = 0\big\}$ | $m_{xz}(i) = n_{xz}^{<}(i) + 1$ |
| **$n_{zy}^{<}(i)$** | $\#\big\{l \in \mathcal{V} \setminus \{i\} \;\big|\; y_l = y_i \text{ 且 } \|\tilde{z}_l - \tilde{z}_i\|_\infty < \rho_i\big\}$ | $\#\big\{l \in \mathcal{V} \setminus \{i\} \;\big|\; y_l = y_i \text{ 且 } \|\tilde{z}_l - \tilde{z}_i\|_\infty = 0\big\}$ | $m_{zy}(i) = n_{zy}^{<}(i) + 1$ |
| **$n_{z}^{<}(i)$** | $\#\big\{l \in \mathcal{V} \setminus \{i\} \;\big|\; \|\tilde{z}_l - \tilde{z}_i\|_\infty < \rho_i\big\}$ | $\#\big\{l \in \mathcal{V} \setminus \{i\} \;\big|\; \|\tilde{z}_l - \tilde{z}_i\|_\infty = 0\big\}$ | $m_{z}(i) = n_{z}^{<}(i) + 1$ |

### 2. $Z = \varnothing$ 精确退化核验
当 $Z = \varnothing$ 时，空条件空间上的 $L_\infty$ 距离恒为 $0$。在正常情形 $\rho_i > 0$ 下，所有 $l \in \mathcal{V} \setminus \{i\}$ 均严格满足 $0 < \rho_i$，从而：
$$n_z^{<}(i) = n_{\mathcal{V}} - 1 \implies m_z(i) = n_{\mathcal{V}}, \qquad n_{zy}^{<}(i) = n_{y_i} - 1 \implies m_{zy}(i) = n_{y_i}$$
代入 E1 估计式即与 Ross (2014) 原始连续–离散 MI 估计式逐项精确一致：
$$\hat{I}_{\text{raw}}(X_j; Y \mid \varnothing) = \frac{1}{n_{\mathcal{V}}} \sum_{i \in \mathcal{V}} \Big[\psi(k_i) + \psi(n_{\mathcal{V}}) - \psi\big(m_x(i)\big) - \psi(n_{y_i})\Big] = \psi(n_{\mathcal{V}}) + \frac{1}{n_{\mathcal{V}}} \sum_{i \in \mathcal{V}} \Big[\psi(k_i) - \psi(n_{y_i}) - \psi\big(m_x(i)\big)\Big]$$

---

## 二、E2 跳过无效箱后的加权口径与审计字段

设训练折样本总数为 $n$，条件变量 $Z_j$（$|Z_j| = 1$）经折内去重等频分箱划分为箱集合 $\mathcal{B} = \{1, \dots, B_{\text{actual}}\}$（$B_{\text{actual}} \le B$），各箱原始样本数为 $n_b$（$\sum_{b \in \mathcal{B}} n_b = n$）。判定箱 $b$ 为**有效箱**（$b \in \mathcal{B}_{\text{valid}}$）的条件为：箱内至少包含 2 个类别，且存在至少 2 个样本量 $\ge 2$ 的类别（满足 Ross-MI 最低有效计算条件；最小类样本数不足 $k_{\text{MI}} + 1$ 时按 Ross 规则截断 $k_{\text{eff}}$ 并记录）。记有效箱总样本量为 $n_{\text{valid}} = \sum_{b \in \mathcal{B}_{\text{valid}}} n_b$。

### 1. 两类加权口径与估计目标区分

| 口径名称 | 数学公式 | 对应统计估计目标与解释边界 | 角色 |
| :--- | :--- | :--- | :---: |
| **有效箱重归一化口径（`cmi_bin_valid_norm`）** | $\hat{I}_{\text{bin, valid}} = \displaystyle\sum_{b \in \mathcal{B}_{\text{valid}}} \frac{n_b}{n_{\text{valid}}}\,\hat{I}_{\text{Ross}}(X_j; Y \mid \tilde{Z}_B = b)$（$\mathcal{B}_{\text{valid}} = \varnothing$ 时记 `NaN`） | 目标量为**条件于有效箱集合上的近似 CMI**：$I(X_j; Y \mid \tilde{Z}_B, \tilde{Z}_B \in \mathcal{B}_{\text{valid}})$。当存在跳过箱时，**严禁直接解释为原始全样本分箱 CMI**。 | 主报告口径（跨估计器排序参照） |
| **原始样本量分母口径（`cmi_bin_orig_n`）** | $\hat{I}_{\text{bin, orig\_n}} = \displaystyle\sum_{b \in \mathcal{B}_{\text{valid}}} \frac{n_b}{n}\,\hat{I}_{\text{Ross}}(X_j; Y \mid \tilde{Z}_B = b) = \frac{n_{\text{valid}}}{n}\,\hat{I}_{\text{bin, valid}}$（$\mathcal{B}_{\text{valid}} = \varnothing$ 时记 `NaN`） | 将跳过箱贡献置为 $0$ 后的原始样本量加权下界参照，反映覆盖率损失对总互信息的衰减。 | 强制同步附报的审计对照口径 |

### 2. E2 强制审计输出字段
每次 E2 估计均记录并在汇总表中保留：`n_orig`（$n$）、`n_valid`（$n_{\text{valid}}$）、`bin_orig_counts`（各箱原始样本量）、`bin_valid_counts`（各箱有效样本量）、`bin_skip_reasons`（按箱记录 `none` / `empty_bin` / `single_class` / `insufficient_valid_classes`）、`skipped_bin_ratio`（跳过箱占比）与 `effective_sample_coverage_pct`（$100 \times n_{\text{valid}} / n$）。

---

## 三、S1、S2-Linear 与 S2-XOR Oracle 的正式 Holm-Bonferroni 检验族（实验前锁定）

全部合成检验均以 **$R_{\text{synth}} = 30$ 次独立数据生成重复**为统计单位，采用**单侧精确配对符号检验**（$H_0: P(D > 0 \mid D \neq 0) \le 0.5$ vs. $H_1: P(D > 0 \mid D \neq 0) > 0.5$），并在各自独立预定义的检验族内执行 Holm-Bonferroni 步降校正（$\alpha = 0.05$）：

| 检验族名称 | 所属基准 | 逐次重复配对差值定义 $d_r$（基于未截断 $\bar{\hat{I}}_{\text{raw}}^{(r)}$） | 检验配置成员 | 固定族规模 $m$ |
| :--- | :---: | :--- | :--- | :---: |
| **`S1-RedundancyCollapse`** | S1 | $d_r = \bar{\hat{I}}_{\text{raw}}^{(r)}(X_2; Y) - \bar{\hat{I}}_{\text{raw}}^{(r)}(X_2; Y \mid X_1)$（检验条件化于 $X_1$ 后冗余特征 $X_2$ 显著下降） | $4$ 维数 $d \in \{4,18,30,60\}$ $\times$ $2$ 样本量 $n \in \{160,400\}$ $\times$ $5$ 组 $|Z|=1$ 估计器（E1 $k \in \{3,5,7\}$、E2 $B \in \{3,4\}$） | **$m = 40$** |
| **`S1-MinPairSelectionBias`** | S1 | $d_r = \bar{\hat{I}}_{\text{raw}}^{(r)}(X_1; Y \mid X_{\text{noise},1}) - \bar{\hat{I}}_{\text{raw}}^{(r),\text{MinPair}}(X_1; Y)$（检验 `Z1-MinPair` 相对单固定噪声条件的向下选择偏移） | $4$ 维数 $d \in \{4,18,30,60\}$ $\times$ $2$ 样本量 $n \in \{160,400\}$ $\times$ $3$ 组 E1 配置（$k \in \{3,5,7\}$） | **$m = 24$** |
| **`S2-Linear-CompVsRedund`** | S2-Linear | $d_r = \bar{\hat{I}}_{\text{raw}}^{(r)}(X_3; Y \mid Z_3^{\text{TopCorr}}) - \bar{\hat{I}}_{\text{raw}}^{(r)}(X_2; Y \mid Z_2^{\text{TopCorr}})$（检验 `Z1-TopCorr` 下互补特征 $X_3$ 高于冗余副本 $X_2$） | $5$ 组 $|Z|=1$ 估计器（E1 $k \in \{3,5,7\}$、E2 $B \in \{3,4\}$） | **$m = 5$** |
| **`S2-XOR-Oracle`** *(v0.7 已锁定)* | S2-XOR | $d_r^{\text{XOR}} = \min(\bar{\hat{I}}_{\text{raw}}^{(r)}(X_1;Y\mid X_3), \bar{\hat{I}}_{\text{raw}}^{(r)}(X_3;Y\mid X_1)) - \max(\bar{\hat{I}}_{\text{raw}}^{(r)}(X_4;Y\mid X_5), \bar{\hat{I}}_{\text{raw}}^{(r)}(X_5;Y\mid X_4))$ | $5$ 组 $|Z|=1$ 估计器（E1 $k \in \{3,5,7\}$、E2 $B \in \{3,4\}$） | **$m = 5$** |

*(注：每条记录均强制输出 `holm_family`、`m`、`n_pos`、`n_neg`、`n_zero`、`n_eff`、`n_pos/30`、`n_pos/n_eff`、描述性统计量 `median(d)` 与 `IQR(d)`、`p_raw`、`p_holm`。)*

---

## 四、措辞修正（不改变计算方式）

将 `docs/step2_2b1b_cmi_pilot_spec_v0.7.md` 第四节 2 中关于 `SentinelEventUpperHalf%` 的表述：
- 原表述：“跨 50 折 × 2 哨兵共 **100 次独立哨兵评估**中 $\mathrm{UpperHalfHit}(U_\ell) = 1$ 的占比”
- 修正为：“跨 50 折 × 2 哨兵共 **100 个哨兵评估事件**中 $\mathrm{UpperHalfHit}(U_\ell) = 1$ 的占比”（因不同 CV 折之间存在训练样本重叠，不称“独立”；计算公式保持完全不变）。