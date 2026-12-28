# 二阶矩核心邻居赋权预研最小冻结规范（v1.0-Frozen）

- **本地归档路径**：`docs/second_order_weighting_pilot_spec_v1.0_frozen.md`
- **当前状态**：**v1.0 最终冻结版（已纳入全部 5 项终审修订，直接进入只读代码实现、门禁测试与预研运行）**
- **定位与隔离红线**：本实验为**独立探索性预研（Exploratory Pre-Study）**，严格只读复用阶段一冻结选壳模块 `src/msni/lcc_shell.py`（$\gamma = 0.01,\; \eta = 10^{-4},\; \tau_{\mathrm{supp}} = 10^{-3},\; \mathrm{tol} = 10^{-8},\; \mathrm{max\_iter} = 2000$）与阶段二冻结概率接口 `src/msni/prob_calibration.py`（`LCC-W_Lap0.25`）。**严禁修改** `src/sni/`、`src/msni/` 下任何已冻结模块，不新增 OAS、核温度搜索或乘法调制，不影响阶段二默认概率接口与阶段三代价敏感实验主线。

---

## v1.0 草案 → v1.0 最终冻结版修订对照表

| 序号 | 修订位置 | 终审意见摘要 | 最终冻结版修订落地 |
| :---: | :--- | :--- | :--- |
| 1 | **第 2.4 节** | 将“当且仅当”改为“在以下条件下”（充分条件而非必要条件） | 修正为“在以下充分条件下”，明晰其为条件数上界成立的充分条件 |
| 2 | **第 3 节（P1）** | 核对冻结 `lcc_shell.py` 零距离判定与支持集构造，确保 SecA/B/C 与 LCC-W 支持集 100% 一致 | 经核对 `src/msni/lcc_shell.py`（`solve_lcc_weights_batch` 与 `extract_lcc_shell_and_weights`），零距离触发为 `any(cand_dists == 0.0)`，在所有 $|Z_0| < 1/\tau_{\mathrm{supp}} = 1000$（覆盖全部 $K \in \{10, 20, 30\}$）下 $Z_0$ 直接构成 $S_{\mathrm{LCC}}$；代码实现在 P1 分支直接复用 `evaluate_lcc_shell_on_fold` 返回的冻结 `active_mask` 与 `W_norm`，确保任意情形下支持集与权重 100% 一致 |
| 3 | **第 6 节** | 将 Go / No-Go 进一步操作化，明确 GO 须同时满足无显著退化、跨数据集方向一致与预先锁定的实际效应大小 | 锁定操作化定量门槛（主范围 10 格上无 Holm 显著退化 + $\ge 6/10$ 胜出格、$\ge 3/5$ 数据集正向均值 + $\overline{\Delta\mathrm{Acc}} \ge +0.30\%$ 实际效应大小 + 重心集回撤 $< 0.50\%$），杜绝事后挑阈值 |
| 4 | **第 2.5 / 5.1 / 6 节** | 明确 Kish-ESS 仅为权重机制诊断指标而非性能指标 | 在公式、指标表与 Go / No-Go 中明确限定 ESS 仅为权重动力学诊断量，不得以 ESS 增大直接宣称获得协方差信息增益，必须联合 `SecA_b0.5`、`SecC` 与 `LCC-Set` 对照解释 |
| 5 | **第 5.2 节** | 明确 5 个数据集仅为探索性证据，P1/P2 须综合方向、效应大小与跨集一致性判断 | 保留 50 折 Nadeau & Bengio（$c_{\mathrm{NB}}=0.27, df=49$）+ Holm（$m=10$），并硬性规定禁止单挑个别显著格宣称 H1 成立 |

---

## 一、核心研究问题与三大待检验假设

本研究的目标**不是**证明复杂的 Mahalanobis 距离必然优于欧氏距离，而是严格回答以下单一问题：

> **在 `LCC-Shell` 已固定核心邻居集合 $S_{\mathrm{LCC}}(x_q)$ 的前提下，邻居群体的局部二阶协方差结构能否为最终赋权提供原生重构权重 $w_j^*$ 之外的有效增量信息？**

围绕该核心问题，本轮预研将以下三项判别置于核心位置：

1. **H1（非对角协方差独立增量）**：方案 B（完整收缩协方差）是否在同核心壳、同收缩强度下稳定优于方案 A（仅对角局部方差）与方案 C（各向同性径向核），以检验增益是否来自特征间协方差/交叉项而非单纯局部尺度缩放。
2. **H2（重心插值优势保护）**：以逐点二阶核权重**纯替换**原生凸重构权重 $w_j^*$，是否会损伤 `LCC-W` 在 `Wine`（及 `Sonar`）等重心插值主导数据集上的既有优势。
3. **H3（反 ESS 扁平化混杂）**：若方案 B 在 `Pima` 等高噪重叠集上表现改善，该改善是否来自真实二阶协方差结构，抑或仅仅源于核权重抬高 Kish-ESS、使其趋近等权对照 `LCC-Set` 的虚假增益。

---

## 二、数学定义与严格嵌套赋权框架

### 2.1 估计集与推理集的严格区分（零泄漏约束）

对当前训练折内完成 `Min-Max [0, 1]` 归一化并剔除零方差常量列后的样本（严格仅在训练折 fit），给定测试样本 $x_q \in \mathbb{R}^{d}$：

- **初始候选集 $N_K(x_q) = \{x_1, \dots, x_K\}$**（训练折内前 $K$ 个标准欧氏近邻，距离 $d_j = \|x_j - x_q\|_2$）：**仅用于估计局部一阶均值与二阶统计结构**，避免核心壳过小（$|S_{\mathrm{LCC}}| \approx 4\text{–}7 \ll d$）导致样本协方差严重奇异。
- **核心邻居集 $S_{\mathrm{LCC}}(x_q) \subseteq N_K(x_q)$**（由冻结 `src/msni/lcc_shell.py::evaluate_lcc_shell_on_fold` 一次性求得并只读锁定）：**用于实际分类投票与概率推理**。SecC、SecA、SecB 全部使用完全相同的 `active_mask`，绝不重新选邻，亦不改动原生重构权重 $w_j^*$。

在当前训练折的 $N_K(x_q)$ 上计算局部统计量（严格不使用任何测试折样本）：

$$\bar{x}_q = \frac{1}{K}\sum_{r \in N_K(x_q)} x_r, \qquad Z_r = x_r - \bar{x}_q, \qquad \hat{S}_q = \frac{1}{K-1} Z^\top Z \in \mathbb{R}^{d \times d}$$

$$\hat{\sigma}_{q,a}^2 = (\hat{S}_q)_{aa}, \qquad \bar{\sigma}_q^2 = \frac{\mathrm{tr}(\hat{S}_q)}{d} = \frac{1}{d}\sum_{a=1}^{d} \hat{\sigma}_{q,a}^2$$

> 注：局部协方差 $\hat{S}_q$ 以邻居均值 $\bar{x}_q$ 为中心刻画群体内部展布与特征耦合；待测样本到核心邻居的偏移向量 $\delta_j = x_j - x_q$ 仍以 $x_q$ 为中心。

### 2.2 三套严格嵌套的二阶距离定义

给定收缩强度 $\beta \in (0, 1]$，三套方案形成严格嵌套序列（$C \subset A \subset B$）：

| 方案 | 定位 | 局部二阶度量矩阵 $\hat{\Sigma}_q$ | 核心邻居 $x_j \in S_{\mathrm{LCC}}$ 的距离平方 $D_m^2(x_j, x_q)$ | 相对上一级唯一新增变量 |
| :--- | :--- | :--- | :--- | :--- |
| **SecC**（轻量级对照） | 壳内径向二阶矩各向同性核 | $\propto I_d$（等价 $\beta = 1$） | $D_C^2(x_j, x_q) = \|x_j - x_q\|_2^2$ | 仅利用壳内径向二阶矩 $\bar{D}_{C,S}^2 = \frac{1}{|S|}\sum_{r \in S}\|x_r - x_q\|_2^2$ |
| **SecA**（稳健起点/对照） | 局部尺度调整（对角方差反比） | $\hat{\Sigma}_q^{(A)} = (1-\beta)\,\mathrm{diag}(\hat{S}_q) + \beta\,\bar{\sigma}_q^2 I_d$ | $D_A^2(x_j, x_q) = \sum_{a=1}^{d} \dfrac{(x_{ja} - x_{qa})^2}{(1-\beta)\hat{\sigma}_{q,a}^2 + \beta\,\bar{\sigma}_q^2}$ | 相对 SecC 仅新增特征边际局部方差（不解释为特征重要性） |
| **SecB**（主要研究假设） | 收缩局部 Mahalanobis 核 | $\hat{\Sigma}_q^{(B)} = (1-\beta)\,\hat{S}_q + \beta\,\bar{\sigma}_q^2 I_d$ | $D_B^2(x_j, x_q) = (x_j - x_q)^\top \big[\hat{\Sigma}_q^{(B)}\big]^{-1} (x_j - x_q)$ | 相对 SecA 仅新增非对角协方差交叉项 |

### 2.3 SecB 的 Woodbury 高效求解与强制数值对拍门禁

令 $a = \beta\,\bar{\sigma}_q^2 > 0$，$c = \frac{1-\beta}{K-1} \ge 0$。对 $\hat{\Sigma}_q^{(B)} = a I_d + c Z^\top Z$，利用 Woodbury 恒等式化为 $K \times K$ 对称正定线性方程组求解：

$$\big[\hat{\Sigma}_q^{(B)}\big]^{-1} = \frac{1}{a} I_d - \frac{c}{a^2} Z^\top \!\left(I_K + \frac{c}{a} Z Z^\top\right)^{-1} Z$$

对每个核心邻居偏移 $\delta_j = x_j - x_q$，记 $u_j = Z \delta_j \in \mathbb{R}^K$，求解 $\left(I_K + \frac{c}{a} Z Z^\top\right) v_j = u_j$，得：

$$D_B^2(x_j, x_q) = \max\!\left(\frac{1}{a}\|\delta_j\|_2^2 - \frac{c}{a^2} u_j^\top v_j,\; 0.0\right)$$

- **强制数值对拍门禁**：在运行预研实验前，`tests/phase2/test_second_order_pilot.py` 必须将 Woodbury 实现与显式 $d \times d$ 直接求解 `np.linalg.solve(Sigma_q, delta)` 在 $d < K$、$d = K$、$d > K$、强共线特征与全局坐标缩放（$x \mapsto s x$）场景下逐元素对拍，要求：
  $$\max \left|D_{B,\mathrm{Woodbury}}^2 - D_{B,\mathrm{direct}}^2\right| \le 10^{-10}, \qquad \max \left|\alpha_{\mathrm{Woodbury}} - \alpha_{\mathrm{direct}}\right| \le 10^{-12}$$

### 2.4 条件数理论上界（充分条件说明）与实测审计口径

- **理论上界及充分条件**：**在以下充分条件下**——① 收缩强度 $\beta \in (0, 1]$，② 局部平均方差严格为正（$\bar{\sigma}_q^2 \ge 10^{-12} > 0$），且 ③ 采用第 2.2 节定义的各向同性迹收缩协方差 $\hat{\Sigma}_q^{(B)} = (1-\beta)\hat{S}_q + \beta\bar{\sigma}_q^2 I_d$（其中 $\hat{S}_q \succeq 0$）——因 $0 \le \lambda_{\min}(\hat{S}_q) \le \lambda_{\max}(\hat{S}_q) \le \mathrm{tr}(\hat{S}_q) = d\,\bar{\sigma}_q^2$，有 $\lambda_{\min}(\hat{\Sigma}_q^{(B)}) \ge \beta\bar{\sigma}_q^2$ 且 $\lambda_{\max}(\hat{\Sigma}_q^{(B)}) \le [\beta + (1-\beta)d]\bar{\sigma}_q^2$，从而条件数满足解析上界：
  $$\kappa\!\left(\hat{\Sigma}_q^{(B)}\right) = \frac{\lambda_{\max}(\hat{\Sigma}_q^{(B)})}{\lambda_{\min}(\hat{\Sigma}_q^{(B)})} \le 1 + \frac{1-\beta}{\beta}\,d$$
- **实测条件数与有效秩强制审计**：审计阶段不能仅汇报理论上界，必须对全部进入 P4 正常二阶分支的查询精确计算实测条件数 $\kappa_{\mathrm{emp}}(\hat{\Sigma}_q^{(B)})$（$K - 1 < d$ 时 $\lambda_{\min}(\hat{S}_q) = 0$，由 $K \times K$ 对称矩阵 $\frac{1}{K-1}ZZ^\top$ 的最大特征值精确求得 $\lambda_{\max}$；$K - 1 \ge d$ 时直接由 $d \times d$ 矩阵 $\hat{S}_q$ 的全特征值求得 $\lambda_{\min}, \lambda_{\max}$），汇报**中位数 / P95 / 最大值**，并同步汇报参与比有效秩：
  $$\mathrm{EffRank}(\hat{S}_q) = \frac{\big(\mathrm{tr}(\hat{S}_q)\big)^2}{\mathrm{tr}(\hat{S}_q^2)} \in \big[1,\; \min(d, K-1)\big]$$

### 2.5 壳内无量纲自归一化核赋权与冻结 `Lap0.25` 概率接口

对核心邻居 $x_j \in S_{\mathrm{LCC}}$ 执行壳内二阶均值归一化与平移稳健 Softmax（固定核温度 $\tau_{\mathrm{kern}} = 1.0$）：

$$\bar{D}_{m,S}^2 = \frac{1}{|S_{\mathrm{LCC}}|}\sum_{r \in S_{\mathrm{LCC}}} D_m^2(x_r, x_q), \qquad \tilde{D}_m^2(x_j, x_q) = \frac{D_m^2(x_j, x_q)}{\bar{D}_{m,S}^2}$$

$$\alpha_j^{(m)} = \frac{\exp\!\left(-\dfrac{\tilde{D}_m^2(x_j, x_q) - \min_{r \in S_{\mathrm{LCC}}} \tilde{D}_m^2}{2\tau_{\mathrm{kern}}}\right)}{\sum_{u \in S_{\mathrm{LCC}}} \exp\!\left(-\dfrac{\tilde{D}_m^2(x_u, x_q) - \min_{r \in S_{\mathrm{LCC}}} \tilde{D}_m^2}{2\tau_{\mathrm{kern}}}\right)} \quad (j \in S_{\mathrm{LCC}}), \qquad \alpha_j^{(m)} = 0 \quad (j \notin S_{\mathrm{LCC}})$$

所有方案获得满足 $\alpha_j^{(m)} \ge 0,\; \sum_{j \in S_{\mathrm{LCC}}} \alpha_j^{(m)} = 1$ 的实际投票权重后，统一使用该**实际投票权重**计算 Kish-ESS 并接入冻结 `Lap0.25` 接口：

$$\hat{P}_{\mathrm{raw}}^{(m)}(c \mid x_q) = \sum_{j \in S_{\mathrm{LCC}}} \alpha_j^{(m)} \mathbb{I}(y_j = c), \qquad n_{\mathrm{eff}}^{(m)}(x_q) = \frac{1}{\sum_{j \in S_{\mathrm{LCC}}} \left(\alpha_j^{(m)}\right)^2}$$

$$\hat{P}_{\mathrm{Lap0.25}}^{(m)}(c \mid x_q) = \frac{n_{\mathrm{eff}}^{(m)}(x_q)\,\hat{P}_{\mathrm{raw}}^{(m)}(c \mid x_q) + 0.25 / C}{n_{\mathrm{eff}}^{(m)}(x_q) + 0.25}$$

> **ESS 指标定位声明**：Kish-ESS（$n_{\mathrm{eff}}$）在本研究中**仅作为权重集中度与机制诊断指标，而非性能评价指标**。方案 B 绝不能仅凭 ESS 增大就被认为获得了协方差信息增益，必须联合 `SecA_b0.5`、`SecC` 与 `LCC-Set` 对照结果共同解释。

---

## 三、退化情形与确定性优先执行链（严格对齐冻结 `lcc_shell.py`）

### 3.1 冻结 `src/msni/lcc_shell.py` 零距离分支核对结论

经直接核对 `src/msni/lcc_shell.py` 源码（`solve_lcc_weights_batch` 与 `extract_lcc_shell_and_weights`）：
1. 零距离判定条件为 `zero_mask = (cand_dists == 0.0)`、`has_zero = np.any(zero_mask, axis=1)`；
2. 命中该分支时，原始权重在重合集合 $Z_0 = \{j \in N_K \mid d_j = 0\}$ 上均分为 $1/|Z_0|$、其余置 `0.0`；
3. 随后经 `extract_lcc_shell_and_weights(W_raw, active_tau=1e-3)` 提取 `active_mask = W_raw > 1e-3`（空行则兜底 `argmax`）并重归一化为 `W_norm`。在全部 $|Z_0| < 1/\tau_{\mathrm{supp}} = 1000$（本实验 $K \in \{10, 20, 30\}$ 恒满足）的情形下，$Z_0$ **直接且精确构成最终支持集** $S_{\mathrm{LCC}}$，权重为 $Z_0$ 上均匀 $1/|Z_0|$；
4. 为确保在一切情形（含极端合成用例）下 SecC / SecA / SecB 与冻结 `LCC-W` 拥有 **100% 相同的最终支持集与零距离权重**，P1 分支直接复用 `evaluate_lcc_shell_on_fold` 返回的 `active_mask` 与 `W_norm`，不单独重新构造零距离集合。

### 3.2 确定性优先执行链（严格顺序 P1 → P4）

| 执行优先级 | 触发条件 | 确定性支持集与权重输出 | 审计计数指标 |
| :---: | :--- | :--- | :--- |
| **P1：零距离分支** | 复用冻结判定：`np.any(cand_dists[i] == 0.0)` | 严格复用冻结 `lcc_shell` 返回的 `active_mask[i]` 与 `W_norm[i]`（当 $|Z_0| < 1000$ 时等价于 $Z_0$ 直接成壳并均分 $1/|Z_0|$）；跳过二阶矩估计 | `ZeroDist%` |
| **P2：单点壳分支** | 未触发 P1，且 `sum(active_mask[i]) == 1`（唯一成员 $j^*$） | 支持集为 `{j*}`，$\alpha_{j^*} = 1.0$，其余为 `0.0`；跳过核归一化 | `SinglePointShell%` |
| **P3：局部零方差 / 零壳距回退** | 未触发 P1–P2，且满足以下任一条件：① 局部平均方差 $\bar{\sigma}_q^2 < 10^{-12}$（对 SecA、SecB）；② 壳内平均二阶距离 $\bar{D}_{m,S}^2 < 10^{-12}$（对 SecC、SecA、SecB） | 确定性回退至冻结核心壳等权：$\alpha_j = 1/|S_{\mathrm{LCC}}|$（$j \in S_{\mathrm{LCC}}$），其余为 `0.0` | `ZeroLocalVarFallback%`、`ZeroShellDistFallback%` |
| **P4：正常二阶核分支** | 未触发 P1–P3 | 按第 2.2–2.5 节计算归一化二阶核权重 $\alpha^{(m)}$ | 纳入 $\kappa_{\mathrm{emp}}$、`EffRank` 与 SecA 低方差维度审计 |

---

## 四、实验对象、参数锁定与模型清单

### 4.1 数据集与 $K$ 范围划分（复用冻结 5×10 = 50 折划分）

| 维度 | 锁定设置 | 定位与边界说明 |
| :--- | :--- | :--- |
| **数据集（5 纯数值集）** | `vehicle` ($846\times 18, 4$)、`sonar` ($208\times 60, 2$)、`wine` ($178\times 13, 3$)、`pima` ($768\times 8, 2$)、`glass` ($214\times 9, 6$) | 覆盖强共线（`vehicle`）、高维秩亏（`sonar`）、重心插值（`wine`）、反 ESS 混杂（`pima`）、低方差零值风险（`glass`）；不含混合离散 `heart` |
| **主验证范围** | **$K \in \{20, 30\}$**（5 集 × 2 $K$ = **10 格**） | 承担本轮主结论、主比较族（P1–P4）与 Go / No-Go 裁决 |
| **小样本诊断范围** | **$K = 10$**（5 集 × 1 $K$ = **5 格**） | **严格隔离**：仅观察小样本协方差退化，不混入主验证范围均值或主 Holm 检验 |

### 4.2 第一轮 7 模型清单（零额外搜索，不含 OAS / 温度扫描 / 乘法调制）

| 编号 | 模型标识 | 核心邻居集 | 赋权机制与冻结参数 | 实验角色 |
| :---: | :--- | :---: | :--- | :--- |
| 1 | `LCC-W_Lap0.25` | $S_{\mathrm{LCC}}$ | 冻结原生重心重构权重 $w_j^*$ | **核心基线** |
| 2 | `LCC-Set_Lap0.25` | $S_{\mathrm{LCC}}$ | 壳内等权 $1/|S_{\mathrm{LCC}}|$ | **反 ESS 扁平化对照** |
| 3 | `LCC-SecC_Lap0.25` | $S_{\mathrm{LCC}}$ | 方案 C：壳内径向二阶矩核（$\tau_{\mathrm{kern}} = 1.0$） | **各向同性径向核对照** |
| 4 | `LCC-SecA_b0.5_Lap0.25` | $S_{\mathrm{LCC}}$ | 方案 A：对角收缩方差核（$\beta = 0.5,\; \tau_{\mathrm{kern}} = 1.0$） | **局部尺度调整对照** |
| 5 | `LCC-SecB_b0.5_Lap0.25` | $S_{\mathrm{LCC}}$ | 方案 B：收缩局部 Mahalanobis 核（**$\beta = 0.5$ 预设默认主点**，$\tau_{\mathrm{kern}} = 1.0$） | **主要研究假设模型** |
| 6 | `LCC-SecB_b0.2_Lap0.25` | $S_{\mathrm{LCC}}$ | 方案 B 弱收缩探针（$\beta = 0.2,\; \tau_{\mathrm{kern}} = 1.0$） | **收缩强度敏感性探针** |
| 7 | `LCC-SecB_b0.8_Lap0.25` | $S_{\mathrm{LCC}}$ | 方案 B 强收缩探针（$\beta = 0.8,\; \tau_{\mathrm{kern}} = 1.0$） | **收缩强度敏感性探针** |

---

## 五、统计检验口径、分块结果表征与精确诊断指标

### 5.1 分块指标表征（遵循分类/推理分离及 `Mean ± Std` + `$p$` 值规范）

- **表块 1（分类任务主指标）**：`Accuracy (Mean ± Std)`、`Macro-F1 (Mean ± Std)`。
- **表块 2（概率推理主指标）**：`Brier (Mean ± Std)`、`Log-Loss (Mean ± Std)`；`ECE (10-bin OOF)` 与 `P0_All%` 仅作描述性补充（不纳入 Holm 主检验）。
- **表块 3（权重动力学与数值稳定性审计）**：`Kish-ESS`（均值/中位数，**纯机制诊断量，非性能指标**）、`MaxW`、`Agree-1NN%`、权重 $L_1$ 距离（相对 `LCC-W` 与 `LCC-Set`）、`FlipFix%`、`FlipBreak%`、`FlipRate%`、`ErrFixRate%` 与整数计数 $(N_{\mathrm{fix}}/N_{\mathrm{break}}/N_{\mathrm{w2w}})$；方案 A 附报 `LowVarDimRatio%` 与 `MaxDimContrib%`；方案 B 附报实测 $\kappa_{\mathrm{emp}}$（中位数/P95/最大）、`EffRank` 及 P1–P3 回退率。

### 5.2 探索性统计检验与综合解释规则

采用 **50 折 Nadeau & Bengio 校正配对 $t$ 检验**（$n_{\mathrm{splits}} = 5,\; c_{\mathrm{NB}} = 0.27,\; df = 49$）与族内 **Holm-Bonferroni 步降校正**（主范围 $K \in \{20, 30\}$ 每族 $m = 10$ 格；$K=10$ 隔离诊断族 $m = 5$ 格）：

| 族别 | 比较对（固定主范围 $K \in \{20, 30\}$，$m = 10$） | 检验目标 |
| :---: | :--- | :--- |
| **P1（核心）** | `LCC-SecB_b0.5` vs `LCC-SecA_b0.5` | 检验非对角协方差项相对同 $\beta$ 对角方差的增量 |
| **P2（核心）** | `LCC-SecB_b0.5` vs `LCC-SecC` | 检验完整收缩协方差相对各向同性径向核的增量 |
| **P3（核心）** | `LCC-SecB_b0.5` vs `LCC-W_Lap0.25` | 检验主假设相对冻结原生重构基线的净得失 |
| **P4（基础）** | `LCC-SecA_b0.5` vs `LCC-SecC` | 检验局部对角方差尺度调整是否本身有效 |
| **Aux（辅助）** | `SecB_b0.5 vs LCC-Set`、`SecA_b0.5 vs LCC-W`、`SecC vs LCC-W`、`SecB_b0.2/b0.8 vs SecB_b0.5` | 反 ESS 混杂核查与 $\beta$ 敏感性描述（严禁事后挑最优 $\beta$ 替代主点） |
| **Diag（隔离）** | $K = 10$（5 格）下同上对比（$m = 5$） | 小样本协方差退化观察 |

> **探索性证据解释红线**：5 个数据集仅构成**探索性预研证据**，不能支撑普遍性宣称。对 P1 与 P2 的判定必须综合**方向符号、跨数据集一致性与实际效应大小**，**严禁仅凭单个或少量显著单元格即宣称 H1 成立**。

### 5.3 `FlipFix%` 与 `FlipBreak%` 精确定义

设 50 折累计评估样本总数为 $N_{\mathrm{eval}} = \sum_{f=1}^{50} |D_{\mathrm{te}}^{(f)}| = 10 N$，相对冻结基线 `LCC-W_Lap0.25` 的预测 $\hat{y}_i^{(\mathrm{W})}$：

$$N_{\mathrm{fix}}^{(m)} = \sum_{i=1}^{N_{\mathrm{eval}}} \mathbb{I}\!\left(\hat{y}_i^{(\mathrm{W})} \neq y_i \;\wedge\; \hat{y}_i^{(m)} = y_i\right), \qquad N_{\mathrm{break}}^{(m)} = \sum_{i=1}^{N_{\mathrm{eval}}} \mathbb{I}\!\left(\hat{y}_i^{(\mathrm{W})} = y_i \;\wedge\; \hat{y}_i^{(m)} \neq y_i\right)$$

$$N_{\mathrm{w2w}}^{(m)} = \sum_{i=1}^{N_{\mathrm{eval}}} \mathbb{I}\!\left(\hat{y}_i^{(\mathrm{W})} \neq y_i \;\wedge\; \hat{y}_i^{(m)} \neq y_i \;\wedge\; \hat{y}_i^{(m)} \neq \hat{y}_i^{(\mathrm{W})}\right), \qquad N_{\mathrm{flip}}^{(m)} = N_{\mathrm{fix}}^{(m)} + N_{\mathrm{break}}^{(m)} + N_{\mathrm{w2w}}^{(m)}$$

$$\mathrm{FlipFix\%} = \frac{N_{\mathrm{fix}}^{(m)}}{N_{\mathrm{eval}}} \times 100\%, \qquad \mathrm{FlipBreak\%} = \frac{N_{\mathrm{break}}^{(m)}}{N_{\mathrm{eval}}} \times 100\%, \qquad \mathrm{FlipRate\%} = \frac{N_{\mathrm{flip}}^{(m)}}{N_{\mathrm{eval}}} \times 100\%$$

严格满足 $\mathrm{FlipFix\%} - \mathrm{FlipBreak\%} \equiv \Delta\mathrm{Acc}_{\mathrm{OOF}}\%$；同步汇报相对基线错判样本的条件修正率 $\mathrm{ErrFixRate\%} = N_{\mathrm{fix}}^{(m)} / N_{\mathrm{err}}^{(\mathrm{W})} \times 100\%$ 与原始计数 $(N_{\mathrm{fix}} / N_{\mathrm{break}} / N_{\mathrm{w2w}})$。

---

## 六、操作化三分支 Go / No-Go 裁决标准（事前锁定，严禁事后调阈值）

以下所有门槛均在实验运行前预先锁定，统一基于主验证范围 **$K \in \{20, 30\}$（10 格）** 上预设默认主点 **`LCC-SecB_b0.5_Lap0.25`** 执行裁决：

| 裁决分支 | 事前锁定的操作化判定条件 | 下一步动作 |
| :--- | :--- | :--- |
| **Branch 1：GO**（推进全 9 数据集正式统计验证） | 必须**同时满足**以下全部 4 项条件：<br>① **门禁与数值稳定**：Woodbury 对拍门禁全绿（$D_B^2 \le 10^{-10},\; \alpha \le 10^{-12}$），零 NaN/Inf，实测 $\kappa_{\mathrm{emp}}$ 全部满足理论解析上界且无病态发散；<br>② **H1 非对角协方差独立增益成立（综合方向 + 一致性 + 效应量）**：在 P1（`SecB_b0.5 vs SecA_b0.5`）与 P2（`SecB_b0.5 vs SecC`）的 4 项主指标（`Acc`, `Macro-F1`, `Brier`, `Log-Loss`）上**零 Holm 显著退化**；且在主范围 10 格中，`SecB_b0.5` 对 `SecA_b0.5` 与 `SecC` 均取得 **$\ge 6/10$ 胜出格**、**$\ge 3/5$ 数据集正向均值**（含强共线主测场 `vehicle` 正向）、且平均实际效应量 **$\overline{\Delta\mathrm{Acc}} \ge +0.30\%$**（或 $\overline{\Delta\mathrm{Macro\text{-}F1}} \ge +0.30\%$）；<br>③ **H3 排除 ESS 扁平化伪增益**：结合 `SecA_b0.5`、`SecC` 与 `LCC-Set` 对照确认——不得仅在 `LCC-Set` 优于 `LCC-W` 的高噪集（如 `pima`）上靠拉高 ESS 趋近等权获得收益，须在 `SecB_b0.5 > LCC-Set` 或非等权优势数据集（如 `vehicle` / `sonar` / `wine`）上呈现真实增益；<br>④ **H2 对冻结基线具有实际净价值（P3）**：相对 `LCC-W_Lap0.25` 在 4 项主指标上**零 Holm 显著退化**，主范围 10 格平均净效应 **$\overline{\Delta\mathrm{Acc}} \ge +0.30\%$**（且 **$\ge 6/10$ 胜出格**、**$\ge 3/5$ 数据集正向均值**），同时重心插值基准 `wine` 与 `sonar` 的平均准确率回撤均 **$< 0.50\%$** | 冻结全量方案，扩展至全 9 数据集正式统计验证（届时可再评估 OAS） |
| **Branch 2：CONDITIONAL**（仅追加一轮乘法温和调制对照） | ① 满足上述条件 ①、②、③（即明确证实非对角协方差方向本身稳定优于 `SecA_b0.5` 与 `SecC` 且排除 ESS 扁平化伪增益）；<br>② **仅因**纯核替换破坏重心插值优势（`wine` 或 `sonar` 相对 `LCC-W_Lap0.25` 平均回撤 $\ge 0.50\%$）而未通过条件 ④ | 仅追加**一轮极简对照** $\alpha_j \propto w_j^*\exp(-\tilde{D}_B^2/2\tau_{\mathrm{kern}})$，验证能否兼得重心插值与二阶协方差信息 |
| **Branch 3：NO-GO**（立即止损并归档负结果） | 不满足 GO 且不满足 CONDITIONAL（包括：未能稳定同时优于 `SecA_b0.5` / `SecC` 达 $\ge 6/10$ 格与 $+0.30\%$ 实际效应量；或表面改善仅来自抬高 ESS 趋近 `LCC-Set`；或相对 `LCC-W_Lap0.25` 无稳定净收益 / 出现 Holm 显著退化） | 立即止损，不叠加新机制；将本轮含 `Mean ± Std`、校正 `$p$` 值与权重动力学审计的完整对比表直接归档为论文“核心邻居赋权机制消融”素材，并向师兄客观汇报 |