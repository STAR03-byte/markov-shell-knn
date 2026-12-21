# Markov-Shell-KNN

本科毕业论文《马尔科夫式 KNN 分类与推理》实验仓库。

## 一、研究阶段与当前进度

* **阶段一：原始 SNI (Zhang, 2011) 纯净复现（已完成并封存，Tag: `v1.0-phase1-reproduction`）**
  * 参考论文：Shichao Zhang, *Shell-neighbor method and its application in missing data imputation*, *Applied Intelligence*, 2011, 35(1): 123–133.
  * 严格复现 Table 2 全部 3 个分类数据集与 Fig. 4 全部 6 个回归数据集（含混合属性距离与边界兜底机制），`src/sni/` 永久保持只读零改动。
* **阶段二：现代公平分类评测台与模块化消融探索（进行中）**
  * **Step 2.1（已完成）**：建立双轨隔离评测台（Track A 原论文参数对照线 / Track B 现代公平分类主线 `minmax_01 + euclidean`），SHA-256 固化 9 个 UCI 基准数据集与 `5×10` 折分层交叉验证划分（`seed=2026`）。
  * **Step 2.2A（已完成并冻结）**：完成 Heart 细粒度基线诊断（`2.2A-0`）、维度封顶计数 `SNI-DimCap` 独立消融（`2.2A-1`）与样本级逆距离衰减 `*-Dist` 独立消融（`2.2A-2`），明确单纯下游计票/距离衰减不足以提供通用 `Accuracy` 确认性改善证据，留存概率校准与票权集中度机制诊断。
  * **Step 2.2B（下一步）**：回到 Step 2.1 冻结基线，开展折内零泄漏特征依赖权重独立消融（`MI` / `CMI` / `mRMR` / `IAMB` 马尔科夫毯）。
  * **Step 2.3 – 2.5（待开展）**：局部几何邻接筛选（Gabriel / RNG）、单侧边界缺失处理、模块组合消融，以及代价敏感分类拓展（对齐 Zhang, 2020）。

## 二、仓库目录结构

```text
markov-shell-knn/
├── src/
│   ├── sni/                 # [只读封存] 阶段一 Zhang (2011) 原始 SNI 复现代码
│   └── msni/                # [阶段二核心] 评测协议、统计检验与各消融候选模块
├── data/phase2/             # SHA-256 校验元数据与固化数据集/5×10折划分快照
├── experiments/
│   ├── phase1/              # 阶段一 Table 2 与 Fig. 4 复现脚本
│   └── phase2/              # 阶段二基线与分步消融实验脚本
├── tests/
│   ├── phase1/              # 阶段一 9 项核心成壳与边界单元测试
│   └── phase2/              # 阶段二 31 项协议、防泄漏、统计与消融门禁测试
└── docs/                    # 冻结实验规范文档、研究笔记与自动运行日志
```

## 三、快速验证与测试

激活虚拟环境后，运行全量自动化测试门禁（当前 **40/40 passed**）：

```bash
source .venv/bin/activate
PYTHONPATH=src pytest -v
```