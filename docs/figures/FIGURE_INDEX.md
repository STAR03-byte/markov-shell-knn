# 毕业论文全套高清配图索引（`docs/figures/`）

> **生成脚本**：`experiments/phase2/generate_thesis_figures.py --lang zh`  
> **输出格式**：300 DPI PNG（直接插入 Word / PPT）+ 矢量 PDF（无损缩放）  
> **使用字体**：`SimHei`  
> **数据完整性**：除图 3-1 为实时精确求解的 2D 解析算例外，图 4-1 至图 5-3 全部 100% 只读提取自 `results/phase2/` 冻结 CSV，零人工手填。

| 图号 | 文件名（`.png` / `.pdf`） | 建议论文位置 | 建议论文题注 |
| :-: | :--- | :---: | :--- |
| **图 3-1** | `fig3_1_shell_formation_mechanism` | 第 3 章 | 两阶段成壳过程与本文 `LCC-Shell` 局部凸组合支持集选点机理示意图（$K=10, \gamma=0.01$） |
| **图 4-1** | `fig4_1_shell_inflation_and_missing` | 第 4 章 | 原始 SNI 高维壳规模膨胀与单侧壳缺失率诊断及 `LCC-Shell` 自适应压缩对比 |
| **图 4-2** | `fig4_2_full9_accuracy_curves` | 第 4 章 | 9 个 UCI 基准数据集（F2 8 纯数值 + F3 Heart）上各算法随初始近邻数 $K$ 变化的 50 折平均准确率曲线 |
| **图 4-3** | `fig4_3_matched_size_anti_confounding` | 第 4 章 | 严格等规模反混杂对照拆解：`LCC-W` 与同支持集规模逆距离近邻 `SM-DW-kNN` 的准确率与 Brier 净差值（$K=20$） |
| **图 4-4** | `fig4_4_stage2_small_ess_calibration` | 第 4 章 | 阶段二紧凑小壳“小 ESS 过平滑效应”伪计数扫描与 $m=0.25$ 统一弱收缩跨模型概率质量公平对照 |
| **图 5-1** | `fig5_1_stage3_meancost_by_ratio` | 第 5 章 | 阶段三不同非对称代价比例（$r \in \{2, 5, 10\}$）下各代价敏感模型在 F2 总体、二分类与多分类子组上的平均误分类代价对比 |
| **图 5-2** | `fig5_2_stage3_spotlight_tradeoff` | 第 5 章 | 阶段三全 9 数据集误分类代价逐集对比与代表数据集“目标类召回率–非目标类误报率”权衡图（$K=20, r=5$） |
| **图 5-3** | `fig5_3_zhang2011_all9_showdown` | 第 5 章 | 冻结 `LCC-Shell`（$K=20, \gamma=0.01$）在 Zhang (2011) 原论文全部 9 个数据集（Table 2 三分类 + Fig. 4 六回归）缺失率协议上的直接对照曲线 |
