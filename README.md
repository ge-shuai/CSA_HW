# CAVIAR 贩毒网络复杂系统分析

本目录是复杂系统课程大作业的完整分析工程：数据、代码、结果、图表和报告。

## 1. 目录

```
new_crime_net/
├── data/
│   ├── caviar/                  # CAVIAR 数据（full + 11 phases + tidy + README）
│   └── baselines/               # Facebook / Email / Dolphins 对照数据
├── code/
│   ├── common.py                # 统一的数据加载、指标、零模型、绘图
│   ├── task1_centrality.py      # 问题 1：关键节点识别
│   ├── task2_communities.py     # 问题 2：社区挖掘 + 加权/无权对比
│   ├── task3_robustness.py      # 问题 3：鲁棒性、KPP-Neg、边移除
│   ├── task4_topology.py        # 问题 4：与普通社交网络的拓扑对比
│   ├── task5_link_prediction.py # 问题 5：链路预测与边存活
│   ├── task6_temporal.py        # 问题 6 + Q1：时序演化、去中心化、模块化
│   ├── q1_multilayer.py         # Q1 深度：多层网络 + 社区谱系 + 扣押事件
│   ├── build_submission.py      # 生成 8–10 页提交版（md/docx/pdf）
│   ├── build_ppt.py             # 生成答辩/汇报 PPT
│   └── run_all.py               # 一键运行六个主任务 + Q1 深度
├── results/                     # 每个任务的 CSV/JSON 结果
├── figures/                     # 每个任务的图
└── materials/                   # 报告与答辩材料
    ├── 报告.md                   # 完整报告（建议先读）
    ├── Q1_深度分析_多层网络与扣押事件.md
    ├── 提交版_8-10页.md           # 8–10 页提交版 Markdown 源
    ├── 提交版_CAVIAR复杂系统分析.docx
    ├── 提交版_CAVIAR复杂系统分析.pdf   # 9 页 A4
    ├── PPT_CAVIAR答辩汇报.pptx     # 13 页答辩 PPT
    ├── PPT_CAVIAR答辩汇报.pdf      # PPT 预览
    └── 可行性评估与研究选题建议.md  # 前期评估（部分数字已被正式分析修正）
```

## 2. 数据

- `data/caviar/`：Netzschleuder 镜像的 CAVIAR 数据；110 节点、295 条有向弧、对称化后 205 条无向边、11 个两月阶段。详见 [data/caviar/README.md](data/caviar/README.md)。
- `data/baselines/`：Facebook（SNAP `facebook_combined`）、Email-Eu-core（SNAP）、Dolphins（Netzschleuder）等对照网络。

## 3. 复现

环境：Windows 11 + conda 环境 `complex_system`，Python 3.9，NetworkX 3.2.1、pandas 2.3.3、NumPy 2.0.2、SciPy 1.13.1、Matplotlib 3.9.4、scikit-learn 1.6.1。

```bash
python -I code/run_all.py
```

全部任务约需数分钟（Task 6 + Q1 深度的零模型最多）。每个脚本也可单独运行：

```bash
python -I code/task1_centrality.py
...
```

## 4. 各任务的主要结论（一句话）

1. **关键节点**：度、强度、PageRank、H-index、无权介数都能完整找回 5 名已知关键人物；特征向量/接近度会漏掉 N12；K-core 因大量并列而失效。N1 同时是度第一和介数第一，“头目度不大”在 CAVIAR 上不成立。
2. **社区**：无权拓扑有显著社区结构（Q=0.480，z=8.5），且 N1/N3/N12/N76/N87 分属不同组；但加权通信的模块度不显著（Q=0.391，z=−0.8），因为 34% 的跨社区边承载了 59% 的通信量。社区边界在“结构”上成立，在“通信强度”上被跨越。
3. **鲁棒性**：随机移除需 39 人才能让 LCC 减半，定向只需 5 人；但 N1 单独移除后 LCC 仍有 79%，前 5 人后 39%，前 9 人后 8%。KPP-Neg 贪心在前 5 步与度策略相同，第 6–8 步明显更优。高频边不是连通性关键，却承载跨社区协调效率。
4. **拓扑对比**：“犯罪网络低聚类”不成立：CAVIAR 聚类 0.335，落在普通社交网络范围内，且显著高于同度序列零模型（z=5.0）；同配性、效率、路径长度几乎完全由度序列解释。真正的特征是极端度异质性/中心化 + 稀疏。
5. **链路预测**：时序新边预测 AUC 约 0.68–0.74，PA 名义最好但与 AA/RA 差异不显著；约 68% 的新边涉及 5 名已知关键人物。边存活率约 72%，边权和最大度有一定预测力，CN/AA 反而低于随机（反直觉，需更多数据）。
6. **时序演化 + Q1**：度中心化 0.79→0.25（ρ=−0.97），N1 介数份额 76%→21%（ρ=−0.89），模块度 0.25→0.67（ρ=0.79）；只有后期阶段显著高于零模型。N3 在 phase 9 还是第一 broker，phase 10 度数从 11 掉到 1；N41 在 phase 11 成为第一 broker。网络从“枢纽主导”转向“分区自治”，但不是平滑线性过程，而是伴随 N3 崩溃、N41 崛起、phase 10 可卡因组断开等事件。

## 5. 四份交付物

| 交付物 | 文件 | 说明 |
| --- | --- | --- |
| 完整报告 | `materials/报告.md` | 628 行，含六个问题 + Q1、24 张图、文献对照 |
| 提交版 | `materials/提交版_CAVIAR复杂系统分析.pdf` / `.docx` / `materials/提交版_8-10页.md` | 9 页 A4，压缩版；不覆盖完整报告 |
| Q1 深度 | `materials/Q1_深度分析_多层网络与扣押事件.md` | 多层 PageRank、社区谱系、扣押事件时间线 |
| 答辩 PPT | `materials/PPT_CAVIAR答辩汇报.pptx` / `.pdf` | 13 页，16:9，关键图 + 要点 |

生成命令：

```bash
python -I code/q1_multilayer.py      # 深度 Q1
python -I code/build_submission.py   # 9 页提交版（需要本机 Word 以导出 PDF）
python -I code/build_ppt.py          # PPT（需要本机 PowerPoint 以导出 PDF 预览）
```

## 6. 重要提醒

- `full` 是两年累计网络，不是任何时刻的真实网络；静态结论要用分阶段分析校正。
- 加权与无权结论可能相反；任何社区/模块度结论都应报告零模型。
- 样本只有 110 节点、11 阶段；统计检验的置信区间较宽，结论应表述为“与……一致/提示”，不宜做强因果断言。
- 数据来自监听与庭审记录，缺失非随机；所有结果只用于方法验证，不用于现实侦查或去匿名化。
