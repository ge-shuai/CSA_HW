# CAVIAR 贩毒网络的复杂系统分析

本目录是复杂系统分析课程大作业的完整工程：数据、代码、结果、图、答辩 PPT 与最终实验报告。

研究对象是 1994--1996 年加拿大蒙特利尔 CAVIAR 贩毒案的公开匿名通信记录：110 名涉案人员、295 条有向通信弧，对称化后得到 205 条无向边；数据按每两个月切成 11 个阶段。报告沿“静态结构 → 时序演化 → 干预策略”的顺序，回答关键人物识别、社区与组间通信、网络鲁棒性、拓扑对比、链路预测、时序演化六个问题，并增加一个补充探索：**不抓五名头目、只抓“不那么关键”的节点，能否瓦解网络？**

## 1. 项目结构

```
CAVIAR_criminal_network/
├── README.md
├── data/
│   ├── caviar/                  # CAVIAR 数据（full + 11 phases + tidy + 说明）
│   └── baselines/               # Facebook / Email / Dolphins 对照数据
├── code/
│   ├── common.py                # 统一的数据加载、指标、零模型、绘图
│   ├── task1_centrality.py      # 问题 1：关键节点识别
│   ├── task2_communities.py     # 问题 2：社区挖掘 + 加权/无权对比
│   ├── task3_robustness.py      # 问题 3：鲁棒性、KPP-Neg、边移除
│   ├── task4_topology.py        # 问题 4：与普通社交网络的拓扑对比
│   ├── task5_link_prediction.py # 问题 5：链路预测与边存活
│   ├── task6_temporal.py        # 问题 6：时序演化、去中心化、模块化
│   ├── q1_multilayer.py         # Q1 深度：多层网络 + 社区谱系 + 扣押事件
│   ├── animate_network.py       # 生成 11 阶段网络演化 GIF
│   └── run_all.py               # 一键运行六个主任务 + Q1 深度
├── results/                     # 每个任务的 CSV / JSON 结果
├── figures/                     # 每个任务的图（含 task6 阶段 GIF）
├── explore_nonkey/              # 补充探索：非关键节点抓捕与网络瓦解
│   ├── code/                    # 约束贪心、SA、策略族、零模型、成本分析
│   ├── results/                 # CSV / JSON / 运行日志
│   ├── figures/                 # 9 张补充探索图
│   ├── 汇总_非关键节点瓦解探究.md
│   └── 非关键节点瓦解_结论版.pdf
├── report/                      # 最终实验报告工程
│   ├── CAVIAR_实验报告.pdf       # 43 页最终报告
│   ├── main.tex                 # LaTeX 主文件
│   ├── body1.tex / body2.tex    # 正文
│   ├── figs/                    # 报告用裁剪图
│   └── make_states_2x2.py       # 四状态对比图生成脚本
└── materials/
    ├── 答辩PPT_最终版.pptx       # 29 页最终答辩 PPT（Q1–Q6 + 小组分工）
    └── Q1_深度分析_多层网络与扣押事件.md
```

## 2. 数据

- `data/caviar/`：Netzschleuder 镜像的 CAVIAR 数据；110 节点、295 条有向弧、205 条无向边、11 个两月阶段。详见 `data/caviar/README.md`。
- `data/baselines/`：Facebook（SNAP `facebook_combined`）、Email-Eu-core（SNAP）、Dolphins（Netzschleuder）等对照网络。
- `full` 是两年累计网络，不是任何时刻的真实网络；静态结论要用 11 个阶段图校正。

## 3. 复现

主分析（六个问题 + Q1 深度）：

```bash
python -I code/run_all.py
```

也可以单独运行某个任务：

```bash
python -I code/task1_centrality.py
python -I code/task2_communities.py
python -I code/task3_robustness.py
python -I code/task4_topology.py
python -I code/task5_link_prediction.py
python -I code/task6_temporal.py
python -I code/q1_multilayer.py
```

补充探索（约 4--6 分钟，模拟退火占大头）：

```bash
python -I explore_nonkey/code/run_analysis.py
python -I explore_nonkey/code/postprocess_breakeven.py
python -I explore_nonkey/code/protection_sensitivity.py
python -I explore_nonkey/code/null_substitution.py
python -I explore_nonkey/code/report_numbers.py
python -I explore_nonkey/code/make_figures.py
```

最终报告（在 `report/` 目录，使用 XeLaTeX，需 TeX Live + ctex）：

```bash
cd report
xelatex main.tex
xelatex main.tex
```

## 4. 六个问题的主要结论

1. **关键人物**：N1 同时是度最大（60，占其余 109 人的 55.0\%）、强度最高（2047，占全网 57.7\%）、介数最高（0.637）的节点；度、强度、无权介数、PageRank、H-index 五项指标都能完整找回文献中的五名关键人物。N12 与 N3 代表两种不同的“重要”：前者是分支内部的协调中心，后者是靠近 N1 的高频联络人。
2. **社区与组间通信**：无权 Louvain 得到 7 个社区，$Q=0.480$；跨组边只占 34.1\% 的边数，却承载 58.9\% 的通信量；加权分组后跨组通信占比降到 17.9\%，说明拓扑边界与通信边界并不重合。
3. **鲁棒性**：随机移除需要 39 人才能把最大连通分量压到 50\%，定向移除只需 4--5 人；删除 30\% 高权重边后 LCC 仍有 90.9\%，但跨社区效率降到 0.314，说明“连通”与“协调”是两件事。
4. **拓扑对比**：CAVIAR 的聚类系数 0.335 落在普通社交网络范围内，且显著高于同度零模型（$z=5.05$）；无权模块度也显著偏高（$z=7.80$）。真正的特征是极端中心化、稀疏、局部聚类与社区结构并存，而不是“低聚类”。
5. **链路预测**：静态补边中 RA/AA 的 AUC 约 0.77，WCN 的 AP 最高；时序新边中 PA 的 AUC/AP 均值最高（0.736/0.202），但与 AA/RA 的差异不显著。既有边延续更受度和边权影响。
6. **时序演化**：度中心化从 0.791 降到 0.251，N1 的介数份额从 76.4\% 降到 21.5\%，加权模块度从 0.247 升到 0.665；N3 在阶段 9 崛起、阶段 10 崩溃，N41 在阶段 11 接替。网络从“枢纽主导”走向“分区自治”，伴随阶段 10 的突然分裂与阶段 11 的重新连通。

## 5. 补充探索：非关键节点抓捕能否瓦解网络？

见 `explore_nonkey/汇总_非关键节点瓦解探究.md`。一句话结论：

- **完全不碰五名关键人物**：50\% 瓦解需要 38 人，20\% 需要 71 人；严格排除共识前十名后分别需要 46 人和 79 人。单靠非关键节点不现实。
- **用非关键节点替代部分关键人物**：4 关键 + N8（5 人）把 LCC 压到 37.3\%，反而优于抓满五人的 39.1\%；3 关键 + N82、N13（5 人）达到 42.7\%，与抓满五人几乎持平；2 关键 + 4 非关键（6 人）达到 49.1\%。
- **机制**：N1 是连接全部社区的极端枢纽，只要它在，非关键抓捕只能在辐条末端做文章；一旦上层被打开，N8、N13、N82、N89 这类“低度但跨社区”的桥节点成为新的瓶颈。
- **时序与成本**：网络越去中心化，非关键瓦解越可行（度中心化 vs 保护代价 $\rho=0.781$）；若中层抓捕成本低于头目的约 43\%--70\%，混合策略比抓头目更便宜。

结论版 PDF：`explore_nonkey/非关键节点瓦解_结论版.pdf`。

## 6. 交付物

| 交付物 | 文件 | 说明 |
| --- | --- | --- |
| 最终实验报告 | `report/CAVIAR_实验报告.pdf` | 43 页，含六个问题 + 补充探索 + 数学定义 + 图表 |
| 报告 LaTeX 工程 | `report/main.tex` 等 | 可用 XeLaTeX 复现 |
| 报告工程包 | `CAVIAR_实验报告_工程包.zip` | 自包含 LaTeX 源、PDF 与全部 22 张引用图，解压后可独立编译 |
| 最终答辩 PPT | `materials/答辩PPT_最终版.pptx` | 29 页，Q1–Q6 + 小组分工 |
| 补充探索汇总 | `explore_nonkey/汇总_非关键节点瓦解探究.md` | 方法、指标、结果、图 |
| 补充探索结论版 | `explore_nonkey/非关键节点瓦解_结论版.pdf` | 9 页结论先行版 |
| Q1 深度分析 | `materials/Q1_深度分析_多层网络与扣押事件.md` | 多层 PageRank、社区谱系、扣押事件 |

## 7. 重要提醒

- `full` 是两年累计网络，不是任何时刻的真实网络；静态结论要用分阶段分析校正。
- 加权与无权结论可能相反；任何社区/模块度结论都应报告零模型。
- 样本只有 110 节点、11 阶段；统计检验的置信区间较宽，结论应表述为“与……一致/提示”，不宜做强因果断言。
- 数据来自监听与庭审记录，缺失非随机；所有结果只用于方法验证，不用于现实侦查或去匿名化。
