# 小麦进口多元化与共同减供暴露

课程汇报采用 2021–2023 年 FAOSTAT 小麦贸易网络。项目包含可复现数据处理、两项主要实验、补充对照和 PowerPoint。 [汇报文件与版本](presentations/README.md) · [主要结果与图表](results/README.md)

## 研究设计

**研究问题。** 一个进口方的小麦采购份额变得更分散后，对指定供应组合共同减供的直接暴露会怎样变化？减供总量相同时，换一组规模接近的出口方，暴露最高的进口方会怎样变化？

**研究对象。** 使用 2021–2023 年 FAOSTAT 双边小麦贸易量。每年建一张有向加权图，节点是国家或地区，边从出口方指向进口方，以正向贸易量（吨）为权重。进口方申报为主口径。跨年比较固定在主口径下三年每年进口量均至少 50 万吨的进口方。模拟先在全体有正向申报流量的贸易关系上分配减供，再在同一批进口方中比较暴露。

**实验一｜跨年变化。** 对每个进口方，用各来源的进口份额平方和计算集中度（HHI），用俄罗斯联邦和乌克兰的合计进口份额衡量共同减供暴露。以 2021 和 2023 年为主比较，展示 2022 年的中间变化。报告 HHI 下降且俄乌份额上升的比例与变化幅度，并补报 HHI 至少下降 0.02、俄乌份额至少上升 5 个百分点的个数。希腊作为机制示例，全部样本用于判断现象的范围。

**实验二｜等量减供。** 在同一年出口量前 20 的出口方中寻找两方组合，以各目的地申报进口量求和估计组合出口量。俄乌参照与比较组的原有出口量差控制在参照量的 20% 以内，每组沿现有贸易边按同一比例减供，合计减供 1,000 万吨。对每个进口方，用减供吨数除以原进口总吨数，比较暴露前十及减量达到 10% 的名单重合程度。对照组合之间也做两两比较，并要求两组出口方互不重合，以判断俄乌参照下的结果是否同样见于其他组合。

**复核与解释。** 先保持进口方名单不变，以出口方申报补齐原主口径中缺少的正贸易边，重算两项实验。随后检查样本门槛、匹配范围和暴露阈值。减供情景衡量给定采购关系下、替代采购和库存调节发生前的直接进口减量，历史比较用于描述网络变化。两项实验的主要发现、图表和敏感性结果见 [结果说明](results/README.md)。

## 数据来源与清洗

上游为 FAOSTAT Detailed Trade Matrix 2025-12-18 数据版本，项目使用 netviz-tools 提供的精简 Parquet 样本。项目随附的原始样本含小麦、玉米和大豆，准备脚本取品种代码 15（小麦）、2021–2023 年、单位为吨的数量记录，保留正贸易量并去除自环。源文件经 SHA-256 固定为 `e50e5e3a58bf82f82d77eeffd3301e370f2326c289db12bea6c68979701cfb45`。 [FAOSTAT 数据库](https://www.fao.org/faostat/en/#data/TM) · [GitHub 样本](https://github.com/tysonjohnsondev/netviz_tools/blob/main/src/netviz_tools/datasets/sample/faostat_trade_sample.parquet) · [版本、单位与许可说明](https://tysonjohnsondev.github.io/netviz_tools/data/)

两套边表均以年份、出口方 FAOSTAT 代码、进口方 FAOSTAT 代码为唯一键。同一贸易边有两侧记录时，补缺口径仍取进口方数值。两套边表都保留所选数值的申报视角（`reported_by`）和源数据标识（`flag`），其中 `importer` 和 `exporter` 表示来源视角，`flag` 保留样本中的 A、I、X 原始代码。样本记录的是正流量，找不到某侧记录时只表示该样本缺少该侧的正流量记录。

数据归属为 FAO，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。上游版本引文见 [项目数据说明](https://tysonjohnsondev.github.io/netviz_tools/data/#citing-faostat)。

## 数据核对

| 年份 | 主口径进口方 | 主口径出口方 | 主口径边数 | 补缺后边数 | 56 个进口方占主口径记录吨数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2021 | 155 | 123 | 1,741 | 2,198 | 87.83% |
| 2022 | 155 | 119 | 1,646 | 2,143 | 89.11% |
| 2023 | 148 | 124 | 1,650 | 2,137 | 93.11% |

在筛选范围的 9,639 条原始申报中，同一申报侧的重复边、自环和非正流量均为 0。共有 3,161 条年度双边流量在两侧都有记录，其中 2,979 条的申报吨数有差异，差异统计包含任意幅度。2022、2023 年样本缺少俄罗斯作为出口方的申报记录，进口方记录仍分别显示从俄罗斯进口约 2,244 万吨、3,396 万吨。这是采用进口方申报作为主口径的一个直接理由。

## 复跑与文件

在本目录用 Python 3.12 运行以下命令。清洗脚本从随附文件读取数据，并生成下列四张 UTF-8 CSV。分析脚本生成跨年、情景和补充对照表，绘图脚本使用结果表生成四张图。绘图使用系统已有的中文字体，其他系统也可安装 Noto Sans CJK SC。

```sh
python -m pip install -r requirements.txt
python prepare_trade_data.py
python analyze_trade.py
python supplementary_analysis.py
python plot_results.py
```

| 文件 | 用途 |
| --- | --- |
| [trade_edges_importer.csv](data/processed/trade_edges_importer.csv) | 主口径网络，三年共 5,037 条边。 |
| [trade_edges_importer_first.csv](data/processed/trade_edges_importer_first.csv) | 进口方优先、出口方补缺，用于敏感性核对，三年共 6,478 条边。 |
| [importer_panel.csv](data/processed/importer_panel.csv) | 56 个固定进口方的代码、名称和各年进口量。 |
| [data_audit.csv](data/processed/data_audit.csv) | 年度申报侧覆盖、双侧差异、补缺、样本吨数和俄罗斯记录的核对结果。 |
