# CSA_HW · 复杂系统分析课程大作业

仓库包含两套课程项目：当前汇报的**小麦贸易网络**，以及已归档的**USTC 网站群网络拓扑分析**。

## 当前项目：小麦进口多元化与共同减供暴露

> 2021–2023 年 FAOSTAT 双边小麦贸易网络：从直接暴露到网络吸收。

| 入口 | 内容 |
|---|---|
| [项目说明](wheat_trade_project/README.md) | 研究问题、数据、两项常规实验、网络吸收、复跑方式 |
| [十页版 PPTX](wheat_trade_project/presentations/小麦进口多元化与共同减供暴露_十页版.pptx) | 最终课堂汇报，10 页，含演讲备注 |
| [十页版 PDF](wheat_trade_project/presentations/小麦进口多元化与共同减供暴露_十页版.pdf) | 投影/存档版 |
| [结果说明](wheat_trade_project/results/README.md) | 跨年变化、等量减供、网络吸收结果 |
| [网络吸收方法](wheat_trade_project/results/absorption/README.md) | 线性规划、吸收率、残余、吸收国 |
| [动态可视化](wheat_trade_project/results/visuals/) | 三帧动画、2021–2023 演化、吸收条形图 |

核心结论：2021→2022 俄乌进口损失 **11.67 Mt**，网络吸收 **11.51 Mt（98.63%）**，残余 **0.160 Mt**；主要吸收国为法国、阿根廷、印度、巴西、澳大利亚，残余集中在墨西哥与尼加拉瓜。

## 归档：USTC 网站群网络拓扑分析

> 已完成的 USTC 子域超链接网络分析，整体归档，不再作为当前汇报主线。

| 入口 | 内容 |
|---|---|
| [归档说明](USTC_网络拓扑分析_归档/README_USTC.md) | 项目总览、结论、复现入口 |
| [分析管线](USTC_网络拓扑分析_归档/pipeline/) | 44/45 单元、31 项锚点、E5/F3 等结果 |
| [报告与方法手册](USTC_网络拓扑分析_归档/report/) | 报告草稿、课堂汇报、方法学手册 |
| [原始数据](USTC_网络拓扑分析_归档/USTC网络拓扑分析/) | 671 子域、2788 条链接、8115 条 URL |
| [独立校验](USTC_网络拓扑分析_归档/verify/) | 锚点与结论复核脚本 |

归档内的相对路径保持原样（`pipeline/` 与 `USTC网络拓扑分析/` 仍在同一层），按原 README 的复跑命令即可运行。

## 仓库结构

```
CSA_HW/
├─ README.md
├─ wheat_trade_project/                 # 当前小麦贸易项目
└─ USTC_网络拓扑分析_归档/               # USTC 网络拓扑分析归档
   ├─ README_USTC.md
   ├─ USTC网络拓扑分析/                  # 原始数据
   ├─ pipeline/                          # 分析管线
   ├─ report/                            # 报告、PPT、方法手册
   ├─ verify/                            # 独立校验
   └─ archive/                           # 早期选题预实验
```
