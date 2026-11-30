# CSA_HW · 小麦进口多元化与共同减供暴露

> 2021–2023 年 FAOSTAT 双边小麦贸易网络：从直接暴露到网络吸收。

## 项目入口

| 入口 | 内容 |
|---|---|
| [项目说明](wheat_trade_project/README.md) | 研究问题、数据、两项常规实验、网络吸收、复跑方式 |
| [十页版 PPTX](wheat_trade_project/presentations/小麦进口多元化与共同减供暴露_十页版.pptx) | 最终课堂汇报，10 页，含演讲备注 |
| [十页版 PDF](wheat_trade_project/presentations/小麦进口多元化与共同减供暴露_十页版.pdf) | 投影/存档版 |
| [结果说明](wheat_trade_project/results/README.md) | 跨年变化、等量减供、网络吸收结果 |
| [网络吸收方法](wheat_trade_project/results/absorption/README.md) | 线性规划、吸收率、残余、吸收国 |
| [动态可视化](wheat_trade_project/results/visuals/) | 三帧动画、2021–2023 演化、吸收条形图 |

## 核心结论

2021→2022 俄乌进口损失 **11.67 Mt**，网络吸收 **11.51 Mt（98.63%）**，残余 **0.160 Mt**；主要吸收国为法国、阿根廷、印度、巴西、澳大利亚，残余集中在墨西哥与尼加拉瓜。2022→2023 损失 3.36 Mt，吸收 99.01%。

## 目录

```
CSA_HW/
└─ wheat_trade_project/
   ├─ code/                 # 数据准备、两项实验、网络吸收、绘图
   ├─ data/                 # source / processed
   ├─ results/              # tables / figures / absorption / visuals
   └─ presentations/        # 十页版 PPTX/PDF、构建脚本、30 页归档
```

## 健壮性预实验（`robustness-pre-experiment` 分支）

2010–2024 年小麦贸易网络的冲击与健壮性预实验，见 [network_robustness_pre_experiment/README.md](network_robustness_pre_experiment/README.md)。

结论：没有证据表明网络在 15 年里变得更健壮。表面上的连边增加主要来自小额边和 2014 年统计覆盖变化；俄乌暴露和进口集中度反而上升。实际损失看起来很小，是因为少数出口国能增产补位，而不是因为进口结构分散。

## USTC 网络拓扑分析

USTC 网站群网络拓扑分析的完整代码、数据、报告与方法手册在独立分支 **`网络拓扑分析归档`**，主分支只保留小麦贸易项目。
