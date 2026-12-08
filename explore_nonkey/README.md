# 非关键节点抓捕能否瓦解犯罪网络？—— CAVIAR 约束式 dismantling 探究

本文件夹是主项目之外的独立探究，回答老师提出的问题：

> 能不能抓捕“不那么关键”的几个节点，也能使犯罪网络瓦解？

**结论版 PPT 式 PDF**：`非关键节点瓦解_结论版.pdf`（9 页，16:9，结论先行，图表 + 图标）。

## 目录

```
explore_nonkey/
├── code/
│   ├── run_analysis.py          # 全部计算：约束贪心、策略族、混合矩阵、SA、时序、零模型
│   ├── postprocess_breakeven.py # 重建盈亏平衡候选表
│   ├── protection_sensitivity.py # 保护范围敏感性
│   ├── null_substitution.py     # 零模型替代检验
│   ├── report_numbers.py        # 报告用精确数字（功能损伤、显著性、相关）
│   ├── make_figures.py          # 读取 results/*.csv 生成 9 张图
│   └── build_conclusion_pdf.py  # 生成结论版 PPT 式 PDF
├── results/                 # CSV / JSON / 运行日志
├── figures/                 # 9 张 PNG
├── 汇总_非关键节点瓦解探究.md   # 方法、指标、结果、图的完整汇总
├── 非关键节点瓦解_结论版.pdf    # 9 页结论版（PPT 式）
└── README.md
```

## 复现

```bash
# 在仓库根目录，按顺序运行
"D:/Anaconda3/python.exe" -I explore_nonkey/code/run_analysis.py
"D:/Anaconda3/python.exe" -I explore_nonkey/code/postprocess_breakeven.py
"D:/Anaconda3/python.exe" -I explore_nonkey/code/protection_sensitivity.py
"D:/Anaconda3/python.exe" -I explore_nonkey/code/null_substitution.py
"D:/Anaconda3/python.exe" -I explore_nonkey/code/report_numbers.py
"D:/Anaconda3/python.exe" -I explore_nonkey/code/make_figures.py
"D:/Anaconda3/python.exe" -I explore_nonkey/code/build_conclusion_pdf.py
```

`run_analysis.py` 约 3–5 分钟（模拟退火占大头）；其余脚本合计约 1 分钟。

## 核心定义

- **关键节点（T1）**：共识中心性 Top-5 = N1、N3、N12、N76、N87，与数据说明中的 5 名已知关键人物完全一致。
- **T2**：共识排名 6–15（N82、N37、N83、N14、N85、N89、N8、N41、N9、N86）。
- **T3**：其余节点。
- **瓦解**：最大连通分量 LCC ≤ 50%（功能性瓦解）、≤ 20%（结构性瓦解）、≤ 10%（近完全瓦解）。
- **保护代价**：π = k\*(非关键池) / k\*(全网)。

## 一句话结论

严格地“只抓非关键节点、完全不碰 5 名关键人物”不可行（需要 38 人才能把 LCC 降到 50%，71 人才能降到 20%）；但**用 1–2 名非关键桥节点替代部分关键人物是可行的**——3 关键 + 2 非关键（N82、N13）用 5 人把 LCC 降到 42.7%，接近抓满 5 名关键人物的 39.1%；4 关键 + 1 非关键（N8）的 LCC 为 37.3%，反而优于 5 名关键人物的 39.1%。

详细论证见 [汇总_非关键节点瓦解探究.md](汇总_非关键节点瓦解探究.md)。
