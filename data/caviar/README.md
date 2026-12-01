# CAVIAR 贩毒团伙网络数据集

## 1. 这是什么

CAVIAR（Project Caviar）是 1994–1996 年加拿大蒙特利尔警方（SPVM）、加拿大皇家骑警（RCMP）及多国执法机构联合侦办的一起**哈希什/可卡因进口贩毒案**。警方采用 “seize and wait”（扣押货物、暂不抓人）策略，在两年内扣押了 11 批毒品，直到行动末期才实施逮捕，因此该案成为研究**犯罪网络在持续打击下如何演化**的罕见自然实验。

数据来自 22 名被告的庭审证据，包含 **4,279 段电话监听记录**；监听中出现 318 人，最终纳入 **110 名实际参与贩毒活动的人员**。节点为涉案人员，有向边表示“谁呼叫谁”，边权表示该时间段内的通信活跃程度。

- 原始整理：Carlo Morselli 的专著 *Inside Criminal Networks*（Springer, 2009）附录；UCINET 数据集项目（University of Manchester）将其数字化。
- 本目录数据取自 **Netzschleuder** 镜像（2026-10-25 收录），该镜像又转自 UCINET。
- 相关论文：Morselli & Petit (2007), *Law-Enforcement Disruption of a Drug Importation Network*, Global Crime 8(2): 109–130；Morselli (2009), *Inside Criminal Networks*, Springer。

### 引用

```bibtex
@article{morselli2007law,
  author  = {Morselli, Carlo and Petit, Katia},
  title   = {Law-Enforcement Disruption of a Drug Importation Network},
  journal = {Global Crime},
  volume  = {8},
  number  = {2},
  pages   = {109--130},
  year    = {2007},
  doi     = {10.1080/17440570701362208}
}
@book{morselli2009inside,
  author    = {Morselli, Carlo},
  title     = {Inside Criminal Networks},
  series    = {Studies of Organized Crime},
  volume    = {8},
  publisher = {Springer},
  year      = {2009},
  doi       = {10.1007/978-0-387-09526-4}
}
```

### 来源链接

- Netzschleuder（本目录所用镜像，含 full + phase1–phase11，CSV/GraphML/GML）：
  https://networks.skewed.de/net/caviar
- UCINET 上游页面（原始 110×110 矩阵，Google Sites，可能需要手动下载）：
  https://sites.google.com/site/ucinetsoftware/datasets/covert-networks/caviar
- R 包 `networkdata` 的 `covert_10`（Caviar，igraph 对象）：
  https://rdrr.io/cran/networkdata/man/covert_10.html
- R 包 `DF21` 的 `Caviar`：
  https://rdrr.io/github/SNAnalyst/DF21/man/Caviar.html

> 描述文档中提到的 “CMU CASOS 网站可下载” 并非当前有效入口；CASOS 的旧链接多已迁移/失效。目前可稳定获取的是 UCINET 页面与 Netzschleuder 镜像。**本目录采用 Netzschleuder 镜像**。

---

## 2. 目录结构

```
data/caviar/
├── README.md                  # 本文件
├── full/                      # 两年聚合网络（110 节点）
│   ├── edges.csv              # 有向边表：source, target, weight
│   ├── nodes.csv              # 节点表：index, name, _pos
│   └── gprops.csv             # 图级元数据（描述、引用、标签）
├── phase1/ … phase11/         # 11 个两月阶段网络
│   ├── edges.csv
│   ├── nodes.csv
│   └── gprops.csv
├── full.csv.zip … phase11.csv.zip   # 原始下载压缩包（保留以备核对）
├── tidy/                      # 统一整理后的分析友好格式（推荐直接用）
│   ├── caviar_nodes.csv
│   ├── caviar_full_edges.csv
│   └── caviar_phases_long.csv
└── (analysis/ 在仓库上一级)     # 快速结构核验的结果，见 ../../analysis/summary.md
```

### 2.1 原始 CSV 的列与坑

- `edges.csv`：`# source, target, weight`
  - `source` / `target` 是 **0-based 的节点下标（0–109）**，不是人名编号。
  - `weight` 是该有向边在对应时间窗口内的通信活跃度（整数计数；聚合网络为两年累计）。
- `nodes.csv`：`# index, name, _pos`
  - `index` 是 0-based 下标；`name` 是 **1-based 的原始编号（1–110）**，即文献中的 N1–N110。
  - `_pos` 只是导出时自动生成的二维布局坐标，**没有实质含义**，不要当作属性使用。
- 因此不能直接把 `edges.source` 当成人名；必须先经 `nodes.csv` 的 `index → name` 映射。

### 2.2 整理后的 `tidy/`（推荐）

| 文件 | 规模 | 列 | 说明 |
| --- | ---: | --- | --- |
| `caviar_nodes.csv` | 110 行 | `node, label, segment` | `node` 为 1–110；`label` 为 N1–N110；`segment` 按文献惯例标记 `trafficker`（N1–N82）或 `legitimate/other`（N83–N110） |
| `caviar_full_edges.csv` | 295 行 | `source, target, weight, source_label, target_label` | 有向弧；`source/target` 已是 1–110 的 N 编号，可直接建图 |
| `caviar_phases_long.csv` | 651 行 | `phase, source, target, weight, source_label, target_label` | 11 个阶段的长表；`phase=1..11`；合计 651 条有向弧 |

> 说明：聚合网络 295 条**有向弧**，对称化后为 **205 条无向边**——这正是描述文档中 “110 节点、205 条加权边” 的口径。两者并不矛盾。

---

### 2.3 `full` 与 `phase` 的一致性核验（重要）

对下载数据逐边比对后发现：**`full` 并不是 11 个阶段网络的精确并集/求和**。

| 项目 | 数值 |
| --- | ---: |
| `full` 节点数 | 110 |
| 阶段并集节点数 | 107（N57、N60、N110 只在 full 出现） |
| `full` 无向边数 | 205 |
| 阶段并集无向边数 | 214 |
| 两者交集 | 185 |
| 只在 `full` 的边 | 20 |
| 只在 phases 的边 | 29 |
| 交集边中 full 权重 = 阶段权重之和 | 101 / 185 |
| 交集边 full 权重 vs 阶段权重之和（Spearman） | 0.962 |

可能原因：`full` 与 phase 矩阵来自书中不同表/不同编码规则，或重建时的阈值、映射差异；公开材料不足以确认。**因此：问题 1–4（主要用 full）与问题 5–6/Q1（主要用 phases）应视为两个相关但不同的网络视图；不要直接把 full 当作 phases 的精确汇总，也不要做逐边的静态—动态对齐。**

## 3. 数据规模与已知事实（对下载数据的直接核验）

| 指标 | 数值 |
| --- | ---: |
| 节点数 | 110 |
| 有向弧数（full） | 295 |
| 无向唯一边数（full） | 205 |
| 互惠边对 | 90 |
| 自环 | 0 |
| 弱连通分量 | 1（全员弱连通） |
| 无向密度 | 0.0342 |
| 平均度 / 平均强度 | 3.73 / 64.5 |
| 度同配系数 | −0.362 |
| 平均聚类系数（无权） | 0.335 |
| 全局传递性 | 0.123 |
| 巨片平均最短路径 / 直径 | 2.655 / 5 |
| 边权 | min=1, max=337, mean=12.0, median=3.0 |
| 边权 Gini / 前 10% 边权占比 | 0.728 / 60.0% |

11 个阶段（2 个月/阶段）的网络规模：

| phase | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 节点 | 15 | 24 | 33 | 33 | 32 | 27 | 36 | 42 | 34 | 42 | 41 |
| 有向弧 | 26 | 35 | 68 | 65 | 50 | 68 | 63 | 75 | 60 | 68 | 72 |
| 无向边 | 18 | 28 | 56 | 48 | 39 | 47 | 49 | 58 | 44 | 50 | 50 |

> **phase7 的重名瑕疵**：`phase7/nodes.csv` 有 37 行，但其中两个不同 `index`（8 和 14）的 `name` 都是 **9**。按人名合并后，phase7 实际只有 **36 个唯一节点**；原始 64 条有向弧中，`3→8` 与 `3→14` 都映射为 `N3→N9`，合并后为 **63 条唯一弧**。Netzschleuder 页面表格按原始行数记为 37 节点/64 弧。这是源数据的重名问题，不是本目录整理时引入的；使用 phase7 时应明确说明按何种口径处理。其余 10 个阶段与 full 均无重名。

### 已知关键人物（文献中的角色）

文献（Morselli 2009；Pajek 数据说明）常提到 5 名关键参与者：

| 编号 | 角色 | 备注 |
| --- | --- | --- |
| N1 | 哈希什协调人（hashish coordinator） | 网络最大 hub；本数据中度数 60（占无向度总和 14.6%），介数 0.637 |
| N12 | 可卡因协调人（cocaine coordinator） | 度数 28，介数 0.292 |
| N3 | 联络人/副手（liaison/lieutenant） | 度数 27；后期介数上升，phase 9 成为第一 broker |
| N76 | 关键毒贩（key trafficker） | 度数 15 |
| N87 | 资金投资人（financial investor） | 度数 16；属于 N83–N110 的“合法/外围”段，但在结构中很关键 |

> 角色信息来自文献与第三方数据说明，不是原始 CSV 的字段。82/28 的分段是文献惯例，不宜当作绝对的身份标签；有研究专门讨论“合法世界”成员的结构作用（Morselli & Giguère, 2006）。

---

## 4. 使用这套数据时必须注意的局限

1. **聚合网络不是“某一时刻的网络”**。`full` 把两年、11 个阶段的所有通话累加在一起；同一对节点在不同阶段可能从未同时活跃。做静态中心性/鲁棒性时，结论描述的是“两年累计通信结构”，不是任何一个真实时刻。
2. **节点集合逐阶段变化**。11 个阶段只有 4 个节点（N1、N3、N83、N85）出现在全部阶段；节点出现次数的中位数只有 2。阶段网络不是固定花名册上的诱导子图；某阶段缺席可能只是“没被监听/没活动”，不一定是“退出”。
3. **边缺失不是随机的**。数据来自监听与庭审证据，警方的监听重点、嫌疑人换手机/面对面交流、以及交易关系的隐蔽性都会造成系统性缺失。随机删边模拟会低估真实的不确定性。
4. **边权是“通信活跃度”，不是交易量或信任强度**。它混合了通话频次、被监听机会和阶段长度；聚合权重还会被长期关系主导。
5. **样本极小（110 节点）**。中心性、社区发现、链路预测的结果对微小扰动敏感；统计推断空间有限，更适合方法演示与机制探索，不适合训练复杂模型或做强因果结论。
6. **伦理与用途**。数据已脱敏、公开用于学术方法验证；不得用于现实侦查、去匿名化或任何针对个人的推断。课程报告中也应明确这一点。

---

## 5. 快速加载示例

```python
import pandas as pd
import networkx as nx

base = "data/caviar/tidy"
nodes = pd.read_csv(f"{base}/caviar_nodes.csv")
edges = pd.read_csv(f"{base}/caviar_full_edges.csv")

# 有向图
D = nx.DiGraph()
D.add_nodes_from(nodes["node"])
for r in edges.itertuples():
    D.add_edge(r.source, r.target, weight=r.weight)

# 无向图（同一对节点双向权重相加）
U = nx.Graph()
for r in edges.itertuples():
    if U.has_edge(r.source, r.target):
        U[r.source][r.target]["weight"] += r.weight
    else:
        U.add_edge(r.source, r.target, weight=r.weight)

# 某一阶段
ph = pd.read_csv(f"{base}/caviar_phases_long.csv")
P8 = nx.from_pandas_edgelist(
    ph.query("phase == 8"), "source", "target",
    edge_attr="weight", create_using=nx.Graph)
```

---

## 6. 快速核验结果

本目录上一级的 `../../analysis/summary.md` 记录了对本数据的快速核验（中心性、节点移除、阶段演化、Louvain 社区），仅用于判断选题可行性，不是正式研究结论。复现脚本：`../../tools/analyze_caviar.py`。
