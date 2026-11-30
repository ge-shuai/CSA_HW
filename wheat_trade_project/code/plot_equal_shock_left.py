# -*- coding: utf-8 -*-
"""Single-panel equal-shock figure for the presentation left column."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

PROJECT = Path(__file__).resolve().parent.parent
TABLES = PROJECT / "results" / "tables"
OUT = PROJECT / "results" / "figures"
INK = "#1F3564"
MUTED = "#555F6D"
RED = "#9C2F24"
BLUE = "#2F5C9E"
GRID = "#DCE4EE"

fonts = {f.name for f in font_manager.fontManager.ttflist}
font = next((n for n in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if n in fonts), "DejaVu Sans")
plt.rcParams.update({"font.family": font, "font.size": 12, "axes.unicode_minus": False})

d = pd.read_csv(TABLES / "scenario_exposure.csv")
d = d.query("reporting == 'importer' and year == 2023")
order = ["Egypt", "Greece", "Japan", "Indonesia"]
labels = ["埃及", "希腊", "日本", "印度尼西亚"]
pairs = [(185, 230, "俄乌减供", RED), (10, 33, "澳加减供", BLUE)]
fig, ax = plt.subplots(figsize=(7.2, 5.4))
fig.subplots_adjust(left=0.18, right=0.96, bottom=0.16, top=0.80)
fig.text(0.06, 0.92, "同样减供 1,000 万吨，四个进口方的直接减量", fontsize=16, weight="bold", color=INK)
fig.text(0.06, 0.86, "2023 年情景；纵轴为减量占该进口方原进口量的比例", fontsize=10, color=MUTED)
y = np.arange(len(order))
for offset, (e1, e2, name, color) in zip((-0.18, 0.18), pairs):
    g = d.query("exporter_1 == @e1 and exporter_2 == @e2").set_index("importer")
    vals = g.loc[order, "direct_import_loss_share"].to_numpy() * 100
    bars = ax.barh(y + offset, vals, height=0.34, color=color, label=name)
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in vals], padding=4, fontsize=10)
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=12)
ax.set_xlim(0, 22)
ax.set_xlabel("直接进口减量（%）", fontsize=11)
ax.grid(axis="x", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="upper right", fontsize=10)
fig.savefig(OUT / "03_equal_shock_left.png", dpi=240, facecolor="white", bbox_inches="tight")
plt.close(fig)
print("saved", OUT / "03_equal_shock_left.png")
