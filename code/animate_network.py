# -*- coding: utf-8 -*-
"""Create a looping animation of the 11 CAVIAR network phases."""
import os
import sys

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb

sys.path.insert(0, os.path.dirname(__file__))
import common as C

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "caviar")
OUTPUT = os.path.join(BASE, "figures", "task6", "caviar_phase_evolution.gif")

KEY_ACTORS = {
    1: ("N1", "#FF6B6B"),
    3: ("N3", "#FFB454"),
    12: ("N12", "#63B3ED"),
    41: ("N41", "#68D391"),
    76: ("N76", "#C792EA"),
    87: ("N87", "#F6E05E"),
}
BACKGROUND = "#101827"
MUTED = "#9AA9BD"
WHITE = "#F3F6FC"


def main():
    data = C.load_caviar(DATA)
    phases = [data["phase"][f"phase{i}"] for i in range(1, 12)]
    full = data["full"]
    nodes = sorted(full.nodes)
    node_index = {node: i for i, node in enumerate(nodes)}
    edges = sorted({
        (min(u, v), max(u, v))
        for graph in phases
        for u, v in graph.edges
    })
    edge_index = {edge: i for i, edge in enumerate(edges)}

    positions = nx.spring_layout(full, seed=42, weight=None, k=0.18, iterations=100)
    coordinates = np.array([positions[node] for node in nodes])
    edge_segments = np.array([
        [positions[u], positions[v]] for u, v in edges
    ])

    phase_weights = np.zeros((len(phases), len(edges)), dtype=float)
    phase_edge_presence = np.zeros((len(phases), len(edges)), dtype=float)
    phase_presence = np.zeros((len(phases), len(nodes)), dtype=float)
    metrics = []
    for phase_index, graph in enumerate(phases):
        phase_presence[phase_index] = [
            float(node in graph) for node in nodes
        ]
        for u, v, attrs in graph.edges(data=True):
            phase_weights[phase_index, edge_index[(min(u, v), max(u, v))]] = (
                attrs.get("weight", 1.0)
            )
            phase_edge_presence[phase_index, edge_index[(min(u, v), max(u, v))]] = 1.0
        components = list(nx.connected_components(graph))
        metrics.append({
            "nodes": graph.number_of_nodes(),
            "edges": graph.number_of_edges(),
            "components": len(components),
            "lcc": max(map(len, components), default=0) / max(graph.number_of_nodes(), 1),
        })

    fig = plt.figure(figsize=(14, 8), facecolor=BACKGROUND)
    graph_ax = fig.add_axes([0.025, 0.12, 0.68, 0.83], facecolor=BACKGROUND)
    info_ax = fig.add_axes([0.735, 0.15, 0.24, 0.78], facecolor=BACKGROUND)
    timeline_ax = fig.add_axes([0.08, 0.055, 0.56, 0.025], facecolor=BACKGROUND)
    graph_ax.set_axis_off()
    info_ax.set_axis_off()
    timeline_ax.set_xlim(0, 10)
    timeline_ax.set_ylim(0, 1)
    timeline_ax.set_yticks([])
    timeline_ax.set_xticks(range(11), [str(i) for i in range(1, 12)])
    timeline_ax.tick_params(axis="x", colors=MUTED, labelsize=8, length=0, pad=5)
    for spine in timeline_ax.spines.values():
        spine.set_visible(False)
    timeline_ax.plot([0, 10], [0.5, 0.5], color="#344155", lw=3, zorder=1)
    progress, = timeline_ax.plot([0, 0], [0.5, 0.5], color="#58A6FF", lw=3, zorder=2)
    cursor, = timeline_ax.plot([0], [0.5], marker="o", color=WHITE, ms=7, zorder=3)

    edge_collection = LineCollection(
        edge_segments,
        colors=np.zeros((len(edges), 4)),
        linewidths=np.zeros(len(edges)),
        zorder=1,
    )
    graph_ax.add_collection(edge_collection)

    base_colors = np.tile(np.array([0.57, 0.65, 0.75]), (len(nodes), 1))
    for node, (_, color) in KEY_ACTORS.items():
        if node in node_index:
            base_colors[node_index[node]] = to_rgb(color)
    node_scatter = graph_ax.scatter(
        coordinates[:, 0], coordinates[:, 1], s=np.full(len(nodes), 24),
        c=np.column_stack([base_colors, np.full(len(nodes), 0.08)]),
        edgecolors="#DCE6F2", linewidths=0.55, zorder=2,
    )
    key_labels = {}
    for node, (label, color) in KEY_ACTORS.items():
        if node in positions:
            x, y = positions[node]
            key_labels[node] = graph_ax.annotate(
                label, (x, y), xytext=(5, 5), textcoords="offset points",
                color=color, fontsize=9, fontweight="bold",
                bbox={"boxstyle": "round,pad=0.18", "fc": BACKGROUND,
                      "ec": "none", "alpha": 0.78},
                zorder=4,
            )
    graph_ax.set_xlim(coordinates[:, 0].min() - 0.15, coordinates[:, 0].max() + 0.15)
    graph_ax.set_ylim(coordinates[:, 1].min() - 0.15, coordinates[:, 1].max() + 0.15)
    graph_ax.set_aspect("equal")

    title = info_ax.text(
        0.02, 0.96, "CAVIAR 网络演化", color=WHITE, fontsize=21,
        fontweight="bold", va="top",
    )
    phase_text = info_ax.text(
        0.02, 0.84, "", color="#58A6FF", fontsize=17, fontweight="bold", va="top",
    )
    stats_text = info_ax.text(
        0.02, 0.72, "", color=WHITE, fontsize=12, linespacing=2.1, va="top",
    )
    actor_title = info_ax.text(
        0.02, 0.39, "关键人物", color=WHITE, fontsize=12, fontweight="bold", va="top",
    )
    legend_texts = []
    for i, (label, color) in enumerate(KEY_ACTORS.values()):
        col, row = i % 2, i // 2
        legend_texts.append(info_ax.text(
            0.03 + col * 0.49, 0.31 - row * 0.075, f"●  {label}",
            color=color, fontsize=10, va="top",
        ))
    note = info_ax.text(
        0.02, 0.035,
        "阶段间为视觉插值；实际观测为 11 个离散阶段",
        color=MUTED, fontsize=8.5, va="bottom", wrap=True,
    )

    weight_max = max(float(phase_weights.max()), 1.0)

    def frame_state(frame):
        start = min(int(frame), 10)
        if start == 10:
            return 10, 10, 0.0
        fraction = frame - start
        eased = fraction * fraction * (3 - 2 * fraction)
        return start, start + 1, eased

    def update(frame):
        left, right, amount = frame_state(frame)
        weights = phase_weights[left] * (1 - amount) + phase_weights[right] * amount
        edge_presence = (
            phase_edge_presence[left] * (1 - amount)
            + phase_edge_presence[right] * amount
        )
        presence = phase_presence[left] * (1 - amount) + phase_presence[right] * amount

        edge_activity = np.clip(weights / weight_max, 0, 1)
        edge_rgba = np.zeros((len(edges), 4))
        edge_rgba[:, :3] = [0.48, 0.67, 0.88]
        edge_rgba[:, 3] = edge_presence * (0.18 + 0.65 * np.sqrt(edge_activity))
        edge_collection.set_color(edge_rgba)
        edge_collection.set_linewidths(0.35 + 1.5 * np.sqrt(edge_activity))

        degrees = np.zeros(len(nodes))
        for (u, v), active in zip(edges, edge_presence):
            degrees[node_index[u]] += active
            degrees[node_index[v]] += active
        node_sizes = 24 + 42 * np.sqrt(degrees / max(float(degrees.max()), 1.0))
        node_scatter.set_sizes(node_sizes)
        node_rgba = np.column_stack([base_colors, 0.08 + 0.9 * presence])
        node_scatter.set_facecolors(node_rgba)
        for node, label in key_labels.items():
            label.set_alpha(0.15 + 0.85 * presence[node_index[node]])

        current = metrics[left]
        following = metrics[right]
        def blend(key):
            return current[key] * (1 - amount) + following[key] * amount

        if left == right:
            phase_text.set_text(f"阶段 {left + 1:02d} / 11")
        else:
            phase_text.set_text(f"阶段 {left + 1:02d} → {right + 1:02d}")
        stats_text.set_text(
            f"节点数      {blend('nodes'):.0f}\n"
            f"关系数      {blend('edges'):.0f}\n"
            f"连通分量    {round(blend('components'))}\n"
            f"最大分量    {blend('lcc'):.0%}"
        )
        progress.set_data([0, frame], [0.5, 0.5])
        cursor.set_data([frame], [0.5])
        return (
            edge_collection, node_scatter, phase_text, stats_text,
            progress, cursor, title, actor_title, note, *legend_texts,
            *key_labels.values(),
        )

    transition_frames = 8
    hold_frames = 4
    frames = []
    for phase in range(10):
        frames.extend([phase] * hold_frames)
        frames.extend(phase + step / transition_frames
                      for step in range(1, transition_frames + 1))
    frames.extend([10] * hold_frames)

    animation = FuncAnimation(
        fig, update, frames=frames, interval=100, blit=False, repeat=True,
    )
    C.ensure_dir(os.path.dirname(OUTPUT))
    animation.save(OUTPUT, writer=PillowWriter(fps=10), dpi=120)
    plt.close(fig)
    print(f"Saved animation: {OUTPUT}")


if __name__ == "__main__":
    main()
