"""Draw a Branch and Bound search tree with Matplotlib."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from .branch_and_bound import (  # noqa: E402
    BRANCHED, INTEGER, PRUNED_BOUND, PRUNED_INFEASIBLE, BranchAndBoundResult,
)

COLORS = {
    BRANCHED: "#F39C12",
    INTEGER: "#27AE60",
    PRUNED_BOUND: "#95A5A6",
    PRUNED_INFEASIBLE: "#E74C3C",
}
LABELS = {
    BRANCHED: "Branched (fractional LP)",
    INTEGER: "Integer solution (new incumbent)",
    PRUNED_BOUND: "Pruned by bound",
    PRUNED_INFEASIBLE: "Pruned: infeasible",
}


def _layout(result: BranchAndBoundResult) -> dict[int, tuple[float, float]]:
    """Tidy tree layout: leaves get consecutive x slots, parents sit above
    the middle of their children, so edges never cross."""
    by_id = {node.id: node for node in result.nodes}
    pos: dict[int, tuple[float, float]] = {}
    next_leaf = [0.0]

    def place(node_id: int) -> float:
        node = by_id[node_id]
        kids = [k for k in node.children if k in by_id]
        if not kids:
            x = next_leaf[0]
            next_leaf[0] += 1
        else:
            xs = [place(k) for k in kids]
            x = (xs[0] + xs[-1]) / 2
        pos[node_id] = (x, -node.depth)
        return x

    place(result.nodes[0].id)
    return pos


def draw_tree(result: BranchAndBoundResult, path: str | Path, title: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pos = _layout(result)
    leaves = sum(1 for node in result.nodes if not node.children)
    depth = max(node.depth for node in result.nodes)

    fig, ax = plt.subplots(figsize=(min(max(8, leaves * 0.28), 22), max(4, depth * 0.55 + 2)))
    for node in result.nodes:
        for child in node.children:
            if child in pos:
                (x0, y0), (x1, y1) = pos[node.id], pos[child]
                ax.plot([x0, x1], [y0, y1], color="#B0B7BF", lw=0.8, zorder=1)

    size = 70 if len(result.nodes) > 40 else 160
    for node in result.nodes:
        x, y = pos[node.id]
        ax.scatter(x, y, s=size, color=COLORS[node.status], edgecolor="#2C3E50",
                   linewidth=0.6, zorder=2)

    root_x, root_y = pos[result.nodes[0].id]
    ax.annotate(f"Root LP bound\n{result.root_lp_value:,.1f} SAR", (root_x, root_y),
                xytext=(12, 4), textcoords="offset points", fontsize=8, color="#2C3E50")
    if result.best_node_id is not None:
        bx, by = pos[result.best_node_id]
        ax.scatter(bx, by, s=size * 3.2, marker="*", color="#1E8449", edgecolor="white",
                   linewidth=0.8, zorder=3)
        ax.annotate(f"Optimum\n{result.objective:,.0f} SAR", (bx, by), xytext=(-14, -26),
                    textcoords="offset points", fontsize=8, color="#1E8449", weight="bold",
                    ha="right")

    handles = [Line2D([], [], marker="o", ls="", color=COLORS[s], markeredgecolor="#2C3E50",
                      label=f"{LABELS[s]} ({result.count(s)})") for s in COLORS]
    handles.append(Line2D([], [], marker="*", ls="", color="#1E8449", markersize=12,
                          label="Optimal solution"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3,
              fontsize=8, frameon=False)
    ax.set_title(f"{title}\n{result.nodes_explored} nodes explored, depth {depth}",
                 fontsize=11, color="#2C3E50")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
