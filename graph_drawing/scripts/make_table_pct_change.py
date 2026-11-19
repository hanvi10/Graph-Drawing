"""
make_table_pct_change.py
========================
Renders the "mean % change vs baseline" table (the paper's Table 4 measure)
as a PNG for slides, from data/results/comparison_per_graph.csv
(run compare.py first).

Each cell = mean over graphs of 100 * (algorithm - baseline) / baseline.
Every metric is lower-is-better. Plain black text, no highlighting;
edge-length variance is left out.

OUTPUT:
    data/figures/table_pct_change.png

HOW TO RUN:
    python scripts/make_table_pct_change.py
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PER_GRAPH = os.path.join(ROOT, "data", "results", "comparison_per_graph.csv")
OUT = os.path.join(ROOT, "data", "figures", "table_pct_change.png")

ALGORITHMS = ["EBC", "currentflow", "cf_cross_sep"]
METRICS = {                      # column in CSV -> header shown
    "crossings":        "Crossings",
    "mean_edge_length": "Mean edge\nlength",
    "path_continuity":  "Path\ncontinuity",
}

INK, MUTED, RULE = "#1f2328", "#59636e", "#d0d7de"


def main():
    df = pd.read_csv(PER_GRAPH)
    table = pd.DataFrame({
        m: df.groupby("algorithm")[f"{m}_pct"].mean() for m in METRICS
    }).loc[ALGORITHMS]
    n_graphs = df.groupby("algorithm").size().loc[ALGORITHMS].min()

    n_rows, n_cols = len(ALGORITHMS), len(METRICS)
    first_w, col_w = 1.75, 1.55                   # column widths (inches)
    head_h, row_h, foot_h = 0.75, 0.5, 0.45
    width = first_w + n_cols * col_w
    height = head_h + n_rows * row_h + foot_h

    fig = plt.figure(figsize=(width, height), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)                        # y grows downwards
    ax.axis("off")

    x_cols = [first_w + (j + 0.5) * col_w for j in range(n_cols)]
    pad = 0.15

    # header
    ax.text(pad, head_h / 2, "Algorithm", ha="left", va="center",
            fontsize=12, fontweight="bold", color=INK)
    for x, label in zip(x_cols, METRICS.values()):
        ax.text(x, head_h / 2, label, ha="center", va="center",
                fontsize=12, fontweight="bold", color=INK, linespacing=1.15)
    ax.plot([pad, width - pad], [head_h, head_h], color=INK, lw=1.2)

    # body
    for i, alg in enumerate(ALGORITHMS):
        y = head_h + (i + 0.5) * row_h
        ax.text(pad, y, alg, ha="left", va="center", fontsize=12, color=INK)
        for x, m in zip(x_cols, METRICS):
            v = table.loc[alg, m]
            ax.text(x, y, f"{v:+.1f}%".replace("-", "−"),
                    ha="center", va="center", fontsize=12, color=INK)
        if i < n_rows - 1:
            yl = head_h + (i + 1) * row_h
            ax.plot([pad, width - pad], [yl, yl], color=RULE, lw=0.8)
    y_end = head_h + n_rows * row_h
    ax.plot([pad, width - pad], [y_end, y_end], color=INK, lw=1.2)

    ax.text(pad, y_end + foot_h / 2,
            f"Mean % change vs. baseline over {n_graphs} graphs. "
            "Lower is better.",
            ha="left", va="center", fontsize=9, color=MUTED)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=300, facecolor="white")
    print(f"Saved: {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
