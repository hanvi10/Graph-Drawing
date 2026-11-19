"""
fast_crossings.py
=================
Vectorized (numpy) copy of graph_drawing/metrics.py's count_crossings.

Same predicate, same floating-point operations in the same order, applied to
every pair of edges at once instead of one pair at a time in Python, so the
count is identical (checked in check_fast_crossings.py) but ~100x faster.
Needed because FloorSet graphs have up to ~8,200 edges (~33M edge pairs) and
the relaxation loop counts crossings up to 100 times per graph.
"""

import networkx as nx
import numpy as np


def count_crossings_fast(G: nx.Graph, pos: dict, chunk: int = 128) -> int:
    """Number of edge crossings, identical to metrics.count_crossings(G, pos)."""
    edges = list(G.edges())
    m = len(edges)
    if m < 2:
        return 0

    index = {v: i for i, v in enumerate(pos)}
    P = np.array([pos[v] for v in pos], dtype=float)
    U = np.array([index[u] for u, _ in edges])
    V = np.array([index[v] for _, v in edges])
    X1, Y1 = P[U, 0], P[U, 1]   # first endpoint of each edge
    X2, Y2 = P[V, 0], P[V, 1]   # second endpoint
    xmin, xmax = np.minimum(X1, X2), np.maximum(X1, X2)
    ymin, ymax = np.minimum(Y1, Y2), np.maximum(Y1, Y2)

    total = 0
    for s in range(0, m - 1, chunk):
        e = min(s + chunk, m - 1)
        # every pair (i, j) with s <= i < e and i < j, as in combinations()
        ii, jj = np.nonzero(np.arange(s + 1, m)[None, :] > np.arange(s, e)[:, None])
        i, j = ii + s, jj + s + 1

        # fast rejection: bounding boxes do not overlap
        ok = ~((xmin[i] > xmax[j]) | (xmax[i] < xmin[j]) |
               (ymin[i] > ymax[j]) | (ymax[i] < ymin[j]))
        # edges sharing an endpoint never cross
        ok &= (U[i] != U[j]) & (U[i] != V[j]) & (V[i] != U[j]) & (V[i] != V[j])
        i, j = i[ok], j[ok]
        if len(i) == 0:
            continue

        ax, ay, bx, by = X1[i], Y1[i], X2[i], Y2[i]   # e1 = (a, b)
        cx, cy, dx_, dy_ = X1[j], Y1[j], X2[j], Y2[j]  # e2 = (c, d)
        total += int(np.count_nonzero(
            ~(_same_side(ax, ay, bx, by, cx, cy, dx_, dy_) |
              _same_side(cx, cy, dx_, dy_, ax, ay, bx, by))))
    return total


def _same_side(px, py, qx, qy, ax, ay, bx, by):
    """metrics._same_side: are a and b on the same side of line p-q?"""
    dx = px - qx
    dy = py - qy
    dxa = ax - px
    dya = ay - py
    dxb = bx - px
    dyb = by - py
    return (dy * dxa - dx * dya > 0) == (dy * dxb - dx * dyb > 0)
