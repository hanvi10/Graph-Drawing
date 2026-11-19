"""
check_fast_crossings.py
=======================
Checks that fast_crossings.count_crossings_fast gives exactly the same count
as graph_drawing/metrics.py's count_crossings, on
  - random graphs with random float layouts,
  - random graphs on a small integer grid (collinear points, shared
    coordinates, coincident nodes: the degenerate cases),
  - the smallest FloorSet instances with their real ForceAtlas2 layout.

Run: .venv/bin/python check_fast_crossings.py
"""

import time

import networkx as nx
import numpy as np

from common import GD_REPO, load_graph, instance_dirs  # noqa: F401 (sets sys.path)
from metrics import count_crossings
from algorithms.baseline import Baseline
from fast_crossings import count_crossings_fast


def check(G, pos, label):
    slow = count_crossings(G, pos)
    fast = count_crossings_fast(G, pos)
    assert slow == fast, f"{label}: slow={slow} fast={fast}"
    return slow


def main():
    rng = np.random.default_rng(0)
    n_cases = 0

    for t in range(60):
        n = int(rng.integers(5, 60))
        G = nx.gnp_random_graph(n, float(rng.uniform(0.05, 0.5)), seed=t)
        pos_f = {v: rng.normal(size=2) for v in G}
        pos_i = {v: rng.integers(0, 4, size=2).astype(float) for v in G}
        check(G, pos_f, f"random float #{t}")
        check(G, pos_i, f"integer grid #{t}")
        n_cases += 2

    for d in instance_dirs()[:6]:
        G = load_graph(d)
        pos = Baseline(seed=42).fa2_layout(G)
        t0 = time.time()
        c = check(G, pos, d.name)
        print(f"{d.name}: {G.number_of_edges()} edges, {c} crossings "
              f"(slow+fast {time.time() - t0:.1f}s)")
        n_cases += 1

    print(f"OK: {n_cases} cases, identical counts")


if __name__ == "__main__":
    main()
