"""
algorithms/edge_relaxation/currentflow.py
=========================================
Edge Current Flow Betweenness (ECFB).

Uses an electrical resistance model instead of shortest paths. Each edge is
treated as a resistor; its betweenness is the expected fraction of current
flowing through it across all source/sink pairs. Unlike EBC, ECFB considers
ALL paths weighted by random-walk probability — it detects soft bottlenecks
that EBC misses because they are not on any shortest path.

Note: O(n³) computation — significantly slower than EBC for large graphs.
Requires a connected graph (guaranteed by the dataset preprocessing).

Every layout step is ForceAtlas2 (as in the Baseline), and minimum node
separation is imposed only once, on the final layout (Baseline.finalize).

After layout(), the relaxed edge weights of the chosen (fewest-crossings)
iteration are available as `relax_weights_` ({edge: scale}, 1.0 = untouched),
e.g. to reuse them outside graph drawing (floorplanning experiment).
"""

import networkx as nx
import numpy as np

from algorithms.base import GraphDrawingAlgorithm
from algorithms.baseline import Baseline
from metrics import count_crossings


def _edge_current_flow_betweenness(G: nx.Graph) -> dict:
    """
    Unnormalized edge current-flow betweenness, computed per connected
    component so that disconnected graphs also work (no current flows between
    components, so cross-component pairs contribute 0). On a connected graph
    this is exactly nx.edge_current_flow_betweenness_centrality.
    """
    if nx.is_connected(G):
        return nx.edge_current_flow_betweenness_centrality(G, normalized=False)
    out = {}
    for comp in nx.connected_components(G):
        if len(comp) > 1:
            out.update(nx.edge_current_flow_betweenness_centrality(
                G.subgraph(comp), normalized=False))
    return out


class EdgeRelaxationCurrentFlow(GraphDrawingAlgorithm):
    """
    Edge Relaxation using Edge Current Flow Betweenness as the edge score.
    Same relaxation loop as EdgeRelaxation (ebc.py); only the score differs.
    """

    def __init__(
        self,
        k_r: float = 0.1,
        k_w: float = 0.05,
        max_iter: int = 100,
        patience: int = 20,
        seed: int = 42,
        initial_layout_iterations: int = 300,
        loop_fa2_iters: int = 50,
        crossing_fn=count_crossings,   # same result, faster versions allowed
    ):
        self.k_r = k_r
        self.k_w = k_w
        self.max_iter = max_iter
        self.patience = patience
        self.seed = seed
        self.initial_layout_iterations = initial_layout_iterations
        self.loop_fa2_iters = loop_fa2_iters
        self.crossing_fn = crossing_fn

    @property
    def name(self) -> str:
        return f"edge_relaxation_currentflow(kr={self.k_r},kw={self.k_w})"

    def layout(self, G: nx.Graph) -> dict:
        G = G.copy()
        np.random.seed(self.seed)

        pos = self._initial_layout(G, self.seed, self.initial_layout_iterations)

        raw_ecfb = _edge_current_flow_betweenness(G)
        ecfb = {}
        for e in G.edges():
            ecfb[e] = raw_ecfb.get(e, raw_ecfb.get((e[1], e[0]), 0.0))

        scale  = {e: 1.0 for e in G.edges()}
        weight = {e: 1.0 for e in G.edges()}
        scores = {e: weight[e] * ecfb[e] for e in G.edges()}

        best_crossings    = np.inf
        best_crossings_it = -1
        best_pos          = None
        best_scale        = dict(scale)
        last_pos          = pos.copy()

        for it in range(self.max_iter):
            selected = max(scores, key=scores.get)

            scale[selected]  *= self.k_r
            weight[selected] *= self.k_w
            scores[selected]  = weight[selected] * ecfb[selected]

            G[selected[0]][selected[1]]['relax'] = scale[selected]

            # ForceAtlas2 warm-started from the last layout; 'relax' scales
            # each edge's attraction (edges without it count as 1)
            pos = nx.forceatlas2_layout(G, pos=last_pos.copy(), weight='relax',
                                        max_iter=self.loop_fa2_iters)
            crossings = self.crossing_fn(G, pos)

            if crossings < best_crossings:
                best_crossings    = crossings
                best_crossings_it = it
                best_pos          = pos
                best_scale        = dict(scale)

            if best_crossings_it + self.patience < it:
                break

            last_pos = pos

        # Relaxed weights of the chosen iteration (the one best_pos comes from)
        self.relax_weights_  = best_scale
        self.best_crossings_ = best_crossings
        self.best_iter_      = best_crossings_it
        self.n_iter_         = it + 1

        # Min separation + rescale happen once, here, after relaxation
        final = best_pos if best_pos is not None else pos
        return Baseline(seed=self.seed).finalize(final)
