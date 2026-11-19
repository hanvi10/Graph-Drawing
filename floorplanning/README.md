# Floorplanning with relaxed edge weights

Experiment: does edge relaxation from graph drawing help chip floorplanning?
We take the 100 FloorSet-Lite validation instances
([IntelLabs/FloorSet](https://github.com/IntelLabs/FloorSet), `LiteTensorDataTest`),
compute new edge weights with the current-flow edge relaxation from
`../graph_drawing`, and write the instances back in the same format, so the
floorplanner can be run with the original weights and with the new ones.

## Layout

```
floorplanning/
├── data/LiteTensorDataTest/config_<n>/        original instances (n = 21..120 blocks)  [not in git]
├── output/currentflow/                                                                  [not in git]
│   ├── LiteTensorDataTest/config_<n>/         same files, new weights
│   ├── summary.csv                            one row per instance
│   └── relaxed_edges.csv                      every edge whose weight changed
├── relax_weights.py         main script
├── common.py                paths + reading via Jordi's reader (CPUPC)
├── fast_crossings.py        vectorized, identical copy of metrics.count_crossings
└── check_fast_crossings.py  checks that the two crossing counters agree
```

The relaxation code is imported from `../graph_drawing` (or `$GD_REPO`), not
copied: `graph_drawing/algorithms/edge_relaxation/currentflow.py`, so a commit
of this repo pins both the relaxation and the floorplanning code.
`data/` (downloadable) and `output/` (regenerated in ~4 min with 6 workers)
are not tracked by git.

## What `relax_weights.py` does

For every instance:

1. Reads the nets with Jordi's reader (`tools/floorset/readnetlist.py`,
   `read_floorset_netlist`). Blocks are `M_<i>`, pins `P_<i>`.
2. Builds the graph: blocks **and pins** are nodes, one edge per distinct pair
   (FloorSet repeats some pairs in several rows). Pins and blocks without nets
   are left out. Original weights are ignored, as in the paper.
3. Runs the current-flow edge relaxation with the graph-drawing parameters
   (k_r = 0.1, k_w = 0.05, max 100 iterations, patience 20, ForceAtlas2).
   Each edge gets the factor from the iteration with the fewest crossings:
   1 = untouched, 0.1 = relaxed once, 0.01 = twice, ...
4. New weight of every row = original weight × factor of its pair.
5. Writes `litedata_1.pth` with only the weight column changed and copies
   `litelabel_1.pth` unchanged, so wirelength (HPWL) is still evaluated with
   the original weights. Re-reads the output with Jordi's reader as a check.

FloorSet's loaders look for a folder named `LiteTensorDataTest` under a root,
so `root=output/currentflow` reads the new instances with no code changes.
Jordi's `readfloorset` tool converts any instance to FPEF as usual.

## Setup and run

From this folder:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python --no-deps \
    "cpupc @ git+https://github.com/jordicf/CPUPC@ac19efebc9ca633957d970e834781d891f89b9d1"

# data: https://huggingface.co/datasets/IntelLabs/FloorSet/resolve/main/LiteTensorDataTest.tar.gz
# extracted into data/

.venv/bin/python relax_weights.py --workers 6
.venv/bin/python check_fast_crossings.py
```
