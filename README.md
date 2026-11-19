# Graph-Drawing

Edge relaxation for graph drawing (Higueras, Escofet, Cortadella, "Graph
Drawing using Edge Relaxation") and its application to chip floorplanning.

| Folder | What it is |
|---|---|
| [`graph_drawing/`](graph_drawing/) | Graph drawing experiments: ForceAtlas2 baseline, edge relaxation (EBC, current flow) and our variants, metrics, dataset of 75 Netzschleuder graphs |
| [`floorplanning/`](floorplanning/) | The current-flow relaxation applied to the FloorSet-Lite floorplanning benchmarks: new edge weights for the 100 validation instances (see its README) |

`floorplanning/` imports the relaxation code from `graph_drawing/`, so one
commit pins both.

## Environments

- Graph drawing: `.venv-fa2` at the repo root (Python 3.12, networkx 3.7),
  from `graph_drawing/requirements.txt`. Run from the repo root, e.g.
  `.venv-fa2/bin/python graph_drawing/run_single.py --algorithm baseline`.
- Floorplanning: `floorplanning/.venv` (adds torch and Jordi Cortadella's
  CPUPC FloorSet reader); see `floorplanning/README.md`.
