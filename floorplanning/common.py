"""
common.py
=========
Shared paths and FloorSet reading for the floorplanning experiment.

- Makes ../graph_drawing importable (or $GD_REPO), so the relaxation code is
  used from there, never copied.
- Reads instances with Jordi's FloorSet reader (CPUPC,
  tools/floorset/readnetlist.py: read_floorset_netlist).
"""

import os
import sys
from pathlib import Path

import networkx as nx

HERE = Path(__file__).resolve().parent
GD_REPO = Path(os.environ.get("GD_REPO", HERE.parent / "graph_drawing")).resolve()
if str(GD_REPO) not in sys.path:
    sys.path.insert(0, str(GD_REPO))

from cpupc.utils.keywords import KW                          # noqa: E402
from tools.floorset.readnetlist import read_floorset_netlist  # noqa: E402

DATA_ROOT = HERE / "data" / "LiteTensorDataTest"
DATA_FILE = "litedata_1.pth"
LABEL_FILE = "litelabel_1.pth"


def instance_dirs(root: Path = DATA_ROOT) -> list[Path]:
    """config_21 ... config_120, sorted by number of blocks."""
    dirs = [p for p in Path(root).glob("config_*") if p.is_dir()]
    return sorted(dirs, key=lambda p: int(p.name.split("_")[1]))


def read_nets(instance_dir: Path) -> list[list]:
    """
    Nets of one instance, via Jordi's reader: [src, dst, weight] per row,
    block-block rows first, then pin-block rows, both in file order.
    Blocks are named M_<i>, pins P_<i>.
    """
    netlist, _, _ = read_floorset_netlist(
        str(instance_dir / DATA_FILE), str(instance_dir / LABEL_FILE), False, None)
    return netlist[str(KW.NETS)]


def nets_to_graph(nets: list[list]) -> nx.Graph:
    """
    Undirected simple graph: blocks and pins are nodes, one edge per distinct
    pair (a pair repeated in several rows is a single edge), weights ignored.
    Pins and blocks without any net do not appear.
    """
    G = nx.Graph()
    G.add_edges_from((src, dst) for src, dst, _ in nets)
    return G


def load_graph(instance_dir: Path) -> nx.Graph:
    return nets_to_graph(read_nets(instance_dir))
