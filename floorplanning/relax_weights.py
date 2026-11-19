"""
relax_weights.py
================
FloorSet-Lite validation set (100 instances) -> the same files with new edge
weights, obtained by edge relaxation with current-flow betweenness
(graph_drawing/algorithms/edge_relaxation/currentflow.py).

Per instance (data/LiteTensorDataTest/config_<n>/):
  1. Read the netlist with Jordi's reader (common.read_nets): rows
     [src, dst, weight], block-block first, then pin-block, in file order.
  2. Graph: blocks + pins are nodes, one edge per distinct pair (a pair that
     appears in several rows is one edge); nodes without nets are left out.
     The original weights are ignored, as in the paper.
  3. Run the currentflow relaxation, same parameters as in graph drawing.
     Every edge gets the relaxation factor of the chosen (fewest-crossings)
     iteration: 1 = untouched, 0.1 = relaxed once, 0.01 = twice, ...
  4. New weight of every row = original weight x factor of its pair.
  5. Write litedata_1.pth with only the weight column changed (indices,
     blocks, constraints and pins identical); copy litelabel_1.pth unchanged,
     so wirelength (HPWL) is still evaluated with the original weights.
     Then re-read the output with Jordi's reader as a check.

Outputs, in output/currentflow/:
  LiteTensorDataTest/config_<n>/{litedata_1.pth, litelabel_1.pth}
      same layout as FloorSet: their loaders work with root=output/currentflow
  summary.csv        one row per instance
  relaxed_edges.csv  every edge whose factor is not 1

Run:  .venv/bin/python relax_weights.py --workers 6
      .venv/bin/python relax_weights.py --only config_21 config_22
"""

import os

# one BLAS thread per worker process (the workers already use all cores)
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse                                             # noqa: E402
import csv                                                  # noqa: E402
import shutil                                               # noqa: E402
import sys                                                  # noqa: E402
import time                                                 # noqa: E402
import traceback                                            # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path                                    # noqa: E402

import networkx as nx                                       # noqa: E402
import torch                                                # noqa: E402

from common import (DATA_FILE, DATA_ROOT, HERE, LABEL_FILE,  # noqa: E402
                    instance_dirs, nets_to_graph, read_nets)
from algorithms.edge_relaxation.currentflow import EdgeRelaxationCurrentFlow  # noqa: E402
from fast_crossings import count_crossings_fast             # noqa: E402

OUT_ROOT = HERE / "output" / "currentflow"

SUMMARY_FIELDS = [
    "config", "n_blocks", "n_pins", "nodes", "edges", "rows", "components",
    "iterations", "best_iter", "best_crossings", "relaxed_edges",
    "relaxed_rows", "weight_sum_old", "weight_sum_new", "seconds",
]


def relax_instance(instance_dir: Path, out_root: Path) -> dict:
    """Relax one instance, write its output files, return its statistics."""
    t0 = time.time()
    nets = read_nets(instance_dir)
    G = nets_to_graph(nets)

    # Relax on integer labels (as graph_drawing does). With string labels,
    # set iteration order depends on Python's hash seed, so networkx's
    # current-flow solver orders the nodes differently on every run; the
    # last-digit differences in the scores change which edges get relaxed.
    Gi = nx.convert_node_labels_to_integers(G, label_attribute="name")
    name = nx.get_node_attributes(Gi, "name")
    algo = EdgeRelaxationCurrentFlow(crossing_fn=count_crossings_fast)
    algo.layout(Gi)
    relax = {(name[u], name[v]): f for (u, v), f in algo.relax_weights_.items()}
    factor_of = {frozenset(e): f for e, f in relax.items()}
    factors = torch.tensor([factor_of[frozenset((s, t))] for s, t, _ in nets],
                           dtype=torch.float64)

    # Original tensors; the reader's rows must be exactly b2b then p2b
    data = torch.load(instance_dir / DATA_FILE, weights_only=True)
    block = data[0]
    mods, b2b, p2b, pins = block
    nb = len(b2b)
    assert len(nets) == nb + len(p2b), "reader rows != b2b + p2b rows"
    expected_names = ([(f"M_{int(s)}", f"M_{int(t)}") for s, t, _ in b2b.tolist()] +
                      [(f"P_{int(s)}", f"M_{int(t)}") for s, t, _ in p2b.tolist()])
    assert expected_names == [(s, t) for s, t, _ in nets], "reader row order differs"

    new_b2b, new_p2b = b2b.clone(), p2b.clone()
    new_b2b[:, 2] = (b2b[:, 2].double() * factors[:nb]).to(b2b.dtype)
    new_p2b[:, 2] = (p2b[:, 2].double() * factors[nb:]).to(p2b.dtype)
    new_data = type(data)([type(block)([mods, new_b2b, new_p2b, pins])])

    out_dir = out_root / "LiteTensorDataTest" / instance_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(new_data, out_dir / DATA_FILE)
    shutil.copy2(instance_dir / LABEL_FILE, out_dir / LABEL_FILE)

    # Check the written file: only weights changed, Jordi's reader accepts it
    chk = torch.load(out_dir / DATA_FILE, weights_only=True)[0]
    assert torch.equal(chk[0], mods) and torch.equal(chk[3], pins)
    assert torch.equal(chk[1][:, :2], b2b[:, :2]) and torch.equal(chk[2][:, :2], p2b[:, :2])
    assert torch.equal(chk[1], new_b2b) and torch.equal(chk[2], new_p2b)
    new_nets = read_nets(out_dir)
    assert [n[:2] for n in new_nets] == [n[:2] for n in nets]
    assert [n[2] for n in new_nets] == new_b2b[:, 2].tolist() + new_p2b[:, 2].tolist()

    relaxed = [(u, v, f, sum(1 for s, t, _ in nets if {s, t} == {u, v}))
               for (u, v), f in relax.items() if f != 1.0]
    return {
        "config": instance_dir.name,
        "n_blocks": len(mods),
        "n_pins": sum(1 for v in G if v.startswith("P_")),
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "rows": len(nets),
        "components": nx.number_connected_components(G),
        "iterations": algo.n_iter_,
        "best_iter": algo.best_iter_,
        "best_crossings": algo.best_crossings_,
        "relaxed_edges": len(relaxed),
        "relaxed_rows": int((factors != 1.0).sum()),
        "weight_sum_old": float(b2b[:, 2].double().sum() + p2b[:, 2].double().sum()),
        "weight_sum_new": float(new_b2b[:, 2].double().sum() + new_p2b[:, 2].double().sum()),
        "seconds": round(time.time() - t0, 1),
        "_relaxed": relaxed,
    }


def _run(instance_dir: Path, out_root: Path):
    try:
        return relax_instance(instance_dir, out_root), None
    except Exception:
        return None, f"{instance_dir.name}:\n{traceback.format_exc()}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, default=DATA_ROOT,
                        help="FloorSet LiteTensorDataTest folder")
    parser.add_argument("--out", type=Path, default=OUT_ROOT, help="output root")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--only", nargs="*", help="instance names, e.g. config_21")
    args = parser.parse_args()

    dirs = instance_dirs(args.data)
    if args.only:
        dirs = [d for d in dirs if d.name in set(args.only)]
    args.out.mkdir(parents=True, exist_ok=True)

    results, errors = [], []
    # biggest first, so the slowest instances do not start last
    todo = sorted(dirs, key=lambda d: -int(d.name.split("_")[1]))
    t0 = time.time()
    if args.workers <= 1:
        outcomes = (_run(d, args.out) for d in todo)
    else:
        pool = ProcessPoolExecutor(max_workers=args.workers)
        outcomes = (f.result() for f in as_completed(
            [pool.submit(_run, d, args.out) for d in todo]))
    for k, (res, err) in enumerate(outcomes, 1):
        if err:
            errors.append(err)
            print(f"[{k}/{len(todo)}] ERROR {err.splitlines()[0]}", flush=True)
            continue
        results.append(res)
        print(f"[{k}/{len(todo)}] {res['config']}: {res['edges']} edges, "
              f"{res['relaxed_edges']} relaxed, {res['iterations']} its, "
              f"{res['seconds']}s", flush=True)

    results.sort(key=lambda r: r["n_blocks"])
    with open(args.out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    with open(args.out / "relaxed_edges.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "u", "v", "factor", "rows"])
        for r in results:
            for u, v, fac, rows in sorted(r["_relaxed"], key=lambda x: (x[2], x[0], x[1])):
                w.writerow([r["config"], u, v, fac, rows])

    print(f"\n{len(results)} instances written to {args.out} "
          f"in {time.time() - t0:.0f}s")
    if errors:
        print(f"{len(errors)} failed:\n" + "\n".join(errors))
        sys.exit(1)


if __name__ == "__main__":
    main()
