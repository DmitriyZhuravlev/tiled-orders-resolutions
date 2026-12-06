"""General recursion (iterated initial subspaces, src/fibers/recursion.py) vs exact minimal resolutions
(src/fibers/lattices.py): beta_0..beta_3 on paths, cycles, small grids, with and without ties.
Writes runs/zz_recursion.json."""
import json, os, sys, time
from fractions import Fraction
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fibers.lattices import P, Lattice, cover_and_kernel  # noqa: E402
from fibers.recursion import resolution_betti  # noqa: E402
src = open(os.path.join(HERE, "zz_local_explore.py")).read().split('R = {"1d"')[0]
ns = {"__file__": os.path.join(HERE, "zz_local_explore.py")}
exec(src, ns)
grid, graph_metric = ns["grid"], ns["graph_metric"]
rng = np.random.default_rng(123)
rows = []
for kind, s in [("path", 9)] * 5 + [("cycle", 8)] * 5 + [("grid", 4)] * 6:
    if kind == "path":
        D, nb = graph_metric([(i, i + 1, int(rng.integers(1, 4))) for i in range(s - 1)], s)
    elif kind == "cycle":
        D, nb = graph_metric([(i, (i + 1) % s, int(rng.integers(1, 4))) for i in range(s)], s)
    else:
        D, nb = grid(s, s, 3, 4)
    k = int(rng.integers(2, 4))
    S = rng.choice(len(D), k, replace=False)
    alpha = (rng.integers(0, 4, k)[:, None] + D[S]).min(0)
    t0 = time.time()
    rec = resolution_betti(alpha, D, nb, steps=3)
    t1 = time.time()
    E = [list(map(int, r)) for r in D]
    M = Lattice([[[Fraction(P) ** int(a)]] for a in alpha])
    ex = []
    for _ in range(4):
        t, Kl = cover_and_kernel(E, M)
        ex.append(int(sum(t)))
        if Kl is None:
            break
        M = Kl
    t2 = time.time()
    n = min(len(rec), len(ex))
    ok = rec[:n] == ex[:n] and (len(rec) == len(ex) or rec[-1] == 0 or len(ex) == 4)
    rows.append({"kind": kind, "betti_recursion": rec, "betti_exact": ex, "match": bool(rec[:n] == ex[:n]),
                 "sec_recursion": round(t1 - t0, 2), "sec_exact": round(t2 - t1, 2)})
    print(rows[-1], flush=True)
print("match", sum(r["match"] for r in rows), "/", len(rows))
json.dump(rows, open(os.path.join(HERE, "..", "runs", "zz_recursion.json"), "w"), indent=1)
