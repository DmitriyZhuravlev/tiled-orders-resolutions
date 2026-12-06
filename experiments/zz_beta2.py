"""Check the initial-subspace formula for beta_2 (src/fibers/syzygy2.py) against exact minimal resolutions on
generic fields (metric scaled by K = 8, distinct seed offsets < 8: no ties), small grids and paths.
Writes runs/zz_beta2.json."""
import json, os, sys, time
from fractions import Fraction
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fibers.lattices import P, Lattice, cover_and_kernel  # noqa: E402
from fibers.syzygy import first_syzygy_top  # noqa: E402
from fibers.syzygy2 import second_syzygy_top  # noqa: E402
src = open(os.path.join(HERE, "zz_local_explore.py")).read().split('R = {"1d"')[0]
ns = {"__file__": os.path.join(HERE, "zz_local_explore.py")}
exec(src, ns)
grid, graph_metric = ns["grid"], ns["graph_metric"]
rng = np.random.default_rng(57)
K = 8
rows = []
cfgs = [("path", 10, None)] * 6 + [("grid", 4, (3, 4))] * 6 + [("grid", 5, (3, 4))] * 6 + [("grid", 5, (1, 1))] * 4
for kind, s, md in cfgs:
    if kind == "path":
        D0, nb = graph_metric([(i, i + 1, int(rng.integers(1, 4))) for i in range(s - 1)], s)
    else:
        D0, nb = grid(s, s, *md)
    D = D0 * K
    for _ in range(20):
        k = int(rng.integers(2, 5))
        S = rng.choice(len(D), k, replace=False)
        off = rng.choice(K, k, replace=False)
        C = off[:, None] + D[S]
        if ((C == C.min(0)).sum(0) == 1).all():
            break
    alpha = C.min(0)
    t0 = time.time()
    T, gens, t2 = second_syzygy_top(alpha, D, nb)
    _, t1 = first_syzygy_top(alpha, D, nb)
    E = [list(map(int, r)) for r in D]
    M = Lattice([[[Fraction(P) ** int(a)]] for a in alpha])
    b = []
    for _ in range(3):
        t, Kl = cover_and_kernel(E, M)
        b.append(int(sum(t)))
        if Kl is None:
            break
        M = Kl
    rec = {"kind": kind, "size": s, "metric": md, "k": int(len(T)), "betti_exact": b,
           "beta1_formula": int(t1.sum()), "beta2_formula": int(t2.sum()),
           "match1": len(b) > 1 and b[1] == int(t1.sum()), "match2": (len(b) > 2 and b[2] == int(t2.sum())) or
           (len(b) <= 2 and int(t2.sum()) == 0), "sec": round(time.time() - t0, 1)}
    rows.append(rec)
    print(rec, flush=True)
print("beta1 match", sum(r["match1"] for r in rows), "/", len(rows), "; beta2 match", sum(r["match2"] for r in rows), "/", len(rows))
json.dump(rows, open(os.path.join(HERE, "..", "runs", "zz_beta2.json"), "w"), indent=1)
