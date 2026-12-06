"""Refined growth criterion on cycles. For a field on a weighted cycle, every boundary between consecutive seeds is a
tie (through a vertex) or crosses an edge (v, v') of weight w. Echo of that boundary: a vertex strictly inside the
antipodal arc (L/2, L/2 + w) measured from v (Proposition echo). Conjecture: Betti numbers stay bounded iff the field
is echo-free. Betti numbers from the recursion (src/fibers/recursion.py), 6 steps. Writes runs/zz_cycle_criterion.json."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fibers.recursion import resolution_betti  # noqa: E402
src = open(os.path.join(HERE, "zz_local_explore.py")).read().split('R = {"1d"')[0]
ns = {"__file__": os.path.join(HERE, "zz_local_explore.py")}
exec(src, ns)
graph_metric = ns["graph_metric"]
rng = np.random.default_rng(321)


def echo_free(pos, L, D, alpha, seeds):
    n = len(pos)
    seeds = sorted(seeds, key=lambda s: pos[s])
    for idx, a in enumerate(seeds):
        b = seeds[(idx + 1) % len(seeds)]
        arc = [(a + j) % n for j in range(((b - a) % n) + 1)] if len(seeds) > 1 else []
        if any(alpha[a] + D[a, y] == alpha[b] + D[b, y] for y in arc):
            continue
        for v, vp in zip(arc, arc[1:]):           # edge where the owner switches from a to b
            if alpha[a] + D[a, v] < alpha[b] + D[b, v] and alpha[a] + D[a, vp] > alpha[b] + D[b, vp]:
                w = (pos[vp] - pos[v]) % L
                q = (pos - pos[v]) % L
                if np.any((q > L / 2) & (q < L / 2 + w)):
                    return False
                break
    return True


rows = []
for trial in range(60):
    n = int(rng.integers(6, 13))
    wts = rng.integers(1, 4, n)
    D, nb = graph_metric([(i, (i + 1) % n, int(wts[i])) for i in range(n)], n)
    pos = np.cumsum(np.r_[0, wts[:-1]])
    L = int(wts.sum())
    k = int(rng.integers(2, 4))
    S = rng.choice(n, k, replace=False)
    alpha = (rng.integers(0, 4, k)[:, None] + D[S]).min(0)
    off = alpha[:, None] + D
    np.fill_diagonal(off, np.iinfo(np.int64).max // 4)
    seeds = list(np.flatnonzero(alpha < off.min(0)))
    if len(seeds) < 2:
        continue
    b = resolution_betti(alpha, D, nb, steps=6)
    bounded = len(b) < 7 or max(b[3:]) <= b[2]
    ef = echo_free(pos, L, D, alpha, seeds)
    rows.append({"n": n, "k": len(seeds), "betti": b, "bounded": bool(bounded), "echo_free": bool(ef),
                 "agree": bool(bounded == ef)})
agree = sum(r["agree"] for r in rows)
print(f"criterion agrees {agree}/{len(rows)}; echo-free {sum(r['echo_free'] for r in rows)}, bounded {sum(r['bounded'] for r in rows)}")
for r in rows:
    if not r["agree"]:
        print(" disagree", r)
json.dump(rows, open(os.path.join(HERE, "..", "runs", "zz_cycle_criterion.json"), "w"), indent=1)
