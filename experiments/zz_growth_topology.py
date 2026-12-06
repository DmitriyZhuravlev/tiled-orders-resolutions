"""Growth of Zhuravlev resolutions vs topology of the metric graph.
Exact minimal resolutions (6 steps) of random distance fields over the tiled order of: random weighted trees
(no cycles), cycles, and unicyclic graphs (tree + one extra edge). Hypothesis: Betti numbers stay bounded for trees
and grow for graphs with a cycle. Writes runs/zz_growth_topology.json."""
import json, os, sys
from fractions import Fraction
import networkx as nx
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from fibers.lattices import P, Lattice, cover_and_kernel  # noqa: E402
rng = np.random.default_rng(13)
STEPS = 6


def betti(D, alpha):
    E = [list(map(int, r)) for r in D]
    M = Lattice([[[Fraction(P) ** int(a)]] for a in alpha])
    out = []
    for _ in range(STEPS):
        t, K = cover_and_kernel(E, M)
        out.append(int(sum(t)))
        if K is None or K.r > 60:
            return out, K is None
        M = K
    return out, False


def metric(G):
    n = G.number_of_nodes()
    D = np.zeros((n, n), np.int64)
    for v, dd in nx.all_pairs_dijkstra_path_length(G):
        for u, l in dd.items():
            D[v, u] = l
    return D


R = {}
for kind in ("tree", "cycle", "unicyclic"):
    rows = []
    for trial in range(25):
        n = int(rng.integers(7, 12))
        if kind == "tree":
            G = nx.random_labeled_tree(n, seed=int(rng.integers(1 << 30)))
        elif kind == "cycle":
            G = nx.cycle_graph(n)
        else:
            G = nx.random_labeled_tree(n, seed=int(rng.integers(1 << 30)))
            while True:
                a, b = rng.choice(n, 2, replace=False)
                if not G.has_edge(a, b):
                    G.add_edge(int(a), int(b))
                    break
        for a, b in G.edges():
            G[a][b]["weight"] = int(rng.integers(1, 4))
        D = metric(G)
        k = int(rng.integers(2, 4))
        S = rng.choice(n, k, replace=False)
        alpha = (rng.integers(0, 4, k)[:, None] + D[S]).min(0)
        b, fin = betti(D, alpha)
        rows.append({"n": n, "k": k, "betti": b, "finite": fin,
                     "bounded": fin or (len(b) == STEPS and max(b[2:]) <= b[2])})
    R[kind] = {"rows": rows, "bounded": sum(r["bounded"] for r in rows), "total": len(rows),
               "max_last": max(r["betti"][-1] for r in rows)}
    print(kind, R[kind]["bounded"], "/", R[kind]["total"], "bounded; max last beta", R[kind]["max_last"], flush=True)
json.dump(R, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", "zz_growth_topology.json"), "w"), indent=1)
