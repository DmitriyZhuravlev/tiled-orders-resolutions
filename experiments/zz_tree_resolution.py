"""Exact test of the tree resolution theorem: for a weighted tree metric and a field with seeds s_1..s_k,
beta_0 = k, beta_1 = b1 + 2 b2, beta_i = 2 b2 (i >= 2); pd = 1 if b2 = 0 (k >= 2), else infinite.
b1 / b2: pairs of adjacent cells whose boundary passes through a vertex / crosses an edge interior.
Writes runs/zz_tree_resolution.json."""
import json, os, sys
from fractions import Fraction
import networkx as nx
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from fibers.lattices import P, Lattice, cover_and_kernel  # noqa: E402
rng = np.random.default_rng(17)
STEPS = 6


def betti(D, alpha):
    E = [list(map(int, r)) for r in D]
    M = Lattice([[[Fraction(P) ** int(a)]] for a in alpha])
    out = []
    for _ in range(STEPS):
        t, K = cover_and_kernel(E, M)
        out.append(int(sum(t)))
        if K is None:
            return out, True
        M = K
    return out, False


def boundaries(G, D, alpha, seeds):
    C = alpha[seeds][:, None] + D[seeds]
    adj = set()
    for y in range(len(alpha)):                      # tie vertices
        own = np.flatnonzero(C[:, y] == alpha[y])
        for a in own:
            for b in own:
                if a < b:
                    adj.add((a, b))
    for y, z in G.edges():                           # edges between cells
        oy, oz = np.flatnonzero(C[:, y] == alpha[y]), np.flatnonzero(C[:, z] == alpha[z])
        for a in oy:
            for b in oz:
                if a != b:
                    adj.add((min(a, b), max(a, b)))
    b1 = b2 = 0
    for a, b in adj:
        path = nx.shortest_path(G, seeds[a], seeds[b])
        if any(C[a, y] == C[b, y] for y in path):
            b1 += 1
        else:
            b2 += 1
    return b1, b2


rows = []
for trial in range(50):
    n = int(rng.integers(7, 13))
    G = nx.random_labeled_tree(n, seed=int(rng.integers(1 << 30)))
    for a, b in G.edges():
        G[a][b]["weight"] = int(rng.integers(1, 4))
    D = np.zeros((n, n), np.int64)
    for v, dd in nx.all_pairs_dijkstra_path_length(G):
        for u, l in dd.items():
            D[v, u] = l
    k = int(rng.integers(2, 5))
    S = rng.choice(n, k, replace=False)
    alpha = (rng.integers(0, 4, k)[:, None] + D[S]).min(0)
    off = alpha[:, None] + D
    np.fill_diagonal(off, np.iinfo(np.int64).max // 4)
    seeds = np.flatnonzero(alpha < off.min(0))
    if len(seeds) < 2:
        continue
    b1, b2 = boundaries(G, D, alpha, seeds)
    got, fin = betti(D, alpha)
    pred = [len(seeds), b1 + 2 * b2] + ([2 * b2] * (STEPS - 2) if b2 else [])
    ok = got == pred[:len(got)] and (fin == (b2 == 0))
    rows.append({"n": n, "k": int(len(seeds)), "b1": b1, "b2": b2, "betti": got, "pred": pred[:max(len(got), 2)],
                 "finite": fin, "match": bool(ok), "delaunay_edges": b1 + b2})
m = sum(r["match"] for r in rows)
print(f"trees: {m}/{len(rows)} match; Delaunay edges == k-1 in",
      sum(r["delaunay_edges"] == r["k"] - 1 for r in rows), "cases")
for r in rows:
    if not r["match"]:
        print(" mismatch", r)
json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", "zz_tree_resolution.json"), "w"), indent=1)
