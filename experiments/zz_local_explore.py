"""Large-scale tests with the pointwise formula for beta_1 (src/fibers/syzygy.py).

(a) 1D, random positive integer edge weights, random seed offsets: beta_1 = sum over consecutive seed pairs of
    g(s_i, s_{i+1}), and pointwise t(x) = #{i : x is a seed of M_i cap M_{i+1}}.
(b) 2D grids with several metrics (4-neighbour L1, 8-neighbour unit, chamfer 3-4, chamfer 5-7 ~ (1, sqrt2) better),
    random seeds and offsets: beta_1 against the alternating Delaunay sum; tie-free vs with ties; pointwise check.
Writes runs/zz_local_explore.json.
"""
import itertools
import json
import os
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from fibers.syzygy import first_syzygy_top, seeds as seeds_of  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", "zz_local_explore.json")
rng = np.random.default_rng(11)


def graph_metric(edges, n):
    r = [a for a, b, w in edges] + [b for a, b, w in edges]
    c = [b for a, b, w in edges] + [a for a, b, w in edges]
    w = [w for a, b, w in edges] * 2
    G = coo_matrix((w, (r, c)), shape=(n, n)).tocsr()
    D = dijkstra(G, directed=False).astype(np.int64)
    nb = [[] for _ in range(n)]
    for a, b, _ in edges:
        nb[a].append(b)
        nb[b].append(a)
    return D, nb


def grid(h, w, axial, diag):
    idx = lambda y, x: y * w + x  # noqa: E731
    E = []
    for y in range(h):
        for x in range(w):
            if x + 1 < w:
                E.append((idx(y, x), idx(y, x + 1), axial))
            if y + 1 < h:
                E.append((idx(y, x), idx(y + 1, x), axial))
            if diag:
                if y + 1 < h and x + 1 < w:
                    E.append((idx(y, x), idx(y + 1, x + 1), diag))
                if y + 1 < h and x - 1 >= 0:
                    E.append((idx(y, x), idx(y + 1, x - 1), diag))
    return graph_metric(E, h * w)


def seed_mask(beta, D):
    off = beta[:, None] + D
    np.fill_diagonal(off, np.iinfo(np.int64).max // 4)
    return beta < off.min(0)


def field(D, S, off):
    return (np.asarray(off)[:, None] + D[S]).min(0)


def nerve(C, alpha, nb):
    """Delaunay complex = nerve of Voronoi cells: faces = sets of owners meeting at a vertex or along an edge
    (owner sets of a vertex and its neighbour united), maximal faces closed under subsets."""
    own = [frozenset(np.flatnonzero(C[:, x] == alpha[x]).tolist()) for x in range(len(alpha))]
    faces = set()
    for x in range(len(alpha)):
        faces.add(own[x])
        for z in nb[x]:
            faces.add(own[x] | own[z])
    out = set()
    for f in faces:
        for r in range(2, len(f) + 1):
            for s in itertools.combinations(sorted(f), r):
                out.add(s)
    return out, own


def alternating(D, C, alpha, faces):
    tot, point = 0, np.zeros(len(alpha), int)
    for s in faces:
        m = seed_mask(C[list(s)].max(0), D)
        tot += (-1) ** len(s) * int(m.sum())
        point += (-1) ** len(s) * m.astype(int)
    return tot, point


R = {"1d": {"n": 0, "beta1_match": 0, "pointwise_match": 0}, "2d": {}}
# ---- (a) 1D
for trial in range(400):
    n = int(rng.integers(12, 40))
    wts = rng.integers(1, 5, n - 1)
    D, nb = graph_metric([(i, i + 1, int(wts[i])) for i in range(n - 1)], n)
    k = int(rng.integers(2, 7))
    S = np.sort(rng.choice(n, k, replace=False))
    off = rng.integers(0, 6, k)
    alpha = field(D, S, off)
    T, t = first_syzygy_top(alpha, D, nb)
    if len(T) < 2:
        continue
    T = np.sort(T)
    C = alpha[T][:, None] + D[T]
    pairs = [(T[i], T[i + 1]) for i in range(len(T) - 1)]
    point = np.zeros(n, int)
    for a, b in pairs:
        point += seed_mask(np.maximum(C[list(T).index(a)], C[list(T).index(b)]), D).astype(int)
    R["1d"]["n"] += 1
    R["1d"]["beta1_match"] += int(t.sum() == point.sum())
    R["1d"]["pointwise_match"] += int((t == point).all())
print("1d", R["1d"], flush=True)

# ---- (b) 2D
metrics = {"L1 (4-nb)": (1, 0), "8-nb unit": (1, 1), "chamfer 3-4": (3, 4), "chamfer 5-7": (5, 7)}
for name, (ax, dg) in metrics.items():
    D, nb = grid(16, 16, ax, dg)
    res = {"n": 0, "tie_free": 0, "match": 0, "match_tie_free": 0, "pointwise_match": 0, "diff_hist": {}}
    for trial in range(60):
        k = int(rng.integers(2, 8))
        S = rng.choice(len(D), k, replace=False)
        off = rng.integers(0, 3 * ax, k)
        alpha = field(D, S, off)
        T, t = first_syzygy_top(alpha, D, nb)
        if len(T) < 2:
            continue
        C = alpha[T][:, None] + D[T]
        faces, own = nerve(C, alpha, nb)
        f, point = alternating(D, C, alpha, faces)
        ties = sum(len(o) > 1 for o in own)
        res["n"] += 1
        res["tie_free"] += ties == 0
        res["match"] += int(t.sum() == f)
        res["match_tie_free"] += int(t.sum() == f and ties == 0)
        res["pointwise_match"] += int((t == point).all())
        dd = str(int(t.sum() - f))
        res["diff_hist"][dd] = res["diff_hist"].get(dd, 0) + 1
    R["2d"][name] = res
    print(name, res, flush=True)
json.dump(R, open(OUT, "w"), indent=1)
