"""The lattice M(0) over Lambda(d) reduces mod pi to S = sum of simples of the distance
algebra Sigma_d, so by Prop 3.4(1) its minimal resolution reduces to the minimal resolution of S, and by Asao-Ivanov
  beta_{n,l}(M(0)) = rank MH_{n,l}(d)   (l = pi-level of the generator = length grading).
Test, bigraded, over GF(32003): P4, C4, K_{2,3}, C5 (graph metrics; C4 and K_{2,3} are not geodetic) and two random
finite integer metrics that are not graph metrics with unit weights. Also the identity with rad P_x.

    python3 growth_note/hG2_graded.py -> growth_note/runs/hG2.json
"""
import itertools
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hG_magnitude import nullspace, rank  # noqa: E402
from betti import graph_metric  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "hG2.json")


def metric_neighbours(D):
    n = len(D)
    nb = []
    for i in range(n):
        row = []
        for j in range(n):
            if i == j:
                continue
            m = np.ones(n, bool)
            m[[i, j]] = False
            if not np.any((D[i] + D[:, j] == D[i, j]) & m):
                row.append(j)
        nb.append(row)
    return nb


def random_integer_metric(n, seed):
    rng = np.random.default_rng(seed)
    W = rng.integers(1, 5, size=(n, n)).astype(np.int64)
    W = np.triu(W, 1)
    W = W + W.T
    D = W.copy()
    for k in range(n):
        D = np.minimum(D, D[:, k:k + 1] + D[k:k + 1, :])
    return D


class Amb:
    def __init__(self, col, deg, arrow):
        self.col, self.deg, self.arrow = np.asarray(col), np.asarray(deg), arrow


def lattice_amb(alpha, D):
    n = len(D)

    def arrow(i, j):
        ok = alpha[i] + D[i, j] == alpha[j]
        return (np.array([i]), np.array([j])) if ok else (np.zeros(0, int), np.zeros(0, int))
    return Amb(range(n), alpha, arrow)


def free_amb(ys, degs, D):
    n = len(D)
    col = [j for _ in ys for j in range(n)]
    deg = [dg + D[y, j] for y, dg in zip(ys, degs) for j in range(n)]

    def arrow(i, j):
        g = [k for k, y in enumerate(ys) if D[y, i] + D[i, j] == D[y, j]]
        return np.array([k * n + i for k in g], int), np.array([k * n + j for k in g], int)
    return Amb(col, deg, arrow)


def act(V, amb, i, j):
    out = np.zeros_like(V)
    s, d = amb.arrow(i, j)
    if len(s):
        out[:, d] = V[:, s]
    return out


def geod(D, nb, y, j):
    p = [y]
    while p[-1] != j:
        a = p[-1]
        p.append(next(z for z in nb[a] if D[a, z] + D[z, j] == D[a, j]))
    return p


def resolve_graded(amb, K, Kdeg, D, nb, steps):
    """K[j]: homogeneous rows (column j), Kdeg[j]: their degrees. Returns list of dicts {degree: count}."""
    n = len(D)
    out = []
    for _ in range(steps):
        gens = []  # (column, degree, vector)
        for j in range(n):
            if len(K[j]) == 0:
                continue
            JJ = [(act(K[i], amb, i, j), Kdeg[i] + D[i, j]) for i in nb[j] if len(K[i])]
            for dg in sorted(set(Kdeg[j].tolist())):
                rows_j = K[j][Kdeg[j] == dg]
                base_rows = [A[dd == dg] for A, dd in JJ]
                cur = np.concatenate(base_rows) if base_rows else np.zeros((0, K[j].shape[1]), np.int64)
                r = rank(cur)
                for v in rows_j:
                    cand = np.concatenate([cur, v[None]])
                    if rank(cand) > r:
                        gens.append((j, dg, v))
                        cur, r = cand, r + 1
        cnt = defaultdict(int)
        for _, dg, _ in gens:
            cnt[int(dg)] += 1
        out.append(dict(cnt))
        if not gens:
            break
        ys, degs = [g[0] for g in gens], [g[1] for g in gens]
        namb = free_amb(ys, degs, D)
        nK, nKd = {}, {}
        for j in range(n):
            imgs = []
            for (y, dg, v) in gens:
                w = v[None].copy()
                p = geod(D, nb, y, j)
                for a, b in zip(p, p[1:]):
                    w = act(w, amb, a, b)
                imgs.append(w[0])
            imgs = np.array(imgs)
            cdeg = np.array([dg + D[y, j] for (y, dg, _) in gens])
            rows, rdeg = [], []
            for dg in sorted(set(cdeg.tolist())):
                idxg = np.nonzero(cdeg == dg)[0]
                N = nullspace(imgs[idxg])
                for x in N:
                    vec = np.zeros(len(namb.col), np.int64)
                    vec[[k * n + j for k in idxg]] = x
                    rows.append(vec)
                    rdeg.append(dg)
            nK[j] = np.array(rows, np.int64).reshape(-1, len(namb.col))
            nKd[j] = np.array(rdeg, np.int64)
        amb, K, Kdeg = namb, nK, nKd
    return out


def lattice_start(alpha, D):
    n = len(D)
    amb = lattice_amb(np.asarray(alpha), D)
    K = {j: np.eye(n, dtype=np.int64)[j:j + 1] for j in range(n)}
    Kd = {j: np.array([alpha[j]], np.int64) for j in range(n)}
    return amb, K, Kd


def magnitude_graded(D, kmax):
    n = len(D)
    ch = {}
    for k in range(kmax + 2):
        ch[k] = defaultdict(list)
        for t in itertools.product(range(n), repeat=k + 1):
            if all(t[i] != t[i + 1] for i in range(k)):
                ch[k][sum(D[t[i], t[i + 1]] for i in range(k))].append(t)

    def brank(k, l):
        src, dst = ch[k].get(l, []), {t: i for i, t in enumerate(ch[k - 1].get(l, []))}
        if not src or not dst:
            return 0
        M = np.zeros((len(src), len(dst)), np.int64)
        for a, t in enumerate(src):
            for i in range(1, k):
                if D[t[i - 1], t[i + 1]] == D[t[i - 1], t[i]] + D[t[i], t[i + 1]]:
                    M[a, dst[t[:i] + t[i + 1:]]] += (-1) ** i
        return rank(M)
    res = {}
    for k in range(kmax + 1):
        res[k] = {}
        for l in sorted(ch[k]):
            r = len(ch[k][l]) - (brank(k, l) if k >= 1 else 0) - brank(k + 1, l)
            if r:
                res[k][int(l)] = r
    return res


def cases():
    C = {}
    C["P4"] = graph_metric([[1], [0, 2], [1, 3], [2]])
    C["C4"] = graph_metric([[1, 3], [0, 2], [1, 3], [0, 2]])
    C["K23"] = graph_metric([[2, 3, 4], [2, 3, 4], [0, 1], [0, 1], [0, 1]])
    C["C5"] = graph_metric([[(i - 1) % 5, (i + 1) % 5] for i in range(5)])
    for s in (1, 2):
        C[f"metric{s}"] = random_integer_metric(5, s)
    return C


def main():
    R = {}
    for name, D in cases().items():
        D = np.asarray(D, np.int64)
        nb = metric_neighbours(D)
        kmax = 3
        mh = magnitude_graded(D, kmax)
        bM0 = resolve_graded(*lattice_start(np.zeros(len(D), np.int64), D), D, nb, kmax + 1)
        bM0 = {k: {int(a): b for a, b in sorted(bM0[k].items())} for k in range(len(bM0))}
        eq = all(bM0.get(k, {}) == mh[k] for k in range(kmax + 1))
        R[name] = {"D": D.tolist(), "MH": {k: mh[k] for k in mh}, "beta_M0": bM0, "bigraded_equal": eq}
        print(name, "equal:", eq, "| MH", mh, "| beta(M(0))", bM0, flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(R, open(OUT, "w"), indent=1, default=int)


if __name__ == "__main__":
    main()
