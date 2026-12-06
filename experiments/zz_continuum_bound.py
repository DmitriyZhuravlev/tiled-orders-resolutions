"""Quick exact check of the band theorem (one half of the continuum conjecture).

Grid graph with edge weights ceil(K * Euclidean length) (so d >= Euclidean distance), sites with additive weights,
generic field alpha = min_s (a_s + d(s, .)). For every first-kernel label (x, u) with owner o and every geodesic
predecessor z of x from u, the sub-pixel point q = x + (t / w)(z - x), t = (h - alpha(x)) / 2, must satisfy
  (i)  |F_o(q) - F_u(q)| <= eps + 2 max(t, w - t)            (F_s(q) = a_s + |q - s|)
  (ii) max(F_o(q), F_u(q)) - min_v F_v(q) <= eps + 2 max(t, w - t)
with eps = max_{s, x} (d(s, x) - |s - x|) over sites s and vertices x. Writes runs/zz_continuum_bound.json.
"""
import json
import os
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fibers.syzygy2 import generators_first_kernel  # noqa: E402

K = 1000
NBH = {"N4": [(1, 0), (0, 1)], "N8": [(1, 0), (0, 1), (1, 1), (1, -1)],
       "N16": [(1, 0), (0, 1), (1, 1), (1, -1), (1, 2), (2, 1), (1, -2), (2, -1)]}


def apollonius_values(q, sites, weights):
    return np.asarray(weights, float) + np.linalg.norm(np.asarray(sites, float) - np.asarray(q, float), axis=1)


def grid(L, offs):
    idx = np.arange(L * L).reshape(L, L)
    r, c, w = [], [], []
    for dy, dx in offs:
        wt = int(np.ceil(K * np.hypot(dy, dx)))
        for yy in range(L):
            for xx in range(L):
                y2, x2 = yy + dy, xx + dx
                if 0 <= y2 < L and 0 <= x2 < L:
                    r += [idx[yy, xx], idx[y2, x2]]
                    c += [idx[y2, x2], idx[yy, xx]]
                    w += [wt, wt]
    A = coo_matrix((w, (r, c)), shape=(L * L, L * L)).tocsr()
    return dijkstra(A, directed=False).astype(np.int64), [A.indices[A.indptr[i]:A.indptr[i + 1]] for i in range(L * L)]


def main(L=30, fields=6, k=6, seed=4):
    rng = np.random.default_rng(seed)
    coords = np.stack(np.divmod(np.arange(L * L), L), 1).astype(float)
    out = {}
    for name, offs in NBH.items():
        D, nbrs = grid(L, offs)
        worst = dict(ratio_i=0.0, ratio_ii=0.0, max_gap_i=0.0, n=0, violations=0)
        for _ in range(fields):
            for _try in range(50):
                S = rng.choice(L * L, k, replace=False)
                a = np.round(K * rng.uniform(0, 3, k)).astype(np.int64) + rng.integers(0, 97, k)
                alpha = (a[:, None] + D[S]).min(0)
                try:
                    T, gens = generators_first_kernel(alpha, D, nbrs)
                    break
                except AssertionError:
                    continue
            C = alpha[T][:, None] + D[T]
            sites, wts = coords[T], alpha[T] / K
            eps = float((D[T] / K - np.linalg.norm(coords[None, :, :] - sites[:, None, :], axis=2)).max())
            for x, u, o, h in gens:
                for z in [z for z in nbrs[x] if C[u, z] + D[z, x] == C[u, x]]:
                    w, t = D[z, x] / K, (h - alpha[x]) / 2 / K
                    q = coords[x] + (t / w) * (coords[z] - coords[x])
                    F = apollonius_values(q, sites, wts)
                    g1, g2 = abs(F[o] - F[u]), max(F[o], F[u]) - F.min()
                    bound = eps + 2 * max(t, w - t)
                    worst["n"] += 1
                    worst["violations"] += int(g1 > bound + 1e-9 or g2 > bound + 1e-9)
                    worst["ratio_i"] = max(worst["ratio_i"], g1 / bound)
                    worst["ratio_ii"] = max(worst["ratio_ii"], g2 / bound)
                    worst["max_gap_i"] = max(worst["max_gap_i"], g1)
            worst["eps_last"] = eps
        out[name] = worst
        print(name, worst, flush=True)
    json.dump(out, open(os.path.join(HERE, "..", "runs", "zz_continuum_bound.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
