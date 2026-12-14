"""The Betti numbers of the paper (irreducible lattices over Lambda_G, by Prop 3.4
those of the injective modules I_x of the distance algebra Sigma_G) are the ranks of magnitude homology of G.

Asao-Ivanov: MH_{n,l}(G) = Tor^{Sigma_G}_{n,l}(S, S), S = sum of the simple modules, so magnitude homology counts the
Betti numbers of the SIMPLE modules S_x. This script computes, over GF(32003):
  (1) magnitude homology ranks from the chain complex (Hepworth-Willerton), total over lengths l;
  (2) minimal projective resolutions over Sigma_G of every simple S_x and every injective I_x
      (I_x = M(-d_x)/pi, Prop 3.4: v_i b_ij = v_j iff d(i,x) = d(i,j) + d(j,x));
and compares sum_x beta_i(S_x) with MH_i (check of the Tor formula and of the code) and with sum_x beta_i(I_x).

    python3 growth_note/hG_magnitude.py -> growth_note/runs/hG.json
"""
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from betti import graph_metric  # noqa: E402

P = 32003
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "hG.json")


# ------------------------------------------------------------------ GF(p) linear algebra
def rref(M):
    M = np.array(M, dtype=np.int64) % P
    if M.ndim != 2 or M.shape[0] == 0 or M.shape[1] == 0:
        return np.zeros((0, M.shape[1] if M.ndim == 2 else 0), np.int64), []
    r, piv = 0, []
    for c in range(M.shape[1]):
        nz = np.nonzero(M[r:, c])[0]
        if len(nz) == 0:
            continue
        i = r + nz[0]
        M[[r, i]] = M[[i, r]]
        M[r] = M[r] * pow(int(M[r, c]), P - 2, P) % P
        col = M[:, c].copy()
        col[r] = 0
        M = (M - np.outer(col, M[r])) % P
        piv.append(c)
        r += 1
        if r == M.shape[0]:
            break
    return M[:r], piv


def rank(M):
    return len(rref(M)[1])


def nullspace(M):
    """rows x with x @ M = 0 (left nullspace), M of shape (a, b) -> (k, a)."""
    M = np.asarray(M, np.int64)
    a = M.shape[0]
    if a == 0:
        return np.zeros((0, 0), np.int64)
    if M.shape[1] == 0:
        return np.eye(a, dtype=np.int64)
    R, piv = rref(M.T)
    free = [c for c in range(a) if c not in piv]
    N = np.zeros((len(free), a), np.int64)
    for k, f in enumerate(free):
        N[k, f] = 1
        for i, pc in enumerate(piv):
            N[k, pc] = (-R[i, f]) % P
    return N


# ------------------------------------------------------------------ modules over Sigma_G
class Ambient:
    """basis coordinates with a column (vertex) each and arrow maps i->j (j a neighbour of i)."""

    def __init__(self, col, arrow):
        self.col = np.asarray(col)
        self.arrow = arrow  # arrow(i, j) -> (src_idx, dst_idx) arrays, partial bijection column i -> column j


def free_ambient(ys, D, nbrs):
    n = len(D)
    col = [j for _ in ys for j in range(n)]
    idx = lambda g, j: g * n + j

    def arrow(i, j):
        src = [idx(g, i) for g, y in enumerate(ys) if D[y, i] + 1 == D[y, j]]
        dst = [idx(g, j) for g, y in enumerate(ys) if D[y, i] + 1 == D[y, j]]
        return np.array(src, int), np.array(dst, int)
    return Ambient(col, arrow), idx


def act(vecs, amb, i, j):
    out = np.zeros_like(vecs)
    s, d = amb.arrow(i, j)
    if len(s):
        out[:, d] = vecs[:, s]
    return out


def path(D, nbrs, y, j):
    p = [y]
    while p[-1] != j:
        p.append(next(z for z in nbrs[p[-1]] if D[z, j] == D[p[-1], j] - 1))
    return p


def resolve(amb, K, D, nbrs, steps):
    """K: dict column -> rows (basis of K e_j in ambient coords). Returns list of Betti vectors (per vertex)."""
    n = len(D)
    bettis = []
    for _ in range(steps):
        gens = []  # (vertex, vector)
        for j in range(n):
            if len(K[j]) == 0:
                continue
            KJ = [act(K[i], amb, i, j) for i in nbrs[j] if len(K[i])]
            KJ = np.concatenate(KJ) if KJ else np.zeros((0, len(amb.col)), np.int64)
            base = rank(KJ)
            cur = KJ
            for v in K[j]:
                cand = np.concatenate([cur, v[None]])
                if rank(cand) > base:
                    gens.append((j, v))
                    cur, base = cand, base + 1
        bettis.append([sum(1 for y, _ in gens if y == x) for x in range(n)])
        if not gens:
            break
        ys = [y for y, _ in gens]
        namb, idx = free_ambient(ys, D, nbrs)
        newK = {}
        for j in range(n):
            # images of the basis elements b_{y_g j} of the new free module, column j
            rows = []
            for y, v in gens:
                w = v[None].copy()
                p = path(D, nbrs, y, j)
                for a, b in zip(p, p[1:]):
                    w = act(w, amb, a, b)
                rows.append(w[0])
            Ns = nullspace(np.array(rows))
            Kj = np.zeros((len(Ns), len(namb.col)), np.int64)
            for g in range(len(gens)):
                Kj[:, idx(g, j)] = Ns[:, g] if len(Ns) else 0
            newK[j] = Kj
        amb, K = namb, newK
    return bettis


def simple(x, n):
    amb = Ambient([x], lambda i, j: (np.zeros(0, int), np.zeros(0, int)))
    K = {j: (np.ones((1, 1), np.int64) if j == x else np.zeros((0, 1), np.int64)) for j in range(n)}
    return amb, K


def injective(x, D):
    n = len(D)

    def arrow(i, j):
        return (np.array([i]), np.array([j])) if D[i, x] == D[i, j] + D[j, x] else (np.zeros(0, int), np.zeros(0, int))
    amb = Ambient(list(range(n)), arrow)
    K = {j: np.eye(n, dtype=np.int64)[j:j + 1] for j in range(n)}
    return amb, K


def lattice_module(alpha, D):
    """M(alpha)/pi M(alpha): v_i b_ij = v_j iff alpha(i) + d(i, j) = alpha(j)."""
    n = len(D)

    def arrow(i, j):
        return (np.array([i]), np.array([j])) if alpha[i] + D[i, j] == alpha[j] else (np.zeros(0, int), np.zeros(0, int))
    return Ambient(list(range(n)), arrow), {j: np.eye(n, dtype=np.int64)[j:j + 1] for j in range(n)}


# ------------------------------------------------------------------ magnitude homology
def magnitude_ranks(D, kmax):
    n = len(D)
    chains = {}
    for k in range(kmax + 2):
        chains[k] = {}
        for t in itertools.product(range(n), repeat=k + 1):
            if any(t[i] == t[i + 1] for i in range(k)):
                continue
            l = sum(D[t[i], t[i + 1]] for i in range(k))
            chains[k].setdefault(l, []).append(t)
    ranks = {}
    def bd(k, l):
        src = chains[k].get(l, [])
        dst = {t: i for i, t in enumerate(chains[k - 1].get(l, []))} if k >= 1 else {}
        M = np.zeros((len(src), len(dst)), np.int64)
        for a, t in enumerate(src):
            for i in range(1, k):
                if D[t[i - 1], t[i + 1]] == D[t[i - 1], t[i]] + D[t[i], t[i + 1]]:
                    M[a, dst[t[:i] + t[i + 1:]]] += (-1) ** i
        return rank(M) if M.size else 0
    for k in range(kmax + 1):
        tot = 0
        for l in set(chains[k]):
            dim = len(chains[k][l])
            tot += dim - (bd(k, l) if k >= 1 else 0) - bd(k + 1, l)
        ranks[k] = tot
    return ranks


def graphs():
    G = {}
    G["P4"] = [[1], [0, 2], [1, 3], [2]]
    G["star3"] = [[1, 2, 3], [0], [0], [0]]
    G["tree6"] = [[1], [0, 2, 3], [1], [1, 4], [3, 5], [4]]
    for L in (4, 5, 6, 7):
        G[f"C{L}"] = [[(i - 1) % L, (i + 1) % L] for i in range(L)]
    G["K4"] = [[j for j in range(4) if j != i] for i in range(4)]
    return G


def main():
    R = {}
    for name, nb in graphs().items():
        D = graph_metric(nb)
        n = len(D)
        steps = 6 if n <= 5 else 5
        kmax = 3
        mh = magnitude_ranks(D, kmax)
        bS = np.array([np.pad(np.array([b for b in map(sum, resolve(*simple(x, n), D, nb, steps))]),
                              (0, steps), constant_values=0)[:steps] for x in range(n)])
        bI_per = []
        for x in range(n):
            res = [sum(b) for b in resolve(*injective(x, D), D, nb, steps)]
            bI_per.append((res + [0] * steps)[:steps])
        bI = np.array(bI_per)
        # Lambda-Betti numbers of simples: beta^Lambda_0(S_x) = 1, beta^Lambda_n(S_x) = beta_{n-1}(M(d_x + delta_x))
        bL = np.zeros(steps, np.int64)
        bL[0] = n
        for x in range(n):
            alpha = D[x].copy()
            alpha[x] = 1
            res = [sum(b) for b in resolve(*lattice_module(alpha, D), D, nb, steps - 1)]
            bL[1:1 + len(res)] += np.array(res[:steps - 1])
        mhl = [mh[k] for k in range(kmax + 1)]
        R[name] = {"MH": mhl, "beta_Lambda_simple": bL.tolist(),
                   "MH_n_plus_MH_n-1": [mhl[0]] + [mhl[k] + mhl[k - 1] for k in range(1, kmax + 1)], "sum_beta_simple": bS.sum(0).tolist(),
                   "sum_beta_injective": bI.sum(0).tolist(), "beta_injective_x0": bI[0].tolist(),
                   "beta_simple_x0": bS[0].tolist()}
        print(name, json.dumps(R[name]), flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(R, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
