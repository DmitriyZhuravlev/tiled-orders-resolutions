"""Pointwise formula for the top of the first syzygy of an irreducible lattice over the tiled order of a metric.

Setting. d: integer metric on a finite set (shortest-path metric of a weighted graph), Lambda = Lambda(d) the tiled
order, M = M(alpha) an irreducible lattice, i.e. alpha is 1-Lipschitz (alpha_j <= alpha_i + d_ij). Seeds
T = {s : alpha_s < min_{k != s} alpha_k + d_ks}; cones c_s = alpha_s + d(s, .); alpha = min_s c_s
(Zhuravlev-Zhuravlyov 2012, Prop. 1). First kernel K = ker(sum_{s in T} pi^{alpha_s} P_s -> M).

Theorem (proved in the article). With S(x) = {s : c_s(x) = alpha(x)} (the Voronoi owners of x),
W_x = {w in k^T : sum_{s in S(x)} w_s = 0} and, for a neighbour z of x, A_z = {s : z lies on a geodesic s -> x},
    U_z = k^{A_z}                                   if S(z) is not contained in A_z,
    U_z = {w supported on A_z : sum_{S(z)} w = 0}     otherwise,
the multiplicity of the indecomposable projective P_x in the projective cover of K is
    t(x) = dim W_x - dim sum_z U_z,
and beta_1 = sum_x t(x). Only neighbours z matter (images from farther points factor through a neighbour).
Ranks are taken over F_p (p = 5, the residue field of the solver in lattices.py).
"""
from __future__ import annotations

import numpy as np


def rank_mod_p(A, p=5):
    """Rank of an integer matrix over F_p (Gaussian elimination)."""
    A = np.asarray(A)
    if A.size == 0:
        return 0
    M = A.astype(np.int64) % p
    r = 0
    for c in range(M.shape[1]):
        if r >= M.shape[0]:
            break
        piv = np.flatnonzero(M[r:, c])
        if piv.size == 0:
            continue
        i = r + piv[0]
        M[[r, i]] = M[[i, r]]
        M[r] = (M[r] * pow(int(M[r, c]), p - 2, p)) % p
        nz = np.flatnonzero(M[:, c])
        for j in nz:
            if j != r:
                M[j] = (M[j] - M[j, c] * M[r]) % p
        r += 1
    return r


def seeds(alpha, D):
    off = alpha[:, None] + D
    np.fill_diagonal(off, np.iinfo(np.int64).max // 4)
    return np.flatnonzero(alpha < off.min(0))


def first_syzygy_top(alpha, D, nbrs, p=5):
    """Returns (T, t) with T the seeds and t[x] the multiplicity of P_x in the cover of the first kernel."""
    alpha = np.asarray(alpha, np.int64)
    T = seeds(alpha, D)
    k = len(T)
    C = alpha[T][:, None] + D[T]                       # c_s(x), shape (k, n)
    assert (C.min(0) == alpha).all(), "alpha is not the min of its seed cones"
    own = C == alpha[None, :]                          # S(x) membership
    n = len(alpha)
    t = np.zeros(n, int)
    if k <= 1:
        return T, t
    for x in range(n):
        gens = []
        for z in nbrs[x]:
            Az = D[T, z] + D[z, x] == D[T, x]
            if not Az.any():
                continue
            Sz = own[:, z]
            idxA = np.flatnonzero(Az)
            if (Sz & ~Az).any():
                for u in idxA:
                    v = np.zeros(k, np.int64)
                    v[u] = 1
                    gens.append(v)
            else:
                Szi = np.flatnonzero(Sz)
                for u in idxA:
                    if not Sz[u]:
                        v = np.zeros(k, np.int64)
                        v[u] = 1
                        gens.append(v)
                for u in Szi[1:]:
                    v = np.zeros(k, np.int64)
                    v[u], v[Szi[0]] = 1, -1
                    gens.append(v)
        rk = rank_mod_p(np.array(gens), p) if gens else 0
        t[x] = (k - 1) - rk
    return T, t
