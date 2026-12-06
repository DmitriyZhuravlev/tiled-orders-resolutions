"""Second Zhuravlev kernel via initial subspaces of a valuated graphic matroid (generic fields).

By the entry-point theorem the first kernel K_1 of a generic field has minimal generators
    g_j = pi^{h_j} (e_{u_j} - e_{o_j}),   h_j = c_{u_j}(x_j),  o_j = owner(x_j),
one for every label (x_j, u_j). They are the edges of the generator graph on the seeds (o_j -- u_j), with signed
incidence matrix B (T x G). In column y the second kernel K_2 is
    K_2 e_y  ~  Z_y = {nu in ker_K B : v(nu_j) >= m_j(y)},   m_j(y) = h_j + d(x_j, y),
and, exactly as in the pointwise theorem for K_1 (whose space is the hyperplane sum = 0),
    t_2(y) = dim in_{m(y)}(ker B) - dim sum_{z ~ y} rho_z( in_{m(z)}(ker B) ),
where in_m is the space of leading coefficients (an initial subspace of the valuated matroid of ker B) and rho_z
keeps the coordinates j with d(x_j, z) + d(z, y) = d(x_j, y). beta_2 = sum_y t_2(y).
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import sympy as sp

from .lattices import P, smith, vp
from .syzygy import rank_mod_p


def leading_mod_p(x, level, p=P):
    """Residue of x / p^level modulo p (x has valuation >= level)."""
    if x == 0:
        return 0
    y = Fraction(x) / Fraction(p) ** level
    if y.denominator % p == 0:
        raise ValueError("valuation below level")
    return (y.numerator * pow(y.denominator, -1, p)) % p


def generators_first_kernel(alpha, D, nbrs):
    """Labels (x, u, o, h) of the minimal generators of K_1 for a generic (tie-free) field."""
    off = alpha[:, None] + D
    np.fill_diagonal(off, np.iinfo(np.int64).max // 4)
    T = np.flatnonzero(alpha < off.min(0))
    C = alpha[T][:, None] + D[T]
    own = C.argmin(0)
    assert ((C == alpha[None, :]).sum(0) == 1).all(), "field is not generic"
    gens = []
    k = len(T)
    for x in range(len(alpha)):
        lab = np.ones(k, bool)
        lab[own[x]] = False
        for z in nbrs[x]:
            pred = C[:, z] + D[z, x] == C[:, x]
            lab &= ~pred | (own[z] == np.arange(k))
        for u in np.flatnonzero(lab):
            gens.append((x, int(u), int(own[x]), int(C[u, x])))
    return T, gens


def initial_space(N, m):
    """Leading-coefficient space (rows over F_p) of {nu in span(N) : v(nu_j) >= m_j}; N: G x r rational basis."""
    G, r = len(N), len(N[0])
    A = [[Fraction(N[j][i]) / Fraction(P) ** int(m[j]) for i in range(r)] for j in range(G)]
    U, S, W = smith(A)
    vecs = []
    for i in range(r):
        e = vp(S[i][i])
        y = [Fraction(P) ** (-e) * W[a][i] for a in range(r)]
        nu = [sum((Fraction(N[j][a]) * y[a] for a in range(r)), Fraction(0)) for j in range(G)]
        vecs.append([leading_mod_p(nu[j], int(m[j])) for j in range(G)])
    return np.array(vecs, np.int64)


def second_syzygy_top(alpha, D, nbrs):
    alpha = np.asarray(alpha, np.int64)
    T, gens = generators_first_kernel(alpha, D, nbrs)
    k, G = len(T), len(gens)
    if G == 0:
        return T, gens, np.zeros(len(alpha), int)
    B = sp.zeros(k, G)
    for j, (x, u, o, h) in enumerate(gens):
        B[u, j] += 1
        B[o, j] -= 1
    ns = B.nullspace()
    if not ns:
        return T, gens, np.zeros(len(alpha), int)
    N = [[Fraction(int(c.p), int(c.q)) for c in row] for row in sp.Matrix.hstack(*ns).tolist()]   # G x r
    r = len(N[0])
    X = np.array([g[0] for g in gens])
    H = np.array([g[3] for g in gens])
    n = len(alpha)
    init = {}
    for y in range(n):
        init[y] = initial_space(N, H + D[X, y])
    t2 = np.zeros(n, int)
    for y in range(n):
        rows = []
        for z in nbrs[y]:
            keep = D[X, z] + D[z, y] == D[X, y]
            if keep.any():
                V = init[z].copy()
                V[:, ~keep] = 0
                rows.append(V)
        rk = rank_mod_p(np.vstack(rows)) if rows else 0
        t2[y] = r - rk
    return T, gens, t2
