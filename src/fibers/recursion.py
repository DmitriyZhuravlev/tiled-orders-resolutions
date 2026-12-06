"""Minimal projective resolutions over a tiled order by iterated initial subspaces.

Theorem (article, "recursion"). Let Lambda = Lambda(E) be a reduced tiled order whose exponent matrix is a graph
metric d, and let K_i = Omega^i M with minimal generators g_1..g_b at points y_1..y_b, written as vectors in a common
ambient space K^R (the coordinates of the previous projective cover). Then
    K_{i+1} e_y = { mu in K^b :  sum_l mu_l g_l = 0,  v(mu_l) >= d(y_l, y) }  =  Z_y,
and the multiplicity of P_y in the projective cover of K_{i+1} is
    t(y) = dim in_{d(Y, y)}(ker G) - dim sum_{z ~ y} rho_z( in_{d(Y, z)}(ker G) ),
rho_z keeping the coordinates l with d(y_l, z) + d(z, y) = d(y_l, y). Minimal generators of K_{i+1} at y are lifts in
Z_y of a basis of the quotient; they are the generators for the next step.
Start: M = M(alpha) of rank 1, generators = seeds s with vectors [pi^{alpha_s}] in K^1.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import sympy as sp

from .lattices import P, smith, vp
from .syzygy import rank_mod_p


def kernel_basis_rational(Gcols):
    """Right null space of the R x b matrix whose columns are the vectors in Gcols."""
    b = len(Gcols)
    R = len(Gcols[0]) if b else 0
    M = sp.Matrix(R, b, lambda i, j: sp.Rational(Gcols[j][i].numerator, Gcols[j][i].denominator))
    return [[Fraction(int(c.p), int(c.q)) for c in v] for v in M.nullspace()]


def lattice_at(N, m):
    """O-basis of Z = {mu in span(N) : v(mu_l) >= m_l} and the leading-coefficient vectors (mod p) of its basis."""
    b, r = len(N[0]), len(N)          # N: list of r basis vectors of length b
    A = [[N[i][l] / Fraction(P) ** int(m[l]) for i in range(r)] for l in range(b)]
    U, S, W = smith(A)
    basis, lead = [], []
    for i in range(r):
        e = vp(S[i][i])
        y = [Fraction(P) ** (-e) * W[a][i] for a in range(r)]
        mu = [sum((N[a][l] * y[a] for a in range(r)), Fraction(0)) for l in range(b)]
        basis.append(mu)
        row = []
        for l in range(b):
            x = mu[l] / Fraction(P) ** int(m[l])
            row.append(0 if x == 0 else (x.numerator * pow(x.denominator, -1, P)) % P)
        lead.append(row)
    return basis, np.array(lead, np.int64)


def step(gens, D, nbrs):
    """gens: list of (point, vector in K^R). Returns (t per point, generators of the next kernel)."""
    n = len(D)
    Y = np.array([g[0] for g in gens])
    N = kernel_basis_rational([g[1] for g in gens])
    if not N:
        return np.zeros(n, int), []
    data = {y: lattice_at(N, D[Y, y]) for y in range(n)}
    t = np.zeros(n, int)
    new = []
    for y in range(n):
        rows = []
        for z in nbrs[y]:
            keep = D[Y, z] + D[z, y] == D[Y, y]
            if keep.any():
                V = data[z][1].copy()
                V[:, ~keep] = 0
                rows.append(V)
        base = np.vstack(rows) if rows else np.zeros((0, len(gens)), np.int64)
        rk = rank_mod_p(base) if len(base) else 0
        basis, lead = data[y]
        t[y] = len(basis) - rk
        cur = base
        for mu, row in zip(basis, lead):          # greedy: lifts whose leading vectors extend the span
            test = np.vstack([cur, row[None, :]]) if len(cur) else row[None, :]
            if rank_mod_p(test) > (rank_mod_p(cur) if len(cur) else 0):
                new.append((y, mu))
                cur = test
            if len([1 for g in new if g[0] == y]) == t[y]:
                break
    return t, new


def resolution_betti(alpha, D, nbrs, steps=3):
    off = alpha[:, None] + D
    np.fill_diagonal(off, np.iinfo(np.int64).max // 4)
    T = np.flatnonzero(alpha < off.min(0))
    gens = [(int(s), [Fraction(P) ** int(alpha[s])]) for s in T]
    betti = [len(gens)]
    for _ in range(steps):
        t, gens = step(gens, D, nbrs)
        betti.append(int(t.sum()))
        if not gens:
            break
    return betti
