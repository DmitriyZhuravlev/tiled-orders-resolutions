"""Minimal resolutions and global dimension of an arbitrary reduced tiled order by iterated initial subspaces.

Same theorem as src/fibers/recursion.py, for a general reduced exponent matrix E (not necessarily a graph metric):
in column y the next kernel is Z_y = {mu in ker G : v(mu_l) >= E[y_l, y]}; the radical contribution of column z is
pi^{E[z, y]} Z_z for every z != y (no neighbour factorisation in general); its leading coefficients survive exactly on
the coordinates l with E[y_l, z] + E[z, y] = E[y_l, y]. pd S_i = 1 + pd(rad P_i); gldim = max_i pd S_i.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from .lattices import P
from .recursion import kernel_basis_rational, lattice_at
from .syzygy import rank_mod_p


def radical_seeds(E, i):
    alpha = (E[i, :] + np.eye(len(E), dtype=np.int64)[i]).astype(np.int64)
    off = alpha[:, None] + E
    np.fill_diagonal(off, np.iinfo(np.int64).max // 4)
    return alpha, [int(j) for j in np.flatnonzero(alpha < off.min(0))]


def step_general(gens, E):
    n = len(E)
    Y = np.array([g[0] for g in gens])
    N = kernel_basis_rational([g[1] for g in gens])
    if not N:
        return np.zeros(n, int), []
    data = {y: lattice_at(N, E[Y, y]) for y in range(n)}
    t = np.zeros(n, int)
    new = []
    for y in range(n):
        rows = []
        for z in range(n):
            if z == y:
                continue
            keep = E[Y, z] + E[z, y] == E[Y, y]
            if keep.any():
                V = data[z][1].copy()
                V[:, ~keep] = 0
                rows.append(V)
        base = np.vstack(rows) if rows else np.zeros((0, len(gens)), np.int64)
        rk = rank_mod_p(base) if len(base) else 0
        basis, lead = data[y]
        t[y] = len(basis) - rk
        cur, cr = base, rk
        for mu, row in zip(basis, lead):
            if sum(1 for g in new if g[0] == y) == t[y]:
                break
            test = np.vstack([cur, row[None, :]]) if len(cur) else row[None, :]
            r2 = rank_mod_p(test)
            if r2 > cr:
                new.append((y, mu))
                cur, cr = test, r2
    return t, new


def pd_rank1(E, alpha, cap=8):
    """Projective dimension of the irreducible lattice M(alpha) (None if > cap) and its Betti numbers."""
    off = alpha[:, None] + E
    np.fill_diagonal(off, np.iinfo(np.int64).max // 4)
    T = np.flatnonzero(alpha < off.min(0))
    gens = [(int(s), [Fraction(P) ** int(alpha[s])]) for s in T]
    betti = [len(gens)]
    for step in range(cap + 1):
        t, gens = step_general(gens, E)
        if not gens:
            return step, betti
        betti.append(int(t.sum()))
    return None, betti


def gldim(E, cap=8):
    out, per = 0, []
    for i in range(len(E)):
        alpha, _ = radical_seeds(E, i)
        pd, _ = pd_rank1(E, alpha, cap=cap - 1)
        per.append(None if pd is None else pd + 1)
        out = None if (pd is None or out is None) else max(out, pd + 1)
    return out, per
