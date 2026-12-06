"""Tiled orders of finite metric spaces (Kirichenko-Zhuravlev exponent matrices).

An exponent matrix E (E_ii = 0, E_ij + E_jk >= E_ik) is the same as an integer quasi-semimetric
(Jategaonkar; Dokuchaev-Mandel-Plakhotnyk). The tiled order is Lambda(E) = {(a_ij): a_ij in pi^{E_ij} O}.
A graph metric gives the tiled order Lambda_G of Chan-Xing (2026).
  Gorenstein (Kirichenko; Iyama-Liu Sec. 2.3): there is a permutation sigma with
      E_ij + E_{j sigma(i)} = E_{i sigma(i)}  for all i, j.
  Quiver of a reduced exponent matrix (Kirichenko): with E^ = E + I (exponents of the radical),
      [Q]_ij = (E^ (min,+) E^)_ij - E^_ij,
  the number of arrows i -> j (the multiplicity of e_i (R/R^2) e_j).
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


def is_exponent_matrix(E) -> bool:
    E = np.asarray(E)
    return bool((np.diag(E) == 0).all() and (E[:, :, None] + E[None, :, :] >= E[:, None, :]).all())


def is_reduced(E) -> bool:
    E = np.asarray(E)
    off = ~np.eye(len(E), dtype=bool)
    return bool((E + E.T)[off].min() > 0) if len(E) > 1 else True


def gorenstein_candidates(E):
    """C_i = {k : E_ij + E_jk = E_ik for every j}."""
    E = np.asarray(E)
    ok = (E[:, :, None] + E[None, :, :] == E[:, None, :])     # [i, j, k]: E_ij + E_jk == E_ik
    return [np.flatnonzero(ok[i].all(axis=0)) for i in range(len(E))]


def gorenstein_permutation(E):
    """Kirichenko's permutation sigma, or None if the exponent matrix is not Gorenstein."""
    C = gorenstein_candidates(E)
    n = len(C)
    if any(len(c) == 0 for c in C):
        return None
    rows = np.concatenate([[i] * len(c) for i, c in enumerate(C)])
    cols = np.concatenate(C)
    M = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    m = maximum_bipartite_matching(M, perm_type="column")
    return None if (m < 0).any() else [int(x) for x in m]


def quiver(E):
    """Adjacency matrix of the quiver of the reduced exponent matrix E."""
    E = np.asarray(E)
    Eh = E + np.eye(len(E), dtype=E.dtype)
    T = (Eh[:, :, None] + Eh[None, :, :]).min(axis=1)
    return T - Eh


def is_multiple_of_doubly_stochastic(Q) -> bool:
    r, c = Q.sum(1), Q.sum(0)
    return bool((r == r[0]).all() and (c == r[0]).all())
