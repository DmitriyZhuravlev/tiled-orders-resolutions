"""Minimal projective resolutions of lattices over a reduced tiled order, and its global dimension.

O = Z_(p) (localised integers; the residue field is F_p), K = Q. For a reduced exponent matrix E the tiled order is
Lambda = (p^{e_jk} O)_{jk} and its Jacobson radical is (p^{e_jk + delta_jk} O). A right Lambda-lattice of rank r is
a family M = (L_1, ..., L_n) of full O-lattices L_j in K^r with p^{e_jk} L_j <= L_k (M e_j = L_j). Projective
indecomposables: P_i = (p^{e_ik} O)_k (rank 1). Simple S_i = P_i / rad P_i, so pd S_i = 1 + pd(rad P_i).
gldim Lambda = max_i pd S_i (a semiperfect noetherian ring). Resolutions are computed up to a depth cap; "None"
means the cap was reached (pd > cap).
Lattices are stored as row-basis matrices of Fractions. All valuations are p-adic.
"""
from __future__ import annotations

from fractions import Fraction

import sympy as sp

P = 5


def vp(x, p: int = P):
    """p-adic valuation of a rational number (inf for 0)."""
    if x == 0:
        return float("inf")
    x = Fraction(x)
    num, den, e = x.numerator, x.denominator, 0
    while num % p == 0:
        num //= p
        e += 1
    while den % p == 0:
        den //= p
        e -= 1
    return e


def smith(A):
    """p-adic Smith form: returns (U, S, W) with U A W = S diagonal, U, W invertible over Z_(p), entries of S
    powers of p (times units) on the diagonal. A: list of lists of Fractions (m x n)."""
    m, n = len(A), len(A[0]) if A else 0
    S = [[Fraction(x) for x in row] for row in A]
    U = [[Fraction(int(i == j)) for j in range(m)] for i in range(m)]
    W = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    for t in range(min(m, n)):
        best, bi, bj = float("inf"), -1, -1
        for i in range(t, m):
            for j in range(t, n):
                v = vp(S[i][j])
                if v < best:
                    best, bi, bj = v, i, j
        if best == float("inf"):
            break
        S[t], S[bi] = S[bi], S[t]
        U[t], U[bi] = U[bi], U[t]
        for row in S:
            row[t], row[bj] = row[bj], row[t]
        for row in W:
            row[t], row[bj] = row[bj], row[t]
        piv = S[t][t]
        for i in range(t + 1, m):           # row elimination (ratio has valuation >= 0)
            f = S[i][t] / piv
            if f:
                S[i] = [a - f * b for a, b in zip(S[i], S[t])]
                U[i] = [a - f * b for a, b in zip(U[i], U[t])]
        for j in range(t + 1, n):           # column elimination
            f = S[t][j] / piv
            if f:
                for row in S:
                    row[j] -= f * row[t]
                for row in W:
                    row[j] -= f * row[t]
    return U, S, W


def lattice_basis(gens, r):
    """O-basis (r rows) of the full-rank lattice spanned by the rows `gens` (each of length r)."""
    U, S, W = smith(gens)
    # gens = U^-1 S W^-1 -> row space = row space of S W^-1; with Winv rows
    Winv = [list(row) for row in sp.Matrix(W).inv().tolist()]
    out = []
    for i in range(r):
        d = S[i][i]
        if d == 0:
            raise ValueError("lattice is not of full rank")
        e = vp(d)
        out.append([Fraction(P) ** e * Fraction(x) for x in Winv[i]])
    return out


def mat_mul(A, B):
    return [[sum((a * b for a, b in zip(row, col)), Fraction(0)) for col in zip(*B)] for row in A]


def det_v(B):
    return vp(Fraction(sp.Matrix(B).det()))


class Lattice:
    def __init__(self, L):
        self.L = L                              # list over j of r x r row-basis matrices
        self.r = len(L[0]) if L and L[0] else 0


def projective(E, i):
    n = len(E)
    return Lattice([[[Fraction(P) ** E[i][k]]] for k in range(n)])


def radical(E, M):
    n, r = len(E), M.r
    out = []
    for j in range(n):
        gens = []
        for k in range(n):
            s = Fraction(P) ** (E[k][j] + (1 if k == j else 0))
            gens += [[s * x for x in row] for row in M.L[k]]
        out.append(lattice_basis(gens, r))
    return Lattice(out)


def cover_and_kernel(E, M):
    """Projective cover of M and its kernel: returns (multiplicities t_j, kernel Lattice or None if zero)."""
    n, r = len(E), M.r
    rad = radical(E, M)
    lifts = []                                   # (j, vector)
    for j in range(n):
        B = M.L[j]
        X = mat_mul(rad.L[j], [list(map(Fraction, row)) for row in sp.Matrix(B).inv().tolist()])
        U, S, W = smith(X)                      # rad = U^-1 S W^-1 B  -> new basis W^-1 B of L_j
        Winv = [list(map(Fraction, row)) for row in sp.Matrix(W).inv().tolist()]
        Bn = mat_mul(Winv, B)
        for i in range(r):
            if vp(S[i][i]) >= 1:
                lifts.append((j, Bn[i]))
    m = len(lifts)
    if m == r:
        return [sum(1 for j2, _ in lifts if j2 == j) for j in range(n)], None
    V = sp.Matrix([[v[a] for _, v in lifts] for a in range(r)])          # r x m
    Nsp = V.nullspace()
    N = [[Fraction(x) for x in col] for col in sp.Matrix.hstack(*Nsp).tolist()]  # m x R'
    Rp = m - r
    L2 = []
    for k in range(n):
        # c_s in p^{e_{j(s) k}} O  <=>  p^{-e} (N y)_s in O
        A = [[Fraction(P) ** (-E[j][k]) * x for x in N[s]] for s, (j, _) in enumerate(lifts)]
        U, S, W = smith(A)                      # U A W = S; A y in O^m <=> z = W^-1 y, s_i z_i in O
        cols = []
        for i in range(Rp):
            e = vp(S[i][i])
            cols.append([Fraction(P) ** (-e) * W[a][i] for a in range(Rp)])
        L2.append(cols)                         # rows = basis vectors y (as row vectors)
    return [sum(1 for j2, _ in lifts if j2 == j) for j in range(n)], Lattice(L2)


def pd_lattice(E, M, cap=8, max_rank=40):
    """Projective dimension of M (None if > cap or the rank exceeds max_rank), and the ranks along the way."""
    ranks = []
    for step in range(cap + 1):
        _, K = cover_and_kernel(E, M)
        if K is None:
            return step, ranks
        ranks.append(K.r)
        if K.r > max_rank:
            return None, ranks
        M = K
    return None, ranks


def gldim(E, cap=8, max_rank=40):
    """Global dimension of the reduced tiled order with exponent matrix E (None if some pd S_i > cap)."""
    out, info = 0, []
    for i in range(len(E)):
        radP = radical(E, projective(E, i))
        pd, ranks = pd_lattice(E, radP, cap=cap - 1, max_rank=max_rank)
        info.append((None if pd is None else pd + 1, ranks))
        if pd is None:
            out = None
        elif out is not None:
            out = max(out, pd + 1)
    return out, info
