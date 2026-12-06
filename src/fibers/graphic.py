"""Combinatorial initial spaces of a valuated graphic matroid and a p-adic-free formula for beta_2.

For a directed graph (edge j = a_j -> b_j, incidence +1 at b_j, -1 at a_j) with integer weights w, the lattice
{nu in cycle space (x) K : v(nu_j) >= w_j} has leading-coefficient space
    in_w(Z) = (+)_{levels l}  Z( G_{<= l} / G_{< l} ) restricted to the edges of weight l :
a cycle C contributes pi^{max_C w} chi_C, whose leading coefficients live on its maximal-weight edges, i.e. on a cycle
of level-l edges after contracting all lighter edges. Process levels in increasing order with a union-find.
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np

from .syzygy import rank_mod_p


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[a] = b


def graphic_initial_space(n_vertices, edges, w):
    """Rows: a basis of in_w(cycle space) (signed fundamental cycles of each level after contraction)."""
    G = len(edges)
    rows = []
    uf = UF(n_vertices)
    for lvl in sorted(set(int(x) for x in w)):
        J = [j for j in range(G) if int(w[j]) == lvl]
        adj = defaultdict(list)                 # rep -> [(rep2, j, sign)]  sign +1 if a->b traversal
        loops = []
        for j in J:
            ra, rb = uf.find(edges[j][0]), uf.find(edges[j][1])
            if ra == rb:
                loops.append(j)
            else:
                adj[ra].append((rb, j, +1))
                adj[rb].append((ra, j, -1))
        for j in loops:
            v = np.zeros(G, np.int64)
            v[j] = 1
            rows.append(v)
        parent = {}                              # rep -> (parent rep, edge j, sign of traversal parent->child)
        tree = set()
        for r0 in list(adj):
            if r0 in parent:
                continue
            parent[r0] = None
            q = deque([r0])
            while q:
                r = q.popleft()
                for r2, j, s in adj[r]:
                    if r2 not in parent:
                        parent[r2] = (r, j, s)
                        tree.add(j)
                        q.append(r2)

        def path_to_root(r):
            out = []
            while parent[r] is not None:
                pr, j, s = parent[r]
                out.append((r, pr, j, s))
                r = pr
            return out

        for j in J:
            if j in tree or j in loops:
                continue
            a, b = uf.find(edges[j][0]), uf.find(edges[j][1])
            v = np.zeros(G, np.int64)
            v[j] = 1                             # traverse a -> b along the edge, then return b -> ... -> a
            pb, pa = path_to_root(b), path_to_root(a)
            # b -> root: each step child->parent traverses the edge against its parent->child sign
            for child, par, jj, s in pb:
                v[jj] += -s
            for child, par, jj, s in pa:          # root -> a: parent->child direction
                v[jj] += s
            rows.append(v)                        # common part above the LCA cancels automatically
        for j in J:
            uf.union(edges[j][0], edges[j][1])
    return np.array(rows, np.int64).reshape(-1, G)


def second_syzygy_top_combinatorial(alpha, D, nbrs, gens, k):
    """t_2(y) from the generators (x, u, o, h) of K_1: in-spaces computed combinatorially (no p-adic arithmetic)."""
    X = np.array([g[0] for g in gens])
    H = np.array([g[3] for g in gens])
    edges = [(g[2], g[1]) for g in gens]         # o -> u (column e_u - e_o)
    n = len(alpha)
    init = {y: graphic_initial_space(k, edges, H + D[X, y]) for y in range(n)}
    r = init[0].shape[0]
    t2 = np.zeros(n, int)
    for y in range(n):
        rows = []
        for z in nbrs[y]:
            keep = D[X, z] + D[z, y] == D[X, y]
            if keep.any():
                V = init[z].copy()
                V[:, ~keep] = 0
                rows.append(V)
        t2[y] = r - (rank_mod_p(np.vstack(rows)) if rows else 0)
    return t2
