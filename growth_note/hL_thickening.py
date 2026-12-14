"""The pi-adic thickenings A_m = Lambda / pi^m Lambda of the tiled order
Lambda(d) of an integer metric carry homological information that A_1 = Sigma_d (the distance algebra) does not, in
particular about near-geodesic triples (Delta(i, j, k) = d(i,j) + d(j,k) - d(i,k) small but positive).

What we expect instead (Shamash 1969 / Eisenbud 1980 for the central non-zero-divisor x = pi^m of Lambda):
  (S) m >= 2, N an A_m-module killed by pi (e.g. a simple module S_x): the minimal graded A_m-resolution is the
      Shamash resolution built from the minimal Lambda-resolution F, with terms F_p + F_{p-2}(-m) + F_{p-4}(-2m) + ...
      i.e.  P^{A_m}_N(t, q) = P^Lambda_N(t, q) / (1 - t^2 q^m).
      (Proof sketch: a system of higher homotopies {s_j} for pi on F scaled to {pi^{(m-1)j} s_j} is one for pi^m; for
      m >= 2 all its maps j >= 1 have entries in pi^{m-1} Lambda, inside the radical, so the Shamash complex is minimal.)
  (L) M a Lambda-lattice: beta^{A_m}(M / pi^m M) = beta^Lambda(M) for every m >= 1 (reduce a Lambda-resolution mod pi^m).
So every Tor^{A_m}(S_x, S_y), for every m, is a function of the Lambda-Betti numbers, which (Prop. 3.4 of the journal
paper, via rad P_x = M(d(x, .) + delta_x)) are Betti numbers over Sigma_d. No new invariant would come from m > 1.

This script computes minimal graded resolutions over A_m directly (exact linear algebra over F_32003; A_m is a
monomial algebra with basis pi^t b_ij, t < m, degree d(i,j) + t, and pi^s b_ij * pi^t b_jk = pi^(s+t+Delta) b_ik) and
compares them with (S) and (L), using the independent Lambda-resolution code hG2_graded / hK_weighting.betti.
Tiny exact linear algebra: CPU only (a GPU gives nothing here).

    python3 growth_note/hL_thickening.py -> growth_note/runs/hL.json
"""
import json
import os
import sys
from collections import Counter, defaultdict

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hG2_graded import random_integer_metric  # noqa: E402
from hK_weighting import betti as lambda_betti  # noqa: E402

P = 32003
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "hL.json")


# ------------------------------------------------------------------------------------------- linear algebra mod P
def left_kernel(M):
    """Rows spanning {v : v M = 0 mod P}."""
    r, c = M.shape
    if r == 0:
        return np.zeros((0, 0), np.int64)
    A = np.hstack([M % P, np.eye(r, dtype=np.int64)])
    row = 0
    for col in range(c):
        if row == r:
            break
        nz = np.nonzero(A[row:, col])[0]
        if len(nz) == 0:
            continue
        k = row + nz[0]
        A[[row, k]] = A[[k, row]]
        A[row] = A[row] * pow(int(A[row, col]), P - 2, P) % P
        oth = np.nonzero(A[:, col])[0]
        oth = oth[oth != row]
        if len(oth):
            A[oth] = (A[oth] - np.outer(A[oth, col], A[row])) % P
        row += 1
    return A[row:, c:] % P


class Span:
    """Incremental echelon form; add(v) returns True if v was independent of the rows added so far."""

    def __init__(self):
        self.piv = []          # sorted pivot columns
        self.rows = {}

    def add(self, v):
        v = np.asarray(v, np.int64) % P
        for c in self.piv:
            if v[c]:
                v = (v - v[c] * self.rows[c]) % P
        nz = np.nonzero(v)[0]
        if len(nz) == 0:
            return False
        c = int(nz[0])
        self.rows[c] = v * pow(int(v[c]), P - 2, P) % P
        self.piv = sorted(self.piv + [c])
        return True


# ------------------------------------------------------------------------------------------- modules over A_m
class Free:
    """Free graded right A_m-module on generators (vertex x_g, degree sigma_g); basis pi^s b_{x_g j}, s < m."""

    def __init__(self, gens, D, m):
        self.gens, self.D, self.m = gens, D, m
        self.blocks = defaultdict(list)
        for g, (x, sg) in enumerate(gens):
            for j in range(len(D)):
                for s in range(m):
                    self.blocks[(sg + int(D[x, j]) + s, j)].append((g, s))
        self.index = {k: {lab: a for a, lab in enumerate(v)} for k, v in self.blocks.items()}

    def mult(self, key, vec, j, t):
        """vec (block key = (degree, i)) times pi^t b_ij; returns (new key, vector) or None."""
        d, i = key
        D = self.D
        k2 = (d + int(D[i, j]) + t, j)
        if k2 not in self.blocks:
            return None
        out = np.zeros(len(self.blocks[k2]), np.int64)
        idx = self.index[k2]
        hit = False
        for a in np.nonzero(vec)[0]:
            g, s = self.blocks[key][a]
            x = self.gens[g][0]
            s2 = s + t + int(D[x, i] + D[i, j] - D[x, j])
            if s2 < self.m:
                out[idx[(g, s2)]] = (out[idx[(g, s2)]] + vec[a]) % P
                hit = True
        return (k2, out) if hit else None


class Simple:
    def __init__(self, x):
        self.blocks = {(0, x): [0]}

    def mult(self, key, vec, j, t):
        return (key, vec) if (t == 0 and key[1] == j) else None


class LatticeMod:
    """M(alpha) / pi^m M(alpha): basis pi^(alpha_j + t) e_j, t < m, degree alpha_j + t."""

    def __init__(self, alpha, D, m):
        self.alpha, self.D, self.m = alpha, D, m
        self.blocks = {(int(alpha[j]) + t, j): [(j, t)] for j in range(len(D)) for t in range(m)}

    def mult(self, key, vec, j, t):
        d, i = key
        s = d - int(self.alpha[i])
        t2 = s + t + int(self.alpha[i] + self.D[i, j] - self.alpha[j])
        if t2 >= self.m or not vec.any():
            return None
        return (int(self.alpha[j]) + t2, j), vec.copy()


def min_gens(T, K, D, m):
    """Minimal homogeneous generators of the submodule of T with graded pieces K[(degree, j)] (rows)."""
    gens = []
    for key in sorted(K, key=lambda k: (k[0], k[1])):
        d, j = key
        if len(K[key]) == 0:
            continue
        S = Span()
        for (i, d0, v) in gens:
            t = d - d0 - int(D[i, j])
            if d0 < d and 0 <= t < m:
                r = T.mult((d0, i), v, j, t)
                if r is not None and r[0] == key:
                    S.add(r[1])
        for row in K[key]:
            if S.add(row):
                gens.append((j, d, row))
    return gens


def resolve(T, gens, D, m, steps):
    """Graded Betti numbers beta_0..beta_steps of the module generated by gens (vertex, degree, vector) in T."""
    out = [dict(Counter(d for _, d, _ in gens))]
    for _ in range(steps):
        F = Free([(x, d) for x, d, _ in gens], D, m)
        K = {}
        for key, labels in F.blocks.items():
            d, j = key
            dimT = len(T.blocks.get(key, []))
            if dimT == 0:
                K[key] = np.eye(len(labels), dtype=np.int64)
                continue
            M = np.zeros((len(labels), dimT), np.int64)
            for a, (g, s) in enumerate(labels):
                x, dg, v = gens[g]
                r = T.mult((dg, x), v, j, s)
                if r is not None:
                    M[a] = r[1]
            K[key] = left_kernel(M)
        gens = min_gens(F, K, D, m)
        out.append(dict(Counter(d for _, d, _ in gens)))
        T = F
    return out


def betti_simple(D, x, m, steps):
    return resolve(Simple(x), [(x, 0, np.array([1], np.int64))], D, m, steps)


def betti_lattice(D, alpha, m, steps):
    T = LatticeMod(alpha, D, m)
    K = {k: np.eye(1, dtype=np.int64) for k in T.blocks}
    return resolve(T, min_gens(T, K, D, m), D, m, steps)


# ------------------------------------------------------------------------------------------- predictions
def lambda_simple(D, x, steps):
    """beta^Lambda_p(S_x): 1 in degree 0, then the Betti numbers of rad P_x = M(d(x, .) + delta_x)."""
    a = np.array(D[x], np.int64)
    a[x] = 1
    return [{0: 1}] + lambda_betti(a, D, steps)


def shamash(bl, m, steps):
    out = []
    for p in range(steps + 1):
        c = Counter()
        for j in range(p // 2 + 1):
            for d, v in bl[p - 2 * j].items():
                c[d + j * m] += v
        out.append(dict(c))
    return out


def norm(b):
    return [{int(k): int(v) for k, v in sorted(r.items()) if v} for r in b]


def tot(b):
    return [sum(r.values()) for r in b]


def metric(name):
    if name == "line (100,100,200)":
        return np.array([[0, 100, 200], [100, 0, 100], [200, 100, 0]])
    if name == "slight bend (100,104,202)":
        return np.array([[0, 100, 202], [100, 0, 104], [202, 104, 0]])
    if name == "right angle (100,100,142)":
        return np.array([[0, 100, 142], [100, 0, 100], [142, 100, 0]])
    if name.startswith("C") and name[1:].isdigit():
        return np.array(nx.floyd_warshall_numpy(nx.cycle_graph(int(name[1:]))), np.int64)
    if name == "K23":
        return np.array(nx.floyd_warshall_numpy(nx.complete_bipartite_graph(2, 3)), np.int64)
    if name == "P4":
        return np.array(nx.floyd_warshall_numpy(nx.path_graph(4)), np.int64)
    if name == "random metric n=5":
        return np.asarray(random_integer_metric(5, 3), np.int64)
    if name == "plane points n=5, eps=0.05":
        pts = np.random.default_rng(4).random((5, 2))
        return np.ceil(np.linalg.norm(pts[:, None] - pts[None], axis=2) / 0.05).astype(np.int64)
    raise ValueError(name)


def main():
    cases = [("line (100,100,200)", 6), ("slight bend (100,104,202)", 6), ("right angle (100,100,142)", 6),
             ("P4", 6), ("C4", 6), ("C5", 6), ("C6", 5), ("K23", 5), ("random metric n=5", 5),
             ("plane points n=5, eps=0.05", 5)]
    MS = (1, 2, 3, 5)
    rec, ok_all = [], True
    for name, steps in cases:
        D = metric(name)
        n = len(D)
        r = {"metric": name, "D": D.tolist(), "simple": {}, "lattice": {}}
        for x in range(n):
            bl = norm(lambda_simple(D, x, steps))
            row = {"Lambda": tot(bl)}
            for m in MS:
                b = norm(betti_simple(D, x, m, steps))
                row[f"A{m}"] = tot(b)
                if m >= 2:
                    good = b == norm(shamash(bl, m, steps))
                    row[f"A{m}_matches_shamash_graded"] = good
                    ok_all &= good
            r["simple"][x] = row
        two = np.minimum(np.asarray(D[0], np.int64), np.asarray(D[n // 2], np.int64) + 1)
        for lab, alpha in (("M(0)", np.zeros(n, np.int64)), ("two seeds", two - two.min())):
            bl = norm(lambda_betti(alpha, D, steps + 1))
            bl += [{}] * (steps + 1 - len(bl))        # the Lambda code stops early when the lattice is projective
            row = {"Lambda": tot(bl)}
            for m in MS:
                b = norm(betti_lattice(D, alpha, m, steps))
                row[f"A{m}"] = tot(b)
                good = b == bl
                row[f"A{m}_equals_Lambda_graded"] = good
                ok_all &= good
            r["lattice"][lab] = row
        rec.append(r)
        s0 = r["simple"][0]
        print(f"{name:28s} S_0: Lambda {s0['Lambda']}  A1 {s0['A1']}  A2 {s0['A2']}  A5 {s0['A5']}  "
              f"shamash ok {all(v for x in r['simple'].values() for k, v in x.items() if 'match' in k)}  "
              f"lattices ok {all(v for x in r['lattice'].values() for k, v in x.items() if 'equals' in k)}",
              flush=True)
    print("ALL PREDICTIONS HOLD:", ok_all)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"all_hold": ok_all, "cases": rec}, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
