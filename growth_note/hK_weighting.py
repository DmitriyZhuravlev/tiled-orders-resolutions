"""The graded Euler characteristic of the minimal resolution of an irreducible lattice
M(alpha) over Lambda(d) is a magnitude weighting,

    E_alpha(q) := sum_{n,l} (-1)^n beta_{n,l}(M(alpha)) q^l = sum_j q^{alpha_j} w_j(q),   w = Z(q)^{-1} 1,

with Z(q)_{xy} = q^{d(x,y)} the similarity matrix of magnitude (Hilbert-series argument: P_x(l) has Hilbert series
q^l Z_{x.}/(1-q), M(alpha) has q^alpha/(1-q)). Consequences to test:
  K1  the identity, coefficient by coefficient (exact over Z), on graph metrics and general integer metrics;
  K2  a pole p of E_alpha with |p| < 1 forces exponential growth: generators of Omega^n sit in degrees
      [n + min alpha, D n + max alpha], so some beta_n >= |p|^{-n} / poly(n);
  K3  converse: if no weighting w_x has a pole in the open unit disk, are all Betti numbers subexponential?
      (even cycles, cube, trees, grid) - this decides Conjectures 8.6 / 8.7 of the paper in the computed range;
  K4  for vertex-transitive graphs w_x = 1 / s(q), s(q) = sum_r |S_r| q^r (sphere sizes): odd cycles always have a
      root of s in the unit disk, even cycles never.

    python3 growth_note/hK_weighting.py -> growth_note/runs/hK.json
"""
import json
import os
import sys
import time

import numpy as np
import sympy as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from betti import graph_metric  # noqa: E402
from hG2_graded import lattice_start, metric_neighbours, random_integer_metric, resolve_graded  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "hK.json")
q = sp.symbols("q")


def weighting_series(D, L):
    n = len(D)
    W = [[0] * (L + 1) for _ in range(n)]
    for l in range(L + 1):
        for x in range(n):
            tot = sum(W[y][l - int(D[x][y])] for y in range(n) if y != x and int(D[x][y]) <= l)
            W[x][l] = (1 if l == 0 else 0) - tot
    return W


def euler_series(alpha, D, L):
    W = weighting_series(D, L)
    e = [0] * (L + 1)
    for j, a in enumerate(alpha):
        for l in range(L + 1 - int(a)):
            e[l + int(a)] += W[j][l]
    return e


def poles(expr):
    """poles of a rational function of q: roots of the irreducible factors of the reduced denominator."""
    num, den = sp.fraction(sp.cancel(sp.together(expr)))
    out = []
    for f, _ in sp.factor_list(sp.Poly(den, q))[1]:
        c = [float(a) for a in sp.Poly(f, q).all_coeffs()]
        if len(c) > 1:
            out.extend(complex(r) for r in np.roots(c))
    return out


def weightings(D):
    n = len(D)
    Z = sp.Matrix(n, n, lambda i, j: q ** int(D[i][j]))
    return list(Z.LUsolve(sp.ones(n, 1)))


def betti(alpha, D, steps):
    nb = metric_neighbours(D)
    res = resolve_graded(*lattice_start(np.asarray(alpha, np.int64), D), D, nb, steps)
    return [{int(a): int(b) for a, b in r.items()} for r in res]


def graphs():
    cyc = lambda L: [[(i - 1) % L, (i + 1) % L] for i in range(L)]
    G = {f"C{L}": cyc(L) for L in (3, 4, 5, 6, 7, 8, 9)}
    G["K4"] = [[j for j in range(4) if j != i] for i in range(4)]
    G["K23"] = [[2, 3, 4], [2, 3, 4], [0, 1], [0, 1], [0, 1]]
    G["K24"] = [[2, 3, 4, 5], [2, 3, 4, 5], [0, 1], [0, 1], [0, 1], [0, 1]]
    G["K33"] = [[3, 4, 5], [3, 4, 5], [3, 4, 5], [0, 1, 2], [0, 1, 2], [0, 1, 2]]
    G["theta223"] = [[2, 3, 4], [2, 3, 5], [0, 1], [0, 1], [0, 5], [4, 1]]  # cycles of lengths 4, 5, 5
    G["bowtie"] = [[1, 2, 3, 4], [0, 2], [0, 1], [0, 4], [0, 3]]
    G["C4pendant"] = [[1, 3, 4], [0, 2], [1, 3], [0, 2], [0]]
    G["C6chord"] = [[1, 5, 3], [0, 2], [1, 3], [2, 4, 0], [3, 5], [4, 0]]
    G["cube"] = [[x ^ (1 << b) for b in range(3)] for x in range(8)]
    G["tree7"] = [[1], [0, 2, 4], [1, 3], [2], [1, 5, 6], [4], [4]]
    return G


def lattices(D):
    n = len(D)
    L = {"M0": [0] * n}
    for x in sorted({0, n // 2}):
        a = D[x].copy()
        a[x] = 1
        L[f"radP{x}"] = a.tolist()
    nb = metric_neighbours(D)
    u, v = 0, nb[0][0]
    L["two_adj"] = np.minimum(D[u], D[v]).tolist()
    far = [y for y in range(n) if D[0, y] == 2]
    if far:
        L["two_d2"] = np.minimum(D[0], D[far[0]]).tolist()
    if n >= 6:
        a, b = n // 3, (2 * n) // 3
        L["three"] = np.minimum(np.minimum(D[0], D[a]), D[b]).tolist()
    return L


def main():
    steps = int(os.environ.get("HK_STEPS", "7"))
    R = {"identity": {}, "graphs": {}}
    # K1 on general integer metrics (not graph metrics)
    for s in (1, 2, 3):
        D = random_integer_metric(5, s)
        for name, al in lattices(D).items():
            b = betti(al, D, 5)
            amin = min(al)
            L = amin + len(b) - 1 if len(b) == 5 else amin + 12
            e = euler_series(al, D, L)
            eb = [sum((-1) ** k * b[k].get(l, 0) for k in range(len(b))) for l in range(L + 1)]
            R["identity"][f"metric{s}/{name}"] = bool(e == eb)
    print("K1 identity on random metrics:", R["identity"], flush=True)
    for gname, nbr in graphs().items():
        D = np.asarray(graph_metric(nbr), np.int64)
        t0 = time.time()
        W = weightings(D)
        wpoles = {x: [p for p in poles(W[x])] for x in range(len(D))}
        rho_w = min((abs(p) for ps in wpoles.values() for p in ps), default=float("inf"))
        G = {"n": len(D), "min_pole_weightings": rho_w,
             "poles_in_disk": sorted({(round(p.real, 4), round(p.imag, 4)) for ps in wpoles.values() for p in ps
                                      if abs(p) < 1 - 1e-9}), "lattices": {}}
        for lname, al in lattices(D).items():
            E = sum(q ** int(a) * W[j] for j, a in enumerate(al))
            pe = poles(E)
            rho = min((abs(p) for p in pe), default=float("inf"))
            st = steps if len(D) <= 6 else steps - 1
            b = betti(al, D, st)
            amin = min(al)
            L = amin + len(b) - 1 if len(b) == st else amin + 15
            e = euler_series(al, D, L)
            eb = [sum((-1) ** k * b[k].get(l, 0) for k in range(len(b))) for l in range(L + 1)]
            tot = [sum(r.values()) for r in b]
            G["lattices"][lname] = {"alpha": [int(a) for a in al], "beta": tot, "graded": b,
                                    "identity_ok": bool(e == eb), "min_pole_E": rho,
                                    "lower_bound_rate": (1 / rho) if rho < 1 else None,
                                    "last_ratio": (tot[-1] / tot[-2]) if len(tot) >= 2 and tot[-2] else None}
            print(f"{gname:10s} {lname:8s} beta={tot} ratio={G['lattices'][lname]['last_ratio']} "
                  f"minpoleE={rho:.4f} id={e == eb}", flush=True)
        G["seconds"] = round(time.time() - t0, 1)
        R["graphs"][gname] = G
        print(f"{gname}: min pole of weightings {rho_w:.4f}, poles in disk {G['poles_in_disk']}", flush=True)
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        json.dump(R, open(OUT, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
