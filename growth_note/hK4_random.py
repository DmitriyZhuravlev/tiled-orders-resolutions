"""Larger graphs: is "det Z(q) has no zero in the open unit disk" (Z = exponential distance matrix
(q^{d(x,y)}), Bapat-Lal-Pati) equivalent to "G is a partial cube"?  Every zero p of det Z with |p| < 1 is a pole of
an entry (Z^{-1})_{xy}, hence of the vertex-wise Euler characteristic of the resolution of rad P_x, so some simple
module S_x of Lambda_G has Betti numbers growing at least like |p|^{-n} (hK_weighting).

Graphs (8-14 vertices): random isometric subgraphs of Q_4 / Q_5 (partial cubes), random connected bipartite graphs
that are not partial cubes, random connected non-bipartite graphs. det Z is computed exactly (integer coefficients by
FFT interpolation, checked by an exact evaluation at q = 2), cyclotomic factors are removed by exact factorisation.

    python3 growth_note/hK4_random.py -> growth_note/runs/hK4.json
"""
import json
import os
import sys
from fractions import Fraction

import networkx as nx
import numpy as np
import sympy as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hK2_census import is_partial_cube  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "hK4.json")
q = sp.symbols("q")


def det_poly_coeffs(D):
    N = int(D.sum()) + 1
    qk = np.exp(2j * np.pi * np.arange(N) / N)
    v = np.array([np.linalg.det(z ** D) for z in qk])
    c = np.round(np.real(np.fft.fft(v) / N)).astype(object)
    c = [int(x) for x in c]
    while len(c) > 1 and c[-1] == 0:
        c.pop()
    return c


def exact_det_at(D, x):
    M = sp.Matrix(len(D), len(D), lambda i, j: sp.Integer(x) ** int(D[i, j]))
    return int(M.det(method="bareiss"))


def zeros_inside(c):
    P = sp.Poly(list(reversed(c)), q)
    inside, rho, noncyc = False, float("inf"), []
    for f, m in sp.factor_list(P)[1]:
        F = sp.Poly(f, q)
        if F.degree() == 0 or F.is_cyclotomic:
            continue
        r = np.abs(np.roots([float(a) for a in F.all_coeffs()]))
        rho = min(rho, float(r.min()))
        inside |= bool((r < 1 - 1e-9).any())
        noncyc.append(str(F.as_expr()))
    return inside, rho, noncyc


def random_partial_cube(rng, k, size):
    cube = nx.hypercube_graph(k)
    nodes = list(cube.nodes())
    for _ in range(200):
        S = {nodes[rng.integers(len(nodes))]}
        while len(S) < size:
            cand = [y for x in S for y in cube.neighbors(x) if y not in S]
            S.add(cand[rng.integers(len(cand))])
        H = cube.subgraph(S)
        d = dict(nx.all_pairs_shortest_path_length(H))
        if all(d[a][b] == sum(i != j for i, j in zip(a, b)) for a in S for b in S):
            return nx.convert_node_labels_to_integers(H)
    return None


def main():
    rng = np.random.default_rng(1)
    rows = []
    gens = []
    for t in range(40):
        g = random_partial_cube(rng, 4 if t % 2 else 5, int(rng.integers(8, 15)))
        if g is not None:
            gens.append(("partial_cube_sample", g))
    t = 0
    while sum(1 for k, _ in gens if k == "bipartite_sample") < 30 and t < 5000:
        t += 1
        a, b = int(rng.integers(3, 7)), int(rng.integers(3, 7))
        g = nx.bipartite.random_graph(a, b, float(rng.uniform(0.3, 0.7)), seed=int(rng.integers(1 << 30)))
        if nx.is_connected(g):
            gens.append(("bipartite_sample", g))
    t = 0
    while sum(1 for k, _ in gens if k == "general_sample") < 30 and t < 5000:
        t += 1
        g = nx.gnp_random_graph(int(rng.integers(8, 13)), float(rng.uniform(0.2, 0.5)), seed=int(rng.integers(1 << 30)))
        if nx.is_connected(g) and not nx.is_bipartite(g):
            gens.append(("general_sample", g))
    for kind, g in gens:
        D = np.array(nx.floyd_warshall_numpy(g), dtype=np.int64)
        edges = [tuple(sorted(e)) for e in g.edges()]
        c = det_poly_coeffs(D)
        ok = sum(Fraction(a) * 2 ** i for i, a in enumerate(c)) == exact_det_at(D, 2)
        inside, rho, noncyc = zeros_inside(c)
        pc = is_partial_cube(D, edges)
        rows.append({"kind": kind, "n": len(D), "edges": edges, "partial_cube": pc, "bipartite": nx.is_bipartite(g),
                     "det_exact_check": bool(ok), "zero_in_disk": inside, "rho": rho, "noncyclotomic": noncyc[:3]})
        print(kind, len(D), "pc" if pc else "--", "zero_in_disk" if inside else "no_zero", f"rho={rho:.3f}",
              "check" if ok else "CHECK_FAILED", flush=True)
    tab = {}
    for r in rows:
        key = f"partial_cube={r['partial_cube']},zero_in_disk={r['zero_in_disk']}"
        tab[key] = tab.get(key, 0) + 1
    summ = {"table": tab, "all_det_checks": all(r["det_exact_check"] for r in rows), "count": len(rows)}
    print(json.dumps(summ, indent=1))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"summary": summ, "rows": rows}, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
