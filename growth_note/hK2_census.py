"""Census: for every connected graph on <= 7 vertices (networkx atlas), where are the zeros of the
q-distance determinant det Z(q), Z = (q^{d(x,y)}), and the poles of the magnitude weightings w = Z^{-1} 1?
By hK_weighting, a pole of w in the open unit disk forces exponential growth of Betti numbers over Lambda_G.

Tested conjecture: no pole in the open unit disk  <=>  G is a partial cube (isometric subgraph of a hypercube;
Winkler: bipartite and the Djokovic-Winkler relation is transitive). Trees, even cycles and cubes are partial cubes;
K_{2,3} is not.

    python3 growth_note/hK2_census.py -> growth_note/runs/hK2.json
"""
import json
import os
import sys

import networkx as nx
import numpy as np
import sympy as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hK_weighting import poles, q  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "hK2.json")


def is_partial_cube(D, edges):
    if any(D[0][u] % 2 == D[0][v] % 2 for u, v in edges):
        return False
    m = len(edges)
    T = np.zeros((m, m), dtype=bool)
    for i, (x, y) in enumerate(edges):
        for j, (u, v) in enumerate(edges):
            T[i, j] = D[x][u] + D[y][v] != D[x][v] + D[y][u]
    T2 = (T.astype(int) @ T.astype(int)) > 0
    return bool(np.all(T2 <= T))


def main():
    rows = []
    for g in nx.graph_atlas_g():
        n = g.number_of_nodes()
        if n < 2 or not nx.is_connected(g):
            continue
        D = np.array(nx.floyd_warshall_numpy(g), dtype=np.int64)
        edges = [tuple(sorted(e)) for e in g.edges()]
        Z = sp.Matrix(n, n, lambda i, j: q ** int(D[i, j]))
        det = sp.Poly(Z.det(method="berkowitz"), q)
        fac = sp.factor_list(det)[1]
        droots = [r for f, _ in fac for r in (np.roots([float(a) for a in sp.Poly(f, q).all_coeffs()])
                                              if sp.Poly(f, q).degree() > 0 else [])]
        noncyc = [str(f.as_expr()) for f, _ in fac if sp.Poly(f, q).degree() > 0 and not sp.Poly(f, q).is_cyclotomic]
        w = Z.LUsolve(sp.ones(n, 1))
        wp = [p for x in range(n) for p in poles(w[x])]
        mag = sp.cancel(sum(w))
        mp = poles(mag)
        rows.append({"n": n, "m": len(edges), "edges": edges, "tree": nx.is_tree(g), "bipartite": nx.is_bipartite(g),
                     "partial_cube": is_partial_cube(D, edges),
                     "rho_det": min((abs(r) for r in droots), default=float("inf")),
                     "rho_w": min((abs(p) for p in wp), default=float("inf")),
                     "rho_mag": min((abs(p) for p in mp), default=float("inf")),
                     "noncyclotomic_det_factors": noncyc})
    inside = lambda r: r < 1 - 1e-9
    summ = {"graphs": len(rows)}
    for key in ("rho_det", "rho_w", "rho_mag"):
        tab = {}
        for pc in (True, False):
            for ins in (True, False):
                tab[f"partial_cube={pc},pole_in_disk={ins}"] = sum(1 for r in rows if r["partial_cube"] == pc
                                                                  and inside(r[key]) == ins)
        summ[key] = tab
    summ["bipartite_not_pc_without_w_pole"] = [r["edges"] for r in rows if r["bipartite"] and not r["partial_cube"]
                                               and not inside(r["rho_w"])][:20]
    summ["pc_with_w_pole"] = [r["edges"] for r in rows if r["partial_cube"] and inside(r["rho_w"])][:20]
    summ["nonbip_without_w_pole"] = [r["edges"] for r in rows if not r["bipartite"] and not inside(r["rho_w"])][:20]
    print(json.dumps(summ, indent=1), flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"summary": summ, "rows": rows}, open(OUT, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
