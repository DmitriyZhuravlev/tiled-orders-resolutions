"""Fast census of det Z(q) = det(q^{d(x,y)}) for every connected graph on <= 7 vertices (networkx atlas):
zero in the open unit disk vs. partial cube. Exact integer determinants (FFT interpolation, hK4_random) and exact
factorisation; hK2_census.py does the same with weightings and magnitude (slow).

    python3 growth_note/hK2_fast.py -> growth_note/runs/hK2_fast.json
"""
import json
import os
import sys

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hK2_census import is_partial_cube  # noqa: E402
from hK4_random import det_poly_coeffs, exact_det_at, zeros_inside  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "hK2_fast.json")


def main():
    rows = []
    for g in nx.graph_atlas_g():
        n = g.number_of_nodes()
        if n < 2 or not nx.is_connected(g):
            continue
        D = np.array(nx.floyd_warshall_numpy(g), dtype=np.int64)
        edges = [tuple(sorted(e)) for e in g.edges()]
        c = det_poly_coeffs(D)
        assert sum(a * 3 ** i for i, a in enumerate(c)) == exact_det_at(D, 3)
        inside, rho, noncyc = zeros_inside(c)
        rows.append({"n": n, "m": len(edges), "edges": edges, "partial_cube": is_partial_cube(D, edges),
                     "bipartite": nx.is_bipartite(g), "tree": nx.is_tree(g), "zero_in_disk": inside, "rho": rho,
                     "noncyclotomic": noncyc[:3]})
    summ = {"graphs": len(rows)}
    for r in rows:
        key = f"partial_cube={r['partial_cube']},zero_in_disk={r['zero_in_disk']}"
        summ[key] = summ.get(key, 0) + 1
    summ["exceptions"] = [r["edges"] for r in rows if r["partial_cube"] == r["zero_in_disk"]][:30]
    summ["max_rho_with_zero"] = max(r["rho"] for r in rows if r["zero_in_disk"])
    print(json.dumps(summ, indent=1), flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"summary": summ, "rows": rows}, open(OUT, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
