"""Dichotomy for trees and products of trees.

Checks, by exact graded minimal resolutions (hK_weighting.betti, over F_32003):
  (1) domination: beta_n(M(alpha)) <= beta_n(M(0)) for every irreducible lattice (M(alpha)/pi has one composition
      factor S_y per vertex, M(0)/pi = sum of all S_y, and beta_n is subadditive on short exact sequences);
  (2) Kuenneth: for an l1-product of metrics, beta_n(M(0)) is the convolution of the factors' sequences
      (Sigma_{d1+d2} = Sigma_{d1} (x) Sigma_{d2});
  (3) on weighted trees beta_n(M(0)) = 2(|T|-1) for n >= 1 (Theorem 7.1 of the journal paper), hence every lattice,
      including lattices with vertices that have three or more owners, has bounded Betti numbers.

    python3 growth_note/hK6_domination.py -> growth_note/runs/hK6.json
"""
import json
import os
import sys

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hK_weighting import betti  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "hK6.json")


def max_owners(alpha, D):
    n = len(alpha)
    seeds = [s for s in range(n) if all(alpha[s] < alpha[y] + D[y][s] for y in range(n) if y != s)]
    return max(sum(1 for s in seeds if alpha[s] + D[s][x] == alpha[x]) for x in range(n))


def convolve_seq(a, b, length):
    c = [0] * length
    for i in range(len(a)):
        for j in range(len(b)):
            if i + j < length:
                c[i + j] += a[i] * b[j]
    return c


def product_metric(D1, D2):
    n1, n2 = len(D1), len(D2)
    return (D1[:, None, :, None] + D2[None, :, None, :]).reshape(n1 * n2, n1 * n2)


def tree_metric(rng, n, wmax):
    g = nx.random_labeled_tree(n, seed=int(rng.integers(1 << 30))) if hasattr(nx, "random_labeled_tree") \
        else nx.random_tree(n, seed=int(rng.integers(1 << 30)))
    for u, v in g.edges():
        g[u][v]["weight"] = int(rng.integers(1, wmax + 1))
    return np.array(nx.floyd_warshall_numpy(g, weight="weight"), dtype=np.int64)


def graph_metric(g):
    return np.array(nx.floyd_warshall_numpy(g), dtype=np.int64)


def random_lattices(D, rng, k, want_triple=False, tries=3000):
    n = len(D)
    out = {}
    for _ in range(tries):
        if len(out) >= k:
            break
        s = rng.choice(n, size=int(rng.integers(2, min(5, n) + 1)), replace=False)
        sh = rng.integers(0, 3, size=len(s))
        a = np.min([D[v] + c for v, c in zip(s, sh)], axis=0)
        a = a - a.min()
        if want_triple and max_owners(a, D) < 3:
            continue
        out.setdefault(tuple(int(x) for x in a), None)
    return [np.array(a, dtype=np.int64) for a in out]


def total(alpha, D, steps):
    return [sum(r.values()) for r in betti(alpha, D, steps)]


def check_graph(name, D, rng, steps, k, want_triple=False, expected_m0=None):
    n = len(D)
    m0 = total(np.zeros(n, dtype=np.int64), D, steps)
    rows = []
    for a in random_lattices(D, rng, k, want_triple) + [np.where(np.arange(n) == x, 1, D[x]) for x in range(n)]:
        b = total(a, D, steps)
        rows.append({"alpha": a.tolist(), "owners": max_owners(a, D), "beta": b,
                     "dominated": all(x <= y for x, y in zip(b, m0))})
    rec = {"graph": name, "n": n, "beta_M0": m0, "lattices": len(rows),
           "all_dominated": all(r["dominated"] for r in rows),
           "max_owners_seen": max(r["owners"] for r in rows), "rows": rows}
    if expected_m0 is not None:
        rec["M0_matches_prediction"] = m0 == expected_m0[:len(m0)]
        rec["predicted_M0"] = expected_m0[:len(m0)]
    print(f"{name:22s} n={n:2d} M0={m0} dominated={rec['all_dominated']} lattices={len(rows)} "
          f"max_owners={rec['max_owners_seen']} match={rec.get('M0_matches_prediction')}", flush=True)
    return rec


def main():
    rng = np.random.default_rng(6)
    res = []
    # (3) weighted trees, lattices with triple owners
    for t in range(8):
        n = int(rng.integers(5, 9))
        D = tree_metric(rng, n, 1 if t < 3 else 3)
        pred = [n] + [2 * (n - 1)] * 20
        res.append(check_graph(f"tree{t}_n{n}", D, rng, 8 if n <= 6 else 7, 6, want_triple=True, expected_m0=pred))
    # (2) products of trees
    K2 = graph_metric(nx.path_graph(2))
    P3 = graph_metric(nx.path_graph(3))
    S3 = graph_metric(nx.star_graph(3))
    W = np.array([[0, 1, 3], [1, 0, 2], [3, 2, 0]], dtype=np.int64)  # weighted path 1,2
    seq = lambda n: [n] + [2 * (n - 1)] * 20  # noqa: E731
    prods = [("K2xK2(=C4)", [K2, K2]), ("K2xK2xK2(=Q3)", [K2, K2, K2]), ("P3xK2", [P3, K2]),
             ("P3xP3", [P3, P3]), ("star3xK2", [S3, K2]), ("W12xK2", [W, K2])]
    for name, fs in prods:
        D = fs[0]
        pred = seq(len(fs[0]))
        for F in fs[1:]:
            D = product_metric(D, F)
            pred = convolve_seq(pred, seq(len(F)), 20)
        res.append(check_graph(name, D, rng, 7, 8, expected_m0=pred))
    # (1) domination on graphs with exponential growth
    for name, g in [("C5", nx.cycle_graph(5)), ("C6", nx.cycle_graph(6)), ("K23", nx.complete_bipartite_graph(2, 3))]:
        res.append(check_graph(name, graph_metric(g), rng, 7, 8))
    summ = {"graphs": len(res), "all_dominated": all(r["all_dominated"] for r in res),
            "M0_predictions": {r["graph"]: r.get("M0_matches_prediction") for r in res if "predicted_M0" in r}}
    print(json.dumps(summ, indent=1), flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"summary": summ, "graphs": res}, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
