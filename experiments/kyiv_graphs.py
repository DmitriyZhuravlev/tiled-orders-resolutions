"""Hypotheses on tiled orders of graph metrics (Kirichenko-Zhuravlev exponent matrices, Chan-Xing Lambda_G).

H1  Validation: Chan-Xing's interval-antipodal examples (even cycles, hypercubes, K_2n minus a perfect matching,
    Johnson J(2n, n)) are Gorenstein in Kirichenko's sense; odd cycles and K_n (n >= 3) are not.
H2  The quiver of Lambda_G is the graph with a loop at every vertex (derived from Kirichenko's quiver formula).
H3  Kirichenko-Zhuravlev: the quiver of a reduced Gorenstein exponent matrix is a multiple of a doubly stochastic
    matrix. For Lambda_G this predicts: every Gorenstein (interval-antipodal) graph is regular. Checked on all
    connected graphs with at most 7 vertices (networkx atlas) and on random regular / random graphs up to 12.
H4  Kirichenko's permutation of a graph metric is an involutive automorphism (the antipodal map).
H5  3D meshes: which surface meshes of solids give Gorenstein tiled orders (cuboid corners, Platonic solids,
    subdivided box surfaces of car-like proportions, cylinders, tori, UV spheres)?
Writes runs/kyiv_graphs.json.
"""
import itertools
import json
import os
import sys

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from fibers.tiled import (gorenstein_permutation, is_exponent_matrix, is_multiple_of_doubly_stochastic,  # noqa
                          is_reduced, quiver)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", "kyiv_graphs.json")


def dist(G):
    nodes = list(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    D = np.zeros((len(nodes), len(nodes)), int)
    for v, dd in nx.all_pairs_shortest_path_length(G):
        for w, l in dd.items():
            D[idx[v], idx[w]] = l
    return D


def analyse(G):
    D = dist(G)
    s = gorenstein_permutation(D)
    Q = quiver(D)
    A = nx.to_numpy_array(G, nodelist=list(G.nodes()), dtype=int)
    out = {"n": G.number_of_nodes(), "gorenstein": s is not None, "regular": len({d for _, d in G.degree()}) == 1,
           "quiver_is_graph_plus_loops": bool((Q == A + np.eye(len(A), dtype=int)).all()),
           "quiver_doubly_stochastic": is_multiple_of_doubly_stochastic(Q),
           "exponent": is_exponent_matrix(D), "reduced": is_reduced(D)}
    if s is not None:
        nodes = list(G.nodes())
        perm = {nodes[i]: nodes[s[i]] for i in range(len(nodes))}
        out["sigma_involution"] = all(perm[perm[v]] == v for v in nodes)
        out["sigma_automorphism"] = all(G.has_edge(perm[a], perm[b]) for a, b in G.edges())
        out["sigma_fixed_points"] = sum(perm[v] == v for v in nodes)
    return out


def box_surface(a, b, c):
    """Grid graph on the surface of an a x b x c box (unit cells): lattice points on the boundary."""
    G = nx.grid_graph(dim=[a + 1, b + 1, c + 1])
    on = [v for v in G if v[0] in (0, c) or v[1] in (0, b) or v[2] in (0, a)]
    H = G.subgraph(on).copy()
    # keep only edges lying on a face (both ends share a boundary coordinate value on the same face)
    bad = []
    for u, v in H.edges():
        same_face = any(u[k] == v[k] and u[k] in (0, (c, b, a)[k]) for k in range(3))
        if not same_face:
            bad.append((u, v))
    H.remove_edges_from(bad)
    return H


def uv_sphere(nlat, nlon):
    G = nx.Graph()
    for i in range(1, nlat):
        for j in range(nlon):
            G.add_edge((i, j), (i, (j + 1) % nlon))
            if i + 1 < nlat:
                G.add_edge((i, j), (i + 1, j))
    for j in range(nlon):
        G.add_edge("N", (1, j))
        G.add_edge("S", (nlat - 1, j))
    return G


R = {}
# ---- H1 validation
val = {f"C{n}": nx.cycle_graph(n) for n in range(3, 11)}
val.update({f"Q{d}": nx.hypercube_graph(d) for d in range(1, 6)})
for n in (2, 3, 4):
    K = nx.complete_graph(2 * n)
    K.remove_edges_from([(2 * i, 2 * i + 1) for i in range(n)])
    val[f"K{2 * n}-matching"] = K
for n in (2, 3):
    J = nx.Graph()
    S = [frozenset(c) for c in itertools.combinations(range(2 * n), n)]
    J.add_edges_from((a, b) for a, b in itertools.combinations(S, 2) if len(a & b) == n - 1)
    val[f"J({2 * n},{n})"] = J
val.update({f"K{n}": nx.complete_graph(n) for n in (3, 4, 5)})
val["Petersen"] = nx.petersen_graph()
R["validation"] = {k: analyse(G) for k, G in val.items()}

# ---- H3 / H4: all connected graphs up to 7 vertices + random graphs
atlas = [G for G in nx.graph_atlas_g() if G.number_of_nodes() >= 2 and nx.is_connected(G)]
stats = {"graphs": 0, "gorenstein": 0, "gor_not_regular": 0, "gor_not_ds": 0, "quiver_formula_fails": 0,
         "sigma_not_involution": 0, "sigma_not_automorphism": 0, "by_n": {}}
examples = []
rng = np.random.default_rng(0)
extra = []
for n in range(8, 13):
    for _ in range(300):
        extra.append(nx.gnp_random_graph(n, rng.uniform(0.2, 0.8), seed=int(rng.integers(1 << 30))))
    for d in (3, 4, 5):
        if n * d % 2 == 0 and d < n:
            for _ in range(60):
                extra.append(nx.random_regular_graph(d, n, seed=int(rng.integers(1 << 30))))
for G in atlas + [G for G in extra if nx.is_connected(G)]:
    a = analyse(G)
    stats["graphs"] += 1
    stats["quiver_formula_fails"] += not a["quiver_is_graph_plus_loops"]
    bn = stats["by_n"].setdefault(str(a["n"]), [0, 0])
    bn[0] += 1
    if a["gorenstein"]:
        stats["gorenstein"] += 1
        bn[1] += 1
        stats["gor_not_regular"] += not a["regular"]
        stats["gor_not_ds"] += not a["quiver_doubly_stochastic"]
        stats["sigma_not_involution"] += not a["sigma_involution"]
        stats["sigma_not_automorphism"] += not a["sigma_automorphism"]
        if len(examples) < 40:
            examples.append({"n": a["n"], "m": G.number_of_edges(), "deg": sorted({d for _, d in G.degree()}),
                             "diam": nx.diameter(G), "fixed": a["sigma_fixed_points"]})
R["census"] = stats
R["census_examples"] = examples

# ---- H5: 3D meshes
mesh = {"cuboid corners (Q3)": nx.hypercube_graph(3), "tetrahedron": nx.tetrahedral_graph(),
        "octahedron": nx.octahedral_graph(), "icosahedron": nx.icosahedral_graph(),
        "dodecahedron": nx.dodecahedral_graph(), "cube": nx.cubical_graph()}
for a, b, c in [(1, 1, 1), (2, 2, 2), (3, 3, 3), (2, 1, 1), (4, 2, 2), (3, 2, 1), (5, 2, 2), (4, 2, 1)]:
    mesh[f"box surface {a}x{b}x{c}"] = box_surface(a, b, c)
for m_, n_ in [(4, 6), (6, 8), (5, 8), (6, 7)]:
    mesh[f"torus C{m_} x C{n_}"] = nx.cartesian_product(nx.cycle_graph(m_), nx.cycle_graph(n_))
for h, n_ in [(2, 6), (3, 8), (3, 7)]:
    mesh[f"cylinder P{h} x C{n_}"] = nx.cartesian_product(nx.path_graph(h), nx.cycle_graph(n_))
for nl, nn in [(3, 4), (4, 6), (4, 8), (5, 8), (6, 8)]:
    mesh[f"UV sphere {nl}x{nn}"] = uv_sphere(nl, nn)
R["meshes"] = {k: analyse(G) for k, G in mesh.items()}

json.dump(R, open(OUT, "w"), indent=1, default=str)
print("validation:", {k: v["gorenstein"] for k, v in R["validation"].items()})
print("census:", json.dumps(stats))
print("meshes:")
for k, v in R["meshes"].items():
    print(f"  {k:28s} n={v['n']:3d} gorenstein={v['gorenstein']} regular={v['regular']}"
          + (f" invol={v['sigma_involution']} auto={v['sigma_automorphism']}" if v["gorenstein"] else ""))
