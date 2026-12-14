"""Betti numbers of rad P_x on the full subdivision of K4 (a partial cube whose det Z has the factor
3q^4 + 2q^2 + 1, zeros of modulus 3^{-1/4}).  usage: hK5_k4sub.py STEPS -> runs/hK5_k4sub.json"""
import sys, json, time
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import networkx as nx, numpy as np, sympy as sp
from hK_weighting import betti, q
G = nx.Graph()
for a, b in [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]:
    m = f's{a}{b}'; G.add_edge(a, m); G.add_edge(m, b)
G = nx.convert_node_labels_to_integers(G, ordering='sorted', label_attribute='old') if False else nx.convert_node_labels_to_integers(G)
D = np.array(nx.floyd_warshall_numpy(G), dtype=np.int64)
n = len(D); deg = [G.degree(i) for i in range(n)]
Zi = sp.Matrix(n, n, lambda i, j: q ** int(D[i, j])).inv()
out = {}
for x in [deg.index(3), deg.index(2)]:
    al = D[x].copy(); al[x] = 1
    rows = [sp.fraction(sp.cancel(Zi[x, y]))[1] for y in range(n)]
    has = any(sp.Poly(r, q).rem(sp.Poly(3*q**4 + 2*q**2 + 1, q)).is_zero for r in rows)
    t = time.time(); b = [sum(r.values()) for r in betti(al.tolist(), D, int(sys.argv[1]))]
    out[f"radP{x}_deg{deg[x]}"] = {"beta": b, "pole_3q4+2q2+1_in_row": bool(has), "sec": round(time.time() - t)}
    print(out, flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs', 'hK5_k4sub.json'), 'w'), indent=1)
