"""Weighted cycles: zeros of det Z(q) in the open unit disk and Betti numbers of the radicals rad P_x.

For integer edge weights w_1, ..., w_n on a cycle, d is the shortest-path metric and Z(q) = (q^{d(x,y)}).
For each weight vector the script prints the factorisation of det Z, the smallest modulus of a zero in the open
unit disk (if any) and the Betti numbers beta_j(rad P_x), j = 0, ..., STEPS-1, of every radical
rad P_x = M(d(x, .) + delta_x), computed over F_32003 by graded minimal resolutions over the distance algebra.

    python3 growth_note/hW_weighted_cycles.py [STEPS] -> growth_note/runs/hW.json
"""
import json
import os
import sys

import numpy as np
import sympy as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hK_weighting import betti  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "hW.json")
q = sp.symbols("q")
WEIGHTS = [(1, 1, 2, 2), (2, 1, 2, 1, 2), (1, 2, 1, 2), (1, 1, 1, 1, 2)]


def cycle_metric(w):
    n = len(w)
    D = np.zeros((n, n), np.int64)
    for i in range(n):
        for j in range(n):
            a = sum(w[(i + k) % n] for k in range((j - i) % n))
            D[i, j] = min(a, sum(w) - a)
    return D


def disk_zeros(D):
    n = len(D)
    det = sp.factor(sp.Matrix(n, n, lambda i, j: q ** int(D[i, j])).det(method="berkowitz"))
    roots = [complex(r) for f, _ in sp.factor_list(det, q)[1] for r in sp.Poly(f, q).nroots(n=30)]
    inside = sorted(abs(r) for r in roots if abs(r) < 1 - 1e-9)
    return str(det), (inside[0] if inside else None)


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 9
    rows = []
    for w in WEIGHTS:
        D = cycle_metric(w)
        det, rho = disk_zeros(D)
        rad = {}
        for x in range(len(w)):
            alpha = D[x].copy()
            alpha[x] += 1
            rad[x] = [sum(r.values()) for r in betti(alpha, D, steps)]
        rows.append({"weights": list(w), "det": det, "min_zero_in_disk": rho, "betti_rad": rad})
        print(w, det, rho, rad, flush=True)
    with open(OUT, "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
