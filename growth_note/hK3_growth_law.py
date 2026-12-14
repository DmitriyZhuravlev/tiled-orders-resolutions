"""Growth law: for an irreducible lattice M(alpha) over Lambda(d) the vertex-wise graded Euler
characteristics are B_x(q) = (q^alpha Z(q)^{-1})_x (Z = (q^{d(x,y)})). Conjecture: the growth type of beta_n(M(alpha))
is read off the poles of the B_x:
    some pole in the open unit disk            -> exponential growth   (the lower bound is a theorem)
    otherwise, k = max order of a pole on |q|=1 -> polynomial growth of degree k - 1 (bounded if k <= 1).
Tested on random irreducible lattices (minima of shifted cones with 2-4 seeds) and all rad P_x, on graphs with and
without poles in the disk.

    python3 growth_note/hK3_growth_law.py -> growth_note/runs/hK3.json
"""
import json
import os
import sys

import numpy as np
import sympy as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from betti import graph_metric  # noqa: E402
from hK_weighting import betti, graphs, q  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "hK3.json")


def pole_data(expr):
    """(min modulus, pole inside the open disk, max order of a pole on the unit circle), exact orders from factoring."""
    num, den = sp.fraction(sp.cancel(sp.together(expr)))
    rho, inside, kmax = float("inf"), False, 0
    for f, mult in sp.factor_list(sp.Poly(den, q))[1]:
        P = sp.Poly(f, q)
        if P.degree() == 0:
            continue
        r = np.abs(np.roots([float(a) for a in P.all_coeffs()]))
        rho = min(rho, float(r.min()))
        inside |= bool((r < 1 - 1e-6).any())
        if P.is_cyclotomic:
            kmax = max(kmax, mult)
    return rho, inside, kmax


def growth_class(seq):
    if len(seq) < 6:
        return "finite" if len(seq) <= 2 else "short"
    t = seq[2:]
    if t[-1] / t[-2] >= 1.25 and t[-2] / t[-3] >= 1.25:
        return "exp"
    cur = list(t)
    for d in range(4):
        if cur[-1] == cur[-2]:
            return f"poly{d}"
        cur = [b - a for a, b in zip(cur, cur[1:])]
        if len(cur) < 2:
            break
    return "poly>=4"


def lattices(D, rng, k=10):
    n = len(D)
    out = {}
    for x in range(n):
        a = D[x].copy()
        a[x] = 1
        out[tuple((a - a.min()).tolist())] = f"radP{x}"
    tries = 0
    while len(out) < n + k and tries < 500:
        tries += 1
        s = rng.choice(n, size=rng.integers(2, min(4, n) + 1), replace=False)
        sh = rng.integers(0, 3, size=len(s))
        a = np.min([D[v] + c for v, c in zip(s, sh)], axis=0)
        key = tuple((a - a.min()).tolist())
        if key not in out:
            out[key] = "rand" + "-".join(map(str, s))
    return {v: list(k_) for k_, v in out.items()}


def main():
    rng = np.random.default_rng(0)
    names = ["C4", "C6", "C8", "tree7", "C4pendant", "C6chord", "cube", "K23", "theta223", "bowtie", "C5", "C7"]
    G = graphs()
    R, agree, total = {}, 0, 0
    for gname in names:
        D = np.asarray(graph_metric(G[gname]), np.int64)
        n = len(D)
        Zi = sp.Matrix(n, n, lambda i, j: q ** int(D[i, j])).inv()
        steps = 8 if n <= 6 else 7
        R[gname] = []
        for lname, al in lattices(D, rng).items():
            qa = [q ** int(a) for a in al]
            pd = [pole_data(sum(qa[j] * Zi[j, x] for j in range(n))) for x in range(n)]
            rho = min(p[0] for p in pd)
            inside = any(p[1] for p in pd)
            kmax = max(p[2] for p in pd)
            pred = "exp" if inside else ("finite" if kmax == 0 else f"poly{max(kmax - 1, 0)}")
            b = [sum(r.values()) for r in betti(al, D, steps)]
            obs = growth_class(b)
            ok = (pred == obs) or (pred == "finite" and obs in ("finite", "short"))
            agree += ok
            total += 1
            R[gname].append({"lattice": lname, "alpha": [int(a) for a in al], "beta": b, "rho": rho,
                             "pole_inside": inside, "max_order_on_circle": kmax, "predicted": pred, "observed": obs,
                             "agree": bool(ok)})
            print(f"{gname:9s} {lname:12s} beta={b} rho={rho:.3f} pred={pred} obs={obs} {'ok' if ok else 'MISMATCH'}",
                  flush=True)
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        json.dump({"agree": agree, "total": total, "graphs": R}, open(OUT, "w"), indent=1)
    print(f"agreement {agree}/{total}", flush=True)


if __name__ == "__main__":
    main()
