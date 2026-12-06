"""Antipodal echo on cycles: for a lattice N with two adjacent seeds v, v' (values a, b, |a - b| < w) on a cycle of
length L, the kernel of its projective cover has exponent K = max(a + d(v,.), b + d(v',.)); prediction: its seeds are
v, v' and 1-2 vertices at the V-bottom near y* = (a - b + L + w)/2 (positions measured from v towards v').
Checked directly on the exponent function (seeds of a rank-1 lattice) and by the exact solver (beta_0 of Omega N).
Writes runs/zz_echo.json."""
import json, os, sys
from fractions import Fraction
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from fibers.lattices import P, Lattice, cover_and_kernel  # noqa: E402
rng = np.random.default_rng(41)
rows = []
for trial in range(60):
    n = int(rng.integers(6, 16))
    w = rng.integers(1, 4, n)
    pos = np.cumsum(np.r_[0, w[:-1]])
    L = int(w.sum())
    dd = np.abs(pos[:, None] - pos[None, :])
    D = np.minimum(dd, L - dd)
    v, vp = 0, 1
    we = int(w[0])
    a = int(rng.integers(0, 6))
    b = a + int(rng.integers(-we + 1, we)) if we > 1 else a
    Kexp = np.maximum(a + D[v], b + D[vp])
    off = Kexp[:, None] + D
    np.fill_diagonal(off, np.iinfo(np.int64).max // 4)
    seeds = np.flatnonzero(Kexp < off.min(0))
    ystar = (a - b + L + we) / 2
    far = [s for s in seeds if s not in (v, vp)]
    near_ystar = all(abs(pos[s] - ystar) <= max(w) for s in far)
    # exact: N = pi^a P_v + pi^b P_v'  (exponent min of the two cones); Omega N via the solver
    Nexp = np.minimum(a + D[v], b + D[vp])
    E = [list(map(int, r)) for r in D]
    t, Kl = cover_and_kernel(E, Lattice([[[Fraction(P) ** int(x)]] for x in Nexp]))
    t2, _ = cover_and_kernel(E, Kl) if Kl is not None else ([], None)
    inside = bool(np.any((pos > L / 2) & (pos < L / 2 + we)))      # a vertex strictly inside the antipodal arc
    rows.append({"n": n, "L": L, "w": we, "a": a, "b": b, "seeds_K": [int(s) for s in seeds], "vertex_in_antipodal_arc": inside,
                 "far_seeds": len(far), "far_near_ystar": bool(near_ystar), "beta0_N": int(sum(t)),
                 "beta0_OmegaN": int(sum(t2)) if t2 else 0})
ok = sum(r["beta0_N"] == 2 and ((1 <= r["far_seeds"] <= 2 and r["far_near_ystar"]) == r["vertex_in_antipodal_arc"])
         and (r["far_seeds"] == 0) != r["vertex_in_antipodal_arc"] and r["beta0_OmegaN"] == len(r["seeds_K"]) for r in rows)
print(f"echo prediction holds in {ok}/{len(rows)}; far seeds distribution:",
      {k: sum(r['far_seeds'] == k for r in rows) for k in range(4)})
for r in rows:
    if not ((r["far_seeds"] > 0) == r["vertex_in_antipodal_arc"] and r["beta0_OmegaN"] == len(r["seeds_K"])):
        print(" exception", r)
json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", "zz_echo.json"), "w"), indent=1)
