"""Exact test of the complete 1D resolution theorem.

Line metric: vertices at integer positions p_0 < ... < p_{n-1}, exponent matrix e_ij = |p_i - p_j| (a tiled order
of "line type"). Field alpha = min_i (o_i + d(s_i, .)) with random seeds and offsets. Prediction:
    beta_0 = k,  beta_1 = b1 + 2 b2,  beta_i = 2 b2 (i >= 2),  pd = 1 if b2 = 0 (k >= 2), infinite otherwise,
b1 / b2 = consecutive Voronoi boundaries through a vertex / inside an edge. Betti numbers from exact minimal
resolutions (src/fibers/lattices.py, 6 steps). Also: cycles (closed contours) with the same prediction over the k
cyclic boundaries. Writes runs/zz_1d_resolution.json.
"""
import json
import os
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from fibers.lattices import P, Lattice, cover_and_kernel  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", "zz_1d_resolution.json")
rng = np.random.default_rng(7)
STEPS = 6


def betti(D, alpha, steps=STEPS):
    E = [list(map(int, r)) for r in D]
    M = Lattice([[[Fraction(P) ** int(a)]] for a in alpha])
    out = []
    for _ in range(steps):
        t, K = cover_and_kernel(E, M)
        out.append(int(sum(t)))
        if K is None:
            return out, True
        M = K
    return out, False


def seeds_of(alpha, D):
    off = alpha[:, None] + D
    np.fill_diagonal(off, np.iinfo(np.int64).max // 4)
    return [int(s) for s in np.flatnonzero(alpha < off.min(0))]


def boundary_types(alpha, D, seeds, cyclic=False):
    """1 if the boundary between consecutive seeds passes through a vertex (tie), 2 if it crosses an edge."""
    n = len(alpha)
    pairs = list(zip(seeds, seeds[1:])) + ([(seeds[-1], seeds[0])] if cyclic and len(seeds) > 1 else [])
    types = []
    for a, b in pairs:
        if not cyclic:
            seg = range(a, b + 1)
        else:
            seg = [(a + j) % n for j in range(((b - a) % n) + 1)]
        tie = any(alpha[a] + D[a, y] == alpha[b] + D[b, y] for y in seg)
        types.append(1 if tie else 2)
    return types


R = {"line": [], "cycle": []}
for kind in ("line", "cycle"):
    for trial in range(60 if kind == "line" else 40):
        n = int(rng.integers(8, 15))
        if kind == "line":
            pos = np.cumsum(np.r_[0, rng.integers(1, 4, n - 1)])
            D = np.abs(pos[:, None] - pos[None, :])
        else:
            w = rng.integers(1, 4, n)
            pos = np.cumsum(np.r_[0, w[:-1]])
            L = int(w.sum())
            dd = np.abs(pos[:, None] - pos[None, :])
            D = np.minimum(dd, L - dd)
        k = int(rng.integers(2, 5))
        S = np.sort(rng.choice(n, k, replace=False))
        alpha = (rng.integers(0, 4, k)[:, None] + D[S]).min(0)
        seeds = seeds_of(alpha, D)
        if len(seeds) < 2:
            continue
        types = boundary_types(alpha, D, seeds, cyclic=(kind == "cycle"))
        b1, b2 = types.count(1), types.count(2)
        pred = [len(seeds), b1 + 2 * b2] + [2 * b2] * (STEPS - 2)
        got, finite = betti(D, alpha)
        pred_cut = pred[:len(got)] if b2 > 0 else [len(seeds), b1]
        ok = (got == pred[:len(got)]) and ((b2 == 0) == finite) if b2 > 0 else (got == pred_cut and finite)
        R[kind].append({"n": n, "k": len(seeds), "b1": b1, "b2": b2, "betti": got, "finite": finite,
                        "predicted": pred_cut, "match": bool(ok)})
    m = sum(r["match"] for r in R[kind])
    print(kind, f"{m}/{len(R[kind])} match", flush=True)
    for r in R[kind]:
        if not r["match"]:
            print("  mismatch", r)
json.dump(R, open(OUT, "w"), indent=1)
