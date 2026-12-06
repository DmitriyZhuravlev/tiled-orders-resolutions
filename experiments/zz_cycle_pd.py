"""Projective dimension of irreducible lattices on weighted cycles (fast recursion, cap 6).

Random cycles of length 5-9 with integer weights 1-3, 1-3 point seeds with offsets 0-3. Records the number of seeds
and pd (None if > cap) with the Betti numbers. Observation in the article: pd in {0, 1, infinity}.
Writes runs/zz_cycle_pd.json incrementally.
"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fibers.tiled_gldim import pd_rank1  # noqa: E402


def cycle_metric(w):
    L = len(w)
    pos = np.concatenate([[0], np.cumsum(w)])
    tot = pos[-1]
    D = np.zeros((L, L), np.int64)
    for i in range(L):
        for j in range(L):
            a = abs(pos[i] - pos[j])
            D[i, j] = min(a, tot - a)
    return D


def main(n=160, seed=7):
    rng = np.random.default_rng(seed)
    rows, stats = [], collections.Counter()
    path = os.path.join(HERE, "..", "runs", "zz_cycle_pd.json")
    for trial in range(n):
        L = int(rng.integers(5, 10))
        w = rng.integers(1, 4, L)
        D = cycle_metric(w)
        k = int(rng.integers(1, 4))
        S = rng.choice(L, k, replace=False)
        a = rng.integers(0, 4, k)
        alpha = (a[:, None] + D[S]).min(0)
        off = alpha[:, None] + D
        np.fill_diagonal(off, 10 ** 9)
        T = np.flatnonzero(alpha < off.min(0))          # column j: min over i != j of alpha_i + d(i, j)
        pd, betti = pd_rank1(D, alpha, cap=6)
        rows.append(dict(w=[int(v) for v in w], alpha=[int(v) for v in alpha], seeds=len(T),
                         pd=pd, betti=[int(b) for b in betti]))
        stats[f"{len(T)} seeds, pd={pd if pd is not None else 'inf'}"] += 1
        if trial % 10 == 0:
            json.dump(dict(rows=rows, stats=dict(stats)), open(path, "w"), indent=1)
            print(trial, dict(stats), flush=True)
    json.dump(dict(rows=rows, stats=dict(stats)), open(path, "w"), indent=1)
    print(dict(stats), flush=True)


if __name__ == "__main__":
    main()
