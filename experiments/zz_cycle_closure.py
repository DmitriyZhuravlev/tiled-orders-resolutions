"""Computer-assisted proof of beta_i = 3 * 2^(i-1) on odd unit cycles via the three-seed splitting lemma.

Splitting lemma (any metric, from the Zhuravlev kernel formula): let N = M(alpha) be a rank-1 lattice with exactly
three seeds and cones C_k = alpha(s_k) + d(s_k, .). Then Omega^1 N = (N_12 + N_13 + N_23) / diagonal(N_123), with
N_ij = M(max(C_i, C_j)). If max(C_i, C_j) >= C_k pointwise for some labelling, then N_ij = N_123 and
Omega^1 N ~ N_ik (+) N_jk.  For two seeds: Omega^1 M ~ M(max(C_1, C_2)).
For each odd L we start from M with two seeds of equal offset (every gap), take N = Omega^1 M, and close the family
of three-seed lattices under the lemma (up to a constant shift and the dihedral symmetry of the cycle, which
preserves Betti numbers). If every member has exactly three seeds, satisfies the hypothesis, and both children are in
the family, then by induction Omega^i M is a direct sum of 2^(i-1) three-seed lattices, so beta_i = 3 * 2^(i-1) for ALL i.
Writes runs/zz_cycle_closure.json.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from zz_cycle_pd import cycle_metric  # noqa: E402


def canon(a):
    b = np.asarray(a, np.int64) - int(np.min(a))
    L = len(b)
    return min(tuple(int(v) for v in np.roll(x, r)) for x in (b, b[::-1]) for r in range(L))


def seeds(alpha, D):
    off = alpha[:, None] + D
    np.fill_diagonal(off, 10 ** 9)
    return [int(j) for j in np.flatnonzero(alpha < off.min(0))]


def children(alpha, D):
    """None if the lemma does not apply; else the two child exponent vectors."""
    S = seeds(alpha, D)
    if len(S) != 3:
        return None, len(S)
    C = [alpha[s] + D[s] for s in S]
    for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
        if (np.maximum(C[i], C[j]) >= C[k]).all():
            return (np.maximum(C[i], C[k]), np.maximum(C[j], C[k])), 3
    return None, 3


def close_family(L, gap):
    D = cycle_metric(np.ones(L, int))
    start = np.maximum(D[0], D[gap])                 # Omega^1 of the two-seed lattice with equal offsets
    todo, fam, ok, info = [start], {}, True, []
    while todo:
        a = todo.pop()
        key = canon(a)
        if key in fam:
            continue
        ch, ns = children(a, D)
        if ch is None:
            fam[key] = None
            ok = False
            info.append(dict(alpha=list(key), seeds=ns, reason="lemma does not apply or not three seeds"))
            continue
        fam[key] = [canon(c) for c in ch]
        todo.extend(ch)
    return ok and all(len(seeds(np.array(k), D)) == 3 for k in fam), len(fam), info


def main():
    out = {}
    for L in range(5, 42, 2):
        for gap in range(1, L // 2 + 1):
            ok, size, info = close_family(L, gap)
            out[f"{L}_{gap}"] = dict(ok=ok, family_size=size, failures=info[:2])
        res = [out[f"{L}_{g}"] for g in range(1, L // 2 + 1)]
        print(L, "all gaps ok:", all(r["ok"] for r in res), "family sizes:", sorted({r["family_size"] for r in res}),
              flush=True)
        json.dump(out, open(os.path.join(HERE, "..", "runs", "zz_cycle_closure.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
