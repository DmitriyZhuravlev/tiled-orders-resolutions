"""Growth of Zhuravlev resolutions on cycles: parity of the cycle length.

(1) Odd unit cycles C_L, L = 5..15, two seeds 0 and gap (every gap) with equal offsets: check beta_0 = 2,
    beta_i = 3 * 2^(i-1) (fast recursion, 7 Betti numbers).
(2) Even unit cycles L = 4, 6, 8, 10: random fields with >= 2 seeds (growth types found: bounded / linear).
The parity analysis of the weighted random cycles is read from runs/zz_cycle_pd.json.
Writes runs/zz_cycle_families.json.
"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from fibers.tiled_gldim import pd_rank1  # noqa: E402
from zz_cycle_pd import cycle_metric  # noqa: E402


def growth_type(b):
    if len(b) < 5:
        return "finite"
    t = b[-4:]
    dif = [t[i + 1] - t[i] for i in range(3)]
    if all(x == 0 for x in dif):
        return "bounded"
    if dif[0] == dif[1] == dif[2]:
        return "linear"
    return "exponential" if t[-1] >= 1.6 * t[-2] else "other"


def main():
    out = {"odd_equal": [], "even_search": []}
    ok = True
    for L in range(5, 16, 2):
        D = cycle_metric(np.ones(L, int))
        for gap in range(1, L // 2 + 1):
            alpha = (np.zeros(2, int)[:, None] + D[[0, gap]]).min(0)      # D[[0, gap]] has shape (2, L)
            pd, b = pd_rank1(D, alpha, cap=5)
            exp = [2] + [3 * 2 ** (i - 1) for i in range(1, len(b))]
            out["odd_equal"].append(dict(L=L, gap=gap, betti=b, match=b == exp))
            ok &= b == exp
    out["odd_formula_holds"] = bool(ok)
    rng = np.random.default_rng(3)
    for L in (4, 6, 8, 10):
        D = cycle_metric(np.ones(L, int))
        for _ in range(25):
            k = int(rng.integers(2, 4))
            S = rng.choice(L, k, replace=False)
            a = rng.integers(0, 3, k)
            alpha = (a[:, None] + D[S]).min(0)
            off = alpha[:, None] + D
            np.fill_diagonal(off, 10 ** 9)
            if (alpha < off.min(0)).sum() < 2:
                continue
            pd, b = pd_rank1(D, alpha, cap=5)
            out["even_search"].append(dict(L=L, alpha=[int(v) for v in alpha], betti=b, type=growth_type(b)))
    rows = json.load(open(os.path.join(HERE, "..", "runs", "zz_cycle_pd.json")))["rows"]
    tab = collections.Counter()
    for r in rows:
        if r["seeds"] >= 2:
            tab["%s/%s" % ("odd" if sum(r["w"]) % 2 else "even", growth_type(r["betti"]))] += 1
    out["weighted_parity_table"] = dict(tab)
    out["even_unit_types"] = dict(collections.Counter(r["type"] for r in out["even_search"]))
    json.dump(out, open(os.path.join(HERE, "..", "runs", "zz_cycle_families.json"), "w"), indent=1)
    print(out["odd_formula_holds"], out["even_unit_types"], dict(tab), flush=True)


if __name__ == "__main__":
    main()
