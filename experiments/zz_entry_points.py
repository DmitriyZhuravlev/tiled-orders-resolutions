"""Tie-free fields: check (i) the proved entry-point formula
    t(x) = #{u != owner(x) : every neighbour z of x on a geodesic u -> x lies in cell(u)},
and (ii) the pair-seed formula t(x) = #{u != owner(x) : x is a seed of M_owner cap M_u}.
Random fields on 2D grids with four metrics. Writes runs/zz_entry_points.json."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from fibers.syzygy import first_syzygy_top  # noqa: E402
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "zz_local_explore.py")).read().split('R = {"1d"')[0]
ns = {"__file__": os.path.join(os.path.dirname(os.path.abspath(__file__)), "zz_local_explore.py")}
exec(src, ns)
grid, field, seed_mask = ns["grid"], ns["field"], ns["seed_mask"]
rng = np.random.default_rng(21)
R = {}
for name, (ax, dg) in {"L1 (4-nb)": (1, 0), "8-nb unit": (1, 1), "chamfer 3-4": (3, 4), "chamfer 5-7": (5, 7)}.items():
    D, nb = grid(14, 14, ax, dg)
    K = 64                                   # generic fields: scaled metric + small distinct offsets
    D = D * K
    st = {"fields": 0, "points": 0, "entry_exact": 0, "pairseed_exact": 0, "attempts": 0}
    while st["fields"] < 25 and st["attempts"] < 300:
        st["attempts"] += 1
        k = int(rng.integers(2, 8))
        S = rng.choice(len(D), k, replace=False)
        alpha = field(D, S, rng.choice(np.arange(0, 3 * ax * K), k, replace=False) + rng.integers(1, K // 4, k))
        T, t = first_syzygy_top(alpha, D, nb)
        C = alpha[T][:, None] + D[T]
        own = C == alpha[None, :]
        if (own.sum(0) > 1).any() or len(T) < 2:
            continue
        o = own.argmax(0)
        st["fields"] += 1
        PS = {(a_, b_): seed_mask(np.maximum(C[a_], C[b_]), D) for a_ in range(len(T)) for b_ in range(len(T)) if a_ != b_}
        for x in range(len(D)):
            e = 0
            ps = 0
            for u in range(len(T)):
                if u == o[x]:
                    continue
                pred = [z for z in nb[x] if D[T[u], z] + D[z, x] == D[T[u], x]]
                e += all(o[z] == u for z in pred)
                ps += bool(PS[(o[x], u)][x])
            st["points"] += 1
            st["entry_exact"] += int(e == t[x])
            st["pairseed_exact"] += int(ps == t[x])
    R[name] = st
    print(name, st, flush=True)
json.dump(R, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", "zz_entry_points.json"), "w"), indent=1)
