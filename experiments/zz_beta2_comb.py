"""Combinatorial beta_2 (graphic initial spaces, src/fibers/graphic.py) vs the p-adic formula (syzygy2) and the exact
solver values stored in runs/zz_beta2.json (same generator: re-create the same fields)."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fibers.syzygy2 import generators_first_kernel, second_syzygy_top  # noqa: E402
from fibers.graphic import second_syzygy_top_combinatorial  # noqa: E402
src = open(os.path.join(HERE, "zz_local_explore.py")).read().split('R = {"1d"')[0]
ns = {"__file__": os.path.join(HERE, "zz_local_explore.py")}
exec(src, ns)
grid, graph_metric = ns["grid"], ns["graph_metric"]
rng = np.random.default_rng(91)
K = 8
ok = tot = 0
for kind, s, md in [("path", 12, None)] * 10 + [("grid", 6, (3, 4))] * 10 + [("grid", 7, (1, 1))] * 10:
    if kind == "path":
        D0, nb = graph_metric([(i, i + 1, int(rng.integers(1, 4))) for i in range(s - 1)], s)
    else:
        D0, nb = grid(s, s, *md)
    D = D0 * K
    for _ in range(50):
        k = int(rng.integers(2, 6))
        S = rng.choice(len(D), k, replace=False)
        C = rng.choice(K, k, replace=False)[:, None] + D[S]
        if ((C == C.min(0)).sum(0) == 1).all():
            break
    alpha = C.min(0)
    T, gens = generators_first_kernel(alpha, D, nb)
    if not gens:
        continue
    t_comb = second_syzygy_top_combinatorial(alpha, D, nb, gens, len(T))
    _, _, t_pad = second_syzygy_top(alpha, D, nb)
    tot += 1
    ok += int((t_comb == t_pad).all())
    print(kind, s, md, "k", len(T), "beta2 comb", int(t_comb.sum()), "p-adic", int(t_pad.sum()), "pointwise equal", bool((t_comb == t_pad).all()), flush=True)
print(f"pointwise agreement {ok}/{tot}")
