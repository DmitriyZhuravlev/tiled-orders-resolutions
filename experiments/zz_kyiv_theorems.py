"""Check of the global-dimension theorems quoted in Chernousova-...-Kirichenko-Zhuravlev II (ADM 2003, Sec. 9) on random
reduced tiled orders, with the exact solver (src/fibers/lattices.py, cap 6):
  Th. 9.6  finite gldim => quiver without loops;
  Th. 9.7  n <= 3: finite gldim <=> no loops;
  Tarsy    finite gldim => gldim <= n - 1 (proved for n <= 5: Jategaonkar n <= 4, Fujita n = 5);
  Jategaonkar n = 4: finite => gldim < 3.
Random exponent matrices: Kleene stars of random integer matrices (entries 0..3). Writes runs/zz_kyiv_theorems.json."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from fibers.lattices import gldim  # noqa: E402
from fibers.tiled import is_reduced, quiver  # noqa: E402
rng = np.random.default_rng(2024)


def kleene(A):
    D = np.array(A, int)
    np.fill_diagonal(D, 0)
    for k in range(len(D)):
        D = np.minimum(D, D[:, [k]] + D[[k], :])
    return D


R = {}
for n, trials, cap in ((2, 30, 6), (3, 120, 6), (4, 80, 6), (5, 25, 5)):
    seen, rows, attempts = set(), [], 0
    while len(rows) < trials and attempts < 5000:
        attempts += 1
        E = kleene(rng.integers(0, 4, size=(n, n)))
        if not is_reduced(E) or tuple(E.ravel()) in seen:
            continue
        seen.add(tuple(E.ravel()))
        g, _ = gldim([list(map(int, r)) for r in E], cap=cap)
        loops = bool((np.diag(quiver(E)) > 0).any())
        rows.append({"E": E.tolist(), "gldim": g, "loops": loops})
    fin = [r for r in rows if r["gldim"] is not None]
    st = {"n": n, "orders": len(rows), "finite": len(fin),
          "hist": {str(k): sum(r["gldim"] == k for r in rows) for k in sorted({r["gldim"] for r in rows}, key=lambda x: -1 if x is None else x)},
          "th96_finite_implies_no_loops": all(not r["loops"] for r in fin),
          "th97_no_loops_implies_finite": all(r["gldim"] is not None for r in rows if not r["loops"]) if n <= 3 else None,
          "no_loops_but_infinite_or_capped": sum(1 for r in rows if not r["loops"] and r["gldim"] is None),
          "tarsy_bound": all(r["gldim"] <= n - 1 for r in fin),
          "jategaonkar_n4_lt3": all(r["gldim"] < 3 for r in fin) if n == 4 else None,
          "max_finite": max([r["gldim"] for r in fin], default=None)}
    R[str(n)] = {**st, "rows": rows}
    print({k: v for k, v in st.items()}, flush=True)
    json.dump(R, open(os.path.join(HERE, "..", "runs", "zz_kyiv_theorems.json"), "w"), indent=1)
