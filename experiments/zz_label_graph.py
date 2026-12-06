"""Label graph of the first syzygy vs the Delaunay (cell adjacency) graph, generic fields.
Labels: pairs {owner(x), u} with u in U(x) (entry-point theorem). Proved: labels are adjacent cells.
Tested here: does every pair of adjacent cells (8-neighbourhood) occur as a label?  Writes runs/zz_label_graph.json."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
src = open(os.path.join(HERE, "zz_local_explore.py")).read().split('R = {"1d"')[0]
ns = {"__file__": os.path.join(HERE, "zz_local_explore.py")}
exec(src, ns)
grid, field = ns["grid"], ns["field"]
rng = np.random.default_rng(31)
R = {}
for name, (ax, dg) in {"L1 (4-nb)": (1, 0), "8-nb unit": (1, 1), "chamfer 3-4": (3, 4), "chamfer 5-7": (5, 7)}.items():
    D0, nb = grid(30, 30, ax, dg)
    K = 1024
    D = D0 * K
    st = {"fields": 0, "labels_subset_adjacent": 0, "adjacent_all_labelled": 0, "missing_pairs": 0, "adjacent_pairs": 0}
    for _ in range(30):
        k = int(rng.integers(3, 12))
        S = rng.choice(len(D), k, replace=False)
        off = rng.choice(np.arange(0, 6 * ax * K, 1), k, replace=False)
        alpha = field(D, S, off)
        C = off[:, None] + D[S]
        if ((C == alpha).sum(0) > 1).any():
            continue
        # keep only true seeds
        own = C.argmin(0)
        keep = np.unique(own)
        C = C[keep]; own = C.argmin(0); kk = len(keep)
        labels, adj = set(), set()
        for x in range(len(D)):
            lab = np.ones(kk, bool); lab[own[x]] = False
            for z in nb[x]:
                w = D[z, x]
                pred = C[:, z] + w == C[:, x]
                lab &= ~pred | (own[z] == np.arange(kk))
                if own[z] != own[x]:
                    adj.add(tuple(sorted((own[z], own[x]))))
            for u in np.flatnonzero(lab):
                labels.add(tuple(sorted((own[x], u))))
        st["fields"] += 1
        st["labels_subset_adjacent"] += labels <= adj
        st["adjacent_all_labelled"] += adj <= labels
        st["missing_pairs"] += len(adj - labels)
        st["adjacent_pairs"] += len(adj)
    R[name] = st
    print(name, st, flush=True)
json.dump(R, open(os.path.join(HERE, "..", "runs", "zz_label_graph.json"), "w"), indent=1)
