"""Which adjacent cell pairs get no label (entry-point theorem)? Classify the contact of the missing pairs:
number of contacting pixel pairs and whether the contact is only diagonal (corner). Generic fields, 30x30 grids,
four metrics. Writes runs/zz_missing_pairs.json."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "zz_local_explore.py")).read().split('R = {"1d"')[0]
ns = {"__file__": os.path.join(HERE, "zz_local_explore.py")}
exec(src, ns)
grid, field = ns["grid"], ns["field"]
rng = np.random.default_rng(31)
W = 30
R = {}
for name, (ax, dg) in {"L1 (4-nb)": (1, 0), "8-nb unit": (1, 1), "chamfer 3-4": (3, 4), "chamfer 5-7": (5, 7)}.items():
    D0, nb = grid(W, W, ax, dg)
    K = 1024
    D = D0 * K
    stats = {"pairs": 0, "missing": 0, "missing_contacts": [], "missing_only_diagonal": 0, "labelled_only_diagonal": 0,
             "labelled_contacts_le2": 0, "labelled": 0}
    for _ in range(30):
        k = int(rng.integers(3, 12))
        S = rng.choice(len(D), k, replace=False)
        off = rng.choice(np.arange(0, 6 * ax * K), k, replace=False)
        C = off[:, None] + D[S]
        alpha = C.min(0)
        if ((C == alpha).sum(0) > 1).any():
            continue
        own = C.argmin(0)
        keep = np.unique(own); C = C[keep]; own = C.argmin(0); kk = len(keep)
        labels, contacts = set(), {}
        for x in range(len(D)):
            lab = np.ones(kk, bool); lab[own[x]] = False
            for z in nb[x]:
                pred = C[:, z] + D[z, x] == C[:, x]
                lab &= ~pred | (own[z] == np.arange(kk))
                if own[z] != own[x] and z > x:
                    p = tuple(sorted((own[z], own[x])))
                    diag = (z // W != x // W) and (z % W != x % W)
                    contacts.setdefault(p, []).append(diag)
            for u in np.flatnonzero(lab):
                labels.add(tuple(sorted((own[x], u))))
        for p, cs in contacts.items():
            stats["pairs"] += 1
            only_diag = all(cs)
            if p in labels:
                stats["labelled"] += 1
                stats["labelled_only_diagonal"] += only_diag
                stats["labelled_contacts_le2"] += len(cs) <= 2
            else:
                stats["missing"] += 1
                stats["missing_contacts"].append(len(cs))
                stats["missing_only_diagonal"] += only_diag
    R[name] = stats
    print(name, {k: v for k, v in stats.items() if k != "missing_contacts"}, "missing contact counts",
          sorted(stats["missing_contacts"]), flush=True)
json.dump(R, open(os.path.join(HERE, "..", "runs", "zz_missing_pairs.json"), "w"), indent=1)
