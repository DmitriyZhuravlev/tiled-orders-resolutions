"""Sharpness of the band width eta (band theorem, journal paper Problem op:eta).

For every label point q of the first syzygy we compute rho(q) = dist(q, A) / eta, where A is the
additively weighted Voronoi (Apollonius) diagram of the sites T with weights alpha(T)/K, and
eta = eps + 2 max(t, w - t).  A is sampled on a fine grid (owner changes between adjacent nodes,
refined by bisection); dist is the nearest sampled point (cKDTree).  The owner map is evaluated on
the GPU (CuPy) when available and checked against numpy on the first field.

Output: runs/zz_eta_sharpness.json
"""
import json
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from fibers.syzygy2 import generators_first_kernel  # noqa: E402
from zz_continuum_bound import K, NBH, apollonius_values, grid  # noqa: E402

try:
    import cupy as cp
    cp.arange(3).sum()
except Exception:  # pragma: no cover
    cp = None


def owner_map(xs, sites, weights, xp):
    """argmin_i (w_i + |p - s_i|) on the grid xs x xs (rows = y)."""
    X = xp.asarray(xs)[None, :]
    own = xp.empty((len(xs), len(xs)), dtype=xp.int32)
    S, W = xp.asarray(sites), xp.asarray(weights)
    for r0 in range(0, len(xs), 256):
        Y = xp.asarray(xs[r0:r0 + 256])[:, None]
        F = W[:, None, None] + xp.sqrt((X[None] - S[:, 0, None, None]) ** 2 + (Y[None] - S[:, 1, None, None]) ** 2)
        own[r0:r0 + 256] = F.argmin(0)
    return own if xp is np else cp.asnumpy(own)


def boundary_points(sites, weights, lo, hi, h, xp):
    xs = np.arange(lo, hi + h / 2, h)
    own = owner_map(xs, sites, weights, xp)
    P, R, I, J = [], [], [], []
    for a, b in [((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
                 ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))]:
        m = own[a] != own[b]
        ry, cx = np.nonzero(m)
        ry2, cx2 = ry + (a[0] == slice(None, -1)), cx + (a[1] == slice(None, -1))
        P.append(np.stack([xs[cx], xs[ry]], 1)); R.append(np.stack([xs[cx2], xs[ry2]], 1))
        I.append(own[a][m]); J.append(own[b][m])
    P, R, I, J = map(np.concatenate, (P, R, I, J))
    if len(P) == 0:
        return np.zeros((0, 2)), own
    g = lambda s: (weights[I] + np.linalg.norm(s - sites[I], axis=1)) - (weights[J] + np.linalg.norm(s - sites[J], axis=1))
    for _ in range(30):                      # g(P) <= 0 <= g(R)
        M = (P + R) / 2
        neg = g(M) <= 0
        P[neg], R[~neg] = M[neg], M[~neg]
    return (P + R) / 2, own


def field(L, offs, rng, k=6):
    D, nbrs = grid(L, offs)
    for _ in range(50):
        S = rng.choice(L * L, k, replace=False)
        a = np.round(K * rng.uniform(0, 3, k)).astype(np.int64) + rng.integers(0, 97, k)
        alpha = (a[:, None] + D[S]).min(0)
        try:
            T, gens = generators_first_kernel(alpha, D, nbrs)
            return D, nbrs, alpha, T, gens
        except AssertionError:
            continue
    raise RuntimeError("no generic field")


def main(sizes=(30, 60, 90), fields=12, seed=11):
    xp = cp if cp is not None else np
    rng = np.random.default_rng(seed)
    out = dict(backend="cupy" if cp is not None else "numpy", K=K, fields=fields, runs={})
    checked = False
    for L in sizes:
        coords = np.stack(np.divmod(np.arange(L * L), L), 1).astype(float)[:, ::-1]
        h = 0.02 * L / 30
        for name, offs in NBH.items():
            t0 = time.time()
            rows = []
            for f in range(fields):
                D, nbrs, alpha, T, gens = field(L, offs, rng)
                C = alpha[T][:, None] + D[T]
                sites, wts = coords[T], alpha[T] / K
                eps = float((D[T] / K - np.linalg.norm(coords[None] - sites[:, None], axis=2)).max())
                B, own = boundary_points(sites, wts, -0.5, L - 0.5, h, xp)
                if not checked:
                    own_cpu = owner_map(np.arange(-0.5, L - 0.5 + h / 2, h), sites, wts, np)
                    out["gpu_cpu_owner_mismatch"] = int((own_cpu != own).sum())
                    checked = True
                tree = cKDTree(B)
                for x, u, o, hh in gens:
                    for z in [z for z in nbrs[x] if C[u, z] + D[z, x] == C[u, x]]:
                        w, t = D[z, x] / K, (hh - alpha[x]) / 2 / K
                        q = coords[x] + (t / w) * (coords[z] - coords[x])
                        F = apollonius_values(q, sites, wts)
                        eta = eps + 2 * max(t, w - t)
                        d = float(tree.query(q)[0])
                        rows.append((d / eta, d, eta, w, t, eps, abs(F[o] - F[u]) / eta, d / (eta - eps)))
            r = np.array(rows)
            rho = r[:, 0]
            byw = {}
            for wv in np.unique(np.round(r[:, 3], 3)):
                m = np.isclose(r[:, 3], wv, atol=1e-3)
                byw[f"{wv:.3f}"] = dict(n=int(m.sum()), median=float(np.median(rho[m])),
                                       p90=float(np.quantile(rho[m], 0.9)), max=float(rho[m].max()))
            res = dict(n=len(r), rho_median=float(np.median(rho)), rho_p90=float(np.quantile(rho, 0.9)),
                       rho_p99=float(np.quantile(rho, 0.99)), rho_max=float(rho.max()),
                       dist_median=float(np.median(r[:, 1])), dist_max=float(r[:, 1].max()),
                       eta_median=float(np.median(r[:, 2])), eps_range=[float(r[:, 5].min()), float(r[:, 5].max())],
                       gap_ratio_max=float(r[:, 6].max()), dist_p99=float(np.quantile(r[:, 1], 0.99)),
                       loc_median=float(np.median(r[:, 7])), loc_p99=float(np.quantile(r[:, 7], 0.99)),
                       loc_max=float(r[:, 7].max()), frac_dist_gt_w=float((r[:, 1] > r[:, 3]).mean()), corr_dist_eps=float(np.corrcoef(r[:, 1], r[:, 5])[0, 1]),
                       by_edge_length=byw, h=h, seconds=round(time.time() - t0, 1))
            out["runs"][f"L{L}_{name}"] = res
            print(L, name, {k_: v for k_, v in res.items() if k_ != "by_edge_length"}, flush=True)
            json.dump(out, open(os.path.join(HERE, "..", "runs", "zz_eta_sharpness.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
