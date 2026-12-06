"""English computed figures for the journal paper (journal_tiled_en/main.tex).

fig_supports_en.pdf : supports of the first and second syzygies on a chamfer (3,4) grid
                      (adapted from paper/figures/make_figures_extra.py, fig_supports).
fig_band_en.pdf     : label points against the Apollonius diagram and the band; distribution of
                      rho = dist(q, A)/eta and |F_o - F_u|/eta (adapted from fig_band; rho uses
                      experiments/zz_eta_sharpness.py).
Run from anywhere: python3 journal_tiled_en/figures/make_figures_en.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = next(r for r in (os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."))   # release / repository layout
            if os.path.isdir(os.path.join(r, "src", "fibers")))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from fibers.syzygy2 import generators_first_kernel  # noqa: E402
from zz_continuum_bound import K, NBH, apollonius_values, grid  # noqa: E402
from zz_eta_sharpness import boundary_points  # noqa: E402

plt.rcParams.update({"font.size": 9})
CMAP = ListedColormap(["#dbe9f6", "#fde2cf", "#dcefd9", "#efdcef", "#f6f1d5"])


def gap_grid(xs, sites, weights):
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    F = weights[:, None, None] + np.hypot(X[None] - sites[:, 0, None, None], Y[None] - sites[:, 1, None, None])
    Fs = np.sort(F, axis=0)
    return Fs[1] - Fs[0], F.argmin(0)


def labels(L, offs, S, a):
    D, nbrs = grid(L, offs)
    alpha = (a[:, None] + D[S]).min(0)
    T, gens = generators_first_kernel(alpha, D, nbrs)
    coords = np.stack(np.divmod(np.arange(L * L), L), 1).astype(float)[:, ::-1]
    C = alpha[T][:, None] + D[T]
    sites, wts = coords[T], alpha[T] / K
    eps = float((D[T] / K - np.linalg.norm(coords[None] - sites[:, None], axis=2)).max())
    B, _ = boundary_points(sites, wts, -0.5, L - 0.5, 0.02, np)
    tree = cKDTree(B)
    pts, gap, rho, etas = [], [], [], []
    for x, u, o, h in gens:
        for z in [z for z in nbrs[x] if C[u, z] + D[z, x] == C[u, x]]:
            w, t = D[z, x] / K, (h - alpha[x]) / 2 / K
            q = coords[x] + (t / w) * (coords[z] - coords[x])
            F = apollonius_values(q, sites, wts)
            eta = eps + 2 * max(t, w - t)
            pts.append(q); gap.append(abs(F[o] - F[u]) / eta); rho.append(tree.query(q)[0] / eta); etas.append(eta)
    return sites, wts, np.array(pts), np.array(gap), np.array(rho), eps, np.array(etas)


def fig_band():
    L = 30
    S = np.array([5 * L + 6, 8 * L + 22, 22 * L + 9, 24 * L + 24, 15 * L + 15])
    a = np.array([0, 1500, 600, 2300, 3100]) + np.array([3, 17, 29, 41, 53])
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.0), gridspec_kw=dict(width_ratios=[1.15, 1]))
    sites, wts, pts, gap, rho, eps, etas = labels(L, NBH["N8"], S, a)
    xs = np.linspace(-0.5, L - 0.5, 600)
    g, own = gap_grid(xs, sites, wts)
    A = ax[0]
    A.pcolormesh(xs, xs, own, cmap=CMAP, shading="auto", rasterized=True)
    A.contour(xs, xs, g, levels=[np.median(etas)], colors="0.35", linewidths=0.7, linestyles="--")
    A.contour(xs, xs, g, levels=[0.02], colors="k", linewidths=0.8)
    A.plot(pts[:, 0], pts[:, 1], ".", color="tab:red", ms=2.2)
    A.plot(sites[:, 0], sites[:, 1], "ks", ms=4)
    A.set_xlim(-0.5, L - 0.5); A.set_ylim(-0.5, L - 0.5); A.set_aspect("equal")
    A.set_xticks([]); A.set_yticks([])
    A.set_title("(a) $N_8$: label points (red), diagram $\\mathcal{A}$ (black),\n"
                "band edge $F_{(2)}-F_{(1)}=\\eta$ (dashed)", fontsize=8.5)
    B = ax[1]
    bins = np.linspace(0, 0.6, 37)
    for name, col in [("N4", "tab:gray"), ("N8", "tab:blue"), ("N16", "tab:green")]:
        _, _, _, gp, r, e, _ = labels(L, NBH[name], S, a)
        B.hist(r, bins=bins, histtype="step", lw=1.3, color=col,
               label=f"{name}: $\\varepsilon={e:.1f}$, max $\\rho$ {r.max():.2f}")
        B.hist(gp, bins=bins, histtype="step", lw=0.9, ls="--", color=col)
    B.set_xlim(0, 0.6)
    B.text(0.59, B.get_ylim()[1] * 0.45, "band theorem: both ratios $\\leq 1$", ha="right", fontsize=7)
    B.set_xlabel("$\\rho=\\mathrm{dist}(q,\\mathcal{A})/\\eta$ (solid),  $\\gamma=|F_o(q)-F_u(q)|/\\eta$ (dashed)")
    B.set_ylabel("number of label points")
    B.legend(fontsize=7, frameon=False)
    B.set_title("(b) ratios to the band width", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_band_en.pdf"), dpi=300)
    print("fig_band eps", eps, "median eta", float(np.median(etas)), "max rho", float(rho.max()),
          "max gap ratio", float(gap.max()))


def fig_supports():
    from fibers.graphic import second_syzygy_top_combinatorial
    src = open(os.path.join(ROOT, "experiments", "zz_local_explore.py")).read().split('R = {"1d"')[0]
    ns = {"__file__": os.path.join(ROOT, "experiments", "zz_local_explore.py")}
    exec(src, ns)
    W, KK = 24, 1024
    D0, nb = ns["grid"](W, W, 3, 4)
    D = D0 * KK
    rng = np.random.default_rng(12)
    while True:
        S = rng.choice(len(D), 5, replace=False)
        C = rng.choice(KK, 5, replace=False)[:, None] + D[S]
        if ((C == C.min(0)).sum(0) == 1).all():
            break
    alpha = C.min(0)
    T, gens = generators_first_kernel(alpha, D, nb)
    t1 = np.bincount([g[0] for g in gens], minlength=len(D))
    t2 = second_syzygy_top_combinatorial(alpha, D, nb, gens, len(T))
    own = (alpha[T][:, None] + D[T]).argmin(0).reshape(W, W)
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 4.0))
    rr, cc = np.divmod(np.arange(len(D)), W)
    for a, t, title, col in [(ax[0], t1, "(a) first syzygy: $t_1(x)$, $\\beta_1=%d$" % t1.sum(), "tab:red"),
                             (ax[1], t2, "(b) second syzygy: $t_2(y)$, $\\beta_2=%d$" % t2.sum(), "tab:purple")]:
        a.imshow(own, cmap=CMAP, origin="lower", interpolation="nearest")
        m = t > 0
        a.scatter(cc[m], rr[m], s=6 + 9 * t[m], color=col, marker="s", linewidths=0)
        a.plot(T % W, T // W, "k*", ms=8)
        a.set_xticks([]); a.set_yticks([])
        a.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_supports_en.pdf"))
    print("supports beta1", int(t1.sum()), "beta2", int(t2.sum()), "max t1", int(t1.max()), "max t2", int(t2.max()))


if __name__ == "__main__":
    fig_supports()
    fig_band()
