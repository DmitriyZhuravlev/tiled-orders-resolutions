# Code for "Minimal projective resolutions of irreducible lattices over tiled orders of integer metrics: Voronoi diagrams, trees and odd cycles"

Python programs behind the computational checks (Appendix B) and the computed figures (Figs. 1–2) of the paper by
V. Zhuravlev and D. Zhuravlev. None of the proofs depend on these computations.

The code was written by Dmitriy Zhuravlev and is released under the MIT licence.

## Layout

```
src/fibers/      library
  syzygy.py        pointwise formula for beta_1, seeds (Theorem 4.1)
  syzygy2.py       minimal generators of the first syzygy, labels (x, u) (Theorem 4.4)
  recursion.py     recursion through initial subspaces (Theorem 6.1)
  graphic.py       combinatorial initial subspaces of the graphic matroid (Corollary 6.3)
  lattices.py      exact minimal resolutions over Z_(p) (Smith normal forms)
  tiled.py         tiled orders from exponent matrices, quivers, Gorenstein test
  tiled_gldim.py   resolutions and global dimension of any reduced tiled order (Section 6.2)
experiments/     one script per check; each writes runs/<script>.json
runs/            the results used in the paper
figures/         make_figures_en.py: Figs. 1 and 2 of the paper
```

## Installation

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

The computations used Python 3.14.10 with the versions in `requirements.txt`. CuPy is optional: without it,
`zz_eta_sharpness.py` runs on the CPU and gives the same result.

## Paper item → script

| Paper | Script(s) | Output |
| :--- | :--- | :--- |
| Theorem 4.1 (pointwise formula) vs exact solver | `zz_local_explore.py` | `runs/zz_local_explore.json` |
| Theorem 4.4 (entry points), 19,600 points | `zz_entry_points.py` | `runs/zz_entry_points.json` |
| Labels vs Delaunay graph, unlabelled pairs | `zz_label_graph.py`, `zz_missing_pairs.py` | `runs/zz_label_graph.json`, `runs/zz_missing_pairs.json` |
| Theorem 5.2 (band), first check, 3654 points | `zz_continuum_bound.py` | `runs/zz_continuum_bound.json` |
| Remark 5.3, rho = dist(q, A)/eta, 44,883 points | `zz_eta_sharpness.py` | `runs/zz_eta_sharpness.json` |
| Theorem 6.1 (recursion) vs Smith normal forms | `zz_recursion.py` | `runs/zz_recursion.json` |
| Corollary 6.3 (second syzygy) | `zz_beta2.py`, `zz_beta2_comb.py` | `runs/zz_beta2.json` |
| Theorem 7.1 (trees), paths | `zz_tree_resolution.py`, `zz_1d_resolution.py` | `runs/zz_tree_resolution.json`, `runs/zz_1d_resolution.json` |
| Proposition 8.1 (antipodal echo) | `zz_echo.py` | `runs/zz_echo.json` |
| Theorem 8.2 (odd cycles): closure of the families, L ≤ 41 | `zz_cycle_closure.py` | `runs/zz_cycle_closure.json` |
| Table B1: odd and even unit cycles, parity table | `zz_cycle_families.py` | `runs/zz_cycle_families.json` |
| Table B1: random weighted cycle fields (pd cap 6) | `zz_cycle_pd.py` | `runs/zz_cycle_pd.json` |
| Echo criterion on cycles; trees, cycles, unicyclic graphs | `zz_cycle_criterion.py`, `zz_growth_topology.py` | `runs/zz_cycle_criterion.json`, `runs/zz_growth_topology.json` |
| Global dimension procedure, theorems of [cdkkmz2, §9] | `zz_kyiv_theorems.py` | `runs/zz_kyiv_theorems.json` |
| Gorenstein graph metrics, regularity (2923 graphs) | `kyiv_graphs.py` | `runs/kyiv_graphs.json` |
| Figs. 1 and 2 | `figures/make_figures_en.py` | `figures/fig_band_en.pdf`, `figures/fig_supports_en.pdf` |

Theorem numbers refer to the submitted version of the paper. Run each script from the repository root, for example

```bash
python3 experiments/zz_eta_sharpness.py
python3 figures/make_figures_en.py
```

All random choices use fixed seeds, so the outputs in `runs/` can be reproduced (apart from timing fields). The
bipartite and diagonal-grid examples of Table B1 have no script of their own; their Betti numbers can be
recomputed with `fibers.recursion.resolution_betti`.

## Licence

MIT, see `LICENSE`.

## Companion note

The folder `growth_note/` contains the code and results for the note *Exponential distance matrices and the growth
of resolutions over tiled orders* by D. Zhuravlev and V. Zhuravlev; see `growth_note/README.md`.
