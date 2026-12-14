# Code for "Exponential distance matrices and the growth of resolutions over tiled orders"

Python programs behind the computations (Section 8) of the note by V. Zhuravlev and D. Zhuravlev. None of the proofs
depend on these computations. The code is released under the MIT licence of this repository (`../LICENSE`); it
needs numpy, scipy, networkx and sympy (`../requirements.txt`, Python 3.14).

Run each script from the repository root; it writes its result to `growth_note/runs/`, for example

```bash
python3 growth_note/hQ_partial_cubes.py enum 10
python3 growth_note/hK5_k4sub.py 9
```

Betti numbers are computed over F_32003 by graded minimal resolutions over the distance algebra; determinants
det Z(q) of the exponential distance matrix are exact (interpolation at roots of unity or modulo several primes,
checked by exact evaluation).

| Note | Script | Output |
| :--- | :--- | :--- |
| Theorem 3.1 (Euler characteristics), Theorem 4.1 | `hK_weighting.py` | `runs/hK.json` |
| Table 2, all connected graphs with at most 7 vertices | `hK2_fast.py` | `runs/hK2_fast.json` |
| Table 2, random graphs with 6 to 14 vertices | `hK4_random.py` | `runs/hK4.json` |
| Evidence for Conjecture 6.3 (growth law) | `hK3_growth_law.py` | `runs/hK3.json` |
| Example 6.1 (full subdivision of K4) | `hK5_k4sub.py STEPS` | `runs/hK5_k4sub.json` |
| Table 3, all partial cubes with N vertices, COM test | `hQ_partial_cubes.py enum N` (N = 4..12) | `runs/hQ_enumN.json` |
| Example 6.2, Knauer-Marc minors Q_n^{-*}, Q_n^{--}(m) | `hQ_partial_cubes.py family`, `family5` | `runs/hQ_family.json`, `runs/hQ_family5.json` |
| Example 6.2, Betti numbers on Q_4^{-*}, Q_4^{--}(1), Q_4^{--}(2) | `hQ_partial_cubes.py growth NAME STEPS` | `runs/hQ_growth.jsonl` |
| Lemma 7.3, Theorems 7.2 and 7.4 (domination, trees and products) | `hK6_domination.py` | `runs/hK6.json` |
| Remark 3.3 (pi-adic thickenings) | `hL_thickening.py` | `runs/hL.json` |

Helper modules: `betti.py`, `hG_magnitude.py`, `hG2_graded.py` (graded resolutions over the distance algebra) and
`hK2_census.py` (Djokovic-Winkler test for partial cubes). The census for N = 12 takes about half an hour on one
CPU core.
