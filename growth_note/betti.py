"""Beta_0 and beta_1 of an irreducible lattice M(alpha) over Lambda(d) for a unit-weight graph metric, by the pointwise
formula (Thm 4.1): t(x) = (|T|-1) - dim sum_{z in Nb(x)} U_z, with dim sum = |B| - dim(annihilator) computed
combinatorially (B = union of the A_z(x); a functional vanishes on k^A iff it is 0 on A, and on
{w in k^A: sum_{S(z)} w = 0} iff it is 0 on A minus S(z) and constant on S(z))."""
import numpy as np


def seeds_of(alpha, nbrs):
    return np.array([j for j in range(len(alpha)) if all(alpha[j] < alpha[k] + 1 for k in nbrs[j])], dtype=np.int64)


def owners(alpha, D, T):
    C = alpha[T][:, None] + D[T]  # (|T|, N)
    return C == C.min(0, keepdims=True), C


def beta01(alpha, D, nbrs):
    """alpha: (N,) int 1-Lipschitz; D: (N,N) int graph metric; nbrs: list of neighbour lists. Returns (beta0, beta1,
    t) with t the per-vertex multiplicities of the projective cover of Omega^1."""
    alpha = np.asarray(alpha)
    T = seeds_of(alpha, nbrs)
    if len(T) < 2:
        return len(T), 0, np.zeros(len(alpha), np.int64)
    Own, _ = owners(alpha, D, T)  # Own[s_idx, x]
    DT = D[T]  # (|T|, N)
    t = np.zeros(len(alpha), np.int64)
    for x in range(len(alpha)):
        B = np.zeros(len(T), bool)
        forced = np.zeros(len(T), bool)
        Ss = []
        for z in nbrs[x]:
            A = DT[:, z] + D[z, x] == DT[:, x]
            S = Own[:, z]
            B |= A
            if (S & ~A).any():
                forced |= A
            else:
                forced |= A & ~S
                Ss.append(S)
        # union the S-sets that intersect; a group survives if none of its members is forced
        groups = []
        for S in Ss:
            merged = S.copy()
            rest = []
            for g in groups:
                if (g & merged).any():
                    merged |= g
                else:
                    rest.append(g)
            groups = rest + [merged]
        ann = sum(1 for g in groups if not (g & forced).any())
        t[x] = (len(T) - 1) - (int(B.sum()) - ann)
    return len(T), int(t.sum()), t


def grid_graph(n):
    idx = np.arange(n * n).reshape(n, n)
    yy, xx = np.divmod(np.arange(n * n), n)
    D = np.abs(yy[:, None] - yy[None]) + np.abs(xx[:, None] - xx[None])
    nbrs = []
    for i in range(n * n):
        y, x = yy[i], xx[i]
        nbrs.append([idx[a, b] for a, b in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)) if 0 <= a < n and 0 <= b < n])
    return D, nbrs


def graph_metric(nbrs):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import shortest_path
    rows = [i for i, nb in enumerate(nbrs) for _ in nb]
    cols = [j for nb in nbrs for j in nb]
    A = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(nbrs), len(nbrs)))
    return shortest_path(A, unweighted=True).astype(np.int64)


def _selftest():
    # cycles: M(-d_x); odd cycle -> beta1 = 3 (Cor. odd-inj), even cycle -> projective (one seed)
    for L, want in ((5, 3), (7, 3), (6, 0), (8, 0)):
        nb = [[(i - 1) % L, (i + 1) % L] for i in range(L)]
        D = graph_metric(nb)
        b0, b1, _ = beta01(-D[0], D, nb)
        assert b1 == want, (L, b0, b1)
    # grid (bipartite): M_uv = M(min(d_u, d_v)) is 1-periodic -> beta1 = 2 (Prop. bipartite)
    D, nb = grid_graph(7)
    for u, v in ((0, 1), (24, 25), (10, 17)):
        b0, b1, _ = beta01(np.minimum(D[u], D[v]), D, nb)
        assert (b0, b1) == (2, 2), (u, v, b0, b1)
    # paths theorem: beta1 = sum g_i, g_i = 1 if the cell boundary passes through a vertex, else 2
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = 30
        nb = [[j for j in (i - 1, i + 1) if 0 <= j < n] for i in range(n)]
        D = graph_metric(nb)
        s = np.sort(rng.choice(np.arange(2, n - 2), 4, replace=False))
        if np.diff(s).min() < 3:
            continue
        a = rng.integers(0, 2, 4)
        alpha = (a[:, None] + D[s]).min(0)
        T = seeds_of(alpha, nb)
        if len(T) != 4:
            continue
        Own, _ = owners(alpha, D, T)
        if any(Own[:, j].sum() > 1 for t_ in T for j in nb[t_]):
            continue
        g = 0
        for i in range(3):
            c1, c2 = a[i] + D[s[i]], a[i + 1] + D[s[i + 1]]
            seg = range(s[i], s[i + 1] + 1)
            g += 1 if any(c1[x] == c2[x] for x in seg) else 2
        assert beta01(alpha, D, nb)[1] == g
    print("selftest ok")


if __name__ == "__main__":
    _selftest()
