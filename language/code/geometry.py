"""Exact orthogonal projectors on a complete permutation orbit."""

from functools import lru_cache
from itertools import combinations, permutations

import numpy as np


def proj(x):
    return x @ np.linalg.pinv(x, rcond=1e-10)


@lru_cache(None)
def design(n):
    p = np.asarray(list(permutations(range(n))))
    edges = np.asarray(list(combinations(range(n), 2)))
    m = len(p)
    inv = p.argsort(1)
    X = np.sign(inv[:, edges[:, 1]] - inv[:, edges[:, 0]]).astype(float)
    B = (np.eye(n)[edges[:, 0]] - np.eye(n)[edges[:, 1]]).T
    C = np.eye(len(edges)) - B.T @ B / n
    positions = np.eye(n)[p].reshape(m, -1)
    P = proj(positions) - 1 / m
    A = X @ C
    PA = 3 * A @ A.T / m
    neigh = np.eye(n * n)[n * p[:, :-1] + p[:, 1:]]
    N = proj(np.column_stack((positions, neigh.sum(1))))
    Nslot = proj(np.column_stack((positions, neigh.reshape(m, -1))))
    R = (np.eye(m) - N) @ A
    Rs = (np.eye(m) - Nslot) @ A
    PR = proj(R)
    PS = proj(Rs) if n >= 5 else np.zeros_like(P)
    patterns = np.asarray(list(permutations(range(n), 2)))
    pair = np.stack(
        [np.all(patterns[:, None] == v[None], axis=-1) for v in (edges, edges[:, ::-1])]
    )
    # A two-block prompt provides one antisymmetric contrast per unordered edge.
    contrast = (pair[0].astype(float) - pair[1].astype(float)) * 0.5
    return dict(
        p=p,
        edges=edges,
        B=B,
        C=C,
        X=X,
        A=A,
        P=P,
        PA=PA,
        N=N,
        Nslot=Nslot,
        PR=PR,
        PS=PS,
        R=R,
        Rs=Rs,
        contrast=contrast,
    )


def check():
    for n in [4, 5]:
        d = design(n)
        B, C, X, A = d["B"], d["C"], d["X"], d["A"]
        P, PA, N, Ns = d["P"], d["PA"], d["N"], d["Nslot"]
        m = len(X)
        assert np.allclose(X.T @ X / m, (np.eye(len(C)) + B.T @ B) / 3)
        assert np.allclose(B @ C, 0) and np.allclose(A.T @ A / m, C / 3)
        assert np.allclose(P @ PA, 0)
        assert np.allclose(PA @ A, A)
        assert np.linalg.matrix_rank(P) == (n - 1) ** 2
        assert np.linalg.matrix_rank(PA) == (n - 1) * (n - 2) // 2
        for name in ("P", "PA", "N", "Nslot", "PS", "PR"):
            H = d[name]
            assert np.allclose(H, H.T) and np.allclose(H @ H, H)
        pairwise = np.zeros((n, n, len(C)))
        for i, (s, t) in enumerate(d["edges"]):
            pairwise[s, t] = C[i]
            pairwise[t, s] = -C[i]
        p = d["p"]
        T = pairwise[p[:, :-1], p[:, 1:]]
        K = np.eye(n - 1)
        K += (np.eye(n - 1, k=1) + np.eye(n - 1, k=-1)) / (n - 2)
        b = np.linalg.solve(K, np.ones(n - 1))
        assert np.allclose(Ns @ A, np.einsum("ntd,t->nd", T, b))
        assert np.allclose(N @ A, T.sum(1) * (n - 1) / (n + 1))
        ratio = 1 - 6 * b.sum() / (n * (n - 1))
        assert np.isclose(np.linalg.norm(d["Rs"]) ** 2 / np.linalg.norm(A) ** 2, ratio)
        assert np.isclose(ratio, 0 if n == 4 else 2 / 11)
        assert np.allclose(d["PS"] @ Ns, 0)
        assert np.allclose(d["PR"] @ N, 0)
        print(
            f"n={n}, ranks of slot / area / local / slot-local / remaining area",
            [round(d[k].trace()) for k in ("P", "PA", "N", "Nslot", "PS")],
            "fraction",
            ratio,
        )


if __name__ == "__main__":
    check()
