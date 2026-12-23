"""A separate, label-free decoder test on 256 abstracts with eight sentences.

Do not build an 8! by 8! projector. Score linear functions of the 28 skew
edges and average the evaluation metrics over all maximizing orders.
"""

from functools import lru_cache
from itertools import combinations, permutations

import numpy as np
import pandas as pd
from analyze import OUT, summarize
from pair_rank import ranks


@lru_cache(None)
def setup(n):
    p = np.array(list(permutations(range(n))))
    inv = p.argsort(axis=1)
    i, j = np.triu_indices(n, 1)
    B = (np.eye(n)[i] - np.eye(n)[j]).T
    C = np.eye(len(i)) - B.T @ B / n
    diff = inv[:, j] - inv[:, i]
    X = np.sign(diff).astype(float)
    path = X * (np.abs(diff) == 1)
    A = X @ C
    scores = dict(linear=X - A, allpairs=X, path=path, removed=path - (6 / n) * A)
    # Each column gives a score vector from a single unit edge.
    assert np.allclose(3 * A.T @ A / len(p), C)
    assert np.allclose(A.T @ scores["removed"], 0)
    assert np.allclose(A.T @ scores["linear"], 0)
    subsets = np.array(list(combinations(range(n), 4)))
    ordered = np.column_stack(
        [(np.diff(inv[:, sub], axis=1) > 0).all(1) for sub in subsets]
    )
    pair = (diff > 0).mean(1)
    # Each pair occurs equally often across the four-element subsets.
    assert np.allclose(
        pair,
        np.mean(
            [
                (np.diff(inv[:, sub], axis=1) > 0).mean(1)
                for sub in combinations(range(n), 2)
            ],
            axis=0,
        ),
    )
    exact = np.zeros(len(p))
    exact[0] = 1
    metrics = np.column_stack([pair, ordered.mean(1), exact])
    return i, j, subsets, scores, metrics


def evaluate(w, n):
    i, j, _, scores, metrics = setup(n)
    edges = w[:, i, j]
    out = {}
    for method, mat in scores.items():
        vals = []
        for k in range(0, len(edges), 128):
            z = edges[k : k + 128] @ mat.T
            hits = (np.abs(z - z.max(axis=1, keepdims=True)) < 1e-7).astype(float)
            vals.append((hits @ metrics) / hits.sum(1, keepdims=True))
        out[method] = np.concatenate(vals)
    return out


def run(model):
    raw = pd.read_csv(OUT / f"{model}-acl8.csv", dtype={"order": str})
    ids = raw.row.unique()
    assert len(ids) == 256 and np.array_equal(raw.row, np.repeat(ids, 56))
    assert raw.order.tolist() == [f"{i}{j}" for i, j in permutations(range(8), 2)] * 256
    for panel in ("gap", "acl4"):
        assert not set(ids) & set(pd.read_csv(OUT / f"{model}-{panel}.csv").row)
    i, j = np.where(~np.eye(8, dtype=bool))
    F = np.zeros((len(ids), 8, 8))
    F[:, i, j] = raw.score.to_numpy().reshape(len(ids), -1)
    W = (F - F.swapaxes(1, 2)) / 2
    assert np.isfinite(W).all()
    subs = setup(8)[2]
    # Each short decoder only sees the principal submatrix for its four items.
    small = W[:, subs[:, :, None], subs[:, None, :]].reshape(-1, 4, 4)
    long = evaluate(W, 8)
    short = evaluate(small, 4)
    # Cross-check the smaller edge matrices against the dense orbit implementation.
    si, sj = np.where(~np.eye(4, dtype=bool))
    ref = ranks(small[:100, si, sj], 4)
    ii, jj, _, maps, _ = setup(4)
    for m in ref:
        assert np.allclose(ref[m], small[:100, ii, jj] @ maps[m].T)
    table = dict(row=ids, cluster=ids)
    for m, u in long.items():
        v = short[m].reshape(len(ids), len(subs), 3).mean(1)
        table[m + "_exact8"] = u[:, 2]
        for col, tag in enumerate(["pair", "four"]):
            table[m + "_short_" + tag] = v[:, col]
            table[m + "_long_" + tag] = u[:, col]
            table[m + "_delta_" + tag] = u[:, col] - v[:, col]
    for a, b, code in [("allpairs", "linear", "all"), ("path", "removed", "path")]:
        for part in [
            "long_four",
            "short_four",
            "delta_four",
            "long_pair",
            "short_pair",
            "delta_pair",
            "exact8",
        ]:
            table[code + "_adv_" + part] = table[a + "_" + part] - table[b + "_" + part]
    t = pd.DataFrame(table)
    t.to_csv(OUT / f"{model}-acl8-metrics.csv", index=False)
    return summarize(t, model, "acl8")


if __name__ == "__main__":
    t = pd.DataFrame(
        sum((run(k) for k in ["qwen", "smol"] if (OUT / f"{k}-acl8.csv").exists()), [])
    )
    if len(t):
        t.to_csv(OUT / "long.csv", index=False)
        print(t.round(5).to_string(index=False))
