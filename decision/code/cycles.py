"""Test the sharp cyclic ceiling, the energy frontier, and four-of-eight decisions."""

import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "language/code"))
from analyze import OUT, design, read
from bank_stats import costs
from completions import groups, setup


def orbit(n):
    perms = list(permutations(range(n)))
    where = {x: i for i, x in enumerate(perms)}
    ix = np.array([[where[x[t:] + x[:t]] for t in range(n)] for x in perms])
    return ix


def energy(x):
    # Column zero is the target. Euclidean cost over the whole score vector.
    z = x - x[:, [0]]
    w = np.sort(z[:, 1:])[:, ::-1]
    level = np.maximum(0, (w.cumsum(1) / np.arange(2, x.shape[1] + 1)).max(1))
    d = -np.maximum(z - level[:, None], 0)
    d[:, 0] = level
    assert np.allclose(d.sum(1), 0)
    assert np.all((z + d)[:, 1:] <= level[:, None] + 1e-8)
    # KKT multipliers are -d_j on nonreference constraints.
    assert np.allclose(d[:, 1:] * (z[:, 1:] + d[:, 1:] - level[:, None]), 0)
    return (d * d).sum(1)


def hit(x):
    return (x[:, 0] > np.max(x[:, 1:], axis=1) + 1e-8).astype(int)


def analyze(f, g, n, labels):
    ix = orbit(n)
    a = ix[0]

    def cap(v):
        return hit(v[:, a])

    delta = g - f
    inv = delta[:, ix].mean(-1)
    start = delta - inv
    cost = energy(f[:, a])
    assert np.allclose(cap(f), cap(f + inv))
    assert np.allclose(cap(g), cap(f + start))
    assert np.all((hit(g) == 0) | (cost <= (start**2).sum(1) + 1e-7))
    assert np.allclose((inv * start).sum(1), 0, atol=1e-7)
    assert np.array_equal(cost < 1e-16, cap(f) == 1)
    idx = design(n)
    assert np.allclose(np.ptp((delta @ idx["PA"])[:, a], axis=1), 0, atol=1e-7)
    return pd.DataFrame(
        dict(
            **labels,
            base=hit(f),
            end=hit(g),
            ceiling=cap(f),
            end_cap=cap(g),
            only_cycle=hit(f + inv),
            only_start=hit(f + start),
            only_area=hit(f + delta @ idx["PA"]),
            repairs=(hit(g) > hit(f)),
            needs_start=(hit(g) > cap(f)),
            cost=cost,
            start_energy=(start * start).sum(1),
        )
    )


def nested(m):
    raw = pd.read_csv(OUT / f"{m}-acl8.csv", dtype={"order": str})
    rows = raw.row.unique()
    w = np.zeros((len(rows), 8, 8))
    w[:, *np.where(~np.eye(8, dtype=bool))] = raw.score.to_numpy().reshape(
        len(rows), -1
    )
    w = (w - w.swapaxes(1, 2)) / 2
    i, j, subs, mats, _ = setup(8)
    full = mats["path"] @ w[:, i, j].T
    mx = np.stack([full[idx].max(1).T for idx in groups()], axis=1)
    a, b, _, small, _ = setup(4)
    mean = 0.5 * (w[:, subs[:, a], subs[:, b]] @ small["path"].T)
    d = analyze(
        mx.reshape(-1, 24),
        mean.reshape(-1, 24),
        4,
        {
            "model": m,
            "panel": "max_to_mean",
            "row": np.repeat(rows, 70),
            "doc": np.repeat(rows, 70),
            "subset": np.tile(np.arange(70), len(rows)),
        },
    )
    old = pd.read_csv(OUT / f"{m}-completions.csv")
    assert np.allclose(d.base.values.reshape(-1, 70).mean(1), old.long)
    assert np.allclose(d.end.values.reshape(-1, 70).mean(1), old.short)
    return d


def verify():
    rng = np.random.default_rng(19853)
    for n in range(3, 9):
        # Exhaust the directed-cycle witness, using only O(n*n!) storage.
        p = np.array(list(permutations(range(n))))
        inv = p.argsort(1)
        cycle = np.sign(np.roll(inv, -1, axis=1) - inv).sum(1)
        assert (cycle == n - 2).sum() == n and np.all(cycle[orbit(n)[0]] == n - 2)
        a = rng.normal(size=(n, n))
        b = a - a.T
        w = b - b.mean(1)[:, None] + b.mean(1)[None, :]
        i, j = np.triu_indices(n, 1)
        val = w[p[:, i], p[:, j]].sum(1)
        assert np.allclose(val, val[orbit(n)[:, 1]])
        energy(rng.normal(size=(1000, n)))
    x = rng.normal(size=(1000, 6))
    assert np.allclose(costs(x), energy(x[:, orbit(3)[0]]))


def main():
    verify()
    parts = []
    for m in ["qwen", "smol"]:
        for panel in ["acl4", "test4", "test5"]:
            ids, g, _ = read(m, panel)
            n = int(panel[-1])
            f = g - g @ design(n)["PA"]
            parts.append(
                analyze(
                    f,
                    g,
                    n,
                    {
                        "model": m,
                        "panel": panel,
                        "row": ids.row,
                        "doc": ids.article,
                        "subset": 0,
                    },
                )
            )
        parts.append(nested(m))
    result = pd.concat(parts)
    result.to_csv(ROOT / "results/cycles.csv", index=False)
    agg = result.groupby(["model", "panel"]).mean().iloc[:, 3:]
    agg.to_csv(ROOT / "results/cycle-summary.csv")
    print(agg.round(4).to_string())


if __name__ == "__main__":
    main()
