"""Identify the max-versus-mean contribution using the same 56 edge scores."""

from functools import lru_cache
from itertools import permutations

import numpy as np
import pandas as pd
from analyze import OUT, center, design, summarize
from long_stats import setup
from pair_rank import top


@lru_cache(None)
def groups():
    p = np.array(list(permutations(range(8))))
    inverse = p.argsort(axis=1)
    _, _, subsets, decoders, _ = setup(8)
    small = setup(4)[3]["path"]
    pairs = np.triu_indices(4, 1)
    matrices = []
    for subset in subsets:
        order = inverse[:, subset].argsort(1)
        # Base 4 encoding is increasing in lexicographic order.
        code = order @ np.array([64, 16, 4, 1])
        ix = code.argsort().reshape(24, -1)
        assert np.array_equal(
            order[ix], np.broadcast_to(design(4)["p"][:, None, :], (24, 1680, 4))
        )
        coeff = decoders["path"][ix].mean(1)
        # Verify the conditional expectation identity on all 28 basis edges.
        expected = np.zeros_like(coeff)
        i, j = subset[pairs[0]], subset[pairs[1]]
        edges = list(zip(*np.triu_indices(8, 1)))
        expected[:, [edges.index(e) for e in zip(i, j)]] = 0.5 * small
        assert np.array_equal(expected, coeff)
        matrices.append(ix)
    return matrices


def run(model):
    raw = pd.read_csv(OUT / f"{model}-acl8.csv", dtype={"order": str})
    base = pd.read_csv(OUT / f"{model}-acl8-metrics.csv")
    assert np.array_equal(base.row, raw.row.unique())
    f = np.zeros((len(base), 8, 8))
    f[:, *np.where(~np.eye(8, dtype=bool))] = raw.score.to_numpy().reshape(
        len(base), -1
    )
    w = (f - f.swapaxes(1, 2)) / 2
    i, j, subs, mats, _ = setup(8)
    z = mats["path"] @ w[:, i, j].T
    # Avoid building all papers x 70 subsets x 40,320 scores at once.
    maxima = np.stack([z[idx].max(1).T for idx in groups()], axis=1)
    a, b, _, short, _ = setup(4)
    mean = 0.5 * (w[:, subs[:, a], subs[:, b]] @ short["path"].T)
    d = design(4)
    g = center(maxima - mean)
    area = g @ d["PA"]
    pos = g @ d["P"]
    rem = g - pos - area

    def hit(t):
        return top(t.reshape(-1, 24)).reshape(len(base), 70).mean(1)

    def energy(x):
        return (x * x).mean((1, 2))

    start = hit(mean)
    end = hit(maxima)
    assert np.allclose(start, base.path_short_four)
    assert np.allclose(end, base.path_long_four)
    assert np.allclose(energy(g), energy(area) + energy(pos) + energy(rem))
    table = dict(
        row=base.row,
        cluster=base.row,
        short=start,
        long=end,
        change=end - start,
        total=energy(g),
    )
    for label, delta in [("position", pos), ("area", area), ("rest", rem)]:
        table[label] = energy(delta)
        remove = hit(maxima - delta)
        alone = hit(mean + delta)
        table["without_" + label] = remove
        table["remove_" + label] = remove - end
        table["only_" + label] = alone
        table["add_" + label] = alone - start
        table["keep_" + label] = alone - end
        table["versus_short_" + label] = remove - start
    result = pd.DataFrame(table)
    result.to_csv(OUT / f"{model}-completions.csv", index=False)
    return summarize(result, model, "acl8")


if __name__ == "__main__":
    rows = []
    for key in ["qwen", "smol"]:
        if (OUT / f"{key}-acl8-metrics.csv").exists():
            rows.extend(run(key))
    report = pd.DataFrame(rows)
    report.to_csv(OUT / "completions.csv", index=False)
    print(report.round(5).to_string(index=False))
