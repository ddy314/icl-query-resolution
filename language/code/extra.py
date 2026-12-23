"""Secondary checks from the same complete score tables, without new training."""

from functools import lru_cache

import numpy as np
import pandas as pd
from analyze import MODELS, OUT, center, design, read, summarize
from scipy.special import logsumexp


@lru_cache(None)
def index(n):
    d = design(n)
    p = d["p"]
    addr = {tuple(q): i for i, q in enumerate(p)}
    # Permute the names of the blocks, never their positional indices.
    maps = np.array([[addr[tuple(perm[q])] for q in p] for perm in p])
    swaps = []
    for a, b in d["edges"]:
        q = np.arange(n)
        q[a], q[b] = q[b], q[a]
        swaps.append(addr[tuple(q)])
    if n == 4:
        cyclic = np.zeros_like(d["PA"])
        for i, q in enumerate(p):
            for j in range(n):
                cyclic[i, addr[tuple(np.roll(q, j))]] += 1 / (2 * n)
                cyclic[i, addr[tuple(np.roll(q[::-1], j))]] -= 1 / (2 * n)
        assert np.allclose(cyclic, d["PA"])
    return maps, swaps


def extras(key, panel):
    n = int(panel[-1])
    d = design(n)
    ids, z, parts = read(key, panel)
    x = center(z)
    a = x @ d["PA"]
    rec = pd.read_csv(OUT / f"{key}-{panel}-metrics.csv")
    assert np.array_equal(ids.row, rec.row)
    rows = {}
    maps, swaps = index(n)
    w = parts @ d["contrast"]
    u = w @ d["A"].T * rec.alpha.iloc[0]
    assert np.allclose((u**2).mean(1), rec.pair * rec.alpha**2)

    def hit(t):
        diff = t - t[..., :1]
        return (diff.max(axis=-1) < 1e-7) / (np.abs(diff) < 1e-7).sum(axis=-1)

    def rank(t):
        diff = t - t[..., :1]
        return 1 + (diff > 1e-7).sum(-1) + 0.5 * ((np.abs(diff) < 1e-7).sum(-1) - 1)

    def nll(t):
        return logsumexp(t - t[..., :1], axis=-1)

    def binary(name, m):
        rows["binary_" + name] = ((m > 0) + 0.5 * (m == 0)).mean(1)
        rows["binary_nll_" + name] = np.logaddexp(0.0, -m).mean(1)

    binary("short", 2 * w)
    for tag, f in [
        ("full", x),
        ("minus", x - a),
        ("minus_pair", x - u),
        ("restored", x - a + u),
    ]:
        binary(tag, f[:, :1] - f[:, swaps])
    for tag in ("short", "minus", "minus_pair"):
        rows["binary_diff_" + tag] = rows["binary_full"] - rows["binary_" + tag]
        rows["binary_nll_diff_" + tag] = (
            rows["binary_nll_" + tag] - rows["binary_nll_full"]
        )
    for tag, h in [("area", a), ("pair", u)]:
        # Each null edit preserves all centered moments and the norm per paragraph.
        control = x[:, None, :] - h[:, maps[1:]]
        rows["null_hit_" + tag] = hit(control).mean(1)
        rows["null_hit_adv_" + tag] = rows["null_hit_" + tag] - hit(x - h)
        rows["null_rank_adv_" + tag] = rank(x - h) - rank(control).mean(1)
        rows["rank_drop_" + tag] = rank(x - h) - rank(x)
        rows["null_nll_adv_" + tag] = nll(x - h) - nll(control).mean(1)
    rows["restored"] = hit(x - a + u)
    rows["restore_gain"] = hit(x - a + u) - hit(x - a)
    rows["restore_cost"] = nll(x - a + u) - nll(x)
    rows["no_fit_err"] = ((a - w @ d["A"].T) ** 2).mean(1)
    rows["adj_err"] = ((a - (6 / n) * w @ d["A"].T) ** 2).mean(1)
    rows["hare"] = ((a) ** 2).mean(1)
    rows["cluster"] = ids.article
    rows["row"] = ids.row
    return pd.DataFrame(rows)


def cross(source, target, panel):

    def data(panel):
        k = int(panel[-1])
        d = design(k)
        labels, y, _ = read(target, panel)
        labels2, _, short = read(source, panel)
        assert np.array_equal(labels.row, labels2.row)
        a = y @ d["PA"]
        p = short @ d["contrast"] @ d["A"].T
        return labels, center(y), a, p

    _, _, av, pv = data("dev4")
    alpha = np.sum(av * pv) / np.sum(pv**2)
    ids, y, a, p = data(panel)
    h = alpha * p

    def hit(t):
        return (t.argmax(1) == 0).astype(float)

    tab = pd.DataFrame(
        dict(
            cluster=ids.article,
            row=ids.row,
            alpha=alpha,
            error=((a - h) ** 2).mean(1),
            area=(a * a).mean(1),
            total=(y * y).mean(1),
            predicted=(h * h).mean(1),
            crosscov=(h * a).mean(1),
            drop=hit(y) - hit(y - h),
            gain=hit(y - a + h) - hit(y - a),
            nll_change=logsumexp(y - h, 1) - logsumexp(y, 1) + h[:, 0],
        )
    )
    return tab


def run():
    rows = []
    transfers = []
    for key in MODELS:
        for panel in ["test4", "test5", "acl4"]:
            if not (OUT / f"{key}-{panel}-metrics.csv").exists():
                continue
            t = extras(key, panel)
            t.to_csv(OUT / f"{key}-{panel}-extra.csv", index=False)
            rows.extend(summarize(t, key, panel))
            for other in MODELS:
                if other == key or not (OUT / f"{other}-{panel}-metrics.csv").exists():
                    continue
                table = cross(other, key, panel)
                transfers.extend(summarize(table, other + "->" + key, panel))
    pd.DataFrame(rows).to_csv(OUT / "extra.csv", index=False)
    pd.DataFrame(transfers).to_csv(OUT / "cross.csv", index=False)


if __name__ == "__main__":
    run()
