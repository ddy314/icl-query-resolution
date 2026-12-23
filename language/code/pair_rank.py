"""Rank paragraphs from pair scores alone. No fitted coefficient or label use."""

import numpy as np
import pandas as pd
from analyze import MODELS, OUT, design, read, summarize


def top(z):
    diff = z - z[:, :1]
    return (diff.max(axis=1) < 1e-7) / (np.abs(diff) < 1e-7).sum(axis=1)


def ranks(short, n):
    d = design(n)
    p = d["p"]
    w = short @ d["contrast"]
    W = np.zeros((len(short), n, n))
    i, j = d["edges"].T
    W[:, i, j] = w
    W[:, j, i] = -w
    net = W.mean(axis=2)
    linear = net[:, p] @ (n - 1 - 2 * np.arange(n))
    area = w @ d["A"].T
    allpairs = w @ d["X"].T
    path = W[:, p[:, :-1], p[:, 1:]].sum(axis=-1)
    assert np.allclose(linear + area, allpairs)
    assert np.allclose(path @ d["PA"], 6 / n * area)
    assert np.allclose(linear @ d["P"], linear)
    return dict(
        linear=linear, allpairs=allpairs, path=path, removed=path - 6 / n * area
    )


def run(key, panel):
    ids, full, short = read(key, panel)
    hit = {method: top(x) for method, x in ranks(short, int(panel[-1])).items()}
    hit["full"] = top(full)
    tab = pd.DataFrame(dict(row=ids.row, cluster=ids.article, **hit))
    tab["all_gain"] = tab.allpairs - tab.linear
    tab["path_gain"] = tab.path - tab.removed
    tab["path_vs_all"] = tab.path - tab.allpairs
    tab["full_vs_path"] = tab.full - tab.path
    tab.to_csv(OUT / f"{key}-{panel}-ranking.csv", index=False)
    return summarize(tab, key, panel)


if __name__ == "__main__":
    d = pd.DataFrame(
        sum((run(m, p) for m in MODELS for p in ["test4", "acl4", "test5"]), [])
    )
    d.to_csv(OUT / "ranking.csv", index=False)
    print(
        d.pivot(index=["model", "panel"], columns="metric", values="value")
        .round(4)
        .to_string()
    )
