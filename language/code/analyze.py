"""Orbit projections, independent transfer, paired cluster bootstrap."""

import sys
from itertools import permutations
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd
from geometry import check, design
from scipy.special import expit, logsumexp

OUT = Path(__file__).resolve().parents[1] / "results"
MODELS = ["pythia", "qwen", "smol"]


def read(model, panel):
    path = OUT / f"{model}-{panel}.csv"
    d = pd.read_csv(path, dtype={"order": str, "labels": str})
    n = 5 if panel == "test5" else 4
    base = list(permutations(range(n))) + list(permutations(range(n), 2))
    seq = ["".join(map(str, p)) for p in base]
    groups = {"dev4": 48, "test4": 192, "test5": 40, "acl4": 128, "sst": 128}[panel]
    extra = 2 if panel == "sst" else 1
    assert d.order.to_list() == seq * (groups * extra)
    assert (
        d.row.nunique() == groups
        and (d.groupby("row").size() == len(base) * extra).all()
    )
    assert np.all(np.isfinite(d.select_dtypes(include=np.number)))
    assert d[d.order.str.len() == n].groupby("row").tokens.nunique().max() == 1
    one = d.iloc[:: len(base) * extra].reset_index(drop=True)
    if panel == "sst":
        assert d.positive.to_list() == (["A"] * len(base) + ["B"] * len(base)) * groups
        z = d.logit_a_minus_b.to_numpy().reshape(groups, 2, -1)
        # The same review has two different label codes across the two prompts.
        q = expit(z * np.array([1, -1])[None, :, None])
        return one, q[:, :, :24], q[:, :, 24:]
    z = d.score.to_numpy().reshape(groups, -1)
    return one, z[:, : factorial(n)], z[:, factorial(n) :]


def center(x):
    return x - x.mean(axis=-1, keepdims=True)


def mse(x):
    return (x * x).mean(axis=-1)


def wikiscores(z, parts, n, alpha=None):
    D = design(n)
    x = center(z)
    a = x @ D["PA"]
    pos = x @ D["P"]
    r = x @ D["PR"]
    rs = x @ D["PS"]
    independent = (parts @ D["contrast"]) @ D["A"].T
    if alpha is None:
        alpha = np.sum(independent * a) / np.sum(independent**2)
    fitted = alpha * independent
    assert np.allclose(fitted @ D["PA"], fitted)
    assert np.allclose(mse(x), mse(a) + mse(pos) + mse(x - a - pos))
    tab = dict(
        total=mse(x),
        position=mse(pos),
        area=mse(a),
        rest=mse(x - pos - a),
        local_res=mse(r),
        strict_res=mse(rs),
        error=mse(a - fitted),
        product=(independent * a).mean(1),
        pair=mse(independent),
        margin=x[:, 0],
        area_margin=a[:, 0],
        local_margin=r[:, 0],
        strict_margin=rs[:, 0],
        pair_margin=fitted[:, 0],
        alpha=alpha,
    )

    def score(label, b):
        diff = b - b[:, :1]
        # Average over ties, including score components with exact symmetries.
        ties = (np.abs(diff) < 1.0e-7).sum(1)
        better = (diff > 1.0e-7).sum(1)
        tab["hit_" + label] = (better == 0) / ties
        tab["rank_" + label] = better + (1 + ties) / 2
        tab["nll_" + label] = logsumexp(diff, axis=1)

    for label, b in [
        ("full", x),
        ("minus", x - a),
        ("position", pos),
        ("area", a),
        ("minus_pair", x - fitted),
        ("minus_local", x - r),
        ("pairs", independent),
        ("minus_strict", x - rs),
        ("plus_pair", x + fitted),
    ]:
        score(label, b)
    tab.update(
        drop=tab["hit_full"] - tab["hit_minus"],
        pair_drop=tab["hit_full"] - tab["hit_minus_pair"],
        strict_drop=tab["hit_full"] - tab["hit_minus_strict"],
        local_drop=tab["hit_full"] - tab["hit_minus_local"],
        nll_cost=tab["nll_minus"] - tab["nll_full"],
        pair_nll_cost=tab["nll_minus_pair"] - tab["nll_full"],
        local_nll_cost=tab["nll_minus_local"] - tab["nll_full"],
        strict_nll_cost=tab["nll_minus_strict"] - tab["nll_full"],
    )
    return pd.DataFrame(tab), alpha


def sstscores(one, q, pairs):
    D = design(4)
    z = center(q)
    a = z @ D["PA"]
    pos = z @ D["P"]
    labels = np.asarray([list(map(int, s)) for s in one.labels])
    inds = np.array(list(permutations(range(4), 2)))
    balanced = labels[:, inds[:, 0]] != labels[:, inds[:, 1]]
    previous = pairs[np.repeat(balanced[:, None, :], 2, 1)].reshape(len(q), 2, 8)
    y = one.gold.to_numpy()[:, None, None]

    def brier(x):
        return ((x - y) ** 2).mean((1, 2))

    def acc(x):
        return (((x > 0.5) == y) * 1.0 - (x == 0.5) * (0.5 - y)).mean((1, 2))

    # Evaluate both mappings, holding the query and demonstrations fixed.
    def energy(x):
        return mse(x).mean(1)

    assert np.allclose(energy(z), energy(a) + energy(pos) + energy(z - a - pos))
    assert np.allclose(brier(q) - brier(q - a), energy(a))
    assert np.allclose(brier(q), brier(q.mean(2, keepdims=True)) + energy(z))
    tab = dict(
        total=energy(z),
        position=energy(pos),
        area=energy(a),
        rest=energy(z - a - pos),
        brier=brier(q),
        brier_no_area=brier(q - a),
        brier_no_pos=brier(q - pos),
        brier_average=brier(q.mean(2, keepdims=True)),
        brier_two=brier(previous),
        brier_change=brier(q) - brier(previous),
        accuracy=acc(q),
        accuracy_two=acc(previous),
        accuracy_no_area=acc(q - a),
        accuracy_average=acc(q.mean(2, keepdims=True)),
        mapping_accuracy=acc(q.mean(1, keepdims=True)),
        mapping_signal=((q.mean((1, 2)) - 0.5) * (2 * one.gold.to_numpy() - 1)),
        # Counter-code prompts evaluated with the original decoder.
        wrong_mapping=brier(1 - q),
        saving=energy(a),
        saving_position=energy(pos),
        outside=((q - a < 0) | (q - a > 1)).mean((1, 2)),
    )
    return pd.DataFrame(tab)


def summarize(tab, key, panel):
    groups = tab["cluster"].to_numpy()
    raw = tab.drop(columns=["row", "cluster"]).astype(float)
    labels, inv = np.unique(groups, return_inverse=True)
    idx = np.eye(len(labels))[inv]
    rng = np.random.default_rng(435379)
    mult = rng.multinomial(
        len(labels), np.full(len(labels), 1 / len(labels)), size=4000
    )
    mult = np.vstack([np.ones(len(labels)), mult])
    weights = mult / (mult @ idx.sum(0))[:, None]
    means = pd.DataFrame(weights @ (idx.T @ raw.to_numpy()), columns=raw.columns)
    for k in ("area", "rest", "position", "local_res", "strict_res"):
        if k in means:
            means[k + "_share"] = means[k] / means.total
    if "error" in means and "product" in means:
        means["explained"] = 1 - means.error / means.area
        means["corr"] = means["product"] / (means.area * means.pair) ** 0.5
    if "crosscov" in means:
        means["explained"] = 1 - means.error / means.area
    if "hare" in means:
        means["unit_explained"] = 1 - means.no_fit_err / means.hare
        means["adjacent_explained"] = 1 - means.adj_err / means.hare
    rows = []
    for name in means:
        x = means[name].to_numpy()
        lo, hi = np.quantile(x[1:], [0.025, 0.975])
        rows.append(
            dict(
                model=key,
                panel=panel,
                n=len(tab),
                clusters=len(labels),
                metric=name,
                value=x[0],
                lo=lo,
                hi=hi,
            )
        )
    return rows


def run(key, panels):
    alpha = None
    allrows = []
    for panel in panels:
        one, x, pairs = read(key, panel)
        if panel == "sst":
            t = sstscores(one, x, pairs)
            t["cluster"] = one.row
        else:
            t, coef = wikiscores(x, pairs, int(panel[-1]), alpha)
            if panel == "dev4":
                alpha = coef
            else:
                assert alpha is not None
            t["cluster"] = one.article
        t["row"] = one.row
        t.to_csv(OUT / f"{key}-{panel}-metrics.csv", index=False)
        allrows += summarize(t, key, panel)
    return allrows


if __name__ == "__main__":
    check()
    allrows = []
    for key in sys.argv[1:] or MODELS:
        panels = [
            p
            for p in ("dev4", "test4", "sst", "test5", "acl4")
            if (OUT / f"{key}-{p}.csv").exists()
        ]
        allrows.extend(run(key, panels))
    d = pd.DataFrame(allrows)
    d.to_csv(OUT / "summary.csv", index=False)
    cols = [
        "position_share",
        "area_share",
        "explained",
        "corr",
        "hit_full",
        "hit_minus",
        "drop",
        "pair_drop",
        "nll_cost",
        "strict_nll_cost",
        "area_margin",
        "strict_margin",
        "alpha",
    ]
    for mask, keys in [
        (d.panel != "sst", cols),
        (
            d.panel == "sst",
            [
                "position_share",
                "area_share",
                "brier",
                "accuracy",
                "brier_change",
                "mapping_accuracy",
                "saving",
                "accuracy_no_area",
                "accuracy_two",
            ],
        ),
    ]:
        print(
            d[mask]
            .pivot(index=["model", "panel"], columns="metric", values="value")
            .reindex(columns=keys)
            .round(5)
            .to_string()
        )
