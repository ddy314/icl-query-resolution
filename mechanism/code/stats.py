"""Recompute the intervention contrasts from saved per-order scores."""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results"
ORDERS = ["".join(p) for p in itertools.permutations("012")]
SIGN = np.array([1, -1, -1, 1, 1, -1])
MODELS = ["qwen", "smol"]


def aggregate(table, columns, ratios=None):
    _, index = np.unique(table.article, return_inverse=True)
    n = index.max() + 1
    ids = np.eye(n)[index]
    rng = np.random.default_rng(2679123)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=4000)
    counts = np.vstack([np.ones(n), counts])
    w = counts / (counts @ ids.sum(0))[:, None]
    a = pd.DataFrame(w @ (ids.T @ table[columns].to_numpy()), columns=columns)
    if ratios:
        ratios(a)
    assert np.isfinite(a.to_numpy()).all()
    return [
        dict(
            n=len(table),
            clusters=n,
            metric=k,
            value=v.iloc[0],
            lo=v.iloc[1:].quantile(0.025),
            hi=v.iloc[1:].quantile(0.975),
        )
        for k, v in a.items()
    ]


def scores(raw, model, panel, signals, partial=False):
    assert np.isfinite(raw[signals].to_numpy()).all()
    assert not raw.duplicated(["row", "arm", "order"]).any()
    arms = raw.arm.unique()
    if partial:
        raw = raw[raw.row.isin(raw.row.unique()[:-1])]
    assert raw.order.tolist() == ORDERS * (len(raw) // 6)
    base = raw[raw.arm == "clean"].iloc[::6]
    assert base.row.nunique() == len(base)
    ids = base[["row", "article"]].reset_index(drop=True)
    rows = []
    for signal in signals:
        arrays = {}
        for arm in arms:
            t = raw[raw.arm == arm]
            assert np.array_equal(t.row, np.repeat(ids.row.values, 6))
            arrays[arm] = t[signal].to_numpy().reshape(len(base), 6)

        def hit(z):
            ties = (abs(z - z[:, :1]) < 1.0e-8).sum(1)
            return (z[:, 0] >= z.max(1) - 1.0e-8) / ties

        def signed(z):
            return z @ SIGN / 6

        def margin(z):
            return z[:, 0] - z.mean(1)

        c = arrays["clean"]
        a = signed(c)
        arrays["output"] = c - a[:, None] * SIGN
        for arm, z in arrays.items():
            b = signed(z)
            v = dict(
                amp=b,
                drop=a - b,
                acc=hit(z),
                loss=hit(c) - hit(z),
                mean_nll_cost=(c - z).mean(1),
                margin=margin(z),
                margin_cost=margin(c) - margin(z),
                clean_power=a**2,
                signed_error=(a - b) ** 2,
                centered_drift=(c - z).var(1),
                cross=a * b,
            )
            for ref in (
                "cut",
                "orth",
                "slot",
                "negative",
                "attn",
                "mlp",
                "routing",
                "value",
                "interaction",
                "matched",
                "random",
                "other",
                "top",
                "none",
                "opposite",
                "cancel",
                "remainder",
                "control",
                "rest",
            ):
                if ref not in arrays or ref == arm:
                    continue
                t = arrays[ref]
                v["amp_vs_" + ref] = b - signed(t)
                v["acc_vs_" + ref] = hit(z) - hit(t)
            data = ids.assign(**v)

            def ratio(x):
                x["slope"] = x.cross / x.clean_power
                x["relative_error"] = x.signed_error / x.clean_power

            for row in aggregate(data, list(v), ratio):
                rows.append(
                    dict(model=model, panel=panel, signal=signal, arm=arm, **row)
                )
    return rows


def states(d, model, panel):
    assert not d.duplicated(["row", "layer"]).any()
    n = int(d.layer.max())
    assert n == dict(qwen=28, smol=24)[model]
    assert d.layer.tolist() == list(range(1, n + 1)) * d.row.nunique()
    rows = []
    for k, g in d.groupby("layer"):

        def ratio(x):
            x["share"] = x.energy / x.variation
            if k == n // 2:
                x["explained"] = (2 * x.dot_midpair - x.pair_energy) / x.energy
                x["cosine"] = x.dot_midpair / (x.energy * x.pair_energy) ** 0.5

        for row in aggregate(
            g, ["variation", "energy", "dot_midpair", "pair_energy"], ratio
        ):
            rows.append(dict(model=model, panel=panel, layer=k, **row))
    return rows


if __name__ == "__main__":
    results = []
    hidden = []
    for model in MODELS:
        for panel, n in [("acl", 128), ("wiki", 96)]:
            file = OUT / f"{model}-{panel}-scores.csv"
            if not file.exists():
                continue
            d = pd.read_csv(file, dtype={"order": str})
            h = pd.read_csv(OUT / f"{model}-{panel}-states.csv")
            assert (
                len(d) == 60 * n and d.row.nunique() == n and set(d.row) == set(h.row)
            )
            results += scores(d, model, panel, ["within", "full"])
            hidden += states(h, model, panel)
    df = pd.DataFrame(results)
    if len(df):
        df.to_csv(OUT / "contrasts.csv", index=False)
        pd.DataFrame(hidden).to_csv(OUT / "layers.csv", index=False)
        print(
            df[df.signal == "within"]
            .pivot(index=["model", "panel", "arm"], columns="metric", values="value")[
                ["amp", "drop", "slope", "acc", "loss", "mean_nll_cost"]
            ]
            .round(4)
            .to_string()
        )
