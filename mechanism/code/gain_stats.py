"""Independent-prompt evaluation of the frozen parameter interventions."""

import numpy as np
import pandas as pd
from stats import MODELS, ORDERS, OUT, SIGN, aggregate


def analyze(model, panel):
    source = f"{model}-prefix.csv" if panel == "prefix" else f"{model}-{panel}-gain.csv"
    raw = pd.read_csv(OUT / source, dtype={"order": str})
    assert raw.order.tolist() == ORDERS * (len(raw) // 6)
    assert not raw.duplicated(["row", "arm", "order"]).any()
    ids = raw[raw.arm == "clean"].iloc[::6][["row", "article"]].reset_index(drop=True)
    assert len(ids) == {"acl": 128, "wiki": 96, "prefix": 256}[panel]
    if panel == "prefix":
        old = set(pd.read_csv(OUT / f"{model}-acl-gain.csv").row)
    else:
        old = set(pd.read_csv(OUT / f"{model}-{panel}-scores.csv").row)
    if panel in ("acl", "prefix"):
        for dataset in ("acl4", "acl8", "gap"):
            old.update(
                pd.read_csv(
                    OUT.parents[1] / "language" / "results" / f"{model}-{dataset}.csv"
                ).row
            )
    assert not old & set(ids.row)
    res = []
    for signal in ["within", "full"]:
        items = {}
        for arm in ["clean", "up", "down", "random_up", "random_down"]:
            v = raw[raw.arm == arm]
            assert np.array_equal(np.repeat(ids.row.values, 6), v.row)
            x = v[signal].to_numpy().reshape(len(ids), 6)
            a = x @ SIGN / 6
            slot = x - x.mean(1, keepdims=True) - a[:, None] * SIGN
            assert np.allclose(np.var(x, axis=1), a**2 + np.mean(slot**2, axis=1))
            hit = (x[:, 0] >= x.max(1) - 1.0e-8) / (abs(x - x[:, :1]) < 1.0e-8).sum(1)
            items[arm] = pd.DataFrame(
                dict(
                    amp=a,
                    acc=hit,
                    power=a * a,
                    slot=np.mean(slot**2, axis=1),
                    nll=-x.mean(1),
                    margin=x[:, 0] - x.mean(1),
                    nll_source=-x[:, 0],
                )
            )
        items["contrast"] = items["up"] - items["down"]
        items["control"] = items["random_up"] - items["random_down"]
        items["specific"] = items["contrast"] - items["control"]
        items["gain"] = items["up"] - items["clean"]
        items["loss"] = items["clean"] - items["down"]
        for arm, t in items.items():
            data = ids.join(t)
            data["base_area"] = items["clean"].power
            data["base_slot"] = items["clean"].slot

            def ratio(z):
                z["area_rel"] = z.power / z.base_area
                z["slot_rel"] = z.slot / z.base_slot
                z["selectivity"] = z.area_rel - z.slot_rel

            for row in aggregate(data, list(data.columns[2:]), ratio):
                res.append(
                    dict(model=model, panel=panel, arm=arm, signal=signal, **row)
                )
    return res


if __name__ == "__main__":
    rows = []
    for m in MODELS:
        for p in ["acl", "wiki"]:
            if (OUT / f"{m}-{p}-gain.csv").exists():
                rows += analyze(m, p)
        if (OUT / f"{m}-prefix.csv").exists():
            rows += analyze(m, "prefix")
    if rows:
        d = pd.DataFrame(rows)
        d.to_csv(OUT / "gain-contrasts.csv", index=False)
        print(
            d.query("signal=='within'")
            .pivot(index=["model", "panel", "arm"], columns="metric", values="value")[
                ["amp", "acc", "area_rel", "slot_rel", "nll", "nll_source"]
            ]
            .round(4)
            .to_string()
        )
