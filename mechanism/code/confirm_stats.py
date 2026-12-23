"""New stream. Summarize matched means, area coefficients and contrasts."""

import pandas as pd
from stats import OUT, aggregate


def run():
    d = pd.read_csv(OUT / "confirm.csv")
    assert set(d.seed) == {103, 419, 953} and len(d) == 512 * 3 * 6
    assert (
        set(d.rep) == set(range(512)) and not d.duplicated(["seed", "rep", "arm"]).any()
    )
    assert d.groupby(["rep", "seed"]).short.nunique().max() == 1
    assert d.groupby("rep").power.nunique().max() == 1
    groups = {str(s): g for s, g in d.groupby("seed")}
    groups["mean"] = d.groupby(["rep", "arm"], as_index=False).mean()
    rows = []
    for key, g in groups.items():
        base = g.pivot(index="rep", columns="arm", values="risk")
        for arm, h in g.groupby("arm"):
            a = h.sort_values("rep").copy()
            a["article"] = a.rep
            a["gap"] = a.risk - a.short
            a["cost"] = a.risk - base.clean.values
            a["vs_orth"] = a.risk - base.orth3.values

            def ratio(z):
                z["eta"] = z["dot"] / z.power

            for r in aggregate(
                a,
                ["risk", "short", "gap", "cost", "vs_orth", "dot", "power", "shift"],
                ratio,
            ):
                rows.append(dict(seed=key, arm=arm, **r))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = run()
    d.to_csv(OUT / "confirm-summary.csv", index=False)
    print(
        d.query('seed=="mean" or (metric=="gap" and arm in ["clean","cut3","orth3"])')
        .query('metric in ["gap","cost","eta","vs_orth"]')
        .round(6)
        .to_string(index=False)
    )
