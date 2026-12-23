"""Summaries of the separate path study and non-additivity checks."""

import pandas as pd
from stats import OUT, aggregate


def run():
    d = pd.read_csv(OUT / "path.csv")
    assert len(d) == 256 * 3 * 7 and set(d.seed) == {103, 419, 953}
    assert not d.duplicated(["seed", "rep", "arm"]).any()
    assert d.write_error.max() < 5e-5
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
            a["vs_orth"] = a.risk - base.orth.values
            a["vs_cut"] = a.risk - base.cut.values
            a["vs_keys"] = a.risk - base["keys"].values
            a["vs_values"] = a.risk - base["values"].values
            a["vs_via"] = a.risk - base.via.values
            a["nonadditive"] = (
                base.cut.values
                - base.via.values
                - base.rescue.values
                + base.clean.values
            )

            def ratio(z):
                z["eta"] = z["dot"] / z.power

            for r in aggregate(
                a,
                [
                    "risk",
                    "short",
                    "gap",
                    "cost",
                    "vs_orth",
                    "vs_cut",
                    "vs_keys",
                    "vs_values",
                    "vs_via",
                    "dot",
                    "power",
                    "shift",
                    "from_cut",
                    "nonadditive",
                ],
                ratio,
            ):
                rows.append(dict(seed=key, arm=arm, **r))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = run()
    d.to_csv(OUT / "path-summary.csv", index=False)
    print(
        d.query('seed=="mean"')
        .pivot(index="arm", columns="metric", values="value")[
            [
                "gap",
                "cost",
                "eta",
                "vs_cut",
                "vs_keys",
                "vs_via",
                "shift",
                "nonadditive",
            ]
        ]
        .round(6)
        .to_string()
    )
