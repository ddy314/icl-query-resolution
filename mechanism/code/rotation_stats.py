"""Summarize paired batches and quantify the projection of changed predictions."""

import pandas as pd
from stats import OUT, aggregate


def run():
    raw = pd.read_csv(OUT / "rotation.csv")
    assert not raw.duplicated(["seed", "step", "arm", "rep"]).any()
    assert raw.seed.nunique() == 6 and set(raw.step) == {0, 9600}
    assert raw.groupby(["seed", "step", "arm"]).size().eq(128).all()
    raw["gap"] = raw.risk - raw.short
    raw["cost"] = raw.risk - raw.clean
    base = raw.query("arm=='clean'").set_index(["seed", "step", "rep"])
    mid = raw.query("arm=='orth2'").set_index(["seed", "step", "rep"])
    d = raw.join(
        base[["dot"]].rename(columns={"dot": "base_dot"}), on=["seed", "step", "rep"]
    )
    d = d.join(
        mid[["risk"]].rename(columns={"risk": "mid_orth"}), on=["seed", "step", "rep"]
    )
    d["vs_mid_orth"] = d.risk - d.mid_orth

    def group(df):
        x = df.groupby(["step", "rep", "arm"], as_index=False).mean()
        return x

    res = []
    subgroups = {str(s): d[d.seed == s] for s in d.seed.unique()}
    subgroups.update(winners=group(d[d.seed.isin([103, 419, 953])]), all=group(d))
    for name, g in subgroups.items():
        for (k, arm), v in g.groupby(["step", "arm"]):

            def ratio(z):
                z["eta"] = z["dot"] / z.power
                z["eta_drop"] = (z.base_dot - z["dot"]) / z.power

            v = v.assign(article=v.rep)
            for row in aggregate(
                v,
                [
                    "gap",
                    "cost",
                    "short",
                    "risk",
                    "shift",
                    "dot",
                    "power",
                    "base_dot",
                    "vs_mid_orth",
                ],
                ratio,
            ):
                res.append(dict(seed=name, step=k, arm=arm, **row))
    return pd.DataFrame(res)


if __name__ == "__main__":
    d = run()
    d.to_csv(OUT / "rotation-summary.csv", index=False)
    print(
        d.query("seed=='winners'")
        .pivot(index=["step", "arm"], columns="metric", values="value")[
            ["gap", "cost", "eta", "shift"]
        ]
        .round(5)
        .to_string()
    )
