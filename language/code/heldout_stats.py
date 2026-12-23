"""Read fixed held-out prompts. Cluster the two label assignments together."""

from analyze import OUT, expit, np, pd, summarize


def run(key):
    d = pd.read_csv(OUT / f"{key}-heldout.csv", dtype={"order": str, "labels": str})
    old = pd.read_csv(OUT / f"{key}-sst.csv")
    assert len(d) == 6416 and d.row.nunique() == 384
    assert not set(d.row).intersection(old.row)
    assert not d.duplicated(["row", "positive", "order"]).any()
    assert d.groupby(["row", "positive"]).tokens.nunique().max() == 1
    assert np.isfinite(d.logit_a_minus_b).all()
    demos = {int(i) for z in d.demos for i in z.split()}
    assert len(demos) == 1536 and not demos.intersection(
        {int(i) for z in old.demos for i in z.split()}
    )
    choices = {
        "single": ["0123"],
        "cyclic": ["0123", "1230", "2301", "3012"],
        "paired": ["0123", "2301", "3210", "1032"],
    }
    d["pred"] = expit(d.logit_a_minus_b * np.where(d.positive == "A", 1, -1))
    rows = []
    for (idx, pos), g in d.groupby(["row", "positive"]):
        row = {"row": idx, "cluster": idx}
        y = g.gold.iloc[0]
        for name in ["single", "random", "cyclic", "paired"]:
            f = (
                g[g.random4 == 1]
                if name == "random"
                else g[g.order.isin(choices[name])]
            )
            assert len(f) == (1 if name == "single" else 4) and "0123" in set(f.order)
            p = f.pred.mean()
            row["brier_" + name] = (y - p) ** 2
            row["acc_" + name] = 0.5 if p == 0.5 else float((p > 0.5) == y)
        for ref in ["single", "random", "cyclic"]:
            row["save_" + ref] = row["brier_" + ref] - row["brier_paired"]
            row["gain_" + ref] = row["acc_paired"] - row["acc_" + ref]
        rows.append(row)
    t = pd.DataFrame(rows).groupby("row", as_index=False).mean()
    t.to_csv(OUT / f"{key}-heldout-metrics.csv", index=False)
    return summarize(t, key, "sst-heldout384")


if __name__ == "__main__":
    d = pd.DataFrame(
        sum(
            (run(k) for k in ["qwen", "smol"] if (OUT / f"{k}-heldout.csv").exists()),
            [],
        )
    )
    if len(d):
        d.to_csv(OUT / "heldout.csv", index=False)
        print(d.round(5).to_string(index=False))
