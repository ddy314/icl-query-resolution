"""Attention factorization, clean implementation check and functional contrasts."""

import numpy as np
import pandas as pd
from stats import MODELS, OUT, SIGN, scores


def run(model):
    d = pd.read_csv(OUT / f"{model}-route-scores.csv", dtype={"order": str})
    h = pd.read_csv(OUT / f"{model}-route-states.csv")
    assert len(d) == 64 * 6 * 5 and set(h.row) == set(d.row)
    assert h.err.max() < 0.001 and np.isfinite(h.to_numpy()).all()
    assert np.allclose(h.r_dot + h.v_dot + h.m_dot, h.total, rtol=5.0e-5, atol=0.0005)
    assert (h.query("layer==1")[["value", "mixed"]].to_numpy() < 1.0e-7).all()
    orig = pd.read_csv(OUT / f"{model}-acl-scores.csv", dtype={"order": str})
    clean = orig[(orig.arm == "clean") & orig.row.isin(d.row)]
    edited = d[d.arm == "clean"]
    assert np.array_equal(clean[["row", "order"]], edited[["row", "order"]])
    a = clean.within.to_numpy().reshape(64, 6)
    b = edited.within.to_numpy().reshape(64, 6)
    print(
        model,
        "signed-score correlation, argmax agreement, max factorization error",
        np.corrcoef(a @ SIGN, b @ SIGN)[0, 1],
        (a.argmax(1) == b.argmax(1)).mean(),
        h.err.max(),
    )
    sums = h.groupby("layer")[
        ["total", "routing", "value", "mixed", "r_dot", "v_dot", "m_dot"]
    ].sum()
    for k in ["routing", "value", "mixed", "r_dot", "v_dot", "m_dot"]:
        sums[k + "_rel"] = sums[k] / sums.total
    sums.to_csv(OUT / f"{model}-factors.csv")
    return scores(d, model, "acl64", ["within", "full"])


if __name__ == "__main__":
    rows = []
    for m in MODELS:
        if (OUT / f"{m}-route-scores.csv").exists():
            rows += run(m)
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(OUT / "route-contrasts.csv", index=False)
        print(
            df.query("signal=='within'")
            .pivot(index=["model", "arm"], columns="metric", values="value")[
                ["amp", "drop", "slope", "acc", "loss", "mean_nll_cost"]
            ]
            .round(4)
            .to_string()
        )
