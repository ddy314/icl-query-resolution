"""All six orderings, sign projector, and verified neighbor cancellation."""

from itertools import permutations

import numpy as np
import pandas as pd
from analyze import MODELS, OUT, center, mse, summarize
from scipy.special import logsumexp
from scipy.stats import binomtest

TRIPLES = np.array(list(permutations(range(3))))
SIGN = np.linalg.det(np.eye(3)[TRIPLES])
assert np.allclose(SIGN, [1, -1, -1, 1, 1, -1])


def score(model):
    d = pd.read_csv(OUT / f"{model}-gap.csv", dtype={"order": str})
    assert len(d) == 256 * 18 and d.row.nunique() == 256
    assert not d.duplicated(["row", "kind", "order"]).any()
    assert d.groupby(["row", "kind"]).tokens.nunique().max() == 1
    assert np.isfinite(d.score).all()
    assert d.groupby(["row", "order"]).score.nunique().max() == 1
    ids = d.row.unique()
    prior = set(pd.read_csv(OUT / f"{model}-acl4.csv").row)
    assert not prior.intersection(ids)
    allrows = []
    tail = []
    bytype = {}
    for kind in ["short", "contiguous", "spaced"]:
        g = d[d.kind == kind]
        p = np.array([[int(c) for c in x] for x in g.order.iloc[:6]])
        assert np.array_equal(p[0], sorted(p[0]))
        assert g.order.tolist() == g.order.iloc[:6].tolist() * 256
        varied = np.where(np.any(p != p[0], axis=0))[0]
        assert np.array_equal(p[:, varied].argsort(1).argsort(1), TRIPLES)
        assert (g.row.to_numpy() == np.repeat(ids, 6)).all()
        if kind == "spaced":
            assert np.array_equal(varied, [0, 2, 4])
            for s in range(4):
                assert np.allclose(SIGN @ np.eye(25)[5 * p[:, s] + p[:, s + 1]], 0)
        x = center(g.score.to_numpy().reshape(256, 6))
        amplitude = x @ SIGN / 6
        a = amplitude[:, None] * SIGN
        pos = x - a
        assert np.allclose(mse(x), mse(a) + mse(pos))

        def hit(t):
            return (np.argmax(t, axis=1) == 0).astype(float)

        def cost(t):
            return logsumexp(t, axis=1) - t[:, 0]

        tab = pd.DataFrame(
            dict(
                row=ids,
                cluster=ids,
                total=mse(x),
                area=mse(a),
                position=mse(pos),
                amp=amplitude,
                win=(amplitude > 0).astype(float),
                full=hit(x),
                minus=hit(pos),
                drop=hit(x) - hit(pos),
                nll=cost(x),
                nll_cost=cost(pos) - cost(x),
            )
        )
        acquired = int((tab["drop"] > 0).sum())
        lost = int((tab["drop"] < 0).sum())
        tail.append(
            dict(
                model=model,
                panel=kind,
                intact_only=acquired,
                edited_only=lost,
                p_exact=binomtest(acquired, acquired + lost).pvalue
                if acquired + lost
                else 1.0,
            )
        )
        bytype[kind] = tab
    gap = bytype["spaced"]
    short = bytype["short"]
    cont = bytype["contiguous"]
    gap["benefit"] = gap.full - short.full
    gap["nll_benefit"] = short.nll - gap.nll
    gap["amp_diff"] = gap.amp - cont.amp
    gap["amp_short_diff"] = gap.amp - short.amp
    for name, tab in bytype.items():
        allrows += summarize(tab, model, name)
    gap[["row", "benefit", "nll_benefit", "amp_diff", "amp_short_diff"]].to_csv(
        OUT / f"{model}-gap-contrasts.csv", index=False
    )
    pd.concat(bytype, join="inner", names=["kind", "index"]).reset_index().drop(
        columns="index"
    ).to_csv(OUT / f"{model}-gap-metrics.csv", index=False)
    pd.DataFrame(tail).to_csv(OUT / f"{model}-exact.csv", index=False)
    return allrows


if __name__ == "__main__":
    d = pd.DataFrame(
        sum(
            (
                score(m)
                for m in MODELS
                if (OUT / f"{m}-gap.csv").exists() and (OUT / f"{m}-acl4.csv").exists()
            ),
            [],
        )
    )
    if len(d):
        d.to_csv(OUT / "gap.csv", index=False)
        print(
            d.pivot(index=["model", "panel"], columns="metric", values="value")[
                ["area_share", "amp", "win", "full", "minus", "drop", "nll_cost"]
            ]
            .round(4)
            .to_string()
        )
