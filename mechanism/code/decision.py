"""Exact decision decomposition for the observed prefix effect, not an inference rule."""

import numpy as np
import pandas as pd
from stats import MODELS, OUT, SIGN, aggregate


def run(m):
    table = pd.read_csv(OUT / f"{m}-prefix.csv", dtype={"order": str})
    ids = (
        table.query('arm=="clean"').iloc[::6][["row", "article"]].reset_index(drop=True)
    )
    rows = []
    for signal in ["within", "full"]:

        def split(arm):
            z = table[table.arm == arm][signal].to_numpy().reshape(len(ids), 6)
            a = z @ SIGN / 6
            p = z - z.mean(1, keepdims=True) - a[:, None] * SIGN
            return p, a

        def win(p, a):
            within = p[:, 0] >= p[:, SIGN > 0].max(1)
            cross = 2 * a > p[:, SIGN < 0].max(1) - p[:, 0]
            z = p + a[:, None] * SIGN
            assert (np.sort(z, axis=1)[:, -1] - np.sort(z, axis=1)[:, -2] > 1e-8).all()
            assert np.array_equal(within & cross, z.argmax(1) == 0)
            return (
                (within & cross).astype(float),
                within.astype(float),
                cross.astype(float),
            )

        p, a = split("clean")
        y, x, c = win(p, a)
        for arm in ("up", "down"):
            q, b = split(arm)
            v, u, w = win(q, b)
            signed = win(p, b)[0]
            slot = win(q, a)[0]
            data = ids.assign(
                clean=y,
                actual=v,
                clean_cyclic=x,
                actual_cyclic=u,
                clean_opposite=c,
                actual_opposite=w,
                signed_only=signed,
                position_only=slot,
                signed_gain=signed - y,
                position_gain=slot - y,
                actual_gain=v - y,
                interaction=v - signed - slot + y,
                gained=v * (1 - y),
                lost=y * (1 - v),
                signed_gained=signed * (1 - y),
                signed_lost=y * (1 - signed),
                signed_change=b - a,
                signed_increased=(b > a).astype(float),
            )
            for row in aggregate(data, list(data.columns[2:])):
                rows.append(dict(model=m, signal=signal, arm=arm, **row))
    return rows


if __name__ == "__main__":
    d = pd.DataFrame([r for m in MODELS for r in run(m)])
    d.to_csv(OUT / "decisions.csv", index=False)
    print(
        d.query('signal=="within"')
        .pivot(index=["model", "arm"], columns="metric", values="value")
        .round(4)
        .to_string()
    )
