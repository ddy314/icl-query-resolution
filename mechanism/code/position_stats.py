"""Static causal attention templates versus deviations in native coordinates."""

import numpy as np
import pandas as pd
from stats import MODELS, OUT, scores


def run(model):
    d = pd.read_csv(OUT / f"{model}-template-scores.csv", dtype={"order": str})
    h = pd.read_csv(OUT / f"{model}-template-states.csv")
    assert len(d) == 64 * 6 * 5 and set(h.row) == set(d.row)
    assert h.err.max() < 0.001 and np.isfinite(h.to_numpy()).all()
    assert np.allclose(
        h.template_dot + h.dynamic_dot, h.total, rtol=1.0e-4, atol=1.0e-4
    )
    ref = pd.read_csv(OUT / f"{model}-route-scores.csv", dtype={"order": str})
    for name in ["clean", "routing"]:
        a = ref[ref.arm == name].reset_index(drop=True)
        b = d[d.arm == name].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b, rtol=0, atol=0.0001)
    return scores(d, model, "acl64", ["within", "full"])


if __name__ == "__main__":
    rows = []
    for m in MODELS:
        if (OUT / f"{m}-template-scores.csv").exists():
            rows += run(m)
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(OUT / "template-contrasts.csv", index=False)
        print(
            df.query("signal=='within'")
            .pivot(index=["model", "arm"], columns="metric", values="value")[
                ["amp", "drop", "slope", "acc", "loss", "mean_nll_cost"]
            ]
            .round(4)
            .to_string()
        )
