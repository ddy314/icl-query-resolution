"""Recompute query-row masks by paired paper. Audit native and batched scores."""

import numpy as np
import pandas as pd
from bank_stats import OUT, N, cap, correct, read, win


def main():
    models = ["qwen", "smol"]
    for panel in N:
        a, b = [read(m, panel, "full")[0] for m in models]
        pd.testing.assert_frame_equal(a.iloc[:, :4], b.iloc[:, :4])
        if panel == "acl-sweep":
            assert (a.groupby("row").bank.nunique() == 6).all()
        else:
            assert np.ptp(a.bank.value_counts().to_numpy()) <= 1
        assert (a.row != a.donor).all()
    out = []
    for model in models:
        df = pd.read_csv(OUT / f"{model}-rows.csv")
        assert len(df) == 86 * 2 * 6 * 6
        for metric in ["full", "within"]:
            idx, base = read(model, "acl", metric)
            for style in ["plain", "list"]:
                t = df[df["style"] == style].pivot(
                    index=["row", "bank"], columns=["arm", "order"], values=metric
                )
                assert np.isfinite(t.values).all() and len(t) == 86
                d = {k: t[k].values for k in df.arm.unique()}
                assert t.index.equals(pd.MultiIndex.from_frame(idx[["row", "bank"]]))
                if style == "plain":
                    for code, ref in [("plain", "copy"), ("cut", "copy_cut")]:
                        assert np.array_equal(win(d[code]), win(base[ref]))
                        assert np.allclose(d[code], base[ref], rtol=0, atol=1.0e-5)
                hit = {a: correct(v) for a, v in d.items()}
                hit.update(
                    native_agree=win(d["native"]) == win(d["plain"]),
                    ceiling=cap(d["plain"]),
                    gain=hit["cut"] - hit["plain"],
                    first_gain=hit["first"] - hit["plain"],
                    second_gain=hit["second"] - hit["plain"],
                    interior_gain=hit["interior"] - hit["plain"],
                    vs_first=hit["interior"] - hit["first"],
                    vs_cut=hit["interior"] - hit["cut"],
                    need_start=hit["cut"] > cap(d["plain"]),
                )
                z = pd.DataFrame(hit, dtype=float)
                draws = np.random.default_rng(2788).multinomial(
                    len(t), np.ones(len(t)) / len(t), size=4000
                )
                vals = draws @ z.values / len(t)
                lo, hi = np.quantile(vals, [0.025, 0.975], axis=0)
                for a, x, l, h in zip(z.columns, z.mean(), lo, hi):
                    out.append(
                        {
                            "model": model,
                            "style": style,
                            "score": metric,
                            "n": len(t),
                            "metric": a,
                            "value": x,
                            "lo": l,
                            "hi": h,
                        }
                    )
    result = pd.DataFrame(out)
    result.to_csv(OUT / "row-summary.csv", index=False)
    print(
        result.query('score=="full"')
        .pivot(index=["model", "style"], columns="metric", values="value")
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
