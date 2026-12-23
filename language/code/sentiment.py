"""Secondary transfer test with calibration/test split at query level."""

from analyze import MODELS, OUT, design, np, pd, read, summarize


def run(key):
    one, q, pairs = read(key, "sst")
    d = design(4)
    a = q @ d["PA"]
    h = pairs @ d["contrast"] @ d["A"].T
    alpha = np.sum(a[:32] * h[:32]) / np.sum(h[:32] ** 2)
    assert not set(one.row.iloc[:32]).intersection(one.row.iloc[32:])
    y = one.gold.to_numpy()[:, None, None]
    avg = lambda x: x.mean((1, 2))
    risk = lambda z: avg((z - y) ** 2)
    u = alpha * h
    delta = risk(q) - risk(q - u)
    area = avg(a**2)
    assert np.allclose(delta, area - avg((a - u) ** 2), atol=1e-11)
    assert np.allclose(avg(u), 0)
    data = pd.DataFrame(
        dict(
            row=one.row,
            cluster=one.row,
            alpha=alpha,
            total=avg((q - q.mean(-1, keepdims=True)) ** 2),
            area=area,
            saved=delta,
            error=avg((a - u) ** 2),
            crosscov=avg(a * u),
            clipped_saved=risk(q) - risk(np.clip(q - u, 0, 1)),
            accuracy_change=avg(
                ((q - u > 0.5) == y).astype(float) - ((q > 0.5) == y).astype(float)
            ),
        )
    )
    data = data.iloc[32:]
    data.to_csv(OUT / f"{key}-sentiment-transfer.csv", index=False)
    return summarize(data, key, "sst-heldout")


if __name__ == "__main__":
    res = pd.DataFrame(
        sum((run(k) for k in MODELS if (OUT / f"{k}-sst.csv").exists()), [])
    )
    res.to_csv(OUT / "sst-transfer.csv", index=False)
    print(res[res.metric.isin(["saved", "explained"])].round(6).to_string(index=False))
