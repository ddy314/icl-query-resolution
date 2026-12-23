"""Equal-cost SST-2 tests, integrating exactly over all starting orders."""

import itertools

from analyze import MODELS, OUT, design, np, pd, read, summarize


def operators():
    d = design(4)
    p = d["p"]
    address = {tuple(q): i for i, q in enumerate(p)}

    def matrix(f):
        H = np.zeros((24, 24))
        for i, q in enumerate(p):
            perms = f(q)
            for a in perms:
                H[i, address[tuple(a)]] += 1 / len(perms)
        return H

    rot = matrix(lambda q: [np.roll(q, j) for j in range(4)])
    rev = matrix(lambda q: [q[::-1]])
    paired = matrix(lambda q: [q, np.roll(q, 2), q[::-1], np.roll(q[::-1], 2)])
    eight = rot @ (np.eye(24) + rev) / 2
    for h in (rot, paired, eight):
        assert np.allclose(h @ d["P"], 0)
        assert np.allclose(h.T, h) and np.allclose(h @ h, h)
        assert np.allclose(h.sum(1), 1)
    assert np.allclose(paired @ d["PA"], 0)
    assert np.allclose(rot - eight, d["PA"])
    return rot, paired, eight


def run(key):
    R, K, D = operators()
    one, q, _ = read(key, "sst")
    y = one.gold.to_numpy()[:, None, None]
    raw = q.mean(-1, keepdims=True)

    def avg(b):
        return b.mean((1, 2))

    def risk(b):
        return avg((b - y) ** 2)

    def acc(b):
        return avg(np.where(b == 0.5, 0.5, (b > 0.5) == y))

    random4 = np.array(list(itertools.combinations(range(24), 4)))
    random = q[:, :, random4].mean(-1)
    t = dict(row=one.row, cluster=one.row)
    for name, x in [
        ("single", q),
        ("random4", random),
        ("cyclic4", q @ R),
        ("paired4", q @ K),
        ("eight", q @ D),
        ("all", raw),
    ]:
        t["brier_" + name] = risk(x)
        t["acc_" + name] = acc(x)
    t["total"] = avg((q - raw) ** 2)
    t["area"] = avg((q @ (R - D)) ** 2)
    assert np.allclose(t["brier_cyclic4"] - t["brier_eight"], t["area"])
    assert np.allclose(t["brier_random4"] - risk(raw), t["total"] * 5 / 23)
    for name in ("random4", "cyclic4", "paired4", "eight", "all"):
        t["save_" + name] = t["brier_single"] - t["brier_" + name]
        t["gain_" + name] = t["acc_" + name] - t["acc_single"]
    for baseline in ("random4", "cyclic4", "eight"):
        t["brier_adv_" + baseline] = t["brier_" + baseline] - t["brier_paired4"]
        t["acc_adv_" + baseline] = t["acc_paired4"] - t["acc_" + baseline]
    table = pd.DataFrame(t)
    table.to_csv(OUT / f"{key}-four-pass.csv", index=False)
    return summarize(table, key, "sst")


if __name__ == "__main__":
    d = pd.DataFrame(
        sum((run(k) for k in MODELS if (OUT / f"{k}-sst.csv").exists()), [])
    )
    d.to_csv(OUT / "four-pass.csv", index=False)
    print(
        d.pivot(index="model", columns="metric", values="value")[
            [
                "acc_single",
                "acc_random4",
                "acc_cyclic4",
                "acc_paired4",
                "acc_all",
                "brier_single",
                "brier_random4",
                "brier_cyclic4",
                "brier_paired4",
                "brier_all",
            ]
        ]
        .round(5)
        .to_string()
    )
