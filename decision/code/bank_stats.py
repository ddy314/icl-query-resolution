"""All six choices are paired. Resample articles, never permutations."""

from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results"
PERMS = list(permutations(range(3)))
REL = np.array(
    [[PERMS.index(tuple(i.index(a) for a in j)) for j in PERMS] for i in PERMS]
)
S = np.array([1, -1, -1, 1, 1, -1])
N = {"dev": 48, "wiki": 192, "acl": 86, "acl-sweep": 86}
ARMS = ["short", "lead", "copy", "copy_cut", "other", "other_cut"]


def read(model, panel, metric):
    df = pd.read_csv(OUT / f"{model}-{panel}.csv")
    arms = ARMS[2:4] if panel.endswith("sweep") else ARMS
    assert len(df) == N[panel] * (6 if panel.endswith("sweep") else 1) * len(arms) * 6
    assert np.isfinite(df[["full", "within"]]).all().all()
    g = df.pivot(
        index=["row", "doc", "bank", "donor", "tokens", "lead"],
        columns=["arm", "order"],
        values=metric,
    )
    assert g.notna().all().all() and g.index.droplevel([1, 3, 4, 5]).is_unique
    assert g.index.get_level_values(0).nunique() == N[panel]
    return g.index.to_frame(index=False), {a: g[a].values for a in arms}


def centered(f):
    return f - f.mean(1, keepdims=True)


def signed(f):
    return np.outer(f @ S / 6, S)


def win(f):
    return f.argmax(1)


def correct(f):
    return (f[:, 0] > f[:, 1:].max(1)).astype(float)


def cap(f):
    return correct(f[:, S == 1])


def costs(f):
    # Squared distance to the cone in which the reference beats its
    # same-orientation competitors, under a free signed adjustment.
    gaps = np.sort(f[:, [3, 4]] - f[:, [0]], axis=1)[:, ::-1]
    t = np.maximum.reduce([np.zeros(len(f)), gaps[:, 0] / 2, gaps.mean(1) * 2 / 3])
    x = np.maximum(0, gaps - t[:, None])
    assert np.allclose(t, x.sum(1))
    return t * t + (x * x).sum(1)


def interval(f, d):
    # Open interval of strengths giving strict recovery
    m = f[:, [0]] - f[:, 1:]
    b = d[:, [0]] - d[:, 1:]
    t = np.divide(-m, b, where=b != 0, out=np.zeros_like(m))
    left = np.where(b > 0, t, -np.inf).max(1)
    right = np.where(b < 0, t, np.inf).min(1)
    failed = np.any((b == 0) & (m <= 0), axis=1)
    left[failed] = np.inf
    return left, right


def fit(model, metric):
    idx, x = read(model, "dev", metric)
    d = centered(x["copy"] - x["copy_cut"])
    return np.take_along_axis(d, REL[idx.bank].argsort(1), axis=1).mean(0)


def analyze(model, panel, metric, kernel):
    idx, x = read(model, panel, metric)
    f = x["copy"]
    v = x["copy_cut"]
    b = idx.bank.to_numpy()
    pred = -kernel[REL[b]]
    u = centered(v - f)
    orient = signed(u)
    place = u - orient
    assert np.allclose(place @ S, 0)
    assert np.allclose(cap(f + orient), cap(f))
    assert np.allclose(
        np.square(place).sum(1) + np.square(orient).sum(1), np.square(u).sum(1)
    )
    x.update(sign=f + orient, slot=f + place, predict=f + pred)
    stats = {a: correct(y) for a, y in x.items()}
    stats.update(
        ceiling=cap(f),
        cut_ceiling=cap(v),
        min_slot_cost=costs(f),
        intact_copy=(win(f) == b),
        cut_copy=(win(v) == b),
        gain=correct(v) - correct(f),
        net_pred=correct(f + pred) - correct(f),
        signed_gain=correct(f + orient) - correct(f),
        slot_gain=correct(f + place) - correct(f),
        beyond=correct(v) - cap(f),
        impossible=(correct(v) > cap(f)),
        fixed=(correct(v) > correct(f)),
        lost=(correct(v) < correct(f)),
        agree=(win(f) == win(v)),
        pred_agree=(win(f + pred) == win(v)),
        agree_gain=(win(f + pred) == win(v)) * 1.0 - (win(f) == win(v)),
        total=(u * u).sum(1),
        sign_energy=(orient**2).sum(1),
        error=((u - pred) ** 2).sum(1),
        pred_margin=np.diff(np.sort(f + pred, axis=1)[:, -2:]).ravel(),
        radius=np.sqrt(2) * np.linalg.norm(u - pred, axis=1),
    )
    if "short" in x:
        stats.update(
            damage=correct(f) - stats["short"],
            advantage=correct(v) - stats["short"],
            vs_lead=correct(v) - stats["lead"],
            other_gain=stats["other_cut"] - stats["other"],
            interaction=stats["gain"] - stats["other_cut"] + stats["other"],
            cap_vs_short=cap(f) - stats["short"],
            lead_gain=stats["lead"] - stats["short"],
        )
    stats["certified"] = stats["pred_margin"] > stats["radius"]
    assert np.all(~stats["certified"] | stats["pred_agree"])
    lo, hi = interval(f, pred)
    for z in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]:
        assert np.array_equal((lo < z) & (z < hi), correct(f + z * pred))
    assert np.all(
        (stats["min_slot_cost"] <= np.sum(place**2, axis=1) + 1e-8) | (correct(v) == 0)
    )
    # Cluster weights also used for the pooled ratios.
    codes, groups = pd.factorize(idx.doc)
    n = len(groups)
    w = np.random.default_rng(552371).multinomial(n, np.ones(n) / n, size=4000)[
        :, codes
    ]
    w = w / w.sum(1, keepdims=True)
    z = pd.DataFrame(stats, dtype=float)
    boot = pd.DataFrame(w @ z.to_numpy(), columns=z.columns)
    avg = z.mean()
    for t in [boot, avg]:
        t["explained"] = 1 - t["error"] / t["total"]
        t["signed_share"] = t["sign_energy"] / t["total"]
        t["need_slot"] = t["impossible"] / t["fixed"]
    lower, upper = boot.quantile(0.025), boot.quantile(0.975)
    info = {"model": model, "panel": panel, "score": metric}
    rows = [
        dict(**info, n=len(f), clusters=n, metric=a, value=y, lo=lower[a], hi=upper[a])
        for a, y in avg.items()
    ]
    detail = pd.concat([idx.rename(columns={"lead": "lead_tokens"}), z], axis=1).assign(
        **info,
        left=lo,
        right=hi,
        choice=win(f),
        cut_choice=win(v),
        pred_choice=win(f + pred),
    )
    return rows, detail


def main():
    summaries = []
    items = []
    kernels = []
    for m in ["qwen", "smol"]:
        for metric in ["full", "within"]:
            k = fit(m, metric)
            kernels.extend(
                {"model": m, "score": metric, "permutation": i, "penalty": x}
                for i, x in enumerate(k)
            )
            for panel in N:
                rows, detail = analyze(m, panel, metric, k)
                summaries.extend(rows)
                items.append(detail)
    result = pd.concat(items)
    for (m, sc), g in result.groupby(["model", "score"]):
        a, b = [
            g.loc[g.panel == p].set_index(["row", "bank"]).sort_index()
            for p in ["acl", "acl-sweep"]
        ]
        assert (
            (b.loc[a.index, ["choice", "cut_choice"]] == a[["choice", "cut_choice"]])
            .all()
            .all()
        )
    pd.DataFrame(summaries).to_csv(OUT / "summary.csv", index=False)
    result.to_csv(OUT / "decisions.csv", index=False)
    pd.DataFrame(kernels).to_csv(OUT / "kernel.csv", index=False)
    print(
        "Verified margins, component energies, per-order decisions and repeated bank choices."
    )


if __name__ == "__main__":
    main()
