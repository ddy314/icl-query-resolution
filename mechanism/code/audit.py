"""Independent numerical checks on frozen data. No model imports or downloads."""

import hashlib
import itertools
import json

import numpy as np
import pandas as pd
from stats import MODELS, OUT, SIGN


def check_design():
    p = np.array(list(itertools.permutations(range(3))))
    slots = np.eye(3)[p].reshape(6, 9)
    # Exactly one degree of freedom remains after arbitrary additive slot effects.
    assert np.allclose(
        np.eye(6) - slots @ np.linalg.pinv(slots), np.outer(SIGN, SIGN) / 6
    )
    rng = np.random.default_rng(6843)
    pairs = rng.normal(size=(3, 3, 12))
    for current in range(3):
        pred = []
        last = []
        for order in p:
            i, j, k = order
            t = list(order).index(current)
            pred.append(pairs[order[t - 1], current] if t else np.zeros(12))
            last.append(
                (pairs[j, k] - pairs[i, k]) / 3 if k == current else np.zeros(12)
            )
        pred = np.array(pred)
        last = np.array(last)
        assert np.allclose(SIGN @ pred / 3, SIGN @ last)
        assert np.allclose(
            np.sum((SIGN @ last / 6) ** 2) * 3, np.mean(np.sum(last**2, axis=1))
        )
    a = rng.normal(size=(6, 14, 14))
    b = rng.normal(size=(6, 14, 8))

    def odd(x):
        return (SIGN[:, None, None] * x).mean(0)

    u = a.mean(0)
    v = b.mean(0)
    assert np.allclose(odd(a @ b), odd(a) @ v + u @ odd(b) + odd((a - u) @ (b - v)))


def check_gates(model):
    d = np.load(OUT / f"{model}-derivatives.npz")
    scores = d["scores"]
    g = d["derivatives"].astype(float)
    assert len(set(d["ids"][:, 0])) == 48 and g.shape[:2] == (48, 6)
    rows = pd.read_csv(OUT / f"{model}-gates.csv")
    axis = rows.axis.to_numpy().reshape(g.shape[2:])
    control = rows.control.to_numpy().reshape(g.shape[2:])
    assert np.allclose(np.linalg.norm(axis, axis=1), np.linalg.norm(control, axis=1))
    assert np.isclose(abs(axis).max(), 0.25)

    # Independently form the directed comparison graph, rather than using
    # the cycle formula in gates.py. Finite differences use archived tangents.
    def function(f):
        W = np.zeros((len(f), 3, 3))
        i, j = np.where(~np.eye(3, dtype=bool))
        W[:, i, j] = f
        W = (W - W.transpose(0, 2, 1)) / 2
        m = W.mean(2)
        grad = m[:, :, None] - m[:, None, :]
        return np.array(
            [np.log(np.sum((W - grad) ** 2)), np.log(np.sum(grad**2)), f.mean()]
        )

    for r in (axis, control):
        assert np.allclose(r.sum(1), 0)
        delta = (g * r).sum((2, 3))
        eps = 1e-4
        observed = (function(scores + eps * delta) - function(scores - eps * delta)) / (
            2 * eps
        )
        projected = rows[["cycle", "net", "mean"]].to_numpy().T @ r.ravel()
        assert np.allclose(projected, observed, atol=1.0e-6)
        assert np.allclose(projected[1:], 0, atol=1.0e-8)
        if r is control:
            assert abs(projected[0]) < 1.0e-8


def check_data():
    raw = ["rotation.csv", "rotation-states.csv", "confirm.csv", "path.csv"]
    for kind in [
        "acl-scores",
        "wiki-scores",
        "acl-states",
        "wiki-states",
        "route-scores",
        "route-states",
        "template-scores",
        "template-states",
        "acl-gain",
        "wiki-gain",
        "prefix",
    ]:
        panels = []
        for m in MODELS:
            filename = f"{m}-{kind}.csv"
            raw.append(filename)
            t = pd.read_csv(OUT / filename, dtype={"order": str})
            if "arm" in t:
                assert t.groupby("row").tokens.nunique().max() == 1
                panels.append(t[["row", "article", "arm", "order"]])
            else:
                panels.append(
                    t[["row", "article"]].drop_duplicates().reset_index(drop=True)
                )
        pd.testing.assert_frame_equal(*panels)
    for m in MODELS:
        check_gates(m)
        raw.extend([f"{m}-derivatives.npz", f"{m}-gates.csv"])
        for panel in ["acl", "wiki"]:
            d = pd.read_csv(OUT / f"{m}-{panel}-states.csv")
            assert (d.variation + 1.0e-7 >= d.energy).all()
    assert not list(OUT.glob("*.partial"))
    for file in OUT.glob("*.csv"):
        assert np.isfinite(
            pd.read_csv(file).select_dtypes(include=np.number).to_numpy()
        ).all(), file
    digests = {
        f: hashlib.sha256((OUT / f).read_bytes()).hexdigest() for f in sorted(raw)
    }
    (OUT / "checksums.json").write_text(json.dumps(digests, indent=2) + "\n")
    print(
        "Signed and slot projections, attention identity, prefix effect, gain derivatives, case alignment and finite scores passed."
    )


if __name__ == "__main__":
    check_design()
    check_data()
