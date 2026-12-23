"""Single-boundary alternating edits with independent continuation of the base run."""

import argparse
import csv
import sys
import time
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reversal" / "code"))
from area import estimate, transported
from common import basis, batch, inner, op, risk, torch
from continue_train import SIX, retrieve
from sector import project

OUTDIR = ROOT / "mechanism" / "results"


def orbit(h, lo):
    s = torch.tensor(list(product([1.0, -1.0], repeat=3)), device=h.device)
    order = [[0, 1, 2]]
    weights = torch.zeros(4, 8, device=h.device)
    for r, (i, j) in enumerate([(0, 1), (0, 2), (1, 2)], 1):
        p = [0, 1, 2]
        p[i], p[j] = p[j], p[i]
        order.append(p)
        weights[0] += s[:, i] * s[:, j] / 16
        weights[r] = -s[:, i] * s[:, j] / 16
    q = torch.cat(
        [lo[None] + h[None, :, :, p] * s[:, None, None, :] for p in order], dim=0
    )
    return q.flatten(0, 1), weights.flatten()


def turn(a):
    x, y = a.chunk(2, dim=-1)
    return torch.cat([-y, x], dim=-1)


def trace(net, c, q, coeff, check):
    n = len(c)

    def axial(x):
        return (coeff @ x.view(32, -1)).reshape(n, 129, 64)

    def base(x):
        return x[:n]

    x = net.embed(c.repeat(32, 1, 1), q)
    if check:
        assert axial(x).abs().max() < 1e-5
    history = []
    att = 0
    mlp = 0
    features = {}
    for k, block in enumerate(net.blocks, 1):
        cache = []
        handle = block.out.register_forward_hook(
            lambda mod, args, y: cache.append(axial(y))
        )
        hook = block.ff.register_forward_hook(
            lambda mod, args, y: cache.append(axial(y))
        )
        try:
            x = block(x)
        finally:
            handle.remove()
            hook.remove()
        a = axial(x)
        b = base(x)
        att = att + cache[0]
        mlp = mlp + cache[1]
        if check:
            assert (a - att - mlp).abs().max() < 2.0e-5
            assert (
                turn(a).square().sum() - a.square().sum()
            ).abs() < 1.0e-3 * a.square().sum() + 1.0e-5
        edits = {f"cut{k}": a, f"orth{k}": turn(a)}
        if k == 2:
            edits.update(
                read=a * 0, demo=a * 0, query=a * 0, attn=att, mlp=mlp, reverse=2 * a
            )
            edits["read"][:, 0] = a[:, 0]
            edits["demo"][:, 1:65] = a[:, 1:65]
            edits["query"][:, 65:] = a[:, 65:]
        adjusted = torch.cat([b - delta for delta in edits.values()])
        z = net.finish(net.run(adjusted, start=k)).split(n)
        history.extend(zip(edits, z))
        for key, ht in [
            ("all", a),
            ("attn", att),
            ("mlp", mlp),
            ("read", a[:, 0]),
            ("demo", a[:, 1:65]),
            ("query", a[:, 65:]),
        ]:
            features[f"{key}{k}"] = ht.square().sum() / n
    clean = net.finish(base(x))
    if check:
        assert torch.allclose(clean, net(c, q[:n]), atol=2.0e-5)
    return dict(clean=clean, **dict(history)), features


@torch.inference_mode()
def compute(steps, reps, bs):
    torch.set_num_threads(2)
    nets = [(s, k, retrieve(s, 16, k), retrieve(s, 64, k)) for s in SIX for k in steps]
    torch.manual_seed(18204319)
    P = op(64, 16)
    R = basis(1024, 64, "cosine").T / (2**0.5)
    Q = basis(64, 64, "cosine") * (2**0.5)
    times = time.monotonic()
    rows = []
    states = []
    for rep in range(reps):
        c, z, t, _, _ = batch(bs, 64, 1024)
        xi = R @ z
        x = Q @ xi
        low = P @ x
        lo = P.T @ low
        A = transported(xi, estimate(c))
        q, w = orbit(x - lo, lo)
        for s, k, coarse, net in nets:
            if rep == 0 and s == SIX[0]:
                # Separately verify the hidden projector against the old functional operator.
                mid = net.run(net.embed(c.repeat(32, 1, 1), q), end=2)
                reference = project(
                    lambda h: net.run(net.embed(c, lo + h), end=2), x - lo
                )["axial"]
                assert torch.allclose(
                    (w @ mid.view(32, -1)).view_as(reference), reference, atol=2e-5
                )
            f = coarse(c, low)
            outputs, feat = trace(net, c, q, w, rep == 0)
            keys = list(feat)
            states.append(
                dict(
                    seed=s,
                    step=k,
                    rep=rep,
                    **dict(zip(keys, torch.stack(list(feat.values())).tolist())),
                )
            )
            short = risk(f, t)
            base = outputs["clean"]
            for arm, y in outputs.items():
                data = torch.stack(
                    [
                        short,
                        risk(y, t),
                        risk(base, t),
                        inner(y - f, A),
                        inner(A, A),
                        risk(y, base),
                    ]
                )
                rows.append(
                    dict(
                        seed=s,
                        step=k,
                        rep=rep,
                        arm=arm,
                        **dict(
                            zip(
                                ["short", "risk", "clean", "dot", "power", "shift"],
                                data.tolist(),
                            )
                        ),
                    )
                )
        if rep == 0 or rep % 8 == 7:
            print(rep + 1, round(time.monotonic() - times, 1), flush=True)
    for name, table in [("rotation", rows), ("rotation-states", states)]:
        tag = "" if reps * bs == 4096 and len(steps) == 2 else "-smoke"
        with (OUTDIR / f"{name}{tag}.csv").open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            wr.writeheader()
            wr.writerows(table)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=128)
    ap.add_argument("--bs", type=int, default=32)
    args = ap.parse_args()
    compute([0, 9600], args.reps, args.bs)
