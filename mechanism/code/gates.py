"""Fit an input-independent attention-head perturbation using only pair scores."""

import argparse
import csv
import time

import numpy as np
import torch
from fresh import fresh
from inside import OUT, PAIR, PERM, Orbit, Scorer


def attach(batch, gains):
    hooks = []

    def writer(k):
        def patch(mod, args):
            x = args[0]
            z = x.view(*x.shape[:2], gains.shape[-1], -1)
            return ((z.float() * gains[k, :, None, :, None]).to(x.dtype).reshape_as(x),)

        return patch

    for k, layer in enumerate(batch.layers):
        hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(writer(k)))
    return hooks


def derivative(orbit):
    net = orbit.net
    inputs = []
    mask = []
    for i, j in PAIR:
        inputs.append(orbit.prefix + orbit.blocks[i] + orbit.blocks[j])
        mask.append(
            [0] * (orbit.start - 1)
            + [0]
            + [1] * (len(orbit.blocks[i]) - 1)
            + [0]
            + [1] * (len(orbit.blocks[j]) - 1)
        )
    l = max(map(len, inputs))
    seq = orbit.tensor([v + [0] * (l - len(v)) for v in inputs])
    valid = orbit.tensor([v + [0] * (l - 1 - len(v)) for v in mask]).bool()
    gates = torch.ones(
        (orbit.n, 6, net.net.config.num_attention_heads),
        device=orbit.dev,
        requires_grad=True,
    )
    hooks = attach(orbit, gates)
    try:
        out = net.net.base_model(input_ids=seq, use_cache=False).last_hidden_state
        h = out[:, :-1, :][valid]
        labels = seq[:, 1:][valid]
        # Backpropagate log p through the output projection in slices without
        # storing a full vocabulary graph for the whole paragraph.
        chunks = []
        scores = torch.zeros(6, device=orbit.dev, dtype=torch.float64)
        owners = valid.nonzero()[:, 0]
        for a, y, r in zip(h.detach().split(160), labels.split(160), owners.split(160)):
            a.requires_grad_()
            tok = -torch.nn.functional.cross_entropy(
                net.head(a).float(), y, reduction="none"
            )
            grad = torch.autograd.grad(tok.sum(), a)[0]
            chunks.append(grad)
            scores.scatter_add_(0, r, tok.detach().double())
        grads = torch.autograd.grad(h, gates, grad_outputs=torch.cat(chunks))[0]
        assert torch.isfinite(grads).all()
        return scores.cpu().numpy(), grads.transpose(0, 1).contiguous().cpu().numpy()
    finally:
        for hook in hooks:
            hook.remove()


def center(x):
    return x - x.mean(-1, keepdims=True)


def remove(x, others):
    flat = x.reshape(-1)
    M = np.stack([v.reshape(-1) for v in others], 1)
    return (flat - M @ np.linalg.lstsq(M, flat, rcond=1.0e-12)[0]).reshape(x.shape)


def directions(s, g):
    """Gradients of circulation, net-preference energy and mean likelihood."""
    assert PAIR == [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]

    def oriented(x):
        return (x[:, [0, 3, 4]] - x[:, [2, 5, 1]]) / 2

    w = oriented(s)
    dw = oriented(g.astype(float))
    a = w.mean(1)
    da = dw.mean(1)
    v = w - a[:, None]
    dv = dw - da[:, None]
    cyc = 2 * (a[:, None, None] * da).sum(0) / (a @ a)
    net = 2 * (v[:, :, None, None] * dv).sum((0, 1)) / (v**2).sum()
    mean = g.astype(float).mean((0, 1))
    direction = remove(center(cyc), [center(mean), center(net)])
    direction *= 0.25 / abs(direction).max()
    rng = np.random.default_rng(747793)
    control = []
    for k, row in enumerate(direction):
        r = remove(
            center(rng.normal(size=row.shape)), [center(z[k]) for z in (cyc, net, mean)]
        )
        control.append(r * np.linalg.norm(row) / np.linalg.norm(r))
    control = np.stack(control)
    assert np.allclose((direction**2).sum(1), (control**2).sum(1))
    for x in (direction, control):
        assert np.allclose(x.mean(1), 0)
        assert abs((x * mean).sum()) < 1.0e-8 and abs((x * net).sum()) < 1.0e-8
    assert abs((control * cyc).sum()) < 1.0e-8
    return dict(cycle=cyc, net=net, mean=mean, axis=direction, control=control)


def calibrate(net, name):
    table = []
    score = []
    derivs = []
    t = time.monotonic()
    for j, (idx, doc, text) in enumerate(fresh("dev")):
        obj = Orbit(net, text)
        values, grads = derivative(obj)
        score.append(values)
        derivs.append(grads)
        table.append([idx, doc])
        if j == 0 or j % 12 == 11:
            print(
                name,
                "calibrate",
                j + 1,
                round(time.monotonic() - t, 1),
                torch.cuda.max_memory_allocated() // 10**6,
                flush=True,
            )
    s = np.stack(score)
    g = np.stack(derivs)
    np.savez_compressed(
        OUT / f"{name}-derivatives.npz", ids=np.array(table), scores=s, derivatives=g
    )
    dirs = directions(s, g)
    with (OUT / f"{name}-gates.csv").open("w", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(["block", "head", *dirs])
        for k, h in np.ndindex(dirs["axis"].shape):
            wr.writerow([k + 1, h + 1, *[v[k, h] for v in dirs.values()]])
    print(
        "predicted log power derivative",
        np.sum(dirs["axis"] * dirs["cycle"]),
        flush=True,
    )
    return dirs


NAMES = ["clean", "up", "down", "random_up", "random_down"]


@torch.inference_mode()
def apply(obj, dirs):
    net = obj.net
    u = dirs["axis"]
    v = dirs["control"]
    levels = np.stack([np.zeros_like(u), u, -u, v, -v], axis=1)
    gains = torch.tensor(
        1 + levels, dtype=torch.float32, device=obj.dev
    ).repeat_interleave(6, dim=1)
    hooks = attach(obj, gains)
    try:
        out = net.net.base_model(
            input_ids=obj.seq.repeat(len(NAMES), 1), use_cache=False
        ).last_hidden_state
        score = obj.score(out)
        assert torch.isfinite(score).all()
        return score.cpu()
    finally:
        for hook in hooks:
            hook.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["qwen", "smol"])
    ap.add_argument("--local")
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--panels", nargs="+", default=["acl", "wiki"])
    args = ap.parse_args()
    torch.set_num_threads(2)
    net = Scorer(args.model, args.local, 4096)
    net.net.requires_grad_(False)
    if args.reuse:
        d = np.load(OUT / f"{args.model}-derivatives.npz")
        dirs = directions(d["scores"], d["derivatives"])
    else:
        dirs = calibrate(net, args.model)
    for panel in args.panels:
        path = OUT / f"{args.model}-{panel}-gain.csv"
        tmp = path.with_suffix(".partial")
        t = time.monotonic()
        with tmp.open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(
                ["row", "article", "tokens", "arm", "order", "within", "full"]
            )
            for j, (idx, doc, sents) in enumerate(fresh(panel)):
                obj = Orbit(net, sents)
                score = apply(obj, dirs)
                for arm, rows in zip(NAMES, score.tolist()):
                    for order, v in zip(PERM, rows):
                        writer.writerow(
                            [
                                idx,
                                doc,
                                obj.t - obj.start,
                                arm,
                                "".join(map(str, order)),
                                *v,
                            ]
                        )
                if j % 16 == 15:
                    f.flush()
                    print(
                        args.model,
                        panel,
                        j + 1,
                        round(time.monotonic() - t, 1),
                        flush=True,
                    )
        tmp.replace(path)


if __name__ == "__main__":
    main()
