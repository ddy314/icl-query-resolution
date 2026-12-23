"""Aligned residual interventions on six causal runs, with independent pair patches."""

import argparse
import csv
import itertools
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "mechanism" / "results"
sys.path.insert(0, str(ROOT / "language" / "code"))
from cases import abstracts, paragraphs
from score import Scorer

PERM = list(itertools.permutations(range(3)))
PAIR = list(itertools.permutations(range(3), 2))
SIG = [1, -1, -1, 1, 1, -1]
ARMS = [
    "clean",
    "cut",
    "orth",
    "slot",
    "restore",
    "negative",
    "early",
    "late",
    "attn",
    "mlp",
]


def cases(panel):
    return abstracts(4) if panel == "acl" else paragraphs()["test4"][:96]


def quarter_turn(a):
    x, y = a.chunk(2, dim=-1)
    return torch.cat([-y, x], dim=-1)


class Orbit:
    def __init__(self, net, items):
        self.net = net
        self.dev = net.device
        self.layers = net.net.base_model.layers
        self.n = len(self.layers)
        self.prefix = net.encode("\n\n")
        self.blocks = [net.encode(" " + s) for s in items[:3]]
        self.start = len(self.prefix)
        self.slices = []
        offset = self.start
        for block in self.blocks:
            self.slices.append(list(range(offset, offset + len(block))))
            offset += len(block)
        self.t = offset
        self.seq = self.tensor(
            [self.prefix + sum((self.blocks[i] for i in order), []) for order in PERM]
        )
        ids = self.tensor(
            [
                list(range(self.start)) + sum((self.slices[i] for i in order), [])
                for order in PERM
            ]
        )
        self.scramble = ids
        self.align = ids.argsort(1)
        self.idx = torch.arange(6, device=self.dev)[:, None]
        self.sign = self.tensor(SIG).float()[:, None, None]
        self.slot = self.tensor(
            [
                [0] * self.start
                + sum(
                    ([p.index(i) - 1] * len(b) for i, b in enumerate(self.blocks)), []
                )
                for p in PERM
            ]
        ).float()[:, :, None] * (1.5**0.5)
        self.interior = self.tensor(
            [
                [0] * (self.start - 1)
                + sum(([0] + [1] * (len(self.blocks[i]) - 1) for i in p), [])
                for p in PERM
            ]
        ).bool()
        assert torch.equal(
            self.seq[self.idx, self.align], self.seq[:1].expand_as(self.seq)
        )
        assert self.interior.shape == (6, self.t - 1)
        assert torch.allclose(
            (self.slot * self.sign).sum(0), torch.zeros_like(self.slot[0]), atol=1e-5
        )

    def tensor(self, x):
        return torch.tensor(x, device=self.dev)

    def component(self, x):
        h = x[self.idx, self.align].float()
        return (h * self.sign).mean(0)

    def broadcast(self, a):
        return self.sign * a[self.scramble]

    def pair_patch(self):
        # All first-position predictions cancel under the signed contrast.
        # Prefix padding on the right leaves scored causal states unchanged.
        pairs = [self.prefix + self.blocks[i] + self.blocks[j] for i, j in PAIR]
        size = max(map(len, pairs))
        seq = self.tensor([v + [0] * (size - len(v)) for v in pairs])
        result = []

        def capture(mod, args, out):
            result.append(out)

        handle = self.layers[self.n // 2 - 1].register_forward_hook(capture)
        try:
            self.net.net.base_model(input_ids=seq, use_cache=False)
        finally:
            handle.remove()
        h = result[0]
        pieces = [h.new_zeros((self.start, h.shape[-1]), dtype=torch.float)]
        for i in range(3):
            summands = []
            for j in range(3):
                if i == j:
                    continue
                k = 3 - i - j
                b = PAIR.index((j, i))
                start = self.start + len(self.blocks[j])
                # Both j,i,k and k,j,i contribute the same sign.
                s = SIG[PERM.index((j, i, k))]
                assert s == SIG[PERM.index((k, j, i))]
                summands.append(h[b, start : len(pairs[b])].float() * s)
            pieces.append(sum(summands) / 3)
        return torch.cat(pieces)

    def score(self, h):
        narm = h.shape[0] // 6
        target = self.seq[:, 1:].repeat(narm, 1).reshape(-1)
        z = h[:, :-1, :].reshape(len(target), -1)
        loss = []
        for x, y in zip(z.split(384), target.split(384)):
            raw = self.net.head(x)
            loss.append(F.cross_entropy(raw.float(), y, reduction="none"))
        token = -torch.cat(loss).reshape(narm, 6, -1).double()
        return torch.stack(
            [(token * self.interior).sum(-1), token[:, :, self.start - 1 :].sum(-1)],
            dim=-1,
        )

    @torch.inference_mode()
    def run(self, arms=ARMS):
        pred = self.pair_patch()
        metrics = []
        handles = []

        def at(name):
            return arms.index(name)

        def branch(tag):
            def patch(mod, args, y):
                f = y.view(len(arms), 6, self.t, -1)
                row = f[at(tag)]
                row.sub_(self.broadcast(self.component(row)).to(row.dtype))

            return patch

        def residual(k):
            def change(mod, args, y):
                f = y.view(len(arms), 6, self.t, -1)
                clean = f[at("clean")]
                a = self.component(clean)
                h = clean[self.idx, self.align].float()
                variation = (h - h.mean(0)).square().sum() / 6
                energy = a.square().sum()
                metrics.append(
                    torch.stack(
                        [variation, energy, (a * pred).sum(), pred.square().sum()]
                    )
                )
                if k == self.n // 4 and "early" in arms:
                    f[at("early")].copy_(clean.float() - self.broadcast(a))
                if k == self.n * 3 // 4 and "late" in arms:
                    f[at("late")].copy_(clean.float() - self.broadcast(a))
                if k != self.n // 2:
                    return
                r = self.broadcast(a)
                ans = self.broadcast(pred)
                for name, edit in [
                    ("cut", r),
                    ("orth", self.broadcast(quarter_turn(a))),
                    ("slot", (self.slot * a)[self.idx, self.scramble]),
                    ("restore", r - ans),
                    ("negative", r + ans),
                ]:
                    if name in arms:
                        f[at(name)].copy_(clean.float() - edit)

            return change

        for k, layer in enumerate(self.layers, 1):
            if "attn" in arms:
                handles.append(
                    layer.self_attn.o_proj.register_forward_hook(branch("attn"))
                )
            if "mlp" in arms:
                handles.append(layer.mlp.register_forward_hook(branch("mlp")))
            handles.append(layer.register_forward_hook(residual(k)))
        try:
            h = self.net.net.base_model(
                input_ids=self.seq.repeat(len(arms), 1), use_cache=False
            ).last_hidden_state
            out = self.score(h)
            assert (
                torch.isfinite(out).all() and torch.isfinite(torch.stack(metrics)).all()
            )
            return out.cpu(), torch.stack(metrics).cpu()
        finally:
            for handle in handles:
                handle.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["qwen", "smol"])
    ap.add_argument("--local")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--panels", nargs="+", default=["acl", "wiki"])
    args = ap.parse_args()
    torch.set_num_threads(2)
    net = Scorer(args.model, args.local, 4096)
    OUT.mkdir(exist_ok=True)
    for panel in args.panels:
        name = f"{args.model}-{panel}"
        files = [OUT / f"{name}-{kind}.csv" for kind in ("scores", "states")]
        temp = [p.with_suffix(".partial") for p in files]
        t = time.monotonic()
        with temp[0].open("w", newline="") as f, temp[1].open("w", newline="") as g:
            writer = csv.writer(f, lineterminator="\n")
            layers = csv.writer(g, lineterminator="\n")
            writer.writerow(
                ["row", "article", "tokens", "arm", "order", "within", "full"]
            )
            layers.writerow(
                [
                    "row",
                    "article",
                    "layer",
                    "variation",
                    "energy",
                    "dot_midpair",
                    "pair_energy",
                ]
            )
            for j, (idx, doc, sents) in enumerate(cases(panel)[: args.limit]):
                batch = Orbit(net, sents)
                out, stats = batch.run()
                for k, values in enumerate(stats.tolist(), 1):
                    layers.writerow([idx, doc, k, *values])
                for arm, rows in zip(ARMS, out.tolist()):
                    for order, v in zip(PERM, rows):
                        writer.writerow(
                            [
                                idx,
                                doc,
                                batch.t - batch.start,
                                arm,
                                "".join(map(str, order)),
                                *v,
                            ]
                        )
                if j == 0 or (j + 1) % 8 == 0:
                    print(
                        name,
                        j + 1,
                        round(time.monotonic() - t, 1),
                        torch.cuda.max_memory_allocated() // 10**6,
                        flush=True,
                    )
                    f.flush()
                    g.flush()
                if j == 0:
                    # Independent normal forward, without hooks.
                    with torch.inference_mode():
                        # Identical batch and sequence shapes avoid precision differences
                        # from dispatching different FP16 matrix multiplication kernels.
                        clean = net.net.base_model(
                            input_ids=batch.seq.repeat(len(ARMS), 1), use_cache=False
                        ).last_hidden_state
                        ref = batch.score(clean)[0].cpu()
                    print(
                        "clean max abs diff",
                        float((ref - out[0]).abs().max()),
                        flush=True,
                    )
                    torch.testing.assert_close(ref, out[0], rtol=0, atol=1e-5)
        if not args.limit:
            for src, dst in zip(temp, files):
                src.replace(dst)


if __name__ == "__main__":
    main()
