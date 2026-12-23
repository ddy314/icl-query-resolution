"""Factor a residual intervention through the third block's readout attention."""

import csv
import time

from rotation import (
    OUTDIR,
    basis,
    batch,
    estimate,
    op,
    orbit,
    retrieve,
    torch,
    transported,
    turn,
)


def swap_read(clean, source):
    return torch.cat([source[:, :1], clean[:, 1:]], 1)


def pathway(net, h, alt):
    third = net.blocks[2]
    qkv = []
    att = []

    def capture(store):
        def save(mod, args, y):
            store.append(y)

        return save

    a = third.qkv.register_forward_hook(capture(qkv))
    b = third.out.register_forward_hook(capture(att))
    try:
        y, z = third(torch.cat([h, alt])).chunk(2)
    finally:
        a.remove()
        b.remove()
    clean, damaged = qkv[0].chunk(2)
    _, u, v = damaged.chunk(3, -1)
    q, k, w = clean.chunk(3, -1)
    # Outside query positions all projected Q/K/V are unchanged.
    assert torch.equal(clean[:, :65], damaged[:, :65])

    def hybrid(keys, values):
        mixed = torch.cat([q, keys, values], -1)
        hook = third.qkv.register_forward_hook(lambda mod, args, out: mixed)
        try:
            other = third(h)
        finally:
            hook.remove()
        return swap_read(y, other)

    att_clean, att_bad = att[0].chunk(2)

    def write(mod, args, out):
        return swap_read(out, att_bad)

    hook = third.out.register_forward_hook(write)
    try:
        patched = third(h)
    finally:
        hook.remove()
    via = swap_read(y, z)
    assert torch.allclose(patched, via, atol=2.0e-5, rtol=1.0e-5)
    return dict(
        clean=y,
        cut=z,
        via=via,
        rescue=swap_read(z, y),
        keys=hybrid(u, w),
        values=hybrid(k, v),
    ), (patched - via).abs().max()


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    models = [
        (s, retrieve(s, 16, 9600), retrieve(s, 64, 9600)) for s in [103, 419, 953]
    ]
    torch.manual_seed(3726105)
    Q = basis(64, 64, "cosine") * 2**0.5
    R = basis(1024, 64, "cosine").T / 2**0.5
    P = op(64, 16)
    n = 32
    path = OUTDIR / "path.csv"
    tmp = path.with_suffix(".partial")
    t0 = time.monotonic()
    with tmp.open("w", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(
            [
                "seed",
                "rep",
                "arm",
                "short",
                "risk",
                "dot",
                "power",
                "shift",
                "from_cut",
                "write_error",
            ]
        )
        for rep in range(256):
            c, z, t, _, _ = batch(n, 64, 1024)
            xi = R @ z
            x = Q @ xi
            low = P @ x
            lo = P.T @ low
            A = transported(xi, estimate(c))
            q, w = orbit(x - lo, lo)
            for s, short, net in models:
                coarse = short(c, low)
                state = net.run(net.embed(c.repeat(32, 1, 1), q), end=2)
                a = (w @ state.view(32, -1)).view(n, 129, 64)
                h = state[:n]
                a[:, :65] = 0
                arms, err = pathway(net, h, h - a)
                arms["orth"] = net.blocks[2](h - turn(a))
                out = net.finish(net.run(torch.cat(list(arms.values())), start=3)).view(
                    len(arms), n, 3, 3
                )
                if rep == 0:
                    assert torch.allclose(net(c, x), out[0], atol=2.0e-5)

                def mean(u):
                    return u.sum((-1, -2)).mean(-1) / 3

                risk = mean((out - t) ** 2)
                columns = torch.stack(
                    [
                        mean((coarse - t) ** 2).expand_as(risk),
                        risk,
                        mean((out - coarse) * A),
                        mean(A * A).expand_as(risk),
                        mean((out - out[0]) ** 2),
                        mean((out - out[1]) ** 2),
                        err.expand_as(risk),
                    ],
                    1,
                )
                for key, r in zip(arms, columns.tolist()):
                    wr.writerow([s, rep, key, *r])
            if rep % 32 == 31 or rep == 0:
                f.flush()
                print(rep + 1, round(time.monotonic() - t0, 1), flush=True)
    tmp.replace(path)


if __name__ == "__main__":
    main()
