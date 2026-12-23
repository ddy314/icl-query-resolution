"""Independent confirmation at the third residual boundary, continued models only."""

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


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    models = [
        (s, retrieve(s, 16, 9600), retrieve(s, 64, 9600)) for s in [103, 419, 953]
    ]
    torch.manual_seed(31980726)
    Q = basis(64, 64, "cosine") * 2**0.5
    R = basis(1024, 64, "cosine").T / 2**0.5
    P = op(64, 16)
    n = 32
    path = OUTDIR / "confirm.csv"
    tmp = path.with_suffix(".partial")
    t0 = time.monotonic()
    arms = ["clean", "cut3", "orth3", "query", "read", "demo"]
    with tmp.open("w", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(["seed", "rep", "arm", "short", "risk", "dot", "power", "shift"])
        for rep in range(512):
            c, z, t, _, _ = batch(n, 64, 1024)
            xi = R @ z
            x = Q @ xi
            low = P @ x
            lo = P.T @ low
            A = transported(xi, estimate(c))
            q, w = orbit(x - lo, lo)
            for s, short, net in models:
                coarse = short(c, low)
                state = net.run(net.embed(c.repeat(32, 1, 1), q), end=3)
                a = (w @ state.view(32, -1)).view(n, 129, 64)
                h = state[:n]
                parts = []
                for sl in (slice(65, None), slice(0, 1), slice(1, 65)):
                    v = torch.zeros_like(h)
                    v[:, sl] = a[:, sl]
                    parts.append(v)
                edited = torch.cat([h, h - a, h - turn(a), *[h - v for v in parts]])
                out = net.finish(net.run(edited, start=3)).view(len(arms), n, 3, 3)
                if rep == 0:
                    assert torch.allclose(net(c, x), out[0], atol=2.0e-5)
                    assert torch.allclose(sum(parts), a)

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
