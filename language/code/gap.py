"""Separate three exchangeable blocks by two fixed, naturally occurring bridges."""

import argparse
import csv
import itertools
import os
import time

import torch
from cases import abstracts
from score import MODELS, OUT, Scorer


def sequences():
    return {
        key: [tuple(x) for x in rows]
        for key, rows in [
            ("short", list(itertools.permutations((0, 2, 4)))),
            ("contiguous", [(*q, 3, 4) for q in itertools.permutations(range(3))]),
            (
                "spaced",
                [(i, 1, j, 3, k) for i, j, k in itertools.permutations((0, 2, 4))],
            ),
        ]
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("--local")
    args = ap.parse_args()
    torch.set_num_threads(2)
    net = Scorer(args.model, args.local, 4096)
    orders = sequences()
    prefix = net.encode("\n\n")
    path = OUT / f"{args.model}-gap.csv"
    tmp = path.with_suffix(".partial")
    t = time.time()
    with tmp.open("w", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(["row", "kind", "order", "tokens", "score"])
        for j, (row, _, sents) in enumerate(abstracts(5)):
            ids = [net.encode(" " + s) for s in sents]
            seqs = {
                p: prefix + sum((ids[i] for i in p), [])
                for perms in orders.values()
                for p in perms
            }
            # The intact order and the swap of slots 1 and 3 occur in both panels.
            assert len(seqs) == 16
            vals = {}
            for length in (3, 5):
                ps = [p for p in seqs if len(p) == length]
                ll = net.score([seqs[p] for p in ps], skip=len(prefix))
                vals.update(zip(ps, ll))
            for key, ps in orders.items():
                for p in ps:
                    wr.writerow(
                        [
                            row,
                            key,
                            "".join(map(str, p)),
                            len(seqs[p]) - len(prefix),
                            vals[p],
                        ]
                    )
            if j % 32 == 31:
                print(args.model, j + 1, round(time.time() - t, 1), flush=True)
    os.replace(tmp, path)


if __name__ == "__main__":
    main()
