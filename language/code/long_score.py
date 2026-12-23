"""Score 56 directed pairs, without a single full eight-sentence LM call."""

import argparse
import csv
import itertools
import os
import time

import torch
from cases import abstracts
from score import OUT, Scorer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["qwen", "smol"])
    ap.add_argument("--local")
    args = ap.parse_args()
    torch.set_num_threads(2)
    net = Scorer(args.model, args.local, 4096)
    prefix = net.encode("\n\n")
    path = OUT / f"{args.model}-acl8.csv"
    tmp = path.with_suffix(".partial")
    start = time.time()
    rows = abstracts(8)
    assert len(rows) == 256
    orders = list(itertools.permutations(range(8), 2))
    with tmp.open("w", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(["row", "article", "order", "tokens", "score"])
        for j, (row, _, sentences) in enumerate(rows):
            ids = [net.encode(" " + s) for s in sentences]
            seqs = [prefix + ids[i] + ids[k] for i, k in orders]
            for (i, k), seq, ll in zip(orders, seqs, net.score(seqs, skip=len(prefix))):
                wr.writerow([row, row, f"{i}{k}", len(seq) - len(prefix), ll])
            if j % 32 == 31:
                print(args.model, j + 1, round(time.time() - start, 1), flush=True)
    os.replace(tmp, path)


if __name__ == "__main__":
    main()
