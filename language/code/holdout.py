"""A fresh SST-2 comparison of equal-cost four-order averages."""

import argparse
import csv
import os
import random
import time
from itertools import permutations

from cases import clean, sentiment, source


def samples():
    rng = random.Random(663271)
    first = list(sentiment())
    used = {t for _, t, _, _ in first} | {t for _, _, _, ex in first for _, t, _ in ex}
    valid = [[], []]
    for i, row in enumerate(source("sst-validation")):
        s = clean(row["sentence"])
        y = row["label"]
        if s not in used and 5 <= len(row["sentence"].split()) <= 30:
            valid[y].append((i, s, y))
            used.add(s)
    pool = [[], []]
    for i, row in enumerate(source("sst-train")):
        s = clean(row["sentence"])
        y = row["label"]
        if (
            s not in used
            and s.endswith((".", "!", "?"))
            and 5 <= len(row["sentence"].split()) <= 15
        ):
            pool[y].append((i, s, y))
            used.add(s)
    for z in pool:
        rng.shuffle(z)
    queries = rng.sample(valid[0], 192) + rng.sample(valid[1], 192)
    rng.shuffle(queries)
    for idx, text, y in queries:
        items = [pool[j].pop() for j in (0, 0, 1, 1)]
        rng.shuffle(items)
        orders = {
            "single": ["0123"],
            "cyclic": ["0123", "1230", "2301", "3012"],
            "paired": ["0123", "2301", "3210", "1032"],
            "random": ["0123"]
            + rng.sample(["".join(p) for p in permutations("0123")][1:], 3),
        }
        yield idx, text, y, items, orders


def main():
    from score import OUT, Scorer, torch

    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["qwen", "smol"])
    ap.add_argument("--local")
    args = ap.parse_args()
    torch.set_num_threads(2)
    net = Scorer(args.model, args.local, 4096)
    opts = [net.encode(" " + s) for s in "AB"]
    assert all(len(v) == 1 for v in opts)
    prefix = net.encode(
        "Classify the sentiment of each movie review. Infer the meaning of A and B from the examples.\n\n"
    )
    path = OUT / f"{args.model}-heldout.csv"
    tmp = path.with_suffix(".partial")
    t = time.time()
    with tmp.open("w", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(
            [
                "row",
                "gold",
                "positive",
                "demos",
                "labels",
                "order",
                "random4",
                "tokens",
                "logit_a_minus_b",
            ]
        )
        for j, (idx, text, y, items, orders) in enumerate(samples()):
            suffix = net.encode("Review: " + text + "\nLabel:")
            seqs = []
            info = []
            for pos in [0, 1]:
                demos = [
                    net.encode(
                        "Review: "
                        + s
                        + "\nLabel: "
                        + "AB"[pos if c else 1 - pos]
                        + "\n\n"
                    )
                    for _, s, c in items
                ]
                for p in sorted(set(sum(orders.values(), []))):
                    seqs.append(prefix + sum((demos[int(i)] for i in p), []) + suffix)
                    info.append(
                        [
                            idx,
                            y,
                            "AB"[pos],
                            " ".join(str(k) for k, _, _ in items),
                            "".join(str(c) for _, _, c in items),
                            p,
                            int(p in orders["random"]),
                            len(seqs[-1]),
                        ]
                    )
            for row, score in zip(info, net.score(seqs, answers=[a[0] for a in opts])):
                wr.writerow(row + [score])
            if j % 64 == 63:
                print(args.model, j + 1, round(time.time() - t, 1), flush=True)
    os.replace(tmp, path)


if __name__ == "__main__":
    main()
