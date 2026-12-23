"""Native continuation scores with and without direct attention to a shuffled copy."""

import argparse
import csv
import itertools
import random
import re
import sys
import time
import xml.etree.ElementTree as et
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "language/code"))

from cases import CACHE, abstracts, paragraphs
from score import Scorer

PERMS = list(itertools.permutations(range(3)))


def short():
    abstracts()  # includes checksum
    rows = []
    for item in et.parse(CACHE / "2025.acl.xml").findall('./volume[@id="short"]/paper'):
        if item.find("abstract") is None:
            continue
        s = "".join(item.find("abstract").itertext())
        parts = re.split(r"(?<=[.?!])\s+(?=[A-Z])", s)[:4]
        if len(set(parts)) != 4 or not parts[-1].endswith((".", "!", "?")):
            continue
        if (
            min(len(x.split()) for x in parts) < 5
            or sum(len(x.split()) for x in parts) > 120
        ):
            continue
        if any("http" in z or z.endswith(("e.g.", "i.e.", "et al.")) for z in parts):
            continue
        i = int(item.attrib["id"])
        rows.append((i, i, parts))
    random.Random(5267).shuffle(rows)
    return rows


def panel(split):
    return (
        short()
        if split == "acl"
        else paragraphs()[{"wiki": "test4", "dev": "dev4"}[split]]
    )


def designs(rows):
    rng = random.Random(312822)
    banks = (list(range(6)) * ((len(rows) + 5) // 6))[: len(rows)]
    rng.shuffle(banks)
    for i, (idx, doc, blocks) in enumerate(rows):
        donor = next(x for x in rows[i + 1 :] + rows[:i] if x[1] != doc)
        yield idx, doc, blocks, banks[i], donor


def concat(xs, order):
    return [token for j in order for token in xs[j]]


@torch.inference_mode()
def compute(net, blocks, bank, donor, arms):
    lead, *items = [net.encode(" " + s) for s in blocks]
    start = net.encode("\n\n")
    copy = concat(items, PERMS[bank])
    other = net.encode(" " + " ".join(donor))
    other = (other * (1 + len(copy) // len(other)))[: len(copy)]
    target = [concat(items, p) for p in PERMS]
    within = torch.tensor(
        [concat([[0] + [1] * (len(a) - 1) for a in items], p) for p in PERMS],
        device=net.device,
    )
    prefixes = {
        "short": start,
        "lead": start + lead,
        "copy": start + copy + start + lead,
        "other": start + other + start + lead,
    }
    output = {}
    for arm in arms:
        name = arm.removesuffix("_cut")
        pref = prefixes[name]
        skip = len(pref)
        seq = torch.tensor([pref + x for x in target], device=net.device)
        t = seq.size(1) - 1
        allowed = torch.ones(t, t, dtype=torch.bool, device=net.device).tril()
        if arm.endswith("_cut"):
            allowed[skip - 1 :, len(start) : len(start) + len(copy)] = False
        mask = torch.zeros((1, 1, t, t), device=net.device, dtype=net.net.dtype)
        mask.masked_fill_(~allowed, torch.finfo(mask.dtype).min)
        h = net.net.base_model(
            input_ids=seq[:, :-1], attention_mask=mask, use_cache=False
        ).last_hidden_state[:, skip - 1 :]
        loss = []
        for x, y in zip(
            h.reshape(-1, h.shape[-1]).split(384), seq[:, skip:].reshape(-1).split(384)
        ):
            loss.append(F.cross_entropy(net.head(x).float(), y, reduction="none"))
        ll = -torch.cat(loss).reshape(6, -1).double()
        scores = torch.stack([ll.sum(1), (ll * within).sum(1)], 1)
        assert torch.isfinite(scores).all()
        output[arm] = scores.tolist()
    return output, len(copy), len(lead)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["qwen", "smol"])
    p.add_argument("split", nargs="+", choices=["dev", "wiki", "acl"])
    p.add_argument("--local")
    p.add_argument("--limit", type=int)
    p.add_argument("--sweep", type=int)
    args = p.parse_args()
    torch.set_num_threads(2)
    net = Scorer(args.model, args.local, 4096)
    for split in args.split:
        rows = panel(split)
        arms = ["short", "lead", "copy", "copy_cut", "other", "other_cut"]
        path = ROOT / "results" / f"{args.model}-{split}.csv"
        n = len(rows)
        if args.limit:
            path = ROOT.parent / "tmp/decision" / path.name
            n = args.limit
        if args.sweep:
            path = ROOT / "results" / f"{args.model}-{split}-sweep.csv"
            n = args.sweep
            arms = ["copy", "copy_cut"]
        start = time.time()
        hit = {a: 0 for a in arms}
        print(split, n, flush=True)
        with path.open("w") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(
                [
                    "row",
                    "doc",
                    "donor",
                    "bank",
                    "tokens",
                    "lead",
                    "arm",
                    "order",
                    "full",
                    "within",
                ]
            )
            for i, (idx, doc, blocks, bank, donor) in enumerate(
                itertools.islice(designs(rows), n)
            ):
                for b in range(6) if args.sweep else [bank]:
                    out, l, k = compute(net, blocks, b, donor[2], arms)
                    for arm, v in out.items():
                        hit[arm] += int(v[0][0] > max(z[0] for z in v[1:]))
                        for j, (y, z) in enumerate(v):
                            w.writerow([idx, doc, donor[0], b, l, k, arm, j, y, z])
                if (i + 1) % 8 == 0 or i + 1 == n:
                    f.flush()
                    print(split, i + 1, hit, round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    main()
