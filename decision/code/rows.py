"""Disjoint query-row interventions and a formatted list on the short-paper panel."""

import argparse
import csv

import torch
from score_bank import PERMS, ROOT, Scorer, concat, designs, short


@torch.inference_mode()
def run(net, blocks, bank, style):
    lead, *items = [net.encode(" " + s) for s in blocks]
    if style == "plain":
        start = sep = net.encode("\n\n")
        body = concat(items, PERMS[bank])
    else:
        start = net.encode("These sentences are in random order:\n")
        lines = [net.encode("-") + item + net.encode("\n") for item in items]
        body = concat(lines, PERMS[bank])
        sep = net.encode("\nOriginal paragraph:\n")
    pref = start + body + sep + lead
    skip = len(pref)
    seq = torch.tensor([pref + concat(items, p) for p in PERMS], device=net.device)
    t = seq.size(1) - 1
    offsets = torch.tensor(
        [concat([list(range(len(a))) for a in items], p) for p in PERMS],
        device=net.device,
    )
    assert ((offsets == 1).sum(1) == 3).all()
    for arm in ["native", "plain", "cut", "first", "second", "interior"]:
        allowed = (
            torch.ones(t, t, dtype=torch.bool, device=net.device)
            .tril()
            .expand(6, t, t)
            .clone()
        )
        rows = {
            "cut": offsets >= 0,
            "first": offsets == 0,
            "second": offsets == 1,
            "interior": offsets != 0,
        }.get(arm, offsets < 0)
        allowed[:, skip - 1 :, len(start) : len(start) + len(body)] &= ~rows[:, :, None]
        mask = torch.zeros_like(allowed, dtype=net.net.dtype)
        mask.masked_fill_(~allowed, torch.finfo(mask.dtype).min)
        h = net.net.base_model(
            input_ids=seq[:, :-1],
            attention_mask=None if arm == "native" else mask[:, None],
            use_cache=False,
        ).last_hidden_state[:, skip - 1 :]
        loss = []
        for x, y in zip(
            h.reshape(-1, h.shape[-1]).split(384), seq[:, skip:].reshape(-1).split(384)
        ):
            loss.append(
                torch.nn.functional.cross_entropy(
                    net.head(x).float(), y, reduction="none"
                )
            )
        ll = -torch.cat(loss).reshape(6, -1).double()
        assert torch.isfinite(ll).all()
        yield arm, ll.sum(1).tolist(), (ll * (offsets != 0)).sum(1).tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["qwen", "smol"])
    p.add_argument("--local")
    args = p.parse_args()
    torch.set_num_threads(2)
    net = Scorer(args.model, args.local, 4096)
    path = ROOT / "results" / f"{args.model}-rows.csv"
    with path.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["row", "bank", "style", "arm", "order", "full", "within"])
        for i, (idx, doc, blocks, bank, donor) in enumerate(designs(short())):
            for style in ["plain", "list"]:
                for arm, ll, part in run(net, blocks, bank, style):
                    for j, (y, z) in enumerate(zip(ll, part)):
                        w.writerow([idx, bank, style, arm, j, y, z])
            if i % 8 == 0:
                print(args.model, i + 1, flush=True)


if __name__ == "__main__":
    main()
