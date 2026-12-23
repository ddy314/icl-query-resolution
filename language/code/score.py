"""Full permutation orbits and independently scored pair prompts on frozen LMs."""

import argparse
import csv
import itertools
import math
import os
import time

import torch
import torch.nn.functional as F
from cases import ROOT, abstracts, paragraphs, sentiment
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "pythia": ("EleutherAI/pythia-160m", "50f5173d932e8e61f858120bcb800b97af589f46"),
    "qwen": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    "smol": (
        "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "31b70e2e869a7173562077fd711b654946d38674",
    ),
}
OUT = ROOT / "results"


def orders(n):
    return list(itertools.permutations(range(n))) + list(
        itertools.permutations(range(n), 2)
    )


class Scorer:
    def __init__(self, key, path, budget):
        self.key = key
        repo, rev = MODELS[key]
        src = path or repo
        kw = {} if path else dict(revision=rev)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(src, **kw)
        self.net = (
            AutoModelForCausalLM.from_pretrained(
                src,
                **kw,
                dtype=torch.float16 if self.device == "cuda" else torch.float32,
                attn_implementation="sdpa",
                use_safetensors=True,
            )
            .eval()
            .to(self.device)
        )
        self.head = self.net.get_output_embeddings()
        self.budget = budget
        self.tokens = 0
        print(repo, rev, self.device, self.net.dtype, flush=True)

    def encode(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    @torch.inference_mode()
    def score(self, seqs, skip=None, answers=None):
        # Right padding can never affect the earlier causal positions.
        size = max(map(len, seqs))
        step = max(1, self.budget // size)
        out = []
        for start in range(0, len(seqs), step):
            chunk = seqs[start : start + step]
            n = max(map(len, chunk))
            ids = torch.tensor(
                [s + [0] * (n - len(s)) for s in chunk], device=self.device
            )
            lens = torch.tensor(list(map(len, chunk)), device=self.device)
            self.tokens += sum(map(len, chunk))
            if answers is not None:
                h = self.net.base_model(
                    input_ids=ids, use_cache=False
                ).last_hidden_state
                h = h[torch.arange(len(ids), device=self.device), lens - 1]
                logits = F.linear(h.float(), self.head.weight[answers].float())
                out.append(logits[:, 0] - logits[:, 1])
            else:
                h = self.net.base_model(
                    input_ids=ids[:, :-1], use_cache=False
                ).last_hidden_state
                h = h[:, skip - 1 :].reshape(-1, h.shape[-1])
                target = ids[:, skip:].reshape(-1)
                # Score every token of each sentence including the first. Cap
                # the full-vocabulary logits tensor independently of batch size.
                loss = []
                for x, y in zip(h.split(512), target.split(512)):
                    raw = F.linear(x, self.head.weight, self.head.bias)
                    loss.append(F.cross_entropy(raw.float(), y, reduction="none"))
                scores = -torch.cat(loss).reshape(len(ids), -1)
                mask = (
                    torch.arange(skip, n, device=self.device)[None, :] < lens[:, None]
                )
                out.append((scores * mask).double().sum(1))
        out = torch.cat(out)
        assert torch.isfinite(out).all(), self.key
        return out.tolist()

    def wiki(self, case):
        idx, doc, sents = case
        prefix = self.encode("\n\n")
        ids = [self.encode(" " + s) for s in sents]
        perms = orders(len(ids))
        seqs = [prefix + sum((ids[i] for i in p), []) for p in perms]
        assert len(set(len(s) for s in seqs[: math.factorial(len(ids))])) == 1
        ll = self.score(seqs, skip=len(prefix))
        return [
            dict(
                row=idx,
                article=doc,
                order="".join(map(str, p)),
                tokens=len(s) - len(prefix),
                score=y,
            )
            for p, s, y in zip(perms, seqs, ll)
        ]

    def sst(self, case):
        idx, query, gold, examples = case
        opts = [self.encode(" " + s) for s in "AB"]
        assert all(len(v) == 1 for v in opts)
        prefix = self.encode(
            "Classify the sentiment of each movie review. Infer the meaning of A and B from the examples.\n\n"
        )
        suffix = self.encode("Review: " + query + "\nLabel:")
        seqs = []
        rows = []
        for pos in [0, 1]:
            items = [
                self.encode(
                    "Review: " + s + "\nLabel: " + "AB"[pos if y else 1 - pos] + "\n\n"
                )
                for _, s, y in examples
            ]
            for p in orders(4):
                seqs.append(prefix + sum((items[i] for i in p), []) + suffix)
                rows.append(
                    dict(
                        row=idx,
                        gold=gold,
                        positive="AB"[pos],
                        demos=" ".join(str(j) for j, _, _ in examples),
                        labels="".join(str(y) for _, _, y in examples),
                        order="".join(map(str, p)),
                        tokens=len(seqs[-1]),
                    )
                )
        scores = self.score(seqs, answers=[a[0] for a in opts])
        for r, z in zip(rows, scores):
            r["logit_a_minus_b"] = z
        return rows


def run(net, key, panel, cases, limit):
    path = OUT / f"{key}-{panel}.csv"
    tmp = path.with_suffix(".partial")
    if limit:
        cases = cases[:limit]
        tmp = OUT / f"{key}-{panel}.smoke"
    t = time.time()
    begin = net.tokens
    with tmp.open("w", newline="") as f:
        for j, c in enumerate(cases):
            rows = net.sst(c) if panel == "sst" else net.wiki(c)
            if not j:
                wr = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                wr.writeheader()
            wr.writerows(rows)
            if j % 16 == 0 or j + 1 == len(cases):
                f.flush()
                print(
                    key,
                    panel,
                    j + 1,
                    len(cases),
                    round(time.time() - t, 1),
                    round((net.tokens - begin) / (time.time() - t)),
                    "tokens/s",
                    flush=True,
                )
    if not limit:
        os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("--local")
    ap.add_argument(
        "--panels", nargs="+", default=["dev4", "test4", "sst", "test5", "acl4"]
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--budget", type=int, default=4096)
    args = ap.parse_args()
    torch.set_num_threads(2)
    net = Scorer(args.model, args.local, args.budget)
    panels = paragraphs()
    panels["sst"] = list(sentiment())
    if "acl4" in args.panels:
        panels["acl4"] = abstracts()
    OUT.mkdir(exist_ok=True)
    for key in args.panels:
        run(net, args.model, key, panels[key], args.limit)


if __name__ == "__main__":
    main()
