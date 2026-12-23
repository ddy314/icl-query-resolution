"""Third-sentence intervention. Each edit uses two causal prefix evaluations."""

import argparse
import csv
import time

import torch
from fresh import novel
from inside import OUT, PAIR, PERM, Orbit, Scorer, quarter_turn

NAMES = ["clean", "up", "down", "random_up", "random_down"]


def helpers(obj):
    inputs = [obj.prefix + obj.blocks[i] + obj.blocks[j] for i, j in PAIR]
    width = max(map(len, inputs))
    seq = obj.tensor([v + [0] * (width - len(v)) for v in inputs])
    store = []

    def capture(mod, args, y):
        store.append(y)

    # Only the first half of the pair model is needed.
    class Stop(Exception):
        pass

    def end(mod, args, y):
        capture(mod, args, y)
        raise Stop

    hook = obj.layers[obj.n // 2 - 1].register_forward_hook(end)
    try:
        obj.net.net.base_model(input_ids=seq, use_cache=False)
    except Stop:
        pass
    finally:
        hook.remove()
    out = store[0]

    def last(i, k):
        index = PAIR.index((i, k))
        return out[index, obj.start + len(obj.blocks[i]) : len(inputs[index])].float()

    delta = out.new_zeros((6, obj.t, out.shape[-1]), dtype=torch.float32)
    for b, (i, j, k) in enumerate(PERM):
        # Neither the opposite three-sentence run nor a future token enters this patch.
        delta[b, -len(obj.blocks[k]) :] = (last(j, k) - last(i, k)) / 3
    return delta


@torch.inference_mode()
def intervene(obj, check=False):
    patch = helpers(obj)
    if check:
        # The mathematical projection equivalence is tested only as a diagnostic.
        expected = obj.broadcast(obj.pair_patch())
        for b, (_, _, k) in enumerate(PERM):
            n = len(obj.blocks[k])
            assert patch[b, :-n].abs().max() == 0
            assert torch.allclose(patch[b, -n:], expected[b, -n:], atol=1e-6)
    control = quarter_turn(patch)

    def edit(mod, args, y):
        states = y.view(len(NAMES), 6, obj.t, -1)
        for row, delta in zip(states[1:], [patch, -patch, control, -control]):
            row.copy_(row.float() + delta)

    hook = obj.layers[obj.n // 2 - 1].register_forward_hook(edit)
    try:
        h = obj.net.net.base_model(
            input_ids=obj.seq.repeat(len(NAMES), 1), use_cache=False
        ).last_hidden_state
        a = h.view(len(NAMES), 6, obj.t, -1)
        for b, (_, _, k) in enumerate(PERM):
            before = a[:, b, : -len(obj.blocks[k])]
            assert torch.equal(before, before[:1].expand_as(before))
        scores = obj.score(h)
        assert torch.isfinite(scores).all()
        return scores.cpu()
    finally:
        hook.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["qwen", "smol"])
    ap.add_argument("--local")
    args = ap.parse_args()
    torch.set_num_threads(2)
    net = Scorer(args.model, args.local, 4096)
    path = OUT / f"{args.model}-prefix.csv"
    tmp = path.with_suffix(".partial")
    t = time.monotonic()
    with tmp.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["row", "article", "tokens", "arm", "order", "within", "full"])
        for j, (idx, doc, sents) in enumerate(novel(128, 256)):
            obj = Orbit(net, sents)
            score = intervene(obj, check=(j == 0))
            for arm, rows in zip(NAMES, score.tolist()):
                for order, v in zip(PERM, rows):
                    writer.writerow(
                        [idx, doc, obj.t - obj.start, arm, "".join(map(str, order)), *v]
                    )
            if j == 0 or j % 16 == 15:
                f.flush()
                print(args.model, j + 1, round(time.monotonic() - t, 1), flush=True)
    tmp.replace(path)


if __name__ == "__main__":
    main()
