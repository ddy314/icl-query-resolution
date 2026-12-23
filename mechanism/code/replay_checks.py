"""Small, independent no-hook and isolation checks using the released weights."""

import argparse
import csv

import numpy as np
import torch
from fresh import fresh
from gates import apply, directions
from inside import ARMS, OUT, Orbit, Scorer, cases


@torch.inference_mode()
def validate(name, local):
    torch.set_num_threads(2)
    net = Scorer(name, local, 4096)
    with np.load(OUT / f"{name}-derivatives.npz") as data:
        gains = directions(data["scores"], data["derivatives"])
    errors = []
    for panel in ["acl", "wiki"]:
        orbit = Orbit(net, cases(panel)[0][2])
        with (OUT / f"{name}-{panel}-scores.csv").open() as stream:
            reference = np.array(
                [
                    [float(r[k]) for k in ("within", "full")]
                    for r in csv.DictReader(stream)
                ][:6]
            )
        h = net.net.base_model(
            input_ids=orbit.seq.repeat(len(ARMS), 1), use_cache=False
        ).last_hidden_state
        actual = orbit.score(h)[0].cpu().numpy()
        err = abs(actual - reference).max()
        errors.append(err)
        assert err < 1e-5
        # Keep order 0 intact and overwrite every other batch neighbor with an unrelated order.
        obj = Orbit(net, fresh(panel)[0][2])
        scored = apply(obj, gains)[:, 0]
        obj.seq[1:] = obj.seq[4].clone()
        one = apply(obj, gains)[:, 0]
        errors.append(float(abs(one - scored).max()))
        torch.testing.assert_close(one, scored, atol=1e-5, rtol=0)
    print(name, "maximum no-hook / independent-prompt differences:", errors)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["qwen", "smol"])
    ap.add_argument("--local")
    args = ap.parse_args()
    validate(args.model, args.local)
