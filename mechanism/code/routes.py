"""Factor the attention output by signed variation in weights and values."""

import argparse
import csv
import time
from types import MethodType

import torch
from inside import OUT, PERM, Orbit, Scorer, cases
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

ARMS = ["clean", "routing", "value", "interaction", "attn"]
TEMPLATE = ["clean", "routing", "template", "dynamic", "matched"]


def split(p, v, s):
    # [arm, permutation, head, query/key token, coordinate]
    def signed(t):
        return (t * s).mean(1)

    mp = p.mean(1)
    mv = v.mean(1)
    y = p @ v
    total = signed(y)
    routing = signed(p) @ mv
    value = mp @ signed(v)
    mixed = signed((p - mp[:, None]) @ (v - mv[:, None]))
    return y, total, routing, value, mixed


@torch.inference_mode()
def run(batch, template=False):
    t = batch.t
    records = []
    sign = batch.sign[None, :, None, :, :]
    mask = torch.ones(t, t, dtype=torch.bool, device=batch.dev).triu(diagonal=1)
    idx = batch.align[None, :, None, :, None]
    col = batch.align[None, :, None, None, :]
    back = batch.scramble[None, :, None, :, None]

    def forward(
        module,
        hidden_states,
        position_embeddings,
        attention_mask=None,
        past_key_values=None,
        **kwargs,
    ):
        assert past_key_values is None and not getattr(module, "sliding_window", None)
        shape = (len(ARMS) * 6, t, -1, module.head_dim)

        def heads(proj):
            return proj(hidden_states).view(shape).transpose(1, 2)

        q, k = apply_rotary_pos_emb(
            heads(module.q_proj), heads(module.k_proj), *position_embeddings
        )
        k = repeat_kv(k, module.num_key_value_groups)
        v = repeat_kv(heads(module.v_proj), module.num_key_value_groups)
        # No pads. The causal mask is applied in native order before alignment.
        weights = (q.float() @ k.float().transpose(-1, -2)) * module.scaling
        weights.masked_fill_(mask, -torch.inf)
        weights = torch.softmax(weights, dim=-1)

        def align(u):
            b = u.reshape(len(ARMS), 6, *u.shape[1:])
            return b.gather(3, idx.expand_as(b))

        p = align(weights)
        p = p.gather(4, col.expand_as(p))
        v = align(v.float())
        if template:
            # Average in the native sequence coordinates, preserving mask and row sums.
            local = weights.reshape(len(ARMS), 6, *weights.shape[1:])
            fixed = align(local.mean(1, keepdim=True).expand_as(local).flatten(0, 1))
            fixed = fixed.gather(4, col.expand_as(fixed))
            y = p @ v

            def routing_term(w):
                return (sign * w).mean(1) @ v.mean(1)

            routing = routing_term(p)
            static = routing_term(fixed)
            dynamic = routing_term(p - fixed)
            err = (routing - static - dynamic).abs().max()
            total, r, d = [z[0].flatten() for z in (routing, static, dynamic)]
            records.append(
                torch.stack([err, total @ total, r @ r, d @ d, r @ total, d @ total])
            )
            x1, x2 = dynamic[4].chunk(2, dim=-1)
            rotated = torch.cat([-x2, x1], dim=-1)
            edit = torch.stack(
                [
                    torch.zeros_like(routing[0]),
                    routing[1],
                    static[2],
                    dynamic[3],
                    rotated,
                ]
            )
        else:
            y, total, routing, value, mixed = split(p, v, sign)
            err = (total - routing - value - mixed).abs().max()
            terms = [m[0].flatten() for m in (total, routing, value, mixed)]
            records.append(
                torch.stack(
                    [err] + [x @ x for x in terms] + [x @ terms[0] for x in terms[1:]]
                )
            )
            edit = torch.stack(
                [torch.zeros_like(total[0]), routing[1], value[2], mixed[3], total[4]]
            )
        y = y - sign * edit[:, None]
        y = y.gather(3, back.expand_as(y)).transpose(2, 3).reshape(len(ARMS) * 6, t, -1)
        return module.o_proj(y.to(hidden_states.dtype)), None

    old = []
    for layer in batch.layers:
        mod = layer.self_attn
        old.append(mod.forward)
        mod.forward = MethodType(forward, mod)
    try:
        h = batch.net.net.base_model(
            input_ids=batch.seq.repeat(len(ARMS), 1), use_cache=False
        ).last_hidden_state
        out = batch.score(h)
        data = torch.stack(records)
        assert torch.isfinite(out).all() and torch.isfinite(data).all()
        assert float(data[:, 0].max()) < 0.001
        return out.cpu(), data.cpu()
    finally:
        for layer, orig in zip(batch.layers, old):
            layer.self_attn.forward = orig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["qwen", "smol"])
    ap.add_argument("--local")
    ap.add_argument("--template", action="store_true")
    args = ap.parse_args()
    arms = TEMPLATE if args.template else ARMS
    dataset = "template" if args.template else "route"
    torch.set_num_threads(2)
    net = Scorer(args.model, args.local, 4096)
    paths = [
        OUT / f"{args.model}-{dataset}-{kind}.csv" for kind in ("scores", "states")
    ]
    tmp = [x.with_suffix(".partial") for x in paths]
    t = time.monotonic()
    with tmp[0].open("w", newline="") as a, tmp[1].open("w", newline="") as b:
        scores = csv.writer(a, lineterminator="\n")
        states = csv.writer(b, lineterminator="\n")
        scores.writerow(["row", "article", "tokens", "arm", "order", "within", "full"])
        if args.template:
            states.writerow(
                [
                    "row",
                    "article",
                    "layer",
                    "err",
                    "total",
                    "template",
                    "dynamic",
                    "template_dot",
                    "dynamic_dot",
                ]
            )
        else:
            states.writerow(
                [
                    "row",
                    "article",
                    "layer",
                    "err",
                    "total",
                    "routing",
                    "value",
                    "mixed",
                    "r_dot",
                    "v_dot",
                    "m_dot",
                ]
            )
        for j, (idx, doc, sents) in enumerate(cases("acl")[:64]):
            obj = Orbit(net, sents)
            out, data = run(obj, args.template)
            for arm, values in zip(arms, out.tolist()):
                for order, pair in zip(PERM, values):
                    scores.writerow(
                        [
                            idx,
                            doc,
                            obj.t - obj.start,
                            arm,
                            "".join(map(str, order)),
                            *pair,
                        ]
                    )
            for layer, values in enumerate(data.tolist(), 1):
                states.writerow([idx, doc, layer, *values])
            if j == 0 or j % 8 == 7:
                a.flush()
                b.flush()
                print(
                    args.model,
                    j + 1,
                    round(time.monotonic() - t, 1),
                    torch.cuda.max_memory_allocated() // 10**6,
                    flush=True,
                )
    for src, dst in zip(tmp, paths):
        src.replace(dst)


if __name__ == "__main__":
    main()
