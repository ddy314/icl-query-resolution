# When Does Order Change a Transformer’s Decision?

Daoyu Dong · Research draft

[Two-column paper](artifacts/paper.pdf) · [Same text in the ICLR template](artifacts/iclr-preview.pdf) · [中文导读](README.zh-CN.md) · [Reproduction guide](REPRODUCE.md)

A paragraph starts with one sentence. Which order of the next three sentences has the highest likelihood? Both frozen language models benefit from seeing the opening. Put a shuffled copy of the continuation above it, and they almost always choose the order they just saw.

![A triangle traced from three starting points, the attention cut, and the measured change in WikiText recovery](artifacts/overview.png)

On 86 ACL short-paper abstracts Qwen2.5-1.5B and SmolLM2-1.7B each recover 15 continuations. Keeping every token and cutting direct attention from prediction positions to the shuffled copy raises both counts to 77. Across all six displays per paper, the corresponding accuracies rise from 16.9% to 90.7% and from 17.4% to 89.9%.

## What changed?

A signed area records direction around a loop. It assigns the same score to ABC, BCA and CAB. We prove that an arbitrary area correction can make an order win exactly when it already leads its cyclic shifts. We also give the minimum squared change needed within the cycle to overcome this limit. For each model, 42 newly correct decisions on the original short-paper panel require such a change.

In contextual rotation prediction, small loops in the newly visible frequency band carry the leading gain from finer measurements. An analytic area correction reverses all six initial losses. Three fine encoders eventually win through training alone. Removing the alternating component after the third block erases all three wins on fresh paths. Matched orthogonal edits preserve them.

## Reproduce the study

- [Decision theory tests](decision/README.md) include the attention masks, row controls, the six-display sweep, per-case decisions and the exact cyclic bound.
- [Inside the networks](mechanism/README.md) covers hidden-state interventions, head decompositions and key/value substitutions.
- [Language results](language/README.md) include complete permutation scores, pair transfer, four-of-eight decisions and a sentiment control.
- [Rotation experiments](reversal/) and [training](attention/) provide 66 model checkpoints, numerical integration checks and batch-level measurements.
- [The paper source](paper/body.tex) drives both layouts. [Inventory](artifacts/inventory.csv) and [checksums](SHA256SUMS) cover the weights, numerical results and PDFs.

After installing the [analysis dependencies](requirements.txt), run the following from the repository root. Rebuilding statistics from archived scores needs no pretrained language model.

```sh
sha256sum -c SHA256SUMS
make check
make verify
make first-page
```
