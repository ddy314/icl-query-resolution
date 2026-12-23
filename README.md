# When Higher Resolution Hurts In-Context Prediction

**Signed Area and the Cost of Missing Order in Transformers**

Daoyu Dong · Research draft

[Two-column paper](artifacts/paper.pdf) · [ICLR format preview](artifacts/iclr-preview.pdf) · [中文导读](README.zh-CN.md) · [Reproduce the results](REPRODUCE.md)

The same sum can describe two turns in either order. The final orientation depends on which turn came first. Can a Transformer use examples to resolve this ambiguity, and will a more detailed query always help?

In this task every coarse query can be recovered exactly from its fine counterpart. An optimal predictor can discard extra information. In six paired training runs, the encoder with the finer query initially made larger errors in every pair.

![Two turn orders, the nested measurements, and held-out risk gaps](artifacts/overview.png)

## What changes the ranking?

At a fixed number of examples, we vary the number of cosine coefficients per axis. The loss is squared Frobenius error divided by three. The following risks come from a shared holdout of 16,384 episodes, averaged over six models.

| Query and prediction | Mean risk |
|---|---:|
| 16 coefficients | 0.15898 |
| 64 coefficients | 0.17285 |
| 64 coefficients plus a signed-area correction | 0.14270 |

The new frequencies trace small loops. Their orientation determines a signed area, and the coarse trajectory determines how to rotate that area into the output frame. We prove that this interaction accounts for the leading improvement available to an optimal predictor. A mixed-derivative bound limits access to it for smooth full attention with fixed architecture and uniformly bounded parameters.

The measured gap has two parts. In the initial models, 52% of the mean gap comes from the response to the added band. The rest is present even after averaging over those coefficients. The [risk decomposition](paper/figures/decomposition.tex) gives the individual training seeds.

After 9,600 more updates, three of the fine models win. We estimate how much of each model's response lies along the predicted area direction using outputs alone. On fresh paths, removing this single direction erases all three wins. Removing the rest of the alternating response preserves them. See the [per-seed results and standard errors](artifacts/tables/direction.csv).

This is a controlled rotation problem. The asymptotic result gives a sufficient condition for reversal. It does not determine a training step at which a particular network will overtake another. The analytic correction uses the known rotation law and additional computation.

## Inside the repository

* [Manuscript and proofs](paper/) include a quantitative bound on the part of the target innovation outside the alternating quadratic space. Both PDFs share the same source text.
* [Initial training and replication](attention/) include the model, synthetic generator, auxiliary diagnostics, recorded evaluations and 30 checkpoints.
* [Reversal study](reversal/) contains conditional sampling, correction, continuation, functional interventions and 36 additional checkpoints. Download the [interactive experiment panel](reversal/findings.html) and open it locally to switch between seeds and controls.
* [Data inventory](artifacts/inventory.csv), [file checksums](SHA256SUMS) and [analysis tables](artifacts/tables/) cover the archived run. Synthetic paths are regenerated from seeded scripts. The optional BROAD reconstruction comparison includes derived errors and [split metadata](motion/results/episodes.json). Raw recordings are available upstream.

## Quick start

With the [dependencies](requirements.txt) installed, run the following commands from the repository root.

```sh
sha256sum -c SHA256SUMS
make check
make verify
make paper
```

The first two commands need no GPU or neural network training. The [reproduction guide](REPRODUCE.md) maps the figures and numerical claims to data files and includes complete evaluation and training commands.

The primary PDF follows a custom two-column preprint layout. The companion uses the single-column ICLR 2027 style with a draft header. This repository contains a working manuscript.
