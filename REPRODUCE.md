# Reproducing the experiments

## Three levels of verification

The main results use synthetic episodes generated online. The stored data are batch summaries, calibration tables, loss traces and trained state dictionaries. Each experiment fixes a stream in its script. A row usually aggregates 64 episodes. The six models evaluated on a batch share the paths. Do not treat those rows as independent draws.

For a single Python environment install the numerical, plotting and PyTorch dependencies from [requirements.txt](requirements.txt). CPU inference is supported. For GPU training use a PyTorch build compatible with the local driver. The archived checkpoints can be evaluated without repeating training.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
make check
make verify
make first-page
```

* `make check` validates the archived CSVs, regenerates the study summaries, figures and local HTML panels, checks the paired training traces and recomputes the statistical analyses. It uses NumPy, pandas, SciPy and Matplotlib.
* `make verify` adds double-precision quadrature, sign-and-swap tests, and a strict CPU load and forward pass for every checkpoint. It also computes slot and coefficient Hessians independently on a trained network, checking diagonal cancellation and the projected trace in Theorem 2. Set `TORCH=/path/to/python` to use a separate PyTorch environment with NumPy and SciPy.
* `make paper` regenerates vector figures, table rows and both PDFs. It needs latexmk, pdfLaTeX, BibTeX and a TeX Live installation with Libertine, Times, microtype, caption, titlesec, flushend, xurl, mathtools, booktabs, fancyhdr and eso-pic. `make first-page` also uses Poppler. The two TeX entry points include a single [body](paper/body.tex).
* `sha256sum -c SHA256SUMS` verifies the distributed weights, recorded results and PDFs before local regeneration. PDF metadata and floating-point output may change across builds.

The local checks used Python 3.14 with NumPy 2.5, pandas 2.3, SciPy 1.18 and Matplotlib 3.11 for analysis, Python 3.12 with PyTorch 2.14 and CUDA 13.0 for inference, and TeX Live 2026. The two Python environments can be combined.

## Replay or train

Use a separate checkout when preserving the published results. These targets write to the result and weight paths they regenerate.

```sh
make replay
make verify
make paper
```

The replay target evaluates the reversal study from the stored checkpoints. For a fresh training run, use `make train` first. It runs the base curriculum, adaptation, three additional seeds and continuation. The separate `make -C attention replay` target regenerates earlier diagnostic experiments. GPU training uses CUDA graphs and bfloat16 autocast. CPU and GPU random streams differ. Report the backend and compare estimates with their sampling variation when changing hardware.

## Map from claims to data

All paths in this table are under [reversal](reversal/). The relevant code is in [code](reversal/code/), the tables are in [results](reversal/results/). Where a seed file is indicated, there is one file for each of 61, 103, 251, 419, 701 and 953.

| Measurement | Generator | Output | Sampling unit |
|---|---|---|---|
| Initial gap, target innovation, frequency sweep | replicas.py | pair.csv, target.csv, sweep.csv | 128 × 64 at the main setting, 64 × 64 per sweep point |
| Prefix and zeroing controls | bands.py, split.py | bands.csv, split.csv | 256 × 64 and 128 × 64 |
| Network symmetry energies | sector.py | sector.csv | 128 × 64 |
| Correction controls | area.py | area.csv | 128 × 64 |
| Forecast and final initial-model holdout | predict.py, holdout.py | forecast.csv, holdout.csv, prediction_check.csv | 128 × 128 shared by all strengths |
| Continuation | continue_train.py | longSEED.csv, curveSEED_M.json | 64 × 64 shared by all stages, plus training traces |
| Full removal | remove.py | remove.csv, ablate.csv | 64 × 64 pilot and 256 × 64 with controls |
| Matched size and context exchange | matched.py | matched.csv | 128 × 64 per path length |
| Single fitted direction | direction.py | direction_fit.csv, direction.csv | Calibration from longSEED.csv, then 256 × 64 fresh episodes |

A gap is fine risk minus coarse risk. The risk is squared Frobenius error divided by three. In pair.csv, low is the shared-input discrepancy, high is the incremental penalty, V is response energy and capital C is its target covariance. Lowercase v and c describe the analytic correction and J is its overlap with the fine predictor. In sector.csv and target.csv the suffix axial means the full alternating projection. In matched.csv, alt, odd and sym are absolute risks after matched edits. In direction.csv, no_area, no_rest, no_both and transfer are gaps relative to the unchanged coarse prediction. Energy shares are ratios of averages.

[attention](attention/) contains the base model, the Gaussian generator, measurement operators, earlier exploration and replication, including auxiliary sensor reconstruction results. [Protocols](attention/protocol.md) and the [follow-up protocol](reversal/protocol.md) record which tests followed earlier observations. The main study uses no external sensor data.

## Optional sensor comparison

The archived [window metadata](motion/results/episodes.json) give file hashes and split assignments. The study includes derived reconstruction errors for 222 windows. The raw BROAD recordings remain with [the upstream data project](https://github.com/dlaidig/broad/tree/7e2f8189bb4a3ac91eae32c69b6bc87f08a6e2ad). Run the following commands for a separate reconstruction check.

```sh
python3 motion/code/data.py
make -C attention sensor
```

The preparation script fetches the pinned revision into a dedicated cache under `tmp/rotation`. Set `BROAD_CACHE` to change that location. The sensor comparison evaluates path reconstruction. It does not measure in-context learning on human participants.

## Layout provenance

The main preprint uses a custom two-column article layout. The [ICLR 2027 template archive](https://media.iclr.cc/Conferences/ICLR2027/iclr-2027-style-files.zip) supplies the two original style files under [paper/iclr](paper/iclr/). The preview uses the named-author mode and replaces the publication header with a research draft label in its own entry point. Neither PDF records a submission or acceptance.
