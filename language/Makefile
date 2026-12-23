PYTHON ?= python3
TORCH ?= $(PYTHON)
export OPENBLAS_NUM_THREADS=1
export SOURCE_DATE_EPOCH ?= 1797984000
.PHONY: all sources data replay check note
all: note
data:
	$(TORCH) code/download.py
sources: data
	$(TORCH) code/check_sources.py
replay: data
	for model in pythia qwen smol; do $(TORCH) code/score.py $$model && $(TORCH) code/gap.py $$model || exit 1; done
	for model in qwen smol; do $(TORCH) code/holdout.py $$model && $(TORCH) code/long_score.py $$model || exit 1; done
check:
	$(PYTHON) code/analyze.py
	$(PYTHON) code/extra.py
	$(PYTHON) code/pair_rank.py
	$(PYTHON) code/long_stats.py
	$(PYTHON) code/completions.py
	$(PYTHON) code/four_pass.py
	$(PYTHON) code/sentiment.py
	$(PYTHON) code/gap_stats.py
	$(PYTHON) code/heldout_stats.py
	$(PYTHON) code/audit.py
note: check
	$(PYTHON) code/report.py
	cd note && latexmk -interaction=nonstopmode -halt-on-error -pdf -outdir=.build language.tex
	cp note/.build/language.pdf language.pdf
