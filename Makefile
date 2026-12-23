# Stabilize PDF timestamps for this draft. Override on later releases.
export SOURCE_DATE_EPOCH ?= 1797984000
PYTHON ?= python3
TORCH ?= $(PYTHON)
LATEX = TEXINPUTS=./iclr: latexmk -pdf -halt-on-error -interaction=nonstopmode -outdir=.build
.PHONY: all check verify tables figures paper first-page replay train manifest
all: check paper
check:
	$(MAKE) -C attention checks
	$(MAKE) -C reversal checks
	$(PYTHON) scripts/check_release.py
	$(MAKE) -C language check
	$(MAKE) -C mechanism check
	$(MAKE) -C decision check
verify: check
	$(MAKE) -C reversal verify TORCH="$(TORCH)"
	$(TORCH) scripts/check_weights.py
	$(TORCH) scripts/check_curvature.py
tables:
	$(PYTHON) scripts/analyze.py
figures: tables
	$(PYTHON) scripts/figures.py
paper: figures
	cd paper && $(LATEX) paper.tex && $(LATEX) iclr-preview.tex
	cp paper/.build/paper.pdf paper/.build/iclr-preview.pdf artifacts/
first-page: paper
	pdftoppm -singlefile -f 1 -l 1 -r 145 -png artifacts/paper.pdf artifacts/first-page
	pdftoppm -singlefile -r 190 -png paper/figures/overview.pdf artifacts/overview
manifest:
	$(PYTHON) scripts/manifest.py
replay:
	$(MAKE) -C reversal replay TORCH="$(TORCH)"
train:
	$(MAKE) -C attention train TORCH="$(TORCH)"
	$(MAKE) -C reversal train TORCH="$(TORCH)"
