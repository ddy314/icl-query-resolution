TORCH ?= python3
export OPENBLAS_NUM_THREADS=1
.PHONY: train replay sensor checks
train:
	$(TORCH) code/model.py
	$(TORCH) code/model.py --key nopos
	$(TORCH) code/adapt.py
	$(TORCH) code/confirm.py
replay:
	$(TORCH) code/evaluate.py
	$(TORCH) code/probe.py
	$(TORCH) code/shift.py
	$(TORCH) code/repair.py
	$(TORCH) code/joint.py
	$(TORCH) code/geometry.py
	$(TORCH) code/spectral.py
	$(TORCH) code/fisher.py
	$(TORCH) -c "import sys; sys.path.insert(0,'code'); from adapt import test; test((16,64))"
	$(TORCH) code/confirm.py --test
sensor:
	python3 code/broad.py
checks:
	python3 code/checks.py
	python3 code/compare.py
	python3 code/plots.py
	python3 code/display.py
