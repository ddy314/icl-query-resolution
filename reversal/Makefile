TORCH ?= python3
export OPENBLAS_NUM_THREADS = 1
.PHONY: checks train replay verify
train:
	$(TORCH) code/continue_train.py
replay:
	$(TORCH) code/split.py
	$(TORCH) code/sector.py
	$(TORCH) code/area.py
	$(TORCH) code/replicas.py
	$(TORCH) code/bands.py
	python3 code/predict.py --forecast
	$(TORCH) code/holdout.py
	python3 code/predict.py
	$(TORCH) code/continue_train.py --test
	$(TORCH) code/remove.py
	$(TORCH) code/remove.py --extra
	$(TORCH) code/matched.py
	$(TORCH) code/direction.py
checks:
	python3 code/checks.py
	python3 code/plots.py
	python3 code/display.py
verify:
	$(TORCH) code/numerics.py
