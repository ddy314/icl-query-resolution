PYTHON ?= python3
TORCH ?= $(PYTHON)
export OPENBLAS_NUM_THREADS=1
.PHONY: check data replay replay-rotation replay-text smoke
check:
	$(PYTHON) code/stats.py
	$(PYTHON) code/gain_stats.py
	$(PYTHON) code/decision.py
	$(PYTHON) code/route_stats.py
	$(PYTHON) code/position_stats.py
	$(PYTHON) code/rotation_stats.py
	$(PYTHON) code/confirm_stats.py
	$(PYTHON) code/path_stats.py
	$(PYTHON) code/audit.py
data:
	$(MAKE) -C ../language data TORCH="$(TORCH)"
replay-rotation:
	$(TORCH) code/rotation.py
	$(TORCH) code/confirm.py
	$(TORCH) code/trace_path.py
replay-text: data
	set -e; for m in qwen smol; do \
		$(TORCH) code/inside.py $$m; \
		$(TORCH) code/gates.py $$m; \
		$(TORCH) code/routes.py $$m; \
		$(TORCH) code/routes.py $$m --template; \
		$(TORCH) code/prefix.py $$m; \
		$(TORCH) code/replay_checks.py $$m; \
	done
smoke: data
	set -e; for m in qwen smol; do $(TORCH) code/replay_checks.py $$m; done
replay: replay-rotation replay-text
	$(MAKE) check
