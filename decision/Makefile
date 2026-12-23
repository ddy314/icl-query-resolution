PYTHON ?= python3
TORCH ?= $(PYTHON)
export OPENBLAS_NUM_THREADS=1
.PHONY: check replay
check:
	$(PYTHON) code/bank_stats.py
	$(PYTHON) code/cycles.py
	$(PYTHON) code/row_stats.py
replay:
	$(MAKE) -C ../language data TORCH="$(TORCH)"
	set -e; for m in qwen smol; do \
		$(TORCH) code/score_bank.py $$m dev acl wiki; \
		$(TORCH) code/score_bank.py $$m acl --sweep 86; \
		$(TORCH) code/rows.py $$m; \
	done
	$(MAKE) check
