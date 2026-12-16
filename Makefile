VENV := venv
PYTHON := $(VENV)/bin/python

.PHONY: run setup check mrproper

run: setup
	$(PYTHON) -m coding_harness $(ARGS)

setup:
	@if [ ! -x $(PYTHON) ]; then \
		rm -rf $(VENV); \
		python3 -m venv $(VENV); \
		$(VENV)/bin/pip install -r requirements.txt; \
	fi

check: setup
	$(VENV)/bin/pip install -q -r requirements-dev.txt
	$(VENV)/bin/ruff check coding_harness tests
	$(VENV)/bin/ruff format --check coding_harness tests
	$(VENV)/bin/ty check --python $(VENV) coding_harness
	$(VENV)/bin/pytest

mrproper:
	rm -rf $(VENV)