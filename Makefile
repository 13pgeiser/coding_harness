VENV := venv
PYTHON := $(VENV)/bin/python

.PHONY: run setup check release install mrproper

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

release: setup
	$(VENV)/bin/pip install -q -r requirements-dev.txt
	$(VENV)/bin/pyinstaller --onefile --clean --name coding_harness \
		--paths . coding_harness/__main__.py
	rm -rf build coding_harness.spec

install: release
	mkdir -p ~/bin
	cp dist/coding_harness ~/bin/

mrproper:
	rm -rf $(VENV) build dist coding_harness.spec
	rm -f .coding_harness_session.jsonl .coverage
	rm -rf .pytest_cache .ruff_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +
