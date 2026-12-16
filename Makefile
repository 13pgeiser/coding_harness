VENV := venv
PYTHON := $(VENV)/bin/python

.PHONY: run setup mrproper

run: setup
	$(PYTHON) -m coding_harness $(ARGS)

setup:
	@if [ ! -x $(PYTHON) ]; then \
		rm -rf $(VENV); \
		python3 -m venv $(VENV); \
		$(VENV)/bin/pip install -r requirements.txt; \
	fi

mrproper:
	rm -rf $(VENV)