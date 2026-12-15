PYTHON ?= python3
VENV := venv
VENV_PY := $(VENV)/bin/python

.PHONY: setup run

# Create the venv (if it does not exist) and install dependencies.
setup:
	@if [ ! -x ./$(VENV_PY) ]; then \
		rm -rf $(VENV); \
		$(PYTHON) -m venv $(VENV); \
	fi
	./$(VENV_PY) -m pip install --quiet -r requirements.txt

# Set up dependencies, then start the application.
run: setup
	./$(VENV_PY) -m coding_harness $(ARGS)