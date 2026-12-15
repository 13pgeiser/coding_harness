PYTHON ?= python3
VENV := venv
VENV_PY := $(VENV)/bin/python

.PHONY: setup setup-dev run check mrproper

# Create the venv (if it does not exist) and install dependencies.
setup:
	@if [ ! -x ./$(VENV_PY) ]; then \
		rm -rf $(VENV); \
		$(PYTHON) -m venv $(VENV); \
	fi
	./$(VENV_PY) -m pip install --quiet -r requirements.txt

# Install the development dependencies (linters, type checker) as well.
setup-dev: setup
	./$(VENV_PY) -m pip install --quiet -r requirements-dev.txt

# Set up dependencies, then start the application.
run: setup
	./$(VENV_PY) -m coding_harness $(ARGS)

# Set up dev dependencies, then lint, format-check, type-check and test the code.
check: setup-dev
	./$(VENV_PY) -m ruff check .
	./$(VENV_PY) -m ruff format --check .
	./$(VENV_PY) -m ty check --python ./$(VENV)
	./$(VENV_PY) -m pytest tests

# Remove everything that was created: the venv, caches and other
# generated artifacts. Leaves only the files tracked by git.
mrproper:
	rm -rf $(VENV) .pytest_cache .ruff_cache .mypy_cache .coverage \
		build dist htmlcov *.egg-info
	find . -path ./.git -prune -o -type d -name '__pycache__' -print0 \
		| xargs -0 rm -rf
	find . -path ./.git -prune -o -type f \( -name '*.pyc' -o -name '*.pyo' \) -print0 \
		| xargs -0 rm -f
