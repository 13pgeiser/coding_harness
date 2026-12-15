PYTHON ?= python3
VENV := venv
VENV_PY := $(VENV)/bin/python
EXE := dist/coding-harness

.PHONY: setup setup-dev run check release install mrproper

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

# Build the single-file executable with pyinstaller.
release: setup-dev
	./$(VENV_PY) -m PyInstaller --onefile --clean --noconfirm \
		--name coding-harness --collect-all tiktoken \
		coding_harness/__main__.py
	@echo "Built $(EXE)"

# Build the executable (see release), then install it in ~/bin.
install: release
	mkdir -p ~/bin
	cp $(EXE) ~/bin/coding-harness
	@echo "Installed ~/bin/coding-harness"

# Remove everything that was created: the venv, caches and other
# generated artifacts. Leaves only the files tracked by git.
mrproper:
	rm -rf $(VENV) .pytest_cache .ruff_cache .mypy_cache .coverage \
		build dist htmlcov *.egg-info coding-harness.spec
	find . -path ./.git -prune -o -type d -name '__pycache__' -print0 \
		| xargs -0 rm -rf
	find . -path ./.git -prune -o -type f \( -name '*.pyc' -o -name '*.pyo' \) -print0 \
		| xargs -0 rm -f
