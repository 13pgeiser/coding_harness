# AGENTS.md

Minimal coding harness.

- The code lives in the `coding_harness` package.
- A Makefile manages the venv and launches the application:
  - `make run`: creates the venv if needed and starts the application
  - `make setup`: creates the venv if it does not exist
  - `make check`: installs the dev requirements (if needed) and runs the linters: `ruff check`, `ruff format --check` and `ty check`
  - `make mrproper`: removes the venv
- Extra CLI arguments can be passed via `ARGS`, e.g. `make run ARGS="--model my-model"`.

Runtime dependencies live in `requirements.txt`, development dependencies (`ruff`, `ty`) in `requirements-dev.txt`.

Command line parameters (via `make run` / `python -m coding_harness`):

- `--base-url`: Base URL of the OpenAI-compatible proxy. Default: `http://localhost:9931/v1`
- `--model`: Model name to use. Default: `None`; if not given, the first model provided by the proxy is used.

Example:

```bash
make run ARGS="--model my-model"
make run ARGS="--base-url http://localhost:8080/v1"
```

When committing, add "Co-authored-by: <your name>"