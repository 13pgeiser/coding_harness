# AGENTS.md

Minimal coding harness.

- The code lives in the `coding_harness` package.
- A Makefile manages the venv and launches the application:
  - `make run`: creates the venv if needed and starts the application
  - `make setup`: creates the venv if it does not exist
  - `make check`: installs the dev requirements (if needed), runs the linters
    (`ruff check`, `ruff format --check` and `ty check`) and runs the unit
    tests with a coverage report (`pytest` + `pytest-cov`, 100% coverage
    required; configured in `pytest.ini`)
  - `make mrproper`: removes the venv
- Extra CLI arguments can be passed via `ARGS`, e.g. `make run ARGS="--model my-model"`.

Runtime dependencies live in `requirements.txt`, development dependencies
(`pytest`, `pytest-cov`, `ruff`, `ty`) in `requirements-dev.txt`.

## Tests

Unit tests live in `tests/` and use `pytest`. They run with coverage
(`pytest-cov`, configured in `pytest.ini`) as part of `make check` and must
keep 100% coverage of the `coding_harness` package.

## Agent tools

The agent (see `coding_harness/main.py`) can use these tools:

- `run_shell`: Execute a shell command.
- `write_file`: Write or overwrite a file.
- `read_file`: Read a file, optionally only a line range (`start_line`/`end_line`, 1-based inclusive).
- `edit_file`: Replace an exact, unique string in a file (`old_str` -> `new_str`).
- `multi_edit`: Apply several exact-string replacements to one file atomically (all succeed or none are written).

Command line parameters (via `make run` / `python -m coding_harness`):

- `--base-url`: Base URL of the OpenAI-compatible proxy. Default: `http://localhost:9931/v1`
- `--model`: Model name to use. Default: `None`; if not given, the first model provided by the proxy is used.

Example:

```bash
make run ARGS="--model my-model"
make run ARGS="--base-url http://localhost:8080/v1"
```

When committing, add "Co-authored-by: <your name>"