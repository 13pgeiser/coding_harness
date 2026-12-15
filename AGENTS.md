# AGENTS.md

Minimal coding harness.

- The code lives in the `coding_harness` package; `make run` sets up
  dependencies and launches it with `python -m coding_harness`.
- `make setup` creates the venv (if it does not exist) and installs
  requirements.
- `make check` sets up the dev dependencies (`requirements-dev.txt`) and
  runs the lint/format/type checks: `ruff check`, `ruff format --check`
  and `ty check`. Run it (and fix any warnings) before committing.
- The package contains the tools: run_shell, read_file, write_file.

When commiting yourself, add "Co-authored-by: Model: / Agent"
with your identity.