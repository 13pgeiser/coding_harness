# AGENTS.md

Minimal coding harness.

- The code lives in the `coding_harness` package
- `make run` sets up dependencies and launches it
   with `python -m coding_harness`.
- `make setup` creates the venv (if it does not exist) and installs
  requirements.
- The harness takes a `--prompt` parameter describing the task; if it is
  not given, the agent is asked to implement `task.md`. See README.md.
- `make check` sets up the dev dependencies (`requirements-dev.txt`) and
  runs the lint/format/type checks: `ruff check`, `ruff format --check`
  and `ty check`. Run it (and fix any warnings) before committing.
- The package contains the tools: run_shell, read_file, write_file,
  edit_file and multi_edit.
  - `read_file` accepts an optional `start_line`/`end_line` range
    (1-based, inclusive); when a range is given, each line is prefixed
    with its line number.
  - `edit_file` replaces a unique, exact text block in a file.
  - `multi_edit` applies several such replacements to one file
    atomically: the file is only written if all edits succeed.

When commiting yourself, add "Co-authored-by: Model: / Agent" with your identity.
