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
  - `make release`: builds a single-file executable (`dist/coding_harness`)
    with PyInstaller
  - `make install`: depends on `release` and copies the executable to `~/bin`
  - `make mrproper`: removes the venv and the build artifacts
- Extra CLI arguments can be passed via `ARGS`, e.g. `make run ARGS="--model my-model"`.

Runtime dependencies live in `requirements.txt`, development dependencies
(`pytest`, `pytest-cov`, `ruff`, `ty`, `pyinstaller`) in
`requirements-dev.txt`.

## Prompt

The default prompt (system + user message) is assembled in `main.py`: it
introduces the model and the tools, tells the agent to read AGENTS.md, adds
"Implement TASK.md" only if TASK.md exists, and appends the user prompt from
`--prompt` / interactive input. It is only sent for the first agent run;
follow-up prompts continue the conversation.

## Terminal UI

The terminal UI is built with `rich` (see `coding_harness/ui.py`):

- Model completions are streamed: the reasoning is shown live in a yellow
  box with orange text (keeping only the latest lines that fit the terminal),
  the reply is shown in a violet box.
- Tool executions are shown in white boxes: shell `stdout` in green,
  `stderr` in red; `edit_file`/`multi_edit` show a diff (removed lines on
  red, added lines on green).
- A spinner counts the elapsed time while waiting for the model or a tool.
- On startup, if the agent detects it is **not** running inside a Docker
  container (`/.dockerenv` or a `docker`/`containerd`/`kubepods` marker in
  `/proc/self/cgroup`), a red warning banner is shown, since tool commands
  then execute directly on the host machine.
- The step header shows the context usage (`prompt_tokens` from the proxy)
  over the model's maximum context (`max_model_len` from the proxy).
- Tool output display is capped at `MAX_TOOL_LINES` (50) lines; hidden lines
  are reported. Set `MAX_TOOL_LINES = 0` to display everything.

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
- `--prompt`: Initial prompt for the agent. Default: `None`; if not given and
  stdin is a terminal, the agent asks for it (multi-line; an empty line
  finishes the input). With piped stdin, the piped text is used; if stdin is
  empty as well, `Implement TASK.md` is assumed when TASK.md exists.
- `--exit`: Exit when the model has finished the task. Default: `False`;
  without the switch the agent stays in an interactive loop and asks for a
  follow-up prompt. Follow-up inputs continue the same conversation (the
  default prompt is only sent once). Commands start with `/`; `/exit` leaves
  the loop. Ctrl-D / Ctrl-C also exit.

Example:

```bash
make run ARGS="--model my-model"
make run ARGS="--base-url http://localhost:8080/v1"
```

When committing, add "Co-authored-by: <your name>"