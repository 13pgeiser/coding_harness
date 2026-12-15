# Coding Harness

A minimal coding agent harness. It connects to an OpenAI-compatible proxy
and runs an autonomous software engineering agent that can inspect and modify
a codebase using a set of local tools: `run_shell` (shell commands, 240 s
timeout), `read_file` (with optional 1-based inclusive line ranges),
`write_file`, `edit_file` (unique, exact text replacement) and `multi_edit`
(several such replacements applied atomically to one file).

## Usage

```sh
make run            # set up dependencies, then implement task.md
make run ARGS="--prompt 'Fix the failing tests'"
make check          # lint, format-check, type-check and run the unit tests
```

`make run` creates the virtual environment (via `make setup`) and launches
the harness with `python -m coding_harness`.

## Command-line parameters

| Parameter    | Default                     | Description                                                                                     |
| ------------ | --------------------------- | ----------------------------------------------------------------------------------------------- |
| `--base-url` | `http://localhost:9931/v1`  | Base URL of the OpenAI-compatible proxy.                                                         |
| `--model`    | first model from the proxy  | Model name to use. If not given, the first model the proxy provides is used (falling back to `local`). |
| `--prompt`   | `Implement task.md.`        | Prompt describing the task. If not given, the agent is asked to implement `task.md`.             |

The prompt sent to the model always begins by identifying the agent (the
resolved model), its supported tools and the current directory, and instructs
the agent to read `AGENTS.md` if it exists; the task from `--prompt` (or the
default `task.md` task) follows.