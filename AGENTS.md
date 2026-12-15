# AGENTS.md

Minimal coding harness.

- The code lives in the `coding_harness` package
- `make run` sets up dependencies and launches it
   with `python -m coding_harness`.
- `make setup` creates the venv (if it does not exist) and installs
  requirements.
- The harness takes a `--prompt` parameter describing the task; with
  `--prompt` the run is non-interactive (execute the task and exit).
  Without it, `task.md` provides the task and the run is likewise
  non-interactive ("Implement task.md.", execute and exit); if there is no
  `task.md` the run is fully interactive. See README.md.
- In interactive mode the loop waits for user input between steps:
  `/compact` compacts, `/quit` and `/exit` (and EOF) end the run, and any
  other text is a follow-up instruction appended to the conversation.
- Context compaction keeps the conversation within the context limit:
  - The effective maximum context length is
    `min(--max-context-length, the proxy's max_model_len)`; if neither is
    available the limit is unknown and compaction is skipped.
  - Server-side compaction (the Responses API with `context_management`)
    runs once the context usage reaches `COMPACT_THRESHOLD_FRACTION`
    (80 %) of the limit; the history is then pruned to the most recent
    `compaction` item (`prune_before_compaction`). If the proxy does not
    support it, the agent falls back to a local summary-based compaction.
  - The `/compact` command (typed on stdin between steps) triggers a
    manual compaction; `/quit` ends the run.
- There is no step limit. Instead:
  - Each step (one model request plus its tool executions) must finish
    within a step timeout, configurable with `--step-timeout`
    (default 1800 s; `0` disables the timeout).
  - A model request identical to one of the last ten requests, or a model
    output identical to one of the last ten outputs, is refused with a
    clear message, to avoid endless loops.
- Robustness:
  - Ctrl-C ends the run cleanly (no traceback); any `run_shell` child
    process tree is killed either way.
  - Transient model-request failures (connection drops, timeouts, 5xx)
    are retried (`MODEL_REQUEST_RETRIES`, default 2) before the run gives
    up; other API errors fail immediately.
  - Invalid tool-call arguments (bad JSON) are fed back to the model as
    an error message instead of crashing the run.
  - `run_shell` kills the whole process tree on timeout (see the tools
    section below).
  - `write_file`, `edit_file` and `multi_edit` write files atomically
    (temporary file plus rename), so an interrupted write can never leave
    a half-written file behind.
  - `read_file` reads files leniently (undecodable bytes become U+FFFD)
    and truncates files over `MAX_FILE_READ_CHARS` characters.
- `make mrproper` removes everything that was created (the venv,
  `__pycache__` directories, `.pytest_cache`, `.ruff_cache`, …), leaving
  only the files tracked by git.
- `make release` builds a single-file executable with pyinstaller (a dev
  dependency, in `requirements-dev.txt`); the binary is `dist/coding-harness`.
- `make install` depends on `release` and copies the executable to `~/bin`.
- `make check` sets up the dev dependencies (`requirements-dev.txt`) and
  runs the lint/format/type checks and the unit tests: `ruff check`,
  `ruff format --check`, `ty check` and `pytest tests`. Run it (and fix
  any warnings) before committing.
- The unit tests live in `tests/` (pytest); they cover the tool
  implementations, the CLI prompt/argument handling and the agent's
  helper/rendering functions (using fake clients, no model needed).
- The terminal UI uses the `rich` library:
  - Tool executions are shown in a white box: stdout in green, stderr in
    red, capped to a maximum of `MAX_TOOL_LINES` lines (a message reports
    how many lines are hidden). `MAX_TOOL_LINES` also applies to the plain
    tool results (e.g. `read_file`); setting it to `None` or `0` shows all
    lines.
  - `edit_file` and `multi_edit` report their change as a small diff
    (`-`/`+` lines with a bit of context), with removed lines on a red
    background and added lines on a green background.
  - The model's reasoning is streamed live into an orange box while it
    thinks. Only the most recent `REASONING_MAX_CHARS` characters are kept
    (the rest scrolls away), so long reasoning keeps flowing instead of
    overflowing the terminal window.
  - A spinner (`Waiting for model …`) is shown while waiting for the
    model's response; it gives way to the reasoning box as soon as
    reasoning tokens arrive. Next to it, the time elapsed since the step
    started and a countdown of the step timeout tick along (refreshed
    every `SPINNER_TICK_INTERVAL` seconds).
  - Each step is labelled `[Step N]` together with the model name, the
    time left of the current step's timeout, and the current context
    usage against the maximum context limit (read from the proxy's
    OpenAI-compatible `/models` API, `max_model_len` field). The step
    counter increases with every model request.
- The package contains the tools: run_shell, read_file, write_file,
  edit_file and multi_edit. Every tool result fed back to the model is
  capped to `TOOL_OUTPUT_MAX_TOKEN` tokens (16384; see
  `coding_harness.tokens`, which integrates tiktoken).
  - `run_shell` runs the command in its own process group with a 240 s
    timeout (`SHELL_TIMEOUT`). On timeout the *entire* process tree
    (shell, children and grandchildren) is SIGKILLed and reaped, so no
    process is left dangling in the background; the timeout (and the
    output produced before it) is reported to the model. Non-zero exit
    codes are reported in the result.
  - `read_file` accepts an optional `start_line`/`end_line` range
    (1-based, inclusive); when a range is given, each line is prefixed
    with its line number.
  - `edit_file` replaces a unique, exact text block in a file.
  - `multi_edit` applies several such replacements to one file
    atomically: the file is only written if all edits succeed.

When commiting yourself, add "Co-authored-by: <model> / coding_harness"
