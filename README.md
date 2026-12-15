# Coding Harness

A minimal coding agent harness. It connects to an OpenAI-compatible proxy
and runs an autonomous software engineering agent that can inspect and modify
a codebase using a set of local tools: `run_shell` (shell commands, 240 s
timeout — on timeout the whole process tree is killed so nothing is left
dangling), `read_file` (with optional 1-based inclusive line ranges),
`write_file`, `edit_file` (unique, exact text replacement) and `multi_edit`
(several such replacements applied atomically to one file). File writes are
atomic (temporary file plus rename), so an interrupted write can never leave
a half-written file behind.

## Usage

```sh
make run            # set up dependencies, then implement task.md
make run ARGS="--prompt 'Fix the failing tests'"
make check          # lint, format-check, type-check and run the unit tests
make release        # build the single-file executable (dist/coding-harness)
make install        # build the executable and copy it to ~/bin
make mrproper       # remove the venv, caches and all other generated files
```

`make run` creates the virtual environment (via `make setup`) and launches
the harness with `python -m coding_harness`.

## Single-file executable

`make release` builds a self-contained single-file executable with
[pyinstaller](https://pyinstaller.org) (a dev dependency, see
`requirements-dev.txt`): the binary lands in `dist/coding-harness` and runs
without a Python environment. `make install` builds it (via `release`) and
copies it to `~/bin/coding-harness`. The binary is built for the platform
it is built on.

## Command-line parameters

| Parameter       | Default                     | Description                                                                                     |
| --------------- | --------------------------- | ----------------------------------------------------------------------------------------------- |
| `--base-url`    | `http://localhost:9931/v1`  | Base URL of the OpenAI-compatible proxy.                                                         |
| `--model`       | first model from the proxy  | Model name to use. If not given, the first model the proxy provides is used (falling back to `local`). |
| `--prompt`      | `Implement task.md.`        | Prompt describing the task. With `--prompt` the run is non-interactive: the task is executed and the run exits. Without it, `task.md` (if it exists) provides the task and the run is likewise non-interactive (execute it and exit); if there is no `task.md` either, the run is fully interactive and ends only on `/quit` or `/exit`. |
| `--step-timeout`| `1800`                      | Wall-clock timeout in seconds for a single step (one model request plus its tool executions), valid for all steps. `0` disables it. |
| `--max-context-length` | the model's `max_model_len` | Override of the maximum context length in tokens; the effective limit is `min(this value, the model's value)`. |

There is no limit on the number of steps. Instead, each step must finish
within the step timeout (`--step-timeout`, default 1800 s), and the history
is verified for both the model requests and the model outputs: a request
identical to one of the last ten requests, or an output identical to one of
the last ten outputs, is refused with a clear message, so the agent cannot
get stuck in an endless loop (the window used to be 5, which was too small:
a model cycling through six or seven alternating steps would slip past it).
Every
step is numbered (`[Step 1]`, `[Step 2]`, …) in the output; while waiting
for the model, the spinner shows the elapsed time and the countdown of the
step timeout. In the tool boxes, the diffs of `edit_file`/`multi_edit`
highlight removed lines with a red background and added lines with a green
one, and the live reasoning box keeps scrolling with the most recent text
when the reasoning grows long.

## Robustness

- **No dangling processes**: `run_shell` runs every command in its own
  process group. On timeout (240 s) the *entire* process tree — the shell,
  its children and grandchildren — is SIGKILLed and reaped, so a timed-out
  command can never leave processes running in the background. The timeout
  (plus any output produced before it) is reported to the model, and
  non-zero exit codes are shown in the result.
- **Clean Ctrl-C**: pressing Ctrl-C ends the run with a short message
  instead of a traceback; any `run_shell` child process tree is killed
  either way.
- **Transient model errors are retried**: connection drops, timeouts and
  5xx responses are retried (`MODEL_REQUEST_RETRIES`, default 2) before
  the run gives up; other API errors (bad request, auth, …) fail
  immediately.
- **Invalid tool calls never crash the run**: bad tool-call JSON is fed
  back to the model as an error message so it can retry.
- **Atomic file writes**: `write_file`, `edit_file` and `multi_edit`
  write through a temporary file and rename it onto the target, so an
  interrupted write can never leave a half-written file behind.
- **Lenient file reads**: `read_file` replaces undecodable bytes with
  U+FFFD and truncates files over `MAX_FILE_READ_CHARS` characters
  (use `start_line`/`end_line` to read a specific range).
- **Safe token estimation**: if tiktoken's encoding cannot be loaded,
  token estimates fall back to a cheap character-based approximation
  instead of failing.

The prompt sent to the model always begins by identifying the agent (the
resolved model), its supported tools and the current directory, and instructs
the agent to read `AGENTS.md` if it exists; the task from `--prompt` (or the
default `task.md` task) follows.

## Context compaction

The conversation is kept within the context limit automatically:

- The effective maximum context length is
  `min(--max-context-length, the proxy's max_model_len)`; when neither is
  available, the limit is unknown and compaction is skipped.
- Once the context usage reaches 80 % of that limit, **server-side
  compaction** runs: the conversation is sent to the Responses API with
  `context_management=[{"type": "compaction", "compact_threshold": ...}]`,
  and the returned `compaction` item replaces everything before it in the
  local history. If the proxy does not support this, the agent falls back
  to a **local compaction** that summarises the oldest part of the
  conversation (the system message is always kept).
- Every tool result fed to the model is capped to `TOOL_OUTPUT_MAX_TOKEN`
  tokens (16384) so no single output can blow up the context.

While the agent runs interactively, you can type commands on stdin:

| Command   | Description                                              |
| --------- | -------------------------------------------------------- |
| `/compact`| Manually compact the conversation (same rules as above). |
| `/quit`   | End the run (also `/exit`, and EOF on stdin).            |
| any other text | Treated as a follow-up instruction for the agent.  |

The interactive mode is only used when neither `--prompt` nor `task.md` was
given: the agent waits for your input between steps. With `--prompt`, or when
`task.md` provides the task, the run is fully non-interactive and never waits
for stdin — it executes the task and exits.