# coding_harness

A minimal coding agent harness: a terminal application that drives an
OpenAI-compatible model (typically a local inference server behind a proxy)
with a small set of tools, so the agent can write, test and debug code for
you.

The agent can:

- run shell commands (`run_shell`, killed on timeout, no dangling
  processes),
- read files (`read_file`, optionally a line range),
- write and edit files atomically (`write_file`, `edit_file`, `multi_edit`).

Everything happens live in your terminal: the model's reasoning and reply
are streamed, tool output is displayed with syntax-highlighted diffs and
error panels, and long runs are protected against loops, runaway steps and
context overflow by client-side context compaction.

## Requirements

- Python 3.12+
- An OpenAI-compatible API endpoint (e.g. a local proxy in front of
  [llama.cpp](https://github.com/ggml-org/llama.cpp) or any other local
  inference server) that supports tool calls and streaming.

## Quick start

```bash
make run
```

The first run creates the virtual environment from `requirements.txt` and
starts the agent against the default proxy at `http://localhost:9931/v1`.
Without `--model` the first model provided by the proxy is used; if it
advertises its `max_model_len`, that value becomes the context budget for
the client-side compaction.

Then either:

- place your task in a `TASK.md` file and run `make run --exit` (see
  [TASK.md](#taskmd-mode)), or
- type a prompt at the `prompt:` prompt the agent asks for.

> **Warning:** unless the harness detects it is running inside a Docker
> container, a red warning banner is shown at startup: tool commands then
> execute directly on the host machine.

## Usage

```bash
make run ARGS="--model my-model --exit"
python -m coding_harness --base-url http://localhost:8080/v1
```

### Command line arguments

| Argument          | Default                    | Description                                                                                                                                                            |
| ----------------- | -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--base-url`      | `http://localhost:9931/v1` | Base URL of the OpenAI-compatible proxy.                                                                                                                                |
| `--model`         | first model of the proxy   | Model name to use. If not given, the first model provided by the proxy is used.                                                                                         |
| `--prompt`        | —                          | Initial prompt for the agent. If not given, the agent asks for it interactively (when stdin is a terminal) or runs `TASK.md` if it exists.                               |
| `--exit`          | `false`                    | Exit when the model has finished the task instead of asking for a follow-up prompt.                                                                                     |
| `--step-timeout`  | `1800`                     | Cancel any agent step that takes longer than this many seconds - the deadline covers every blocking phase (waiting for the model, the stream, the compaction incl. its summarization calls). The cancellation is reported to the model and the run stops. Must be a positive number. |
| `--max-context`   | model's `max_model_len`    | Maximum context window in tokens for client-side compaction. The effective limit is `min(given value, max_model_len)`; helps testing the compaction algorithm.           |

### Prompt selection

- `--prompt` given: it takes precedence (and `TASK.md`, if it exists, is
  still appended). The run honors `--exit`. A one-line `--prompt`
  starting with `/` is a **slash command**, not a message for the model
  (e.g. `--prompt "/init"` refreshes `AGENTS.md` right away,
  `--prompt "/exit"` ends the session). The same applies to the
  interactive `prompt:` prompt: a single line typed there starting
  with `/` is a command too (a multi-line input is never one). An
  unknown command reports an error and returns to the `> ` prompt — or
  exits with a fatal error in `--exit` mode.
- No `--prompt` and a `TASK.md` exists: the agent runs immediately with
  "Implement TASK.md" — no interaction until the task is done. Without
  `--exit` it then asks for follow-up input.
- Neither: the agent asks for a prompt (terminal, piped stdin, or
  interactive).

### TASK.md mode

The typical non-interactive workflow:

1. Write your task description into `TASK.md`.
2. Run `make run ARGS="--exit"`.

The agent reads `AGENTS.md` (if present) and `TASK.md`, works through the
task with its tools and exits when it is done. If the previous run was
interrupted (crash, Ctrl-C, SIGTERM), the harness offers to **resume the
previous session** at startup — in `--exit` mode the question is not
asked at all: the previous session is simply resumed, so non-interactive
runs never block.

### Interactive follow-ups

Without `--exit` the agent stays in a loop and asks for a follow-up prompt
(`> `) after each run; follow-up inputs continue the same conversation.
The following slash commands are understood at the prompt:

- `/exit` — leave the loop and quit.
- `/continue` — resume the conversation after a mistaken ESC press
  (a no-op: it only continues, with no extra context).
- `/compact` — force a context compaction right now (the automatic
  compaction still triggers on its own).
- `/init` — ask the model to refresh or create `AGENTS.md` right away:
  a detailed prompt is appended to the conversation (and displayed, so
  you see what is being sent to the model) and the agent continues
  immediately (at the interruption prompt and with `--prompt "/init"`
  too).

Unknown commands report an error and leave you at the prompt; with
`--exit` a command that cannot run there (`/exit`, unknown, `/compact`)
is a fatal error instead of a silent drop.

The model can also **ask you questions** with its `question` tool: your
answer is fed back to the model verbatim, and you see what you type as
you type it (no spinner around the prompt - it would fight the echoed
typing; the step timeout still runs in the background and closes the
prompt if you never answer). The tool is offered only when the session
is interactive (a terminal with `--exit` not given); in `--exit` or
piped-stdin runs it is not advertised — and a `question` call emitted
anyway is refused with an error instead of blocking the run.

Ctrl-D / Ctrl-C also exit.

### Interrupting a run

While a run waits for the model or executes tools it can be interrupted
with **ESC**. The key press is queued, not acted on immediately: the
current step still runs to completion, and the run stops at the next
safe point. On an interactive terminal the harness then asks for the
extra context (an empty reply is fine; `/continue` at the prompt then
resumes the agent with no extra text); the queued message is appended to
the conversation and the agent continues right away. Slash commands work
at this prompt too. **Ctrl-C** instead just stops the running tool: it
is left to the terminal, so the keyboard interrupt it raises is handled
by the normal input prompts (the run itself is not queued).

## Makefile targets

| Target     | Description                                                                   |
| ---------- | ----------------------------------------------------------------------------- |
| `make run` | Create the venv if needed and start the application (`ARGS` passes CLI flags). |
| `make setup` | Create the virtual environment if it does not exist.                        |
| `make check` | Install dev requirements (if needed), run the linters (`ruff`, `ty`) and the unit tests with a coverage report (100% required). The tests run in parallel on all cores (`pytest-xdist`, one worker per core). |
| `make release` | Build a single-file executable (`dist/coding_harness`) with PyInstaller.   |
| `make install` | Depends on `release` and copies the executable to `~/bin`.                 |
| `make mrproper` | Remove the venv and all build artifacts.                                   |

Example:

```bash
make run ARGS="--model my-model"
make run ARGS="--base-url http://localhost:8080/v1"
```

## Reliability features

- **Context compaction**: before every model request the conversation
  history is measured against the token budget. Heavy tool outputs are
  pruned first; if the history is still too large, the middle of the older
  turns is summarized by the model into a rolling checkpoint. The system
  prompt, the initial goal and the most recent messages are never compacted.
  The summarization call streams with its own, longer read timeout
  (`CHECKPOINT_TIMEOUT` = 600s, per chunk): a checkpoint call carries a
  huge prompt and generates a long checkpoint, so a slow local model can
  need minutes - the short client timeout would abort it mid-generation
  and the failed compaction would repeat the identical doomed call on
  every step. If the summarization fails permanently (or returns an
  empty checkpoint), the history is kept untouched, you are warned and
  the model is told to keep its steps small. Every conversation message
  is logged to `.coding_harness_session.jsonl`, which backs the
  resumable sessions.
- **Loop & repetition detection**: the guard is progress-aware — repetition
  alone is never treated as a loop. Identical tool calls, near-duplicate
  long shell commands, state oscillations and repeated error signatures are
  only flagged when the model makes no observable progress (no file change,
  no edit) between the calls, so legitimate run → fix → rerun cycles,
  re-reading files after an external change and short command variations
  are never blocked. The first offense of any kind is a soft warning (the
  call still runs); only a confirmed repeat is blocked and pruned. Near-
  duplicate shell commands also cover *morphing* loops (every command
  tweaked differently, e.g. a growing echo counter): the first
  near-identical command warns, the second is blocked. The file-modifying
  tools are temporarily disabled (and a text-only reflection
  is required) if the model keeps looping. The tuning knobs can be
  overridden via environment variables:

  | Variable | Default | Meaning |
  | --- | --- | --- |
  | `CODING_HARNESS_ACTION_WINDOW` | `10` | How many recent actions are kept for exact-repeat detection. |
  | `CODING_HARNESS_ERROR_REPEAT_LIMIT` | `3` | Consecutive failures with the same error signature before a retry of the failing action is blocked. |
  | `CODING_HARNESS_NEAR_REPEAT_RATIO` | `0.85` | Similarity ratio (0–1) above which two long shell commands count as a near-duplicate. |
  | `CODING_HARNESS_NEAR_REPEAT_MIN_LENGTH` | `200` | Minimum command length for the near-duplicate detector to apply. |
- **Robustness**: agent steps are cancelled on `--step-timeout`, shell
  commands are killed on their process group, file writes are atomic,
  invalid tool-call arguments are fed back as errors, transient request
  failures are retried, and an unreachable proxy is reported clearly.