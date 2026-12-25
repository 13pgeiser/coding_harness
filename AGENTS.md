# AGENTS.md

Minimal coding harness.

- The code lives in the `coding_harness` package.
- A Makefile manages the venv and launches the application:
  - `make run`: creates the venv if needed and starts the application
  - `make setup`: creates the venv if it does not exist
  - `make check`: installs the dev requirements (if needed), runs the linters
    (`ruff check`, `ruff format --check` and `ty check`) and runs the unit
    tests with a coverage report (`pytest` + `pytest-cov` + `pytest-xdist`,
    100% coverage required; configured in `pytest.ini`). The tests run in
    parallel (`-n auto`, one worker per core, `--dist loadfile`); the suite
    is xdist-safe: every test runs in its own temporary working directory
    (an autouse `conftest.py` fixture chdirs into a per-test `tmp_path`),
    because `main()` derives the session-log path and the TASK.md check
    from `os.getcwd()`.
  - `make release`: builds a single-file executable (`dist/coding_harness`)
    with PyInstaller
  - `make install`: depends on `release` and copies the executable to `~/bin`
  - `make mrproper`: removes the venv and the build artifacts
- Extra CLI arguments can be passed via `ARGS`, e.g. `make run ARGS="--model my-model"`.

Runtime dependencies live in `requirements.txt`, development dependencies
(`pytest`, `pytest-cov`, `pytest-xdist`, `ruff`, `ty`, `pyinstaller`) in
`requirements-dev.txt`.

## Prompt

The default prompt (system + user message) is assembled in `main.py`: it
introduces the model and the tools (including the `run_shell` timeout),
tells the agent to read AGENTS.md, adds "Implement TASK.md" when TASK.md
exists, and appends the user prompt from `--prompt` / interactive input.
It is only sent for the first agent run; follow-up prompts continue the
conversation.

## Prompt selection

- `--prompt` given: it takes precedence; the run honors `--exit`. (If
  TASK.md also exists, "Implement TASK.md" is still appended.) A
  one-line `--prompt` starting with `/` is a **slash command**, not a
  message for the model: it goes through the same unified command
  handling as the interactive prompts (`--prompt "/init"` refreshes
  AGENTS.md right away, `--prompt "/exit"` ends the session). An
  unknown command reports an error and returns to the `> ` prompt
  (interactive) or exits with a fatal error (`--exit`); a command that
  cannot run in the non-interactive mode (`/exit`, unknown, plain
  `/compact`) is a fatal error there. The same applies to the
  interactive `prompt:` prompt: a single line typed there starting
  with `/` is a command too (a multi-line input is never one), so
  `/init` typed at `prompt:` refreshes AGENTS.md right away.
- No `--prompt` and TASK.md exists: the agent runs immediately with
  "Implement TASK.md" — no interaction until the task is done. Without
  `--exit` it then asks for follow-up input.
- Neither: the agent asks for a prompt (terminal, piped stdin, or empty).

## Terminal UI

The terminal UI is built with `rich` (see `coding_harness/ui.py`):

- Model completions are streamed: the reasoning is shown live in a yellow
  box with orange text (keeping only the latest lines that fit the terminal),
  the reply is shown in a violet box.
- Tool executions are shown in white boxes: shell `stdout` in green,
  `stderr` in red (a timed-out command is marked and its partial output
  kept); `edit_file`/`multi_edit` show a diff (removed lines on red, added
  lines on green).
- A spinner counts the elapsed time while waiting for the model or a tool.
- On startup, if the agent detects it is **not** running inside a Docker
  container (`/.dockerenv` or a `docker`/`containerd`/`kubepods` marker in
  `/proc/self/cgroup`), a red warning banner is shown, since tool commands
  then execute directly on the host machine.
- The step header shows the context usage (`prompt_tokens` from the proxy)
  over the model's maximum context (`max_model_len` from the proxy).
- Tool output display is capped at `MAX_TOOL_LINES` (50) lines; hidden lines
  are reported. Set `MAX_TOOL_LINES = 0` to display everything.
- When context compaction triggers, the cyan "context compaction" box shows
  the kept head (system prompt and initial user goal) on top, followed by
  the complete checkpoint summary (see `coding_harness/compaction.py`).

## Interrupting a run to give more context

While a run waits for the model or executes tools it can be interrupted
with **ESC** (see `coding_harness/interrupt.py`):

- The key press is **queued**, not acted on immediately: the current step
  still runs to completion (its reply is kept), and the run stops at the
  next safe point — between steps or between tool calls. The spinner shows
  the interrupt keys next to the elapsed time.
- On an interactive terminal the harness then asks for the extra context
  (an empty reply is fine — `/continue` at the prompt resumes the agent
  with no extra text); the queued message is appended to the
  conversation and the agent continues right away — the same way a
  follow-up prompt continues it. A press without a terminal (piped stdin)
  just stops the run after the current step.
- **Ctrl-C** instead just stops the running tool: ISIG stays on, so the
  Ctrl-C raises a KeyboardInterrupt that the normal `input()` prompts
  handle (the run itself is not queued).
- Slash commands work at this prompt too: `/compact`, `/init`, `/exit`,
  `/continue` (a no-op: it only resumes after a mistaken ESC press) and
  unknown commands are handled right there (like at the `> ` prompt)
  instead of being delivered to the model — e.g. `/compact` typed at the
  interrupt prompt forces a compaction immediately and the agent
  continues right after it (the loops keep going without an idle prompt;
  no `/continue` needed); `/init` continues the agent with the
  AGENTS.md refresh prompt right away.
- The key listener puts the terminal into cbreak mode (no line
  buffering, no echo; **ISIG stays on** — only a lone ESC is read as a
  key press) and is armed **synchronously on the main thread** around
  every phase where an interrupt is possible — a background setup would
  race against the first key press. It is disarmed whenever the terminal
  is needed normally (`input()` prompts, exit).

## Client-side context compaction

Before every model request the conversation history is measured against
the token budget (`coding_harness/compaction.py`):

- **Measurement**: the proxy's `prompt_tokens` of the previous response is
  preferred; when unavailable (first request, or right after a compaction
  which resets it), the history is estimated with `tiktoken` (cl100k_base).
  The same value feeds the `Step N | context X / Y (Z%)` counter in the
  step title, so it is never blank. The effective limit is
  `min(--max-context, max_model_len)`; `--max-context` mainly helps to
  test the algorithm with small local models.
- **Trigger**: compaction starts when either condition holds: the
  remaining margin drops below `MIN_REMAINING_TOKENS` (24000), or the
  current context exceeds 80% of the context window (`COMPACT_RATIO`).
  The threshold is intentionally high to avoid frequent KV-cache
  invalidation on local engines (replacing messages at the start of the
  conversation causes a one-time latency spike on the next turn).
- **Protected context**: the system prompt, the initial user goal and the
  most recent `KEEP_RECENT_MESSAGES` (4) messages are never compacted.
  The recent-slice boundary is extended backwards so an assistant
  `tool_calls` message is never split from its `tool` responses (local
  inference servers such as llama.cpp reject orphaned tool messages).
- **Prune first**: heavy tool outputs (> `HEAVY_TOOL_TOKENS` = 1024) in
  the older messages are truncated (head + tail kept) before any LLM
  summarization is spent.
- **Recent-slice pruning**: when the history is still over budget after
  that pass (the older messages were pruned to their floor) and the
  recent slice itself carries the weight, the recent tool outputs are
  shrunk iteratively — oldest first, starting above
  `HEAVY_RECENT_TOOL_TOKENS` (8192, a much larger threshold: recent
  outputs are kept verbatim) — until the history fits or nothing above
  the threshold is left. Without this, a huge recent output (a whole
  file read) pins the history over the budget forever and the
  compaction loops (prune nothing → summarize → still over budget).
  The event is logged with `recent_slice: true`.
- **Summarize**: if the history is still too large, the middle slice of
  older turns is sent to the local model in a separate, stateless
  completion call (`temperature=0.0`) using `COMPACTION_SYSTEM_PROMPT`
  and merged with the previous checkpoint (rolling updates), producing a
  structured markdown checkpoint. The transcript sent for summarization
  truncates heavy messages and tool-call arguments, so it can never
  exceed the model's context by itself. The rolling previous checkpoint
  is bounded too (`CHECKPOINT_SHARE` of the call's budget, head-first
  truncated), so a checkpoint grown by many compactions can never push
  the transcript of the next chunk out of the call's budget. The call
  **streams** with its own read timeout (`CHECKPOINT_TIMEOUT` = 600s,
  per chunk): a checkpoint call carries a huge prompt and generates a
  long checkpoint, so a slow local model can need minutes - the client's
  short `CLIENT_TIMEOUT` would abort such a call mid-generation (the
  model keeps generating, the client gives up), and the failed
  compaction would repeat the identical doomed call on every step (the
  compaction loop: every step burning a full timeout window on the
  failed call). The call is retried on transient failures with a bounded
  count (`CHECKPOINT_MAX_RETRY` = 1 < `MAX_RETRY`: every failed attempt
  burns a full timeout window, and an identical retry of a failed
  checkpoint call is very unlikely to succeed); if it fails permanently
  (or returns an empty checkpoint), the history and the previous
  checkpoint are kept untouched **and the failure is reported**
  (`on_failure`): the user sees a warning and the model is told the
  compaction failed (keep your steps small), so the run does not
  silently loop on the same doomed call. The history becomes
  `[system_prompt, initial_goal, summary_message, *recent_messages]`.
- **Session log**: every conversation message is appended to
  `.coding_harness_session.jsonl` in the working directory (one JSON
  line per event, tagged by `type`, appended with a single `write` +
  `fsync`; a failed append triggers an atomic full rewrite of the log,
  so a transient write failure never leaves a half-written file).
  Each compaction is logged with the hash of its summary, the token
  counts and the number of events it processed; only the events since
  the last compaction (or the session start) are processed for the next
  one.
- When compaction triggers, the loop-detection action window in
  `guard.py` is cleared: the model continues from the checkpoint, so the
  harness restarts "fresh".
- **Manual compaction** (`/compact`): the user can force a compaction at
  any point with the `/compact` command — at the `> ` follow-up prompt or
  at the interruption prompt (the "add context" prompt after an ESC
  press, where it also continues the agent right away).
  `Compactor.force_compact()` bypasses the budget check and compacts the
  history immediately (same protected context, same safety guarantees: if
  nothing removable is left between the protected head and the recent
  messages, or the checkpoint call fails permanently, the history is kept
  untouched and nothing is shown). The automatic compaction keeps working
  when the user does nothing. After a forced compaction the loop-detection
  window is cleared like after an automatic one.
- **Progress notice**: whenever a compaction really starts (automatic or
  forced, after the "nothing removable" no-op check), the cyan message
  `"Compaction in progress..."` is printed — pruning and the (possibly
  chunked) summarization calls can take a while, and the notice tells the
  user the harness is working instead of looking stuck.

## Resumable sessions

If the session file exists at startup (a previous run was interrupted by a
crash, Ctrl-C or SIGTERM), the harness asks **"Resume previous session?
[Y/n]"** — the question is **never asked with `--exit`**: the non-
interactive mode simply resumes the previous session (it never blocks);
answering `n` starts a fresh session instead. On resume,
only `type: "message"` events are replayed (`replay_messages`); damaged
lines are skipped, and assistant `tool_calls` whose `tool` responses were
never logged (interrupted during tool execution) are completed with an
error message, so the replayed history is valid again. The replayed events
are truncated from the session log, so the conversation is never held (and
replayed) twice. The session file is deleted on a clean exit; an interrupted
run leaves it behind for the next start.

## Robustness

- Every agent step is cancelled when it exceeds `--step-timeout`
  (default 1800s); the cancellation is reported to the model and the agent
  stops that run. The deadline is a **true watchdog for every blocking
  phase** of a step (`coding_harness/deadline.py`): the wait for the
  first stream chunk (a wedged proxy can stall there — the per-request
  `CLIENT_TIMEOUT` alone is not a watchdog), the chunk loop itself, and
  the context compaction (its pruning and the blocking, possibly
  chunked, summarization calls). A passed deadline is never retried
  (`retry.py` re-raises it) and cancels the step like any other
  timeout; a compaction cancelled by the deadline keeps the history
  untouched. Where no signal is available (a non-main thread, Windows)
  a watchdog thread injects the exception instead (best effort).
- `run_shell` starts the command in its own process group and SIGKILLs the
  whole group on timeout (`SHELL_TIMEOUT`, default 240s), so no dangling
  processes are left; partial output and non-zero exit codes are reported.
- `write_file`/`edit_file`/`multi_edit` write atomically (temp file +
  rename), so an interrupted write never leaves a half-written file.
- Invalid tool-call arguments (bad JSON) are fed back to the model as a
  tool error.
- Transient model request failures (agent steps, compaction call) are
  retried with the shared policy in `coding_harness/retry.py`
  (`MAX_RETRY` = 2, after `RETRY_DELAY` = 5s). A request failure
  that survives the retries ends the run with a clear error message
  instead of a traceback; the same applies to an unreachable proxy at
  startup.
- The OpenAI client has a connection/read timeout (`CLIENT_TIMEOUT` =
  60s), so a wedged proxy cannot hang a single read indefinitely; the
  step deadline (`--step-timeout`) is the watchdog for the whole step.
  The compaction's summarization call is the exception: it streams with
  its own, much longer per-chunk timeout (`CHECKPOINT_TIMEOUT` = 600s),
  because a checkpoint call (huge prompt + long generation) legitimately
  needs minutes on a slow local model - the short client timeout would
  abort it mid-generation and the failed compaction would repeat the
  identical doomed call on every step (the compaction loop).
- `--step-timeout` must be a positive number; invalid values are rejected
  at startup.
- Tool output fed back to the model is capped at `MAX_TOOL_TOKEN` (16384)
  tokens (counted with `tiktoken`, cl100k_base; the tail is kept).
- The duration of each tool step is reported to the model.

## Loop & repetition detection

The harness acts as a referee for the model (see `coding_harness/guard.py`):

- **Identical action hashing**: before every tool call, the tool name and
  its exact arguments (canonical JSON) are hashed. A call identical to one
  in the recent window (`ACTION_WINDOW` = 10 actions) is blocked and the
  model is told to try a different approach.
- **Near-duplicate command detection**: the same exact-hash check misses
  loops where the model re-runs a long script with only a one-token tweak
  (e.g. the same debug heredoc with a bumped constant, over and over), or
  where every call is tweaked differently so no hash ever repeats (a
  *morphing* loop, e.g. a growing `echo END<N>` counter). For
  `run_shell`, the arguments of the recent commands in the window are also
  compared with `difflib.SequenceMatcher`: the first command at least
  `NEAR_REPEAT_RATIO` (0.85) similar to one of them (both at least
  `NEAR_REPEAT_MIN_LENGTH` = 200 characters long, so short legitimate
  variations like "make check" vs "make release" stay free) is a soft
  warning; the **second** one is blocked as a `repeat` — tracked by a
  dedicated offense counter (`_near_count`), because the per-key tag alone
  could never block a morphing loop (the warned key is never repeated
  exactly). A file change (a real fix) or a compaction resets the counter,
  so the run -> fix -> rerun cycle stays free.
- **State oscillation detection**: for file-modifying tools, the file's
  hash is snapshotted before every call. If the same file flips back to an
  older state (A -> B -> A), the cycle is flagged.
- **Error signature tracking**: tool outputs starting with `Error` are
  normalized (truncation markers, durations and exit codes removed). The
  same error output three times in a row (`ERROR_REPEAT_LIMIT`) means the
  current approach is failing.

When a loop is detected the harness intervenes instead of crashing:

- an intervention message ("Stop and try a completely different approach,
  or ask the user for help") is injected into the conversation,
- stale tool outputs are pruned from the context (the newest few are kept),
- after three interventions on the same tool, the file-modifying tools
  (`write_file`, `edit_file`, `multi_edit`) are disabled for one step to
  force a text-only reflection; read-only tools stay available. The
  reflection ends as soon as the model replies without tool calls: the
  edit tools are offered again immediately (and a compaction also
  releases a stale lock, since the run continues from the checkpoint).

## Tests

Unit tests live in `tests/` and use `pytest`. They run with coverage
(`pytest-cov`, configured in `pytest.ini`) as part of `make check` and must
keep 100% coverage of the `coding_harness` package.

## Agent tools

The agent (see `coding_harness/tools.py`) can use these tools:

- `run_shell`: Execute a shell command.
- `write_file`: Write or overwrite a file.
- `read_file`: Read a file, optionally only a line range (`start_line`/`end_line`, 1-based inclusive).
- `edit_file`: Replace an exact, unique string in a file (`old_str` -> `new_str`).
- `multi_edit`: Apply several exact-string replacements to one file atomically (all succeed or none are written).
- `question`: Ask the user a question and wait for the answer. It is
  **interactive-only**: the advertised list (`advertised_tools`) drops it
  when the session cannot interact with the user (`--exit` or stdin is
  not a tty), and a `question` call emitted anyway in a non-interactive
  session is refused with an error instead of blocking the run. The
  answer is read as multi-line free text (an empty line ends it) and fed
  back to the model verbatim; no answer becomes
  "(the user did not answer)". There is **no spinner** around the
  question prompt (its Live view would fight the echoed typing), so the
  terminal echoes the answer character by character; the interrupt
  listener is disarmed around the prompt (cooked mode), and a queued
  interrupt press does not stop the step: the user is answering the
  model's question right now. The step timeout still runs in the
  background: a SIGALRM timer (a watchdog-thread injection where no
  signal is available) closes the blocking prompt with a
  `KeyboardInterrupt` when it passes, so the question ends like an empty
  one instead of waiting forever.

## AGENTS.md refresh command

`/init` (at the `prompt:` prompt, the `> ` follow-up prompt, the
interruption prompt or passed with `--prompt "/init"`) appends the
`INIT_PROMPT` user message
(`coding_harness/prompt.py`, re-exported by `main.py`) asking the model
to refresh or create `AGENTS.md` right away — investigate the repo,
extract high-signal facts, ask the user (via the `question` tool) only
about what the repo cannot answer — shows the prompt in a panel (so the
user sees what is being sent to the model) and then continues the
agent. Like `/compact`, it returns `"continue-run"` (no idle prompt in
between).

## Unified prompt handling

The user input of an interactive session (no `--exit`) is centralized
in `coding_harness/prompt.py`:

- `PromptSession` reads every prompt — the initial `prompt:` prompt, the
  idle `> ` prompt and the follow-up context of a queued interrupt
  press — and delivers the typed follow-up messages (and `/init`'s
  appended prompt) to the conversation (logging them to the session
  file). `decode_command` + `handle_command` do the command decoding
  (`/exit`, `/compact`, `/init`) and report the next action
  (`"exit"` / `"continue"` / `"continue-run"` / regular text).
- The command handling is **unified**: a one-line `--prompt` *or* a
  single line typed at the interactive `prompt:` prompt starting with
  `/` goes through the same `handle_command` (e.g. `--prompt "/init"`
  and typing `/init` at `prompt:` both refresh AGENTS.md right away;
  a multi-line `prompt:` input is never a command). An unknown command
  reports an error and returns to the `> ` prompt (interactive) or
  exits with a fatal error (`--exit`); a command that cannot run in
  the non-interactive mode (`/exit`, unknown, plain `/compact`) is a
  fatal error there.
- The prompts are only used in interactive mode; `main.py` keeps thin
  wrappers (`_ask_prompt`, `_ask_followup`, `_run_command`) for the
  established call sites.
- No spinner is shown while a prompt is up (it would fight the echoed
  typing); the step timeout keeps running in the background — the
  question tool's blocking answer read is closed by the deadline
  machinery in `prompt.py` (`read_lines_until_blank` with a `deadline`,
  SIGALRM with a watchdog-thread fallback).

The command line parameters (via `make run` / `python -m coding_harness`)
are documented for the end user in `README.md` (see "Command line
arguments" there); keep the two in sync when changing them.

When committing, add "Co-authored-by: <your name>"