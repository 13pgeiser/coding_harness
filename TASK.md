# Reliability Report — `coding_harness`

Reviewed: `coding_harness/` (main, guard, compaction, tokens, ui), `tests/`,
`Makefile`, `pytest.ini`, `AGENTS.md`.
Baseline verified on 2024-12-18: `make check` passes — ruff, ruff format,
`ty`, **295 tests**, **100 % coverage** enforced.

Overall the codebase is in good shape for a single-machine coding agent.
The findings below focus on failure modes that could corrupt state, wedge a
run, or silently lose work.

---

## What is already good

- **Tests & CI discipline**: 295 unit tests, 100 % coverage gate, lint +
  format + type checks (`ty`) wired into `make check`. Fast (~2 s), no
  network required (model calls are mocked).
- **Process hygiene**: `run_shell` runs in its own session (`start_new_session`)
  and SIGKILLs the whole process group on timeout, tolerating already-gone
  groups. `communicate()` avoids pipe deadlocks; partial output and exit codes
  are reported.
- **Atomic writes everywhere**: `_write_atomic` (temp file + `fsync` +
  `os.replace`) is used for file tools and the session log — an interrupted
  write can never leave a half-written file.
- **Crash-resilient session replay**: `replay_messages` skips damaged JSON
  lines; `repair_tool_responses` back-fills missing `tool` responses so a
  resumed history is valid for inference servers; the resume prompt defaults
  to "yes" with `--exit` so non-interactive runs never block.
- **Model-call robustness**: retry with back-off for transient failures,
  per-step deadline that cancels streaming *and* tool execution, step
  timeout reported back to the model, graceful `TimeoutError` handling.
- **Context safety**: compaction never splits an assistant `tool_calls` group
  from its `tool` responses (`safe_boundary` walks back over groups),
  prunes heavy tool outputs before spending a summarization call, and keeps
  the head + recent slice protected. An empty checkpoint is rejected rather
  than applied.
- **Loop referee**: identical-action hashing (canonical JSON), file-state
  oscillation detection with 2-cycle guard (an unchanged file can't self-cycle),
  error-signature normalization that strips durations/exit codes. Interventions
  prune stale tool outputs but always keep the newest tool result and preserve
  `tool_call_id` linkage.
- **Clear tool-error taxonomy**: missing/wrong-typed arguments, non-JSON tool
  arguments, unknown tools, non-object args — all fed back as `Error: ...`
  messages instead of crashing the loop.
- **Docker/host warning banner** before executing commands directly on the
  host — a good safety affordance.

---

## High priority

### H1. Reflection lock is permanent once engaged (soft deadlock)
`guard.LoopGuard.clear_reflection()` clears `_reflection_required` only;
`_locked_tools` is **never cleared** (only `reset()` on compaction clears
detector windows, and even that does not touch `_locked_tools`). After three
edit interventions, `write_file`/`edit_file`/`multi_edit` are filtered from
the tool list *forever* for the rest of the session (and across follow-up
prompts, since the same `LoopGuard` instance is reused in `main`).

- `AGENTS.md` promises the lock lasts "one step"; the implementation
  contradicts the docs.
- A model that asks for help / pauses is never re-enabled by a human reply;
  the *only* escape is triggering a compaction (which today still wouldn't
  help, see H2).

**Fix**: clear `_locked_tools` in `clear_reflection()` (the text-only reply
arrived → unlock), and/or add a human-confirmation path to re-enable editing.
Update the tests accordingly (`test_clear_reflection_allows_resuming_after_text_reply`
currently only asserts the reflection flag).

### H2. `LoopGuard.reset()` does not clear the lock → compaction cannot recover
`run_agent` calls `loop_guard.reset()` after compaction ("restart fresh"),
but `reset()` clears only actions/oscillation/error signatures. If H1's lock
is active, `tools_parameter()` keeps stripping the edit tools on every
subsequent step even though the guard was "reset". Compaction is currently
the documented escape hatch and it does not work.

**Fix**: include `_locked_tools` (and `_interventions`, `_reflection_required`)
in `reset()`, or document the exception explicitly.

### H3. Compaction summarization is an unguarded LLM call inside the critical path
`Compactor.compact()` → `update_checkpoint()` makes a synchronous
`client.chat.completions.create()` with **no retry, no timeout, no
exception handling**. Any transient proxy error (connection reset, 500,
model busy) propagates out of `run_agent` and crashes the whole run —
even though the session log would allow a resume, an unattended
`--exit` TASK.md run simply dies. It is also the only place where the
compaction can fail *after* `prune_tool_outputs` already mutated the history.

**Fix**: wrap the call in the same retry policy as `_iter_completion_stream`
and on permanent failure keep the history and return `pruned > 0`
(the "empty summary" path already does exactly this for empty replies).

---

## Medium priority

### M1. Session log rewrites the entire file on every message
`SessionLog.append` serializes and atomically rewrites the whole event list
after **every** message. With long sessions (many tool results up to 16k
tokens each) this is O(n²) I/O and amplifies any future event type. Fine at
current scale; will degrade on marathon runs.

**Fix**: append-only writes (open once, `write` + `flush`), or a plain
`open(path, "a")` for message appends, keeping atomic rewrite only for
structural events.

### M2. `SessionLog` events can duplicate after resume
On resume, `SessionLog(path)` loads existing events, and every logged message
is appended again. `replay_messages` then returns the *old* messages plus the
*new* ones — the replayed history contains the whole conversation twice
(from the first `system`/`user` message on). Nothing deduplicates. This
inflates tokens and can confuse the model ("Done." appears twice).

**Fix**: on resume, either truncate/rename the old file after replay, or
skip re-logging the replayed prefix, or dedupe in `replay_messages`.

### M3. `client.models.list()` in `main()` has no error handling
The proxy is contacted before anything else; a refused connection or a slow
proxy produces a raw `openai.APIConnectionError` traceback (or an indefinite
hang — no timeout is configured on the `OpenAI` client). A friendlier fatal
error (and a connect/read timeout) would improve operability.

**Fix**: `OpenAI(base_url=..., timeout=..., max_retries=...)`, catch
`openai.APIConnectionError` / `openai.APIStatusError` around the initial call
and exit with a clear message.

### M4. Streaming has no idle (chunk) timeout — only the step deadline
`_stream_completion` enforces the step deadline per chunk, so a wedged stream
is eventually cut off (good). But `_iter_completion_stream`'s `create()`
call itself relies on the OpenAI client defaults (600 s × 2 retries). For an
interactive UX a shorter read timeout on the client would be more consistent
with `--step-timeout`. Also note the deadline is checked *before* consuming
each chunk, so a single chunk delivery can overshoot the deadline once —
acceptable, but worth knowing.

### M5. `update_checkpoint` transcript is unbounded
The middle slice sent to the summarizer can itself be huge (the very reason
compaction triggered). A single transcript exceeding the model's context
makes the summarization call fail (→ see H3). Capping the transcript (e.g.
per-message `truncate_text`, or overall budget) would make compaction
self-consistent.

### M6. File permissions of sensitive temp/session files
`tempfile.NamedTemporaryFile` creates files `0600` — after `os.replace` the
final file keeps `0600` (harmless, slightly surprising), while
`SessionLog` rewrites make the session file world-readable depending on umask.
The session file can contain the whole conversation (potentially secrets).
Not a correctness bug; a hardening item (`os.chmod(path, 0o600)` after replace,
or create the session file with restrictive perms).

### M7. `run_shell` inherits the harness environment and cwd with no sandbox
Expected for this design (and the Docker banner mitigates), but note the
agent can `rm -rf` the checkout or write anywhere on the host. At minimum,
document that `--step-timeout` and the loop guard are the only brakes; the
banner already exists — consider also refusing to start (or requiring an
explicit `--allow-host`) when not in a container, as an opt-in safety switch.

---

## Low priority

### L1. `_write_atomic` duplicates in `main.py` and `compaction.py`
Two identical implementations. Drift risk; extract to a shared module.

### L2. `guard._hash_file_default` (private) is used from `main._tool_call_state`
Cross-module access to a private symbol. Rename to a public helper (e.g.
`guard.hash_file`) for cleanliness.

### L3. `error_signature` normalization is coarse
It only recognizes outputs starting with `Error` and strips a few patterns;
tool outputs that start with `STDOUT:`/diffs but contain the same compiler
error won't be flagged as repeating. Works as designed, but the false-negative
rate on real compiler output (which never starts with "Error") is high —
`run_shell` results with non-zero exit codes are the most common loop fuel
and mostly evade detection (they're covered indirectly by the identical-action
detector only if the command string is identical too).

### L4. `confirm()` reads from stdin even in `--exit` mode
With `--exit` the default is `y` and an EOF returns the default, so no hang —
but if stdin is a pipe carrying the initial prompt, the resume question would
consume from the same stream. In practice the prompt is read before resume is
offered only in the fresh-session branch; keep an eye on ordering if the CLI
grows.

### L5. `--step-timeout` / `--max-context` accept 0 or negative values
`--step-timeout 0` cancels every step immediately; `--max-context 0` disables
compaction (`needs_compaction` guards `<= 0`) — the latter is handled, the
former silently bricks the run. Add `type=positive float` validation.

### L6. Dead code / unused knobs
`maybe_compact()` in `compaction.py` and `tokens.reset_encoder_cache` exist
mainly for tests; `Compactor.tokens()` duplicates the free function
`current_tokens`. Harmless, but the API surface could shrink.

### L7. `ui.ElapsedSpinner.stop()` join timeout
`thread.join(timeout=self._interval * 50)` = 5 s worst case per stop; with
many stop/start cycles this could add visible latency. In practice `_tick`
exits on the first `wait` after `_stop.set()`, so it's fine — noted only.

---

## Summary table

| # | Finding | Impact | Priority |
|---|---------|--------|----------|
| H1 | Edit-lock never released after reflection | Session loses all write tools permanently | High |
| H2 | `reset()` doesn't clear lock → compaction can't recover | Documented escape hatch broken | High |
| H3 | Compaction LLM call unguarded (no retry/timeout/handling) | Transient proxy failure kills the run | High |
| M1 | Full-file rewrite per logged message | O(n²) I/O on long runs | Medium |
| M2 | Duplicated messages after resume | Token bloat / confusing replay | Medium |
| M3 | No error handling / timeout on initial proxy calls | Raw traceback or hang at startup | Medium |
| M4 | No client-level read timeout on streaming | Long stalls until step deadline | Medium |
| M5 | Unbounded summarization transcript | Compaction call can exceed context | Medium |
| M6 | Session file / temp file permissions | Hardening | Medium |
| M7 | No sandbox / opt-in host-execution switch | Blast radius on host | Medium |
| L1–L7 | Duplication, private access, detection gaps, arg validation, dead code | Hygiene | Low |

The three high-priority items are small, localized fixes (roughly one
function each) and should be done first; H1+H2 together would restore the
behavior AGENTS.md already promises.

# TASK

Implement the fixes recommanded by this reliability report.

When you're done, please:
- delete TASK.md
- run "make check"
- update AGENTS.md if needed
- commit your changes
