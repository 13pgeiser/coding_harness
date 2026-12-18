# TASK

Implement the fixes recommanded in this report.
All changes must keep `make check` (including the 100 % coverage gate) green.
While you're refactoring, please move the tool implementation in a
separate file like (tool.py).

When you're done, please:
- delete TASK.md
- run "make check"
- update AGENTS.md if needed
- commit your changes

## High-value duplicates (real logic, drift risk)

### 1. Duplicated retry loops for LLM requests

- `coding_harness/main.py:416-430` — `_iter_completion_stream()`
- `coding_harness/compaction.py:292-305` — `update_checkpoint()`
- Constants duplicated: `main.py:31-32` (`MAX_RETRY = 2`, `RETRY_DELAY = 5.0`)
  and `compaction.py:59-60` (identical values; the comment there even admits
  "mirrors coding_harness.main").

Both implement the same `for attempt in range(MAX_RETRY + 1)` / catch
everything / `time.sleep(RETRY_DELAY)` / re-raise-or-give-up skeleton.
If the retry policy changes (backoff, jitter, more attempts), two places
must be changed in lockstep. **Fix:** one shared `retry_request(fn)` helper
(or move the constants into a single module both import — `compaction.py`
*can* import from `main.py`, or better, put them in a small `retry.py` or in
`tokens.py`-style shared module).

### 2. Duplicated "keep the most recent lines, report hidden count" logic

- `coding_harness/ui.py:33-51` — `format_capped()`: keeps the last
  `MAX_TOOL_LINES` lines, prepends `[... N more line(s) hidden]` (dim).
- `coding_harness/ui.py:54-68` — `render_diff()`: the *same* block repeated
  inline for `diff_lines` (`hidden = len(...) - MAX_TOOL_LINES`,
  `text.append(f"[... {hidden} more line(s) hidden]\n", style="dim")`).
- `coding_harness/ui.py:83-101` — `reasoning_panel()`: the same keep-tail /
  count-hidden pattern a third time with a different limit
  (`CONSOLE.height - 6`) and wording ("earlier line(s) hidden").

**Fix:** one helper like `tail_lines(lines, limit) -> (kept, hidden)` used by
all three panels.

### 3. Duplicated JSONL reading loops in `compaction.py`

- `coding_harness/compaction.py:315-338` — `replay_messages()`
- `coding_harness/compaction.py:363-378` — `SessionLog.load()`

Both iterate lines, `strip()`, skip empty lines, `json.loads()` with
`except json.JSONDecodeError: continue`. Only the post-processing differs
(`type == "message"` filter vs. appending to `_events`). **Fix:** a shared
`iter_events(path) -> Iterator[dict]` generator that skips damaged lines;
both callers consume it.

### 4. Duplicated token-budget logic (three copies)

- `coding_harness/compaction.py:117-125` — module function `current_tokens()`
  (proxy value preferred, else `estimate_tokens`).
- `coding_harness/compaction.py:491-496` — `Compactor.tokens()`: the exact
  same logic, method form, *not even called by production code* (only the
  test `test_compactor_tokens_prefers_proxy` exercises it).
- `coding_harness/main.py:378-395` — `_cap_content()`: a third
  "count with tiktoken, else `len(text) // 4` heuristic" fallback that
  duplicates the knowledge encoded in `tokens.count_tokens()`
  (main.py:390-395 mirrors tokens.py:23-27).

**Fix:** drop `Compactor.tokens()` (delegate to `current_tokens`), and
factor `_cap_content()`'s encode/decode/fallback tail-keeping into a
`tokens.py` helper (e.g. `cap_tokens(text, max_tokens)`) so the encoder-None
fallback lives in one place.

### 5. Duplicated truncation-with-marker logic

- `coding_harness/compaction.py:194-222` — `truncate_text()`: encoder path
  and encoder-None char fallback with `[... N ... pruned ...]` markers.
- `coding_harness/main.py:378-395` — `_cap_content()`: same structure
  (encoder path keeps the token tail, fallback uses `len * 4`) with its own
  `[... output truncated to N tokens ...]` marker.

Same skeleton, subtly different wording/semantics (head+tail vs. tail only).
**Fix:** one parametrized helper in `tokens.py`; keep the marker text as an
argument.

### 6. Placeholder string duplicated across modules

- `coding_harness/guard.py:118` — literal
  `"[... earlier tool output pruned ...]"` inside `prune_context()`.
- `coding_harness/compaction.py:62` — `PRUNED_PLACEHOLDER` with the *same*
  literal, used by `prune_tool_outputs()` (compaction.py:232) to detect
  already-pruned content.

If one string changes, `prune_tool_outputs()` silently stops recognizing
guard-pruned outputs. **Fix:** define the constant once (e.g. in
`compaction.py`, imported by `guard.py`, or in a shared constants module) and
use it in both places.

### 7. Duplicated "TASK.md exists" check in `main()`

- `coding_harness/main.py:1039` — `task_md = os.path.exists("TASK.md")`
- `coding_harness/main.py:1055` — `task_md_exists = os.path.exists("TASK.md")`
  (same expression, second local, computed again inside the `else` branch).

Redundant filesystem check and two names for one concept. **Fix:** compute
`task_md` once and use it in both places.

## Structural duplication in the tool definitions (moderate)

### 8. Repetitive JSON-schema boilerplate in `main.py`

- `coding_harness/main.py:40-166` — the `tools` list: all five entries share
  the identical `{"type": "function", "function": {"name", "description",
  "parameters": {"type": "object", "properties": {...}, "required": [...]}}}`
  skeleton (the clone detector flags 9 windows at similarity 0.88–1.00).
  `{"type": "string", "description": "File path"}` for `path` alone appears
  in four of the five tools (main.py:67, 85, 114, 142).
- Related: `main.py:1047` (`tool_names = [tool["function"]["name"] ...]`)
  and `guard.py:321-327` (`[t for t in tools if t["function"]["name"] ...]`)
  both re-derive names from the same nested schema.

**Fix (optional):** a small builder, e.g.
`def _fn(name, description, properties, required)` plus a shared
`_PATH_PARAM = {"type": "string", "description": "File path"}`, and a
`tool_names(tools)` helper. This is partly inherent to the OpenAI tool
format, so keep it pragmatic.


## Test-side duplicates

### 9. Fake streaming-client builders in tests

- `tests/test_agent.py:21-70` — `make_delta()`, `make_chunk()`,
  `make_usage()`, `make_fragment()`, `make_client()`.
- `tests/test_compaction.py:52-63` — `fake_completion()`, `fake_client()`
  building the same `SimpleNamespace`/`MagicMock` completion shapes.

Two independent mock hierarchies for the same OpenAI client surface. Not
urgent, but a shared `tests/conftest.py` with the chunk/completion builders
would keep both suites consistent when the client usage changes.

### 10. Repeated message/tool-call dict factories (minor)

`tests/test_compaction.py:30-45` (`msg()`, `tool_call()`) build the same
dicts as inline literals in `tests/test_agent.py` and `tests/test_guard.py`.
Low priority; only worth consolidating if more suites need them.

