## Goal

If a run is aborted (crash, Ctrl-C, SIGTERM), the session must be
**resumable** on the next start:

- When the harness starts and the session file already exists, ask the user
  **"Resume previous session? [Y/n]"**.
  - Default answer is **`y` when `--exit` is given** (non-interactive
    TASK.md-style runs should not block on a prompt); otherwise the default
    is accept as well but the question is always shown (no `--resume` flag
    needed — an explicit `n` starts a fresh session instead).
- When the program **exits cleanly**, the session file is **deleted**.
- `--exit` semantics stay unchanged: exit after the task instead of the
  interactive follow-up loop.

Two caveats make naive "replay everything" wrong:

1. `type: "compaction"` / `type: "prune"` events are metadata, not messages.
2. `SessionLog` keeps `self._events` **in memory** and rewrites the whole
   file on every append. Replaying into a fresh `SessionLog` would duplicate
   events; but a resume run does not need the old events bookkeeping for
   compaction correctness (the compacted `messages` list is self-contained),
   so the simplest fix is a separate replay path that only extracts
   `type: "message"` events.

Also missing: a resume prompt, a delete-on-clean-exit, and handling of an
`assistant` message with `tool_calls` whose `tool` responses never got
logged (crash **during** tool execution).

1. Implement resumable session.
2. Delete TASK.md
3. Run "make check" and fix everything
4. Update AGENTS.md if needed
5. Commit your changes when everything is ready.
