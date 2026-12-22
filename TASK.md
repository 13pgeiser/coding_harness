# Loop detection

The current loop detection works well but triggers too often. It
impacts the performance of the model.

Please implement the following suggestions:

# Loop detection: analysis & improvement proposals

Current state: `coding_harness/guard.py` has 4 detectors (identical action hash,
near-duplicate `run_shell`, file-state oscillation, repeated error output),
`ACTION_WINDOW=10`, `NEAR_REPEAT_RATIO=0.85`/`MIN_LENGTH=200`, edit lock after 3
interventions. The core design flaw: **repetition alone is treated as a loop,
without checking whether the model made progress in between**. A repeat that
is followed by a real change (edit, passing test, changed file state) is
legitimate work; the guard blocks it anyway. This is the main source of false
positives — and each false positive costs the model context (injected
intervention + pruned tool outputs), which slows it down.

## False-positive risks (ordered by impact)

1. **Exact repeat blocks the run→fix→rerun cycle.** `make check` fails, model
   edits code, re-runs `make check` — same hash, still in the 10-action
   window → blocked, even though the repo changed in between. Extremely
   common during debugging; probably the biggest slowdown.
2. **Error detector blocks *any* next tool call.** After 3 identical error
   outputs, the next `check()` returns a `LoopAction` regardless of tool name —
   even `read_file` or an unrelated command gets blocked.
3. **Interventions never decay.** `_interventions` only clears on compaction or
   reflection; 3 scattered legitimate flags over a long run lock the edit
   tools once and keep them locked until a text-only reply.
4. **No progress awareness in near-duplicate detection.** A long script tweaked
   by one token after a real fix is indistinguishable from a loop.
5. **Oscillation A→B→A** can flag a legitimate revert (rewriting a file to its
   previous content after realizing the edit was wrong).
6. **Prune on every repeat** (`prune=True`): repeated false positives
   progressively destroy useful context (head + tail of tool outputs),
   degrading model quality — the "slows down the model" effect is partly this.

## Proposals

### P1 — Make blocking progress-aware (highest value)
Only treat a repeat as a loop if there was **no observable progress** since the
previous identical call:
- Track a per-action-key record of the result signature (reuse
  `error_signature`). Block only if the previous identical call produced the
  *same* normalized output (true no-op loop).
- Or simpler/stronger: clear (or mark "consumed") the window entries for
  `run_shell` whenever a file-modifying tool ran and changed file state
  (the `state` snapshots already exist). Edit→rerun then never trips.

### P2 — Per-category windows
Read-only tools (`read_file`, read-only `run_shell` like `ls`/`grep`/`git
status`) rarely loop meaningfully and re-reading after an external change is
legitimate. Use a short window (2–3) or skip repeat detection entirely for
read-only calls; keep window 10 for mutating tools.

### P3 — Scope the error-loop block
When the error-signature limit is hit, only block a *retry of the same failing
action* (or just intervene once without blocking), instead of blocking every
subsequent tool call.

### P4 — Decay intervention counts
Reset or decay `_interventions` when a tool call succeeds with a *different*
result than before (progress), not only on compaction/reflection. The edit
lock should require 3 interventions *without any intervening success*.

### P5 — Warn before blocking (soft intervention)
First offense per detector: don't block — inject a warning ("this looks like
a loop, verify it is intentional"). Block only on the second offense. Cheap
false-positive insurance; real loops are caught one step later at worst.

### P6 — Reduce prune aggressiveness
Keep `prune` only for confirmed loops (second offense / error loop), not for
the first detected repeat. Pruning on first offense destroys context needed
for recovery.

### P7 — Oscillation: require a non-trivial cycle
Only flag A→B→A if at least one *other* action happened between the visits
(current code can flag a plain undo), and cap it to a warning (P5) rather than
an immediate block.

### P8 — Minor
- Near-duplicate check: compare the *command part* of `run_shell` args, not the
  whole JSON (paths/quotes inflate or deflate the ratio).
- Perf is a non-issue (10 × SequenceMatcher on ≤ a few KB); not a bottleneck.
- Expose `ACTION_WINDOW`, `NEAR_REPEAT_RATIO`, `ERROR_REPEAT_LIMIT` as CLI
  flags / env vars so aggressiveness is tunable without code changes.

## Suggested order

P1 + P3 + P6 first (kills the run→fix→rerun false positive and the collateral
blocking/pruning), then P4/P5, then the rest. P1 alone removes the bulk of the
observed slowdown while keeping real-loop detection (identical call + identical
result is still caught).
