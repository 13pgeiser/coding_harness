"""Loop & repetition detection: the harness acts as a referee for the model.

The detectors are deliberately progress-aware: repetition alone is not a
loop. A repeat is only *blocked* when the model made no observable progress
between the two calls (no file change by a file-modifying tool) *and* the
repeat is not the first offense of its kind (a first offense is only a
soft warning), so the common run -> fix -> rerun cycle stays free and each
false positive costs less context.

Four detectors watch the tool calls of a run:

* :class:`LoopGuard` — blocks an identical tool call (same name + exact
  arguments) repeated within the recent window when it is not progress-
  justified (see above). The window is shorter for read-only calls, which
  legitimately repeat (re-reading a file after an external change).
* :class:`LoopGuard` (near-duplicate check) — blocks a near-duplicate
  tool call: a long ``run_shell`` command that is almost identical
  (>= ``NEAR_REPEAT_RATIO``) to one in the recent window catches loops
  where the model keeps tweaking the same script instead of changing
  strategy. Only the *command part* of the arguments is compared. The
  first near-duplicate is a soft warning, the second is blocked — even
  when every command is tweaked differently (a *morphing* loop, where
  the per-key tag could never fire because the warned key is never
  repeated exactly), via the dedicated ``_near_count`` offense counter.
* :class:`LoopGuard` (oscillation check) — warns about a cycle of file
  states (A -> B -> A) for file-modifying tools, but only when other
  actions happened in between (a plain undo is legitimate).
* :class:`LoopGuard` (error check) — flags when the same error output
  (e.g. a compiler error or stack trace) appears ``repeat_limit`` times
  in a row; then only a retry of the *same failing action* is blocked,
  never an unrelated tool call.

:func:`inject_intervention` turns a detected loop into a system-style
intervention message for the conversation history, and :func:`prune_context`
prunes stale tool results from the context — but pruning is reserved for
confirmed loops (second offenses, error loops, oscillation cycles), never
for the first detected repeat.

After three interventions on the same tool *without any successful,
different result in between*, the file-modifying tools are disabled
(:meth:`LoopGuard.tools_disabled`), forcing a text-only reflection or
diagnosis. A successful, different result decays the count again.
"""

import difflib
import hashlib
import json
import os
import re
from collections import deque
from collections.abc import Callable

from coding_harness.compaction import PRUNED_PLACEHOLDER


def _env_int(name: str, default: int) -> int:
    """Read an integer tuning knob from the environment (fallback: default)."""
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    """Read a float tuning knob from the environment (fallback: default)."""
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


# Maximum number of recent actions inspected by the identical-action
# detector (env: CODING_HARNESS_ACTION_WINDOW).
ACTION_WINDOW = _env_int("CODING_HARNESS_ACTION_WINDOW", 10)
# Shorter window for read-only tool calls: they legitimately repeat
# (re-reading a file after an external change), so they need less history.
READONLY_WINDOW = 3
# Number of consecutive identical error outputs that count as a loop
# (env: CODING_HARNESS_ERROR_REPEAT_LIMIT).
ERROR_REPEAT_LIMIT = _env_int("CODING_HARNESS_ERROR_REPEAT_LIMIT", 3)
# Minimum similarity ratio (0..1) for two tool calls to count as a
# near-duplicate, and the minimum length of the arguments they must share.
# The length floor keeps short commands free: "make check" vs "make release"
# is a legitimate variation, while a near-identical multi-line script is a
# loop even when its hash differs.
# (env: CODING_HARNESS_NEAR_REPEAT_RATIO / CODING_HARNESS_NEAR_REPEAT_MIN_LENGTH)
NEAR_REPEAT_RATIO = _env_float("CODING_HARNESS_NEAR_REPEAT_RATIO", 0.85)
NEAR_REPEAT_MIN_LENGTH = _env_int("CODING_HARNESS_NEAR_REPEAT_MIN_LENGTH", 200)

# Tools that modify files; they are disabled while the reflection lock is on.
EDIT_TOOLS = frozenset({"write_file", "edit_file", "multi_edit"})

# Pruning keeps the newest few tool results verbatim.
PRUNE_KEEP = 4


_EDIT_INTERVENTION = (
    "You have already tried this exact {kind} and it resulted in the same "
    "error. Stop and try a completely different approach, or ask the user "
    "for help."
)
_NEAR_REPEAT_INTERVENTION = (
    "Your recent commands are near-identical variations of the same "
    "approach and you made no progress with them - this is a loop. Stop "
    "and try a completely different approach, or ask the user for help."
)
_WARNING_INTERVENTION = (
    "This looks like a loop: you repeated {what} without making progress "
    "since the last time. If it is intentional, continue; otherwise stop "
    "and try a completely different approach, or ask the user for help."
)
_OSCILLATION_WARNING = (
    "This looks like a loop: the file '{path}' changed between two states "
    "and came back - you may be undoing and redoing the same change. If it "
    "is intentional, continue; otherwise decide on one final state and "
    "stop alternating."
)
_OSCILLATION_INTERVENTION = (
    "The file '{path}' keeps changing between two states: you are undoing "
    "and redoing the same change. Decide on one final state and stop "
    "alternating."
)
_REFLECTION_INTERVENTION = (
    "Your recent edits kept repeating a failing pattern, so the "
    "file-modifying tools ({tools}) are temporarily disabled. Reflect in "
    "plain text: explain the root cause of the failure and your plan, then "
    "continue with read-only tools (e.g. read_file, run_shell for "
    "diagnosis) or ask the user for help."
)
_LOCKED_TOOLS_NOTE = (
    "Note: the file-modifying tools ({tools}) are temporarily disabled "
    "because of a detected loop. Reply with text only to reflect on the "
    "problem; you may keep using read-only tools."
)


def action_key(name: str, arguments: str) -> str:
    """Hash a tool call: name plus the exact arguments (canonical JSON).

    The arguments are re-serialized canonically, so the same call with a
    different JSON formatting produces the same key. Arguments that are not
    valid JSON are hashed as raw text.
    """
    try:
        canonical = json.dumps(
            json.loads(arguments), sort_keys=True, separators=(",", ":")
        )
    except (json.JSONDecodeError, ValueError):
        canonical = arguments
    return hashlib.sha256(f"{name}\x00{canonical}".encode()).hexdigest()


def error_signature(content: str) -> str | None:
    """Normalized signature of a tool result, or None if it is not an error.

    The volatile parts are removed (output truncation markers, step
    durations and exit codes), so the same compiler error or stack trace
    produces the same signature even when its timing differs.
    """
    if not content.startswith("Error"):
        return None
    text = content
    text = re.sub(r"\[.*?truncated.*?\]", "", text)
    text = re.sub(r"\d+\.\d+s", "Ns", text)
    text = re.sub(r"Exit code: -?\d+", "Exit code: N", text)
    return " ".join(text.split())


def prune_context(messages: list, keep: int = PRUNE_KEEP) -> list[str]:
    """Replace old tool results in ``messages`` with a short placeholder.

    The placeholder is :data:`coding_harness.compaction.PRUNED_PLACEHOLDER`,
    so :func:`compaction.prune_tool_outputs` still recognizes pruned
    outputs. Only the newest ``keep`` tool results are preserved verbatim; the most
    recent tool result is always kept, so the model can still see how its
    latest attempt played out. The placeholders keep the ``tool_call_id``
    linkage intact, so the history stays valid. Returns the list of pruned
    tool-call ids.
    """
    tool_indices = [
        i
        for i, m in enumerate(messages)
        if isinstance(m, dict) and m.get("role") == "tool"
    ]
    stale = tool_indices[: max(0, len(tool_indices) - keep)]
    if stale and stale[-1] == tool_indices[-1]:
        stale = stale[:-1]  # never prune the newest tool result
    pruned: list[str] = []
    for index in stale:
        message = messages[index]
        content = message.get("content")
        if not isinstance(content, str):
            content = "" if content is None else str(content)
        message["content"] = PRUNED_PLACEHOLDER
        pruned.append(str(message.get("tool_call_id", "")))
    return pruned


class LoopAction:
    """What the harness should do when a loop was detected."""

    def __init__(
        self,
        kind: str,
        message: str,
        *,
        tool_name: str | None = None,
        prune: bool = False,
    ):
        self.kind = kind
        self.message = message
        self.tool_name = tool_name
        self.prune = prune


class LoopGuard:
    """Stateful referee: call :meth:`check` before every tool execution."""

    def __init__(
        self,
        window: int = ACTION_WINDOW,
        error_repeat_limit: int = ERROR_REPEAT_LIMIT,
        *,
        file_hash: Callable[[str], str | None] | None = None,
    ):
        self.window = window
        self.error_repeat_limit = error_repeat_limit
        self._file_hash = file_hash or hash_file
        self._actions: deque[tuple[str, str]] = deque(maxlen=window)
        # Raw argument texts of the recent run_shell calls (deque, same
        # maxlen): near-duplicate detection compares texts, not hashes.
        self._shell_args: deque[str] = deque(maxlen=window)
        # Per-action-key record of the previous result (the error signature
        # when the call failed, else None): a repeat only counts as a loop
        # when the previous identical call also failed with the same error.
        self._key_results: dict[str, str | None] = {}
        # Offense counters per action key: 0 = warned softly (the repeat ran
        # anyway), 1 = the next repeat is blocked. Blocked calls never reach
        # record_result, so the counter only advances on a *new* repeat.
        self._repeat_counts: dict[str, int] = {}
        # Offense counter of the near-duplicate detector (one script, one
        # loop): the first near-identical command is a soft warning, the
        # second is blocked - even when every command is tweaked
        # differently (a morphing loop), where the per-key tag could never
        # fire because the warned key is never repeated exactly. Tracked
        # separately so an exact-repeat warning does not clear it; a file
        # change (a real fix) or a compaction resets it.
        self._near_count = 0
        # Index (into self._actions) of the last recorded file-modifying
        # call: an edit to the same file as the *immediately preceding*
        # action is a plain undo, not a state cycle (P7).
        self._last_edit_index = -1
        self._oscillation: dict[str, tuple[dict, dict]] = {}
        # Warned-once state per file path: an oscillation cycle warns softly
        # the first time (P7); only a repeat cycle is blocked.
        self._oscillation_warned: set[str] = set()
        self._last_signature: str | None = None
        self._last_signature_count = 0
        self._last_error_key: str | None = None
        self._interventions: dict[str, int] = {}
        self._locked_tools: set[str] = set()
        self._reflection_required = False

    # --- helpers -------------------------------------------------------------

    def _record_intervention(self, tool_name: str) -> None:
        self._interventions[tool_name] = self._interventions.get(tool_name, 0) + 1
        if tool_name in EDIT_TOOLS and self._interventions[tool_name] >= 3:
            self._locked_tools |= EDIT_TOOLS
            self._reflection_required = True

    def _clear_shell_window(self) -> None:
        """Forget the recent run_shell calls (progress: files changed)."""
        self._actions = deque(
            (name, key) for name, key in self._actions if name != "run_shell"
        )
        self._shell_args.clear()

    def _note_file_change(self, state: dict | None) -> None:
        """Remember that a file-modifying tool ran (progress since repeats)."""
        if state:
            self._clear_shell_window()
            self._repeat_counts.clear()
            self._near_count = 0

    def _blocked_message(self, name: str, key: str) -> str:
        """The message of a blocked call.

        A retry of the last failing action while the error-signature limit
        is hit is reported as an error loop (P3), so the model learns the
        command keeps failing with the same error.
        """
        if (
            self._last_signature_count >= self.error_repeat_limit
            and self._key_results.get(key) is not None
        ):
            return _EDIT_INTERVENTION.format(kind="command")
        return _EDIT_INTERVENTION.format(
            kind="command" if name == "run_shell" else "edit"
        )

    def _is_read_only(self, name: str) -> bool:
        """Whether a tool call is read-only (no file state to compare)."""
        return name not in EDIT_TOOLS

    def note_intervention(self, action: "LoopAction") -> None:
        """Count a detected loop as an intervention (called by the agent).

        A soft warning is not a confirmed loop yet, so it does not count
        toward the reflection lock (P4); only confirmed blocks do.
        """
        if action.tool_name is not None and action.kind != "warning":
            self._record_intervention(action.tool_name)

    # --- public API ------------------------------------------------------------

    def check(
        self, name: str, arguments: str, state: dict[str, str | None] | None = None
    ) -> LoopAction | None:
        """Check a tool call before execution; return the intervention or None.

        ``arguments`` is the raw JSON string the model produced. ``state``
        maps file paths to their hashes before the tool runs; it enables the
        state-oscillation detector for file-modifying tools and counts as
        observable progress when the hashes differ from the recorded ones.

        A repeat is only blocked (and only then pruned) when it is a
        confirmed loop: the model made no observable progress since the
        previous identical call *and* the repeat is not the first offense
        (the first offense is a soft warning). Read-only calls use a
        shorter window; once the error-signature limit is hit, only a
        retry of the same failing action is blocked.
        """
        if not name:
            # Unassembled tool call (no name, often bad JSON): no detection.
            return None

        if name in self._locked_tools:
            return LoopAction(
                "reflection",
                _REFLECTION_INTERVENTION.format(tools=", ".join(sorted(EDIT_TOOLS))),
                tool_name=name,
            )

        key = action_key(name, arguments)

        # 1. State oscillation: the same file flips between two known
        # states. Only flagged when other actions happened in between (a
        # plain undo of the previous edit is legitimate), and only as a
        # soft warning the first time. Checked before the exact-repeat
        # block so a cycle is reported as oscillation, not as a repeat.
        if name in EDIT_TOOLS and state:
            for path, digest in state.items():
                if digest is None:
                    continue
                previous = self._oscillation.get(path)
                if previous is None:
                    continue
                state_a, state_b = previous
                # Flag when the file returns to an *older* state that is no
                # longer the most recent one: a -> b -> ... -> a is a cycle.
                if digest == state_a and state_a != state_b:
                    # A cycle back to the older state. A plain undo (the
                    # immediately preceding action was an edit to the same
                    # file and no cycle has been flagged yet) is legitimate
                    # work; keep the memory so a later cycle can still be
                    # seen. Once a cycle has been flagged for this file the
                    # next return is a confirmed repeat, not an undo.
                    if (
                        self._last_edit_index == len(self._actions) - 1
                        and path not in self._oscillation_warned
                    ):
                        continue
                    if path in self._oscillation_warned:
                        # The second cycle: block it and clear the memory,
                        # so a later flip can still be seen (the model may
                        # legitimately alternate after reflecting).
                        del self._oscillation[path]
                        self._oscillation_warned.discard(path)
                        return LoopAction(
                            "oscillation",
                            _OSCILLATION_INTERVENTION.format(path=path),
                            tool_name=name,
                            prune=True,
                        )
                    self._oscillation_warned.add(path)
                    return LoopAction(
                        "oscillation",
                        _OSCILLATION_WARNING.format(path=path),
                        tool_name=name,
                    )

        # A retry of a failing action while the error limit is hit is the
        # error loop (P3). It is checked *before* the exact-repeat window
        # scan so the stale-record cleanup cannot drop the recorded error
        # result. First warned about (P5), then blocked (P3). The blocked
        # call is never recorded, so the offense stays until the next
        # successful (non-error) result of the same key clears it. The key
        # must have a recorded error result; it need not be the *most recent*
        # failing action, only one that is known to fail.
        if (
            self._last_signature_count >= self.error_repeat_limit
            and self._key_results.get(key) is not None
        ):
            if self._repeat_counts.get(key, 0) == 0:
                # First retry of the failing action: warn, then block the
                # next retry (the offense is promoted in record_result).
                self._repeat_counts[key] = 0
                return LoopAction(
                    "warning",
                    _WARNING_INTERVENTION.format(what="the same failing command"),
                    tool_name=name,
                )
            message = self._blocked_message(name, key)
            return LoopAction("error", message, tool_name=name, prune=True)

        # 2. Identical action repeated within the window (shorter for
        # read-only calls: re-reading after an external change is
        # legitimate work, P2).
        recent = READONLY_WINDOW if self._is_read_only(name) else self.window
        duplicate = None
        for index, (old_name, old_key) in enumerate(self._actions):
            if old_name == name and old_key == key:
                if index >= len(self._actions) - recent:
                    # The repeat is still inside the window: count it.
                    duplicate = old_key
                else:
                    # The duplicate has fallen out of the (shorter) window:
                    # no offense, but the stale record must not linger.
                    del self._actions[index]
                    self._repeat_counts.pop(old_key, None)
                    self._key_results.pop(old_key, None)
                break
        # A repeat inside the window: observable progress (a real file
        # change) is handled by _note_file_change(), which clears the
        # offense counters, so a run -> fix -> rerun cycle is never a loop
        # (P1). A repeat that was already warned about (offense 1) is
        # blocked without a second warning (P5).
        if duplicate is not None and self._repeat_counts.get(duplicate, 0) >= 1:
            message = self._blocked_message(name, key)
            return LoopAction("repeat", message, tool_name=name, prune=True)
        # First offense of an identical repeat: a soft warning, the call
        # runs and nothing is pruned (P5 + P6). The offense is marked right
        # here; the call then runs and is recorded normally - the *next*
        # repeat of the same key is blocked (see above).
        if duplicate is not None:
            self._repeat_counts[key] = 0
            what = "the same command" if name == "run_shell" else "the same edit"
            return LoopAction(
                "warning",
                _WARNING_INTERVENTION.format(what=what),
                tool_name=name,
            )

        # 2b. Near-duplicate run_shell command within the window: the model
        # keeps tweaking the same long script (one constant, one token) instead
        # of changing its strategy. Only long commands are compared (the
        # *command part* of the arguments, P8), so short legitimate
        # variations ("make check" vs "make release") pass. A file change in
        # between (a real fix) clears the shell window, so the run -> fix ->
        # rerun cycle never trips this detector either.
        if name == "run_shell" and len(arguments) >= NEAR_REPEAT_MIN_LENGTH:
            new_command = _command_part(arguments)
            for old_arguments in self._shell_args:
                old_command = _command_part(old_arguments)
                if (
                    len(old_command) >= NEAR_REPEAT_MIN_LENGTH
                    and difflib.SequenceMatcher(
                        None, old_command, new_command, autojunk=False
                    ).ratio()
                    >= NEAR_REPEAT_RATIO
                ):
                    # One script, one loop: the near-duplicate detector has
                    # its own offense counter (_near_count), because a
                    # *morphing* loop - every command tweaked differently,
                    # so every key is new - never repeats the warned key
                    # exactly and the per-key tag alone could never block
                    # it. The first near-identical command is a soft
                    # warning (the call runs); the second is blocked.
                    if self._near_count >= 1:
                        return LoopAction(
                            "repeat",
                            _NEAR_REPEAT_INTERVENTION,
                            tool_name=name,
                            prune=True,
                        )
                    # First offense: warn softly and mark the offense on the
                    # warned call's key (offense 0), so an *exact* repeat of
                    # the warned command is blocked by the exact detector
                    # as well (P5). The warned call runs, and record_result
                    # promotes that key to 1.
                    self._near_count = 1
                    self._repeat_counts[key] = 0
                    return LoopAction(
                        "warning",
                        _WARNING_INTERVENTION.format(what="a near-identical command"),
                        tool_name=name,
                    )

        # 3. Repeated identical failing output (tracked after execution):
        # only a retry of the same failing action is blocked; every other
        # tool call stays available (P3). The warn-then-block progression
        # of a failing retry lives in the early check above (P5).

        return None

    def record_result(
        self, name: str, arguments: str, output_content: str, state: dict | None = None
    ) -> None:
        """Update the detector state after a tool call has been executed.

        ``output_content`` is the result fed back to the model (without the
        step duration suffix). Identical error outputs are counted towards
        the error-signature limit and the failing action's key is remembered
        (only its retries are blocked afterwards). ``state`` is the pre-call
        file-hash snapshot passed to :meth:`check`: when a file actually
        changed, the run made progress — the shell action window is cleared
        so the run -> fix -> rerun cycle stays free.
        """
        if not name:
            return
        key = action_key(name, arguments)
        # A call that ran after a soft warning is now a confirmed offense:
        # the *next* repeat of the same key is blocked (P5). A fresh key
        # (the first offense) stays at 0 and is not promoted. The near-
        # duplicate detector tracks its own offense so an exact-repeat
        # warning does not clear it (one script, one loop).
        if self._repeat_counts.get(key) == 0:
            self._repeat_counts[key] = 1
        self._actions.append((name, key))
        if name == "run_shell":
            self._shell_args.append(arguments)
        if name in EDIT_TOOLS:
            # Remember the last edit index: an edit to the same file as the
            # immediately preceding action is a plain undo (P7).
            self._last_edit_index = len(self._actions) - 1

        file_changed = False
        if name in EDIT_TOOLS and state:
            before = {
                path: digest for path, digest in state.items() if digest is not None
            }
            file_changed = any(
                digest is not None and digest != self._file_hash(path)
                for path, digest in before.items()
            )
            for path, digest in before.items():
                previous = self._oscillation.get(path)
                if previous is None:
                    self._oscillation[path] = (digest, digest)
                else:
                    state_a, state_b = previous
                    if digest == state_a:
                        # The file returned to the first state of a known
                        # pair: keep the pair intact so a repeat cycle can
                        # still be detected (the block clears it).
                        continue
                    if digest != state_b:
                        # A genuinely new state: form a new pair from the
                        # last two distinct states.
                        self._oscillation[path] = (state_b, digest)
        if file_changed:
            self._note_file_change(state)

        signature = error_signature(output_content)
        self._key_results[key] = signature
        if signature is None:
            self._last_signature = None
            self._last_signature_count = 0
            self._last_error_key = None
            # A successful, different result is progress: the intervention
            # count of this tool decays (P4).
            if name in self._interventions:
                self._interventions[name] = max(0, self._interventions[name] - 1)
        elif signature == self._last_signature:
            self._last_signature_count += 1
            self._last_error_key = key
        else:
            self._last_signature = signature
            self._last_signature_count = 1
            self._last_error_key = key

    def tools_disabled(self) -> bool:
        """Whether the reflection lock is currently active."""
        return bool(self._locked_tools)

    def tools_set(self) -> frozenset[str]:
        """The tool names that are currently disabled."""
        return frozenset(self._locked_tools)

    def reflection_required(self) -> bool:
        """Whether a text-only reply is required right now.

        True right after the edit lock engaged; it is cleared as soon as the
        model replies without tool calls (see :meth:`clear_reflection`).
        """
        return self._reflection_required

    def clear_reflection(self) -> None:
        """Clear the reflection lock (a text-only reply arrived).

        The edit tools are re-enabled as well: the lock lasts only until
        the model has reflected in plain text (as AGENTS.md promises).
        """
        self._reflection_required = False
        self._locked_tools.clear()

    def reset(self) -> None:
        """Clear all detector state, including the reflection lock.

        Called when the conversation was compacted: the model continues
        from the checkpoint, so the harness restarts "fresh" and old
        actions, file states and error signatures must not trigger. The
        edit lock (and the interventions that led to it) are part of
        that stale state, so a compaction also recovers the file-modifying
        tools.
        """
        self._actions.clear()
        self._shell_args.clear()
        self._key_results.clear()
        self._repeat_counts.clear()
        self._near_count = 0
        self._last_edit_index = -1
        self._oscillation.clear()
        self._oscillation_warned.clear()
        self._last_signature = None
        self._last_signature_count = 0
        self._last_error_key = None
        self._interventions.clear()
        self._locked_tools.clear()
        self._reflection_required = False


def tools_parameter(tools: list, guard: LoopGuard | None = None):
    """The tool list sent to the model, minus the disabled file-modifying tools.

    Returns the original list object when no tools are disabled (so callers
    that compare it by identity keep working).
    """
    if guard is None or not guard.tools_disabled():
        return tools
    disabled = guard.tools_set()
    return [t for t in tools if t["function"]["name"] not in disabled]


def loop_tools_note() -> str:
    """Note appended to the tools description while editing is locked."""
    return _LOCKED_TOOLS_NOTE.format(tools=", ".join(sorted(EDIT_TOOLS)))


def inject_intervention(messages: list, action: LoopAction) -> None:
    """Append the intervention to the conversation as a user-role message.

    A dedicated ``system`` message is not universally supported mid-conversation
    by OpenAI-compatible servers, so the referee speaks as the user.
    """
    messages.append({"role": "user", "content": action.message})


def _command_part(arguments: str) -> str:
    """The ``command`` field of run_shell arguments, or the raw arguments.

    Near-duplicate detection compares the command texts, not the whole
    JSON wrapper: surrounding paths/quotes would otherwise inflate or
    deflate the similarity ratio (P8).
    """
    try:
        parsed = json.loads(arguments)
    except (json.JSONDecodeError, ValueError):
        return arguments
    if isinstance(parsed, dict):
        command = parsed.get("command")
        if isinstance(command, str):
            return command
    return arguments


def hash_file(path: str) -> str | None:
    """SHA-256 of a file's content; None if the file cannot be read."""
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None
