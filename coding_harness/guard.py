"""Loop & repetition detection: the harness acts as a referee for the model.

Four detectors watch the tool calls of a run:

* :class:`ActionTracker` — blocks an identical tool call (same name + exact
  arguments) when it is repeated within the last ``window`` actions.
* :class:`NearRepeatTracker` — blocks a near-duplicate tool call: a long
  ``run_shell`` command that is almost identical (>= ``NEAR_REPEAT_RATIO``)
  to one in the recent window catches loops where the model keeps editing
  the same script with a one-token tweak instead of changing strategy.
* :class:`OscillationTracker` — flags a cycle of file states (A -> B -> A)
  for file-modifying tools, based on the file hashes across turns.
* :class:`ErrorTracker` — flags when the same error output (e.g. a compiler
  error or stack trace) appears ``repeat_limit`` times in a row.

:func:`detect` turns a detected loop into a ``LoopAction``:

* a system-style intervention message for the conversation history
  (:func:`inject_intervention`),
* pruning of stale tool results from the context (:func:`prune_context`),
* after ``edit_lock_after`` interventions on the same run, the
  file-modifying tools are disabled (:meth:`LoopGuard.tools_disabled`),
  forcing a text-only reflection or diagnosis.
"""

import difflib
import hashlib
import json
import re
from collections import deque
from collections.abc import Callable

from coding_harness.compaction import PRUNED_PLACEHOLDER

# Maximum number of recent actions inspected by the identical-action detector.
ACTION_WINDOW = 10
# Number of consecutive identical error outputs that count as a loop.
ERROR_REPEAT_LIMIT = 3
# Minimum similarity ratio (0..1) for two tool calls to count as a
# near-duplicate, and the minimum length of the arguments they must share.
# The length floor keeps short commands free: "make check" vs "make release"
# is a legitimate variation, while a near-identical multi-line script is a
# loop even when its hash differs.
NEAR_REPEAT_RATIO = 0.85
NEAR_REPEAT_MIN_LENGTH = 200

# Tools that modify files; they are disabled while the reflection lock is on.
EDIT_TOOLS = frozenset({"write_file", "edit_file", "multi_edit"})

# Pruning keeps the newest few tool results verbatim.
PRUNE_KEEP = 4

_EDIT_INTERVENTION = (
    "You have already tried this exact {kind} and it resulted in the same "
    "error. Stop and try a completely different approach, or ask the user "
    "for help."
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
        self._oscillation: dict[str, tuple[dict, dict]] = {}
        self._last_signature: str | None = None
        self._last_signature_count = 0
        self._interventions: dict[str, int] = {}
        self._locked_tools: set[str] = set()
        self._reflection_required = False

    # --- helpers -------------------------------------------------------------

    def _record_intervention(self, tool_name: str) -> None:
        self._interventions[tool_name] = self._interventions.get(tool_name, 0) + 1
        if tool_name in EDIT_TOOLS and self._interventions[tool_name] >= 3:
            self._locked_tools |= EDIT_TOOLS
            self._reflection_required = True

    def note_intervention(self, action: "LoopAction") -> None:
        """Count a detected loop as an intervention (called by the agent)."""
        if action.tool_name is not None:
            self._record_intervention(action.tool_name)

    # --- public API ------------------------------------------------------------

    def check(
        self, name: str, arguments: str, state: dict[str, str | None] | None = None
    ) -> LoopAction | None:
        """Check a tool call before execution; return the intervention or None.

        ``arguments`` is the raw JSON string the model produced. ``state``
        maps file paths to their hashes before the tool runs; it enables the
        state-oscillation detector for file-modifying tools.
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

        # 1. State oscillation: the same file flips between two known states.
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
                    del self._oscillation[path]
                    return LoopAction(
                        "oscillation",
                        _OSCILLATION_INTERVENTION.format(path=path),
                        tool_name=name,
                        prune=True,
                    )

        # 2. Identical action repeated within the window.
        key = action_key(name, arguments)
        for old_name, old_key in self._actions:
            if old_name == name and old_key == key:
                message = _EDIT_INTERVENTION.format(kind="edit")
                if name == "run_shell":
                    message = _EDIT_INTERVENTION.format(kind="command")
                return LoopAction("repeat", message, tool_name=name, prune=True)

        # 2b. Near-duplicate run_shell command within the window: the model
        # keeps tweaking the same long script (one constant, one token) instead
        # of changing its strategy. Only long commands are compared, so short
        # legitimate variations ("make check" vs "make release") pass.
        if name == "run_shell" and len(arguments) >= NEAR_REPEAT_MIN_LENGTH:
            for old_arguments in self._shell_args:
                if (
                    len(old_arguments) >= NEAR_REPEAT_MIN_LENGTH
                    and difflib.SequenceMatcher(
                        None, old_arguments, arguments, autojunk=False
                    ).ratio()
                    >= NEAR_REPEAT_RATIO
                ):
                    return LoopAction(
                        "repeat",
                        _EDIT_INTERVENTION.format(kind="command"),
                        tool_name=name,
                        prune=True,
                    )

        # 3. Repeated identical failing output (tracked after execution).
        if self._last_signature_count >= self.error_repeat_limit:
            return LoopAction(
                "error",
                _EDIT_INTERVENTION.format(kind="command"),
                tool_name=name,
            )

        return None

    def record_result(
        self, name: str, arguments: str, output_content: str, state: dict | None = None
    ) -> None:
        """Update the detector state after a tool call has been executed.

        ``output_content`` is the result fed back to the model (without the
        step duration suffix). Identical error outputs are counted towards
        the error-signature limit. ``state`` is the pre-call file-hash
        snapshot passed to :meth:`check`; it is remembered as one of the two
        states of the file for the oscillation detector.
        """
        if not name:
            return
        key = action_key(name, arguments)
        self._actions.append((name, key))
        if name == "run_shell":
            self._shell_args.append(arguments)

        if name in EDIT_TOOLS and state:
            before = {
                path: digest for path, digest in state.items() if digest is not None
            }
            for path, digest in before.items():
                previous = self._oscillation.get(path)
                if previous is None:
                    self._oscillation[path] = (digest, digest)
                else:
                    state_b = previous[1]
                    # Remember the current pre-call state as ``b``; only a
                    # genuinely different state may form the pair, so an
                    # unchanged file cannot itself form a 2-cycle.
                    if digest != state_b:
                        self._oscillation[path] = (state_b, digest)

        signature = error_signature(output_content)
        if signature is None:
            self._last_signature = None
            self._last_signature_count = 0
        elif signature == self._last_signature:
            self._last_signature_count += 1
        else:
            self._last_signature = signature
            self._last_signature_count = 1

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
        self._oscillation.clear()
        self._last_signature = None
        self._last_signature_count = 0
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


def hash_file(path: str) -> str | None:
    """SHA-256 of a file's content; None if the file cannot be read."""
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None
