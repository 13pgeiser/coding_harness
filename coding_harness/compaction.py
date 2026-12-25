"""Client-side context compaction.

Before every model request the conversation history is measured against
the token budget (the proxy's ``prompt_tokens`` when available, a
``tiktoken`` estimate otherwise). When the budget is exceeded the history
is compacted:

* the system prompt and the initial user goal are never touched,
* the most recent ``keep_recent`` messages are kept verbatim — the slice
  boundary is extended backwards so an assistant ``tool_calls`` message is
  never split from its ``tool`` responses (local inference servers such as
  llama.cpp reject orphaned tool messages),
* heavy tool outputs in the older messages are truncated first
  (:func:`prune_tool_outputs`), so often no summarization is needed,
* if the history is still too large, the middle slice of older turns is
  sent to the local model in a separate, stateless completion call
  (:func:`update_checkpoint`) and replaced by a single summary message,
  resulting in ``[system_prompt, summary_message, *recent_messages]``.

Every message appended to the conversation is logged to a session file
(JSON lines, each tagged with its ``type``). Each compaction is logged
too (with the range of events it processed), so repeated compactions of
one session can be inspected. Only the events between the last compaction
(or the start of the session) and now are processed for the next one.

Note: replacing messages at the start of the conversation invalidates the
prompt prefix cache on local engines, causing a one-time latency spike on
the turn right after a compaction; the thresholds (``COMPACT_RATIO``) are
set so compaction happens rarely.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Iterator
from typing import Any

from coding_harness.atomic import write_atomic
from coding_harness.deadline import DeadlineExceeded, deadline_guard
from coding_harness.retry import retry_request as _retry_request
from coding_harness.tokens import count_tokens, truncate_text

# Read timeout (seconds) of the summarization calls. The client-level
# timeout is far too short for them: a checkpoint call carries a huge
# (multi-chunk) prompt and generates a long checkpoint, so a slow local
# model can need minutes - the client aborts such a call mid-generation
# (radiance: ``finish=abort`` at exactly the client timeout, the model
# still generating), the history is never compacted and the next step
# triggers the same doomed call again (the compaction loop). The timeout
# is per *chunk* (the call streams): a slow-but-progressing generation
# is never cut off; only a truly wedged call aborts.
CHECKPOINT_TIMEOUT = 600.0
# Retries of a failed summarization call: less than the shared policy's
# MAX_RETRY, because every failed attempt burns a full timeout window
# (and the failure is reported to the user/model instead of looping).
CHECKPOINT_MAX_RETRY = 1

# Compact once the history reaches this share of the context window.
COMPACT_RATIO = 0.8
# Compact as well when fewer than this many tokens are left.
MIN_REMAINING_TOKENS = 24000
# Number of recent messages always kept verbatim.
KEEP_RECENT_MESSAGES = 4
# Token threshold per message above which it counts as "heavy".
HEAVY_TOOL_TOKENS = 1024
# Tool-output threshold of the *iterative* pruning of a too-large recent
# slice: a much larger threshold than HEAVY_TOOL_TOKENS, because the
# recent messages are kept verbatim - only outputs too big for the
# context window (like a huge file read) are sacrificed, and only when
# pruning the older messages alone cannot bring the history into budget.
HEAVY_RECENT_TOOL_TOKENS = 8192
# Head and tail kept when a heavy old tool output is pruned.
PRUNE_HEAD_TOKENS = 256
PRUNE_TAIL_TOKENS = 256
# Token threshold per message above which it is truncated for the
# summarization transcript (the middle slice can itself be huge).
TRANSCRIPT_MESSAGE_TOKENS = 4096
# Token budget of one summarization call: system prompt + transcript must
# stay below it, so the checkpoint call never exceeds the model's context
# window (a huge middle slice is summarized in chunks instead). When no
# context window is known, a conservative default budget is used.
TRANSCRIPT_TOKEN_BUDGET = 16384
# Share of the summarization call's token budget the rolling previous
# checkpoint may take: above it the checkpoint is compacted head-first
# so the transcript of the next chunk still fits the call's budget.
CHECKPOINT_SHARE = 0.2
# Hard cap of the previous checkpoint fed into a summarization call
# (head-first truncation when even CHECKPOINT_SHARE of the budget does
# not fit it): a rolling checkpoint can never grow the call beyond it.
MAX_SUMMARY_TOKENS = 8192
DEFAULT_TRANSCRIPT_BUDGET = TRANSCRIPT_TOKEN_BUDGET
# Placeholder used by guard.prune_context (single source of truth: guard
# imports it, so guard-pruned outputs are still recognized below).
PRUNED_PLACEHOLDER = "[... earlier tool output pruned ...]"
# Marker of pruned (head + tail) tool outputs.
PRUNED_MARKER = "[... "

COMPACTION_SYSTEM_PROMPT = """You are a context compaction engine. Your job is to merge a previous state summary with new conversation turns into an updated, high-density state checkpoint.

STRICT RULES:
1. Preserve exact identifiers: keep all file paths, function names, variable names, CLI commands, URLs, and exact error messages verbatim.
2. Separate facts from plans: clearly distinguish between actions already completed and actions still pending.
3. Retain user constraints: never drop formatting rules, library preferences, or negative constraints (e.g., "do not use X").
4. Eliminate noise: remove greetings, apologies, raw stack traces (keep only the root error line), and superseded attempts.
5. Output ONLY the markdown structure below. Do not add conversational intro or outro text.

REQUIRED OUTPUT FORMAT:
## Primary Goal
[1-2 sentences describing the user's overarching objective]

## Constraints & Preferences
- [Explicit rules, tech stack choices, or boundaries set by the user]

## Completed Actions & Decisions
- [Factual bullet points of what has been built, decided, or verified, including exact file/function names]

## Current State & Artifacts
- [Active files, key data structures, or configuration values currently in play]

## Unresolved Issues & Next Steps
- [Open bugs, pending questions, or the immediate next step to take]
"""

_SUMMARY_NOTE = (
    "Earlier conversation turns were compacted into this checkpoint by "
    "the harness. Continue the task from the current state described in "
    "the checkpoint.\n\n"
)


# --- token measurement ---------------------------------------------------------


def message_tokens(message: dict) -> int:
    """Estimated token count of one message (content + tool-call arguments)."""
    content = message.get("content")
    text = content if isinstance(content, str) else ""
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        text += str(function.get("name") or "") + str(function.get("arguments") or "")
    return count_tokens(text) + 4


def estimate_tokens(messages: list) -> int:
    """Estimated token count of the whole history."""
    return sum(message_tokens(m) for m in messages)


def current_tokens(messages: list, prompt_tokens: int | None = None) -> int:
    """Tokens the next request will use.

    ``prompt_tokens`` from the proxy is preferred (it counts the exact
    encoded prompt); the local tiktoken estimate is the fallback.
    """
    if prompt_tokens is not None:
        return prompt_tokens
    return estimate_tokens(messages)


def needs_compaction(
    tokens: int, max_context: int | None, min_remaining: int = MIN_REMAINING_TOKENS
) -> bool:
    """Whether the history must be compacted before the next request.

    True when either condition holds:

    * the remaining margin is below ``min_remaining`` tokens
      (``max_context - tokens < min_remaining``, default 24000), or
    * the current context exceeds ``COMPACT_RATIO`` (0.8) of the context
      window (``tokens > max_context * 0.8``).

    The margin condition is checked first, so a huge history always
    triggers compaction regardless of the ratio.
    """
    if not max_context or max_context <= 0:
        return False
    if max_context - tokens < min_remaining:
        return True
    return tokens > max_context * COMPACT_RATIO


# --- protected slice boundary ----------------------------------------------------


def safe_boundary(messages: list, boundary: int) -> int:
    """Move ``boundary`` back so no tool call is split from its response.

    If the message at ``boundary`` is a tool response, its assistant
    message (and earlier tool responses of the same call group) are
    included as well. Only *complete* groups are protected: if the
    message before an assistant message is itself a tool response, the
    group started earlier and splitting here is fine, so the walk stops.
    """
    while boundary > 0:
        if boundary >= len(messages):
            boundary = len(messages) - 1
            if boundary <= 0:
                break
        message = messages[boundary]
        if not (isinstance(message, dict) and message.get("role") == "tool"):
            break
        boundary -= 1
        previous = messages[boundary]
        if isinstance(previous, dict) and previous.get("role") == "tool":
            # An earlier response of the same call group: keep walking.
            continue
        if (
            isinstance(previous, dict)
            and previous.get("role") == "assistant"
            and previous.get("tool_calls")
        ):
            # The assistant message of this group. If the message before
            # it is itself a tool response, the group started earlier and
            # this assistant is not its origin: keep walking.
            earlier = messages[boundary - 1] if boundary > 0 else None
            if isinstance(earlier, dict) and earlier.get("role") == "tool":
                continue
            break  # complete group: everything from here on is kept
        break  # orphaned tool message (or unexpected history): stop here
    return max(boundary, 0)


# --- pruning heavy tool outputs ----------------------------------------------------


def prune_tool_outputs(
    messages: list,
    upto: int,
    threshold: int = HEAVY_TOOL_TOKENS,
) -> int:
    """Truncate heavy tool outputs in ``messages[:upto]`` in place.

    Only messages that are neither already pruned nor placeholder-pruned
    are touched; outputs at or below ``threshold`` tokens are left alone.
    Returns the number of messages that were pruned.
    """
    pruned = 0
    for message in messages[:upto]:
        if not (isinstance(message, dict) and message.get("role") == "tool"):
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        if PRUNED_MARKER in content or content == PRUNED_PLACEHOLDER:
            continue
        if count_tokens(content) <= threshold:
            continue
        message["content"] = truncate_text(
            content, threshold, PRUNE_HEAD_TOKENS, PRUNE_TAIL_TOKENS
        )
        pruned += 1
    return pruned


def max_tool_tokens(messages: list, upto: int) -> int:
    """Largest tool-output token count in ``messages[:upto]`` (0 when none)."""
    biggest = 0
    for message in messages[:upto]:
        if not (isinstance(message, dict) and message.get("role") == "tool"):
            continue
        content = message.get("content")
        if isinstance(content, str):
            biggest = max(biggest, count_tokens(content))
    return biggest


def _prune_pass(messages: list, upto: int, threshold: int, head: int, tail: int) -> int:
    """One truncation pass over the tool outputs below ``threshold``.

    Unlike :func:`prune_tool_outputs` this pass respects the
    ``PRUNED_MARKER`` of an earlier pass (it re-truncates its result
    further instead of skipping it), so the iterative pruning can shrink
    an already pruned output again.
    """
    pruned = 0
    for message in messages[:upto]:
        if not (isinstance(message, dict) and message.get("role") == "tool"):
            continue
        content = message.get("content")
        if not isinstance(content, str) or content == PRUNED_PLACEHOLDER:
            continue
        if count_tokens(content) <= threshold:
            continue
        message["content"] = truncate_text(content, threshold, head, tail)
        pruned += 1
    return pruned


# --- summarization ------------------------------------------------------------------


def summarization_budget(max_context: int | None) -> int:
    """Token budget for one summarization call given the context window.

    A quarter of the window is left for the transcript; the rest is
    reserved for the generated checkpoint and the request overhead
    (system prompt, payload wrapper). Without a known window, a
    conservative default is used, so even a small local model never sees
    an oversized summarization request.
    """
    if not max_context or max_context <= 0:
        return DEFAULT_TRANSCRIPT_BUDGET
    # At least a minimal chunk for tiny windows.
    return max(1024, max_context // 4)


def checkpoint_share(budget: int) -> int:
    """Tokens the previous checkpoint may take in one call's payload."""
    return max(256, int(budget * CHECKPOINT_SHARE))


def _truncate_tokens(text: str, max_tokens: int) -> str:
    """Head-first truncation of ``text`` to ``max_tokens`` tokens.

    Used for the rolling previous checkpoint, whose size must stay
    bounded no matter how many compactions chained onto it.
    """
    if count_tokens(text) <= max_tokens:
        return text
    return truncate_text(text, max_tokens, max_tokens - 256, 256)


def _transcript_line(message: dict) -> str:
    """One transcript line: the message and its tool calls (truncated).

    Heavy contents and tool-call arguments are truncated (head + tail),
    so a single message can never blow up the transcript on its own.
    """
    role = str(message.get("role", "?"))
    content = message.get("content")
    if not isinstance(content, str):
        content = ""
    if count_tokens(content) > TRANSCRIPT_MESSAGE_TOKENS:
        content = truncate_text(content, TRANSCRIPT_MESSAGE_TOKENS, 1024, 1024)
    line = f"{role.upper()}: {content}"
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        arguments = str(function.get("arguments", ""))
        if count_tokens(arguments) > TRANSCRIPT_MESSAGE_TOKENS:
            arguments = truncate_text(arguments, TRANSCRIPT_MESSAGE_TOKENS, 1024, 1024)
        line += f" [tool_call {function.get('name', '')}({arguments})]"
    return line


def transcript_of(messages: list) -> str:
    """Flat transcript of messages for the summarization prompt.

    Heavy messages are truncated (head + tail), so the transcript of the
    middle slice can never exceed the summarization model's context just
    because the very messages it summarizes are huge. A transcript that
    is still too long *as a whole* is split into per-chunk transcripts by
    :func:`update_checkpoint` (chunked, rolling summarization).
    """
    return "\n".join(_transcript_line(message) for message in messages)


def _checkpoint_call(
    client, model: str, previous_summary: str | None, transcript: str, deadline=None
) -> str | None:
    """One stateless checkpoint call (no retries of its own).

    The call runs under ``deadline`` (the step's timeout): a blocking
    summarization request must never stall the run - the step watchdog
    covers every phase of a step, not only the streaming loop.

    The request **streams** with a per-chunk read timeout
    (:data:`CHECKPOINT_TIMEOUT`): a checkpoint call carries a huge
    prompt and generates a long checkpoint, so a slow local model can
    need minutes - a non-streaming call with the client's short read
    timeout aborts such a call mid-generation (the model keeps
    generating, the client gives up), and the failed compaction repeats
    the identical doomed call on every step (the compaction loop). With
    streaming the timeout applies per chunk: a slow-but-progressing
    generation is never cut off, only a truly wedged one aborts.
    """
    user_payload = (
        "### PREVIOUS CHECKPOINT:\n"
        f"{previous_summary or 'None (First compaction)'}\n\n"
        "### NEW CONVERSATION TURNS TO MERGE:\n"
        f"{transcript}"
    )
    content = ""
    with deadline_guard(deadline):
        stream = client.chat.completions.create(
            model=model,
            temperature=0.0,  # deterministic: prevent creative drift
            messages=[
                {"role": "system", "content": COMPACTION_SYSTEM_PROMPT},
                {"role": "user", "content": user_payload},
            ],
            stream=True,
            stream_options={"include_usage": True},
            timeout=CHECKPOINT_TIMEOUT,
        )
        for chunk in stream:
            for choice in getattr(chunk, "choices", None) or []:
                delta = getattr(choice, "delta", None)
                piece = getattr(delta, "content", None) if delta is not None else None
                if isinstance(piece, str):
                    content += piece
    return content


def _chunked_transcript(messages: list, budget: int) -> list[str]:
    """Split the transcript into chunks whose payload fits ``budget`` tokens.

    The messages are cut at message boundaries, so no tool call is split
    across chunks; a single message too heavy for one chunk (up to
    ``TRANSCRIPT_MESSAGE_TOKENS``, already truncated) is sent alone.
    """
    chunks: list[list[str]] = []
    current: list[str] = []
    size = 0
    for message in messages:
        line = _transcript_line(message)
        line_tokens = count_tokens(line)
        if current and size + line_tokens > budget:
            chunks.append(current)
            current = []
            size = 0
        if size + line_tokens > budget:
            # An oversized line on its own (it starts a fresh chunk):
            # sending it alone keeps the message whole - splitting it
            # would cut a tool call in half.
            chunks.append([line])
            continue
        current.append(line)
        size += line_tokens
    if current:
        chunks.append(current)
    return ["\n".join(chunk) for chunk in chunks]


def update_checkpoint(
    client,
    model: str,
    previous_summary: str | None,
    new_turns: list,
    max_context: int | None = None,
    deadline: float | None = None,
) -> str | None:
    """Merge the previous checkpoint with new turns via stateless calls.

    The previous checkpoint (if one exists) is passed along, so repeated
    compactions produce rolling updates instead of losing old context.
    A middle slice whose transcript would not fit the model's context
    window is summarized in chunks: each chunk merges into the checkpoint
    of the previous one, so no single call ever exceeds the window
    (``max_context``, the context limit of the model; without it a
    conservative default budget is used). The rolling checkpoint is
    bounded (``checkpoint_share`` of the call's budget, head-first
    truncated), so a checkpoint grown by many compactions can never push
    the transcript of the next chunk out of the call's budget.

    ``deadline`` (a ``time.monotonic()`` value) bounds every blocking
    call: when it passes, :exc:`~coding_harness.deadline.DeadlineExceeded`
    is raised (the caller - the step - reports the cancellation; the
    history is kept untouched).

    Returns the updated checkpoint markdown (empty for an empty reply),
    or None when a call failed permanently (after the retries): a
    transient proxy failure must not crash the whole run.
    """
    budget = summarization_budget(max_context)
    # The transcript budget leaves room for the checkpoint share too (the
    # rolling previous checkpoint rides along in the same payload), so a
    # chunk is sized for the whole payload: the call never exceeds it.
    # A single transcript line too heavy for one chunk is sent alone as
    # its own chunk (see _chunked_transcript), so no message is ever
    # split across chunks.
    #
    # The chunk budget is the *full* call budget (not the reduced one):
    # an oversized line is sent alone anyway, and reducing the budget
    # would split a line that still fits the call - the payload budget
    # (system + checkpoint share + transcript share) is what bounds it.
    chunks = _chunked_transcript(new_turns, budget) or [""]
    summary_limit = min(checkpoint_share(budget), MAX_SUMMARY_TOKENS)
    # The first chunk merges the previous checkpoint (rolling update);
    # later chunks chain onto the checkpoint of the chunk before them.
    summary = previous_summary
    for chunk in chunks:
        previous = summary  # bind the rolling checkpoint for the lambda
        if previous and count_tokens(previous) > summary_limit:
            # A rolling checkpoint grown beyond the share: compact it
            # head-first so the next call's transcript still fits.
            previous = _truncate_tokens(previous, summary_limit)

        def _call(chunk: str = chunk, previous: str | None = previous) -> str | None:
            return _checkpoint_call(client, model, previous, chunk, deadline)

        try:
            # The retry count is bounded (CHECKPOINT_MAX_RETRY < the
            # shared MAX_RETRY): every failed attempt burns a full
            # timeout window, and a checkpoint call that fails once is
            # very unlikely to succeed on an identical retry.
            summary = _retry_request(_call, max_retry=CHECKPOINT_MAX_RETRY)
        except DeadlineExceeded:
            # The step deadline passed: not a transient failure - the
            # exception propagates so the caller cancels the step (the
            # history is kept untouched).
            raise
        except Exception:  # noqa: BLE001 - any request failure is retried
            return None
    return summary


# --- session log ----------------------------------------------------------------------


def iter_events(path: str) -> Iterator[dict]:
    """Yield the parsed JSON events of a session file.

    Empty and damaged lines (e.g. a crash in the middle of a write) are
    skipped, so reading a session file never fails on partial content.
    """
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def replay_messages(path: str) -> list[dict]:
    """Extract the conversation messages from a session file (resume support).

    Only ``type: "message"`` events are returned; metadata events such as
    ``compaction`` or ``prune`` are skipped (the compacted ``messages``
    list is self-contained, so a resume run does not need the old events
    bookkeeping for compaction correctness). Damaged lines (e.g. a crash
    in the middle of a write) are skipped, so a resume never fails.
    """
    messages: list[dict] = []
    for event in iter_events(path):
        if event.get("type") != "message":
            continue
        message = event.get("message")
        if isinstance(message, dict):
            messages.append(message)
    return messages


class SessionLog:
    """Append-only JSON-lines log of every conversation exchange.

    Each line tags one event by ``type`` (``message``, ``compaction``,
    ``prune``, ...), so the exchanges of a session can be replayed and
    the compaction points inspected. New events are appended with a
    single ``write`` + ``flush`` (cheap even for marathon sessions); a
    failed append triggers an atomic rewrite of the whole log, so a
    transient write failure never leaves a half-written file behind.

    When the file already exists (a resumed session), the previously
    logged events are loaded into memory and appended after them, so
    they would otherwise be duplicated.
    """

    def __init__(self, path: str):
        self.path = path
        self._events: list[dict] = []
        self._fd: int | None = None
        self.load()

    def load(self) -> None:
        """Load events from an existing session file (if any).

        A damaged line is skipped; a missing file simply starts a new log.
        """
        if not os.path.exists(self.path):
            return
        self._events.extend(iter_events(self.path))

    def append(self, event: dict) -> None:
        record = {"ts": time.time(), **event}
        self._events.append(record)
        line = json.dumps(record) + "\n"
        try:
            self._append_line(line)
        except OSError:
            # The append failed (e.g. the file was replaced underneath
            # us): rebuild the whole log atomically instead.
            self._close_handle()
            write_atomic(self.path, self._render(), private=True)
            self._open_handle()

    def _append_line(self, line: str) -> None:
        """Append one JSON line (open once, write + flush)."""
        if self._fd is None:
            self._fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        os.write(self._fd, line.encode("utf-8"))
        os.fsync(self._fd)

    def _open_handle(self) -> None:
        self._fd = os.open(self.path, os.O_WRONLY | os.O_APPEND, 0o600)

    def _close_handle(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None

    def _render(self) -> str:
        return "".join(json.dumps(e) + "\n" for e in self._events)

    def log_message(self, message: dict) -> None:
        """Log one conversation message, tagged by its role."""
        self.append(
            {
                "type": "message",
                "role": message.get("role"),
                "message": message,
            }
        )

    def events(self) -> list[dict]:
        """All logged events so far."""
        return list(self._events)

    def events_since(self, compaction_index: int) -> list[dict]:
        """Events after the compaction at ``compaction_index`` (-1: from start)."""
        return self._events[compaction_index + 1 :]

    def truncate_from(self, index: int) -> None:
        """Drop every event from ``index`` on and rewrite the file atomically.

        Used when a resumed session stops replaying: the old events have
        already been replayed, so keeping them would duplicate them in
        the session log (and in the next replay).
        """
        del self._events[index:]
        self._close_handle()
        try:
            write_atomic(self.path, self._render(), private=True)
        except OSError:
            return
        if self._events:
            self._open_handle()

    def delete(self) -> None:
        """Remove the session file (and reset the in-memory events)."""
        self._close_handle()
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass
        self._events = []


def repair_tool_responses(messages: list) -> None:
    """Complete assistant tool calls whose tool responses are missing.

    An interrupted run can leave a ``tool_calls`` assistant message whose
    ``tool`` responses were never executed (a crash, a Ctrl-C between the
    tool calls, or a compaction that dropped one of the responses).
    Inference servers reject such a history (HTTP 400: "an assistant
    message that made tool calls cannot be continued"), so every missing
    response is completed with an error message here: the conversation
    stays valid and the model can re-run the call if it needs the result.

    Used both when a resumed session is replayed (an interrupted tool
    execution) and after every compaction (the recent slice is kept
    verbatim and may hold an incomplete tool group of its own).
    """
    responded: set = {
        m.get("tool_call_id")
        for m in messages
        if isinstance(m, dict) and m.get("role") == "tool"
    }
    for message in messages:
        if not (isinstance(message, dict) and message.get("role") == "assistant"):
            continue
        for call in message.get("tool_calls") or []:
            call_id = call.get("id")
            if call_id is None or call_id in responded:
                continue
            responded.add(call_id)
            name = (call.get("function") or {}).get("name", "the tool")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": (
                        f"Error: the result of {name} was never recorded: the "
                        "previous run was interrupted during tool execution. "
                        "Re-run the call if you still need its result."
                    ),
                }
            )


def summary_hash(text: str) -> str:
    """SHA-256 of a checkpoint summary (stamped into the session log)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- the compactor ----------------------------------------------------------------------


class Compactor:
    """Decides when (and how) the conversation history is compacted."""

    def __init__(
        self,
        client: Any,
        model: str,
        max_context: int | None = None,
        *,
        keep_recent: int = KEEP_RECENT_MESSAGES,
        min_remaining: int = MIN_REMAINING_TOKENS,
        session_log: SessionLog | None = None,
    ):
        self.client = client
        self.model = model
        self.max_context = max_context
        self.keep_recent = keep_recent
        self.min_remaining = min_remaining
        self.session_log = session_log
        self.previous_summary: str | None = None
        self.last_compaction_index = -1
        self.summary_tokens = 0

    # --- budget ---------------------------------------------------------------

    def tokens(self, messages: list, prompt_tokens: int | None = None) -> int | None:
        """Tokens the next request will use (proxy value preferred)."""
        return current_tokens(messages, prompt_tokens)

    def should_compact(self, tokens: int | None) -> bool:
        return tokens is not None and needs_compaction(
            tokens, self.max_context, self.min_remaining
        )

    def pending_events(self) -> list[dict]:
        """Logged events since the last compaction (or the session start)."""
        if self.session_log is None:
            return []
        return self.session_log.events_since(self.last_compaction_index)

    # --- compaction -------------------------------------------------------------

    def force_compact(
        self,
        messages: list,
        prompt_tokens: int | None = None,
        on_summary=None,
        on_start=None,
        deadline: float | None = None,
        on_failure=None,
    ) -> bool:
        """Compact ``messages`` regardless of the budget (the ``/compact``
        command).

        True when the history was modified; False when it cannot be
        compacted (too short, or nothing removable between the protected
        head and the recent messages) - the automatic thresholds play no
        role here. ``on_start`` (optional) is called when the compaction
        really begins (the no-op cases never fire it), so the UI can show
        a progress message while the potentially long work runs.
        ``deadline`` (optional, a ``time.monotonic()`` value) bounds the
        blocking summarization calls; when it passes the run is not
        stalled (see :func:`update_checkpoint`). ``on_failure``
        (optional) receives a message when the summarization failed
        permanently (the history is kept): the caller reports it instead
        of silently triggering the same doomed compaction again.
        """
        return self._compact(
            messages,
            prompt_tokens,
            on_summary,
            force=True,
            on_start=on_start,
            deadline=deadline,
            on_failure=on_failure,
        )

    def compact(
        self,
        messages: list,
        prompt_tokens: int | None = None,
        on_summary=None,
        on_start=None,
        deadline: float | None = None,
        on_failure=None,
    ) -> bool:
        """Compact ``messages`` in place if the budget is exceeded.

        ``messages[0]`` (the system prompt) and ``messages[1]`` (the
        initial user goal) are always kept verbatim. Returns True when
        the history was modified. ``on_summary`` (optional) receives the
        checkpoint markdown so the UI can display it; ``on_start``
        (optional) is called when the compaction really begins, so the
        UI can show a progress message during the (potentially long) work.
        ``deadline`` (optional, a ``time.monotonic()`` value) bounds the
        blocking summarization calls; when it passes the run is not
        stalled (see :func:`update_checkpoint`). ``on_failure``
        (optional) receives a message when the summarization failed
        permanently (the history is kept): the caller reports it instead
        of silently triggering the same doomed compaction again.
        """
        return self._compact(
            messages,
            prompt_tokens,
            on_summary,
            force=False,
            on_start=on_start,
            deadline=deadline,
            on_failure=on_failure,
        )

    def _recent_target(self, messages: list, local_after: int) -> int:
        """Recent-slice token target for the iterative recent pruning.

        When the whole history (after the older-messages pruning) still
        does not fit the budget - and the middle slice was already
        pruned to its floor, so pruning it further is a no-op - the only
        context left to shrink is the recent slice itself. Its outputs
        are then shrunk iteratively (oldest first) until the local
        estimate fits or nothing above ``HEAVY_RECENT_TOOL_TOKENS`` is
        left to prune. Without a known window the history is kept
        verbatim (there is no budget to satisfy).
        """
        if not self.max_context or not self.should_compact(local_after):
            return 0
        target = local_after - max(0, local_after - self.max_context)
        return max(0, math.ceil(target * 0.95))

    def _compact(
        self,
        messages: list,
        prompt_tokens: int | None = None,
        on_summary=None,
        force: bool = False,
        on_start=None,
        deadline: float | None = None,
        on_failure=None,
    ) -> bool:
        """The shared compaction body (see :meth:`compact`/:meth:`force_compact`).

        With ``force`` the budget check is skipped: the history is compacted
        on the user's request (the ``/compact`` command), while the
        automatic path only compacts when ``should_compact`` says the
        budget is exceeded.
        """
        tokens = current_tokens(messages, prompt_tokens)
        # The user forced the compaction (the ``/compact`` command): the
        # budget check does not apply.
        if not force and not self.should_compact(tokens):
            return False

        # The first index that may be removed, and the start of the recent
        # window that is always kept verbatim.
        boundary = self._protected_boundary(messages)
        recent_start = safe_boundary(messages, max(0, len(messages) - self.keep_recent))
        if recent_start <= boundary:
            # Nothing removable between the protected head and the recent
            # messages: the history is all critical context.
            return False

        # The compaction really starts now: report it before the (potentially
        # long) pruning and summarization so the user sees that something is
        # happening instead of a seemingly stuck terminal.
        if on_start is not None:
            on_start()

        # Local estimate before pruning: used to translate the pruning
        # reduction into the proxy's scale (see below).
        local_before = estimate_tokens(messages)

        # Prune heavy tool outputs in the older messages first: often the
        # history fits into the budget without any summarization.
        pruned = prune_tool_outputs(messages, recent_start)
        if self.session_log is not None and pruned:
            self.session_log.append(
                {
                    "type": "prune",
                    "tool_outputs_pruned": pruned,
                    "messages_scanned": recent_start,
                }
            )

        # Heavy tool outputs pruned: the history may fit into the budget now.
        #
        # The local tiktoken estimate UNDERESTIMATES the real request size:
        # it excludes the system prompt, the tools definition and the
        # per-message encoding overhead, while the proxy value (the
        # server's exact prompt_tokens) includes all of it. Checking only
        # the local estimate can therefore declare the history "in budget"
        # while the next request still exceeds the window (HTTP 400), which
        # kills the run. The pruning reduction is translated into the
        # proxy's scale so the post-prune check uses the authoritative
        # measure whenever the proxy value is consistent with the local
        # estimate (a reasonable, bounded overhead). An implausibly large
        # gap means the proxy value does not describe this history, and the
        # local estimate is trusted instead.
        local_after = estimate_tokens(messages)
        reduced = local_before - local_after
        estimated = local_after
        if prompt_tokens is not None:
            overhead = prompt_tokens - local_before
            limit = self.max_context or 0
            # A consistent proxy value differs from the local estimate by a
            # bounded overhead (system prompt + tools + encoding). Anything
            # beyond half the window is not this history's overhead.
            if limit and overhead <= limit // 2:
                estimated = prompt_tokens - reduced
        if (
            not force
            and not self.should_compact(estimated)
            and not self.should_compact(local_after)
        ):
            # Pruning brought the history back into budget: no summarization
            # needed (a forced compaction always continues to summarize).
            return pruned > 0
        tokens = max(estimated, local_after)

        # The history is still over budget after the first pruning pass.
        # When the recent slice itself carries the weight (the middle was
        # already pruned to its floor, so the next pass prunes nothing
        # new), the recent tool outputs are shrunk iteratively - oldest
        # first, above a much larger threshold - so a huge recent output
        # (a whole file read) cannot pin the history over the budget
        # forever: without this the compaction loops (prune nothing ->
        # summarize -> the recent slice alone still exceeds the window).
        recent_pruned = 0
        recent_target = self._recent_target(messages, local_after)
        if recent_target > 0:
            threshold = HEAVY_RECENT_TOOL_TOKENS
            head = max(64, PRUNE_HEAD_TOKENS)
            tail = max(64, PRUNE_TAIL_TOKENS)
            while estimate_tokens(messages) > recent_target:
                if max_tool_tokens(messages, len(messages)) <= threshold:
                    break  # nothing above the threshold is left to shrink
                _prune_pass(messages, len(messages), threshold, head, tail)
                recent_pruned += 1
                threshold = max(64, int(threshold * 0.75))
                head = max(64, int(head * 0.75))
                tail = max(64, int(tail * 0.75))
            if self.session_log is not None and recent_pruned:
                self.session_log.append(
                    {
                        "type": "prune",
                        "tool_outputs_pruned": recent_pruned,
                        "messages_scanned": len(messages),
                        "recent_slice": True,
                    }
                )
            local_after = estimate_tokens(messages)
            if prompt_tokens is not None:
                overhead = prompt_tokens - local_before
                limit = self.max_context or 0
                if limit and overhead <= limit // 2:
                    estimated = prompt_tokens - (local_before - local_after)
            tokens = max(estimated, local_after)
            # The recent pruning brought the history back into budget:
            # the history fits now, no summarization needed (a forced
            # compaction always continues to summarize).
            if (
                not force
                and not self.should_compact(estimated)
                and not self.should_compact(local_after)
            ):
                return pruned > 0 or recent_pruned > 0

        # Summarize the middle slice (everything before the recent messages,
        # after the protected head). The summarization call itself must fit
        # the model's context window, so a huge slice is summarized in
        # chunks (rolling updates), never in one oversized request.
        middle = messages[boundary:recent_start]
        summary = update_checkpoint(
            self.client,
            self.model,
            self.previous_summary,
            middle,
            self.max_context,
            deadline,
        )
        if summary is None or not summary.strip():
            # The summarization failed permanently (None) or came back
            # empty: either way, replacing the history would lose
            # information. Keep it (with the pruned outputs, if any).
            #
            # Report the failure (when a hook is given): without this
            # the history stays over budget and the next step triggers
            # the same doomed summarization again - the compaction loop
            # (every step burning a full timeout window on the failed
            # call, the run too slow to be usable). The caller decides
            # how to surface it (a warning for the user, a note for the
            # model).
            if on_failure is not None:
                if summary is None:
                    on_failure(
                        "the context compaction could not summarize the "
                        "conversation (the summarization call failed)"
                    )
                else:
                    on_failure(
                        "the context compaction got an empty checkpoint from the model"
                    )
            return pruned > 0

        # Replace the history with
        # [system_prompt, summary_message, *recent_messages].
        head = messages[:boundary]
        summary_message = {"role": "user", "content": _SUMMARY_NOTE + summary}
        messages[:] = [*head, summary_message, *messages[recent_start:]]

        # The recent slice is kept verbatim and may hold an incomplete
        # tool group of its own (an interrupted run: the assistant
        # called two tools but only the first response was executed).
        # Such a history is rejected by inference servers (HTTP 400), so
        # the missing tool responses are completed right here - the same
        # repair the resume path performs.
        repair_tool_responses(messages)

        # Show what the conversation becomes after compaction: the
        # system prompt and the initial goal are kept at the top.
        if on_summary is not None:
            kept_head = "\n\n".join(
                str(m.get("content"))
                for m in messages[:boundary]
                if isinstance(m.get("content"), str) and m.get("content")
            )
            on_summary(f"{kept_head}\n\n{summary}" if kept_head else summary)

        self.previous_summary = summary
        self.summary_tokens = count_tokens(summary_message["content"])
        if self.session_log is not None:
            # The events processed are everything since the previous
            # compaction (or the start of the session).
            processed = len(self.pending_events())
            self.session_log.append(
                {
                    "type": "compaction",
                    "summary_hash": summary_hash(summary),
                    "tokens_before": tokens,
                    "summary_tokens": self.summary_tokens,
                    "events_processed": processed,
                    "messages_replaced": len(middle),
                    "summary": summary,
                }
            )
            # The compaction event itself marks the start of the next
            # "pending" range: the following summary message and all
            # later exchanges are processed by the next compaction.
            self.last_compaction_index = len(self.session_log.events()) - 1
            self.session_log.log_message(summary_message)
        return True

    def _protected_boundary(self, messages: list) -> int:
        """First index that may be pruned or summarized.

        The system prompt and the initial user goal (the first two
        messages) are protected; the boundary is additionally moved back
        so no assistant tool-call group is split.
        """
        boundary = min(2, len(messages) - 1) if len(messages) > 1 else len(messages)
        return safe_boundary(messages, boundary)


def maybe_compact(
    client: Any,
    model: str,
    messages: list,
    compactor: Compactor | None = None,
    max_context: int | None = None,
    prompt_tokens: int | None = None,
    on_summary=None,
) -> bool:
    """Convenience wrapper: create a :class:`Compactor` and compact once.

    Returns True when the history was compacted.
    """
    compactor = compactor or Compactor(client, model, max_context)
    return compactor.compact(messages, prompt_tokens, on_summary)
