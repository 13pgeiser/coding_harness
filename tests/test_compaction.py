"""Tests for the client-side context compaction in coding_harness.compaction."""

import json
import os
import time
from types import SimpleNamespace
from unittest import mock

import pytest
from conftest import fake_chunk, fake_client, fake_stream
from conftest import make_msg as msg
from conftest import make_tool_call as tool_call

from coding_harness import compaction
from coding_harness import retry as retry_module
from coding_harness.compaction import (
    COMPACTION_SYSTEM_PROMPT,
    DEFAULT_TRANSCRIPT_BUDGET,
    Compactor,
    SessionLog,
    checkpoint_share,
    current_tokens,
    estimate_tokens,
    maybe_compact,
    message_tokens,
    needs_compaction,
    prune_tool_outputs,
    replay_messages,
    safe_boundary,
    summarization_budget,
    summary_hash,
    transcript_of,
    truncate_text,
    update_checkpoint,
)
from coding_harness.tokens import count_tokens

# --- helpers ------------------------------------------------------------------


def heavy(text="x", n=40000):
    """A tool output far above HEAVY_TOOL_TOKENS (1024)."""
    return text * n


# --- token measurement ---------------------------------------------------------


def test_message_tokens_counts_content_and_tool_calls():
    m = msg("assistant", "hello", tool_calls=[tool_call(arguments='{"path": "f"}')])
    assert message_tokens(m) > 0
    plain = msg("user", "hello")
    assert message_tokens(m) > message_tokens(plain)


def test_message_tokens_handles_missing_content_and_tool_calls():
    assert message_tokens({"role": "user"}) >= 4
    m = msg("assistant", None, tool_calls=[{"function": {}}])
    assert isinstance(message_tokens(m), int)


def test_estimate_tokens_sums_messages():
    messages = [msg("user", "a" * 100), msg("assistant", "b" * 100)]
    assert estimate_tokens(messages) == sum(message_tokens(m) for m in messages)


def test_current_tokens_prefers_proxy_value():
    messages = [msg("user", "a" * 100)]
    assert current_tokens(messages, 1234) == 1234
    assert current_tokens(messages, None) == estimate_tokens(messages)


# --- needs_compaction -----------------------------------------------------------


def test_needs_compaction_margin_condition():
    """remaining margin < 24000 triggers compaction, even below 80%."""
    # margin = 23999 < 24000: compact.
    assert needs_compaction(76001, 100000) is True
    # margin = 24000 exactly: not below the threshold.
    assert needs_compaction(76000, 100000) is False
    # A tiny margin always triggers, far below the 80% ratio.
    assert needs_compaction(99999, 100000) is True
    # Custom margin.
    assert needs_compaction(90, 100, min_remaining=24000) is True
    assert needs_compaction(10, 100, min_remaining=5) is False
    assert needs_compaction(50, 100, min_remaining=5) is False


def test_needs_compaction_ratio_condition():
    """current context > 0.8 * max_context triggers compaction."""
    # 80.001% > 80%: compact (margin is 19999 < 24000 anyway).
    assert needs_compaction(80001, 100000) is True
    # Strictly above the 80% line, with a margin large enough that only
    # the ratio condition can trigger.
    assert needs_compaction(81, 100, min_remaining=10) is True
    assert needs_compaction(80, 100, min_remaining=10) is False  # exactly 80%: no


def test_needs_compaction_neither_condition():
    """Below both thresholds: no compaction."""
    assert needs_compaction(60, 100, min_remaining=10) is False
    assert needs_compaction(50000, 100000) is False  # 50% and margin 50000


def test_needs_compaction_without_context_is_false():
    assert needs_compaction(10**9, None) is False
    assert needs_compaction(10**9, 0) is False
    assert needs_compaction(10**9, -5) is False


# --- safe_boundary ----------------------------------------------------------------


def test_safe_boundary_leaves_non_tool_boundary_alone():
    messages = [msg("user", "a"), msg("assistant", "b")]
    assert safe_boundary(messages, 1) == 1
    assert safe_boundary(messages, 0) == 0


def test_safe_boundary_extends_over_single_tool_response():
    messages = [
        msg("user", "a"),
        msg("assistant", None, tool_calls=[tool_call()]),
        msg("tool", "result", tool_call_id="c1"),
    ]
    # Boundary 2 would orphan the tool message: include its assistant.
    assert safe_boundary(messages, 2) == 1


def test_safe_boundary_extends_over_multi_tool_group():
    messages = [
        msg("user", "a"),
        msg("assistant", None, tool_calls=[tool_call("c1"), tool_call("c2")]),
        msg("tool", "r1", tool_call_id="c1"),
        msg("tool", "r2", tool_call_id="c2"),
    ]
    # Boundary 3 (second tool response): extend back to the assistant.
    assert safe_boundary(messages, 3) == 1
    # Boundary 2 (first tool response): also extend to the assistant —
    # the whole call group must stay together.
    assert safe_boundary(messages, 2) == 1


def test_safe_boundary_stops_at_previous_tool_response():
    """A complete earlier group means the split before is fine."""
    messages = [
        msg("user", "a"),
        msg("assistant", None, tool_calls=[tool_call("c1")]),
        msg("tool", "r1", tool_call_id="c1"),
        msg("assistant", "text"),
        msg("assistant", None, tool_calls=[tool_call("c2")]),
        msg("tool", "r2", tool_call_id="c2"),
    ]
    # Boundary 5 (tool r2) extends to assistant 4; message 3 is a plain
    # assistant message, so the group of 4 is complete there: stop.
    assert safe_boundary(messages, 5) == 4


def test_safe_boundary_handles_orphaned_tool_message():
    messages = [msg("user", "a"), msg("tool", "orphan", tool_call_id="c1")]
    # No assistant message before the tool response: stop at 0.
    assert safe_boundary(messages, 1) == 0


def test_safe_boundary_clamps_negative():
    messages = [msg("user", "a")]
    assert safe_boundary(messages, -3) == 0
    # Out of range boundaries are clamped, never raise.
    assert safe_boundary(messages, 5) == 0


# --- truncate_text / prune_tool_outputs ------------------------------------------


def test_truncate_text_short_unchanged():
    assert truncate_text("short text", 100, 10, 10) == "short text"


def test_truncate_text_keeps_head_and_tail():
    text = "a" * 4000
    result = truncate_text(text, 100, 40, 40)
    assert "tokens pruned" in result
    assert result.startswith("a" * 100)
    assert result.endswith("a" * 100)


def test_truncate_text_zero_max_is_noop():
    text = "a" * 4000
    assert truncate_text(text, 0, 40, 40) == text


def test_truncate_text_char_fallback(monkeypatch):
    monkeypatch.setattr(
        "coding_harness.tokens.get_encoder",
        lambda: None,
    )
    monkeypatch.setattr(compaction, "count_tokens", lambda text: max(1, len(text) // 4))
    text = "b" * 4000
    result = truncate_text(text, 100, 10, 10)
    assert "characters pruned" in result
    assert result.startswith("b" * 40)
    assert result.endswith("b" * 40)
    # Short text (below the char budget) is left alone.
    short = "b" * 10
    assert truncate_text(short, 100, 10, 10) == short


def test_prune_tool_outputs_truncates_heavy_only():
    messages = [
        msg("tool", heavy(), tool_call_id="c1"),
        msg("tool", "tiny output", tool_call_id="c2"),
        msg("assistant", "not a tool message"),
    ]
    pruned = prune_tool_outputs(messages, len(messages))
    assert pruned == 1
    assert "tokens pruned" in messages[0]["content"]
    assert messages[1]["content"] == "tiny output"


def test_prune_tool_outputs_skips_already_pruned():
    messages = [
        msg("tool", "[... 500 tokens pruned ...]\nhead\ntail", tool_call_id="c1"),
        msg(
            "tool",
            compaction.PRUNED_PLACEHOLDER,
            tool_call_id="c2",
        ),
        msg("tool", None, tool_call_id="c3"),
    ]
    assert prune_tool_outputs(messages, 3) == 0


def test_prune_tool_outputs_respects_upto():
    messages = [msg("tool", heavy(), tool_call_id="c1")]
    assert prune_tool_outputs(messages, 0) == 0
    assert messages[0]["content"] == heavy()


# --- transcript_of ------------------------------------------------------------------


def test_transcript_of_includes_tool_calls():
    messages = [
        msg("user", "do the thing"),
        msg(
            "assistant", None, tool_calls=[tool_call(name="run_shell", arguments="{}")]
        ),
        msg("tool", "output"),
    ]
    transcript = transcript_of(messages)
    assert "USER: do the thing" in transcript
    assert "ASSISTANT:  [tool_call run_shell({})]" in transcript
    assert "TOOL: output" in transcript


def test_transcript_of_handles_non_string_content():
    assert transcript_of([{"role": "user"}]) == "USER: "


def test_transcript_of_truncates_heavy_messages():
    """The transcript truncates huge messages (and tool arguments) (H3)."""
    big = "word " * 8000  # ~8000 tokens
    messages = [
        msg("tool", big, tool_call_id="t1"),
        msg(
            "assistant",
            None,
            tool_calls=[tool_call(name="write_file", arguments=big)],
        ),
    ]
    transcript = transcript_of(messages)
    # Both the tool content and the tool-call arguments are truncated.
    assert "tokens pruned" in transcript
    assert transcript.count("tokens pruned") == 2
    assert transcript.count("word") < big.count("word")


# --- update_checkpoint ----------------------------------------------------------------


def test_update_checkpoint_sends_deterministic_request():
    client = fake_client("## Primary Goal\nfix the bug")
    turns = [msg("user", "goal"), msg("assistant", "working on it")]
    result = update_checkpoint(client, "m", "previous checkpoint", turns)
    assert result == "## Primary Goal\nfix the bug"
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "m"
    assert kwargs["temperature"] == 0.0
    messages = kwargs["messages"]
    assert messages[0] == {"role": "system", "content": COMPACTION_SYSTEM_PROMPT}
    assert "### PREVIOUS CHECKPOINT:\nprevious checkpoint" in messages[1]["content"]
    assert "USER: goal" in messages[1]["content"]


def test_update_checkpoint_first_compaction_marker():
    client = fake_client()
    update_checkpoint(client, "m", None, [])
    payload = client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert "None (First compaction)" in payload


def test_update_checkpoint_empty_content_becomes_empty_string():
    client = mock.MagicMock()
    client.chat.completions.create.return_value = iter(
        [
            SimpleNamespace(
                usage=None,
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content=None), finish_reason=None
                    )
                ],
            )
        ]
    )
    assert update_checkpoint(client, "m", None, []) == ""


def test_update_checkpoint_returns_none_on_permanent_failure(monkeypatch):
    """A proxy that fails after the retries yields None, not an exception (H3).

    The retry count of the checkpoint call is bounded (CHECKPOINT_MAX_RETRY
    < the shared MAX_RETRY): every failed attempt burns a full timeout
    window, and an identical retry of a failed checkpoint call is very
    unlikely to succeed (the compaction-loop regression: the failed call
    repeated on every step).
    """
    monkeypatch.setattr(retry_module.time, "sleep", lambda s: None)
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = RuntimeError("proxy exploded")
    assert update_checkpoint(client, "m", None, []) is None
    assert (
        client.chat.completions.create.call_count == compaction.CHECKPOINT_MAX_RETRY + 1
    )
    assert compaction.CHECKPOINT_MAX_RETRY < retry_module.MAX_RETRY


def test_update_checkpoint_retries_transient_failure(monkeypatch):
    """The first attempt fails, the retry succeeds."""
    monkeypatch.setattr(retry_module.time, "sleep", lambda s: None)
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = [
        RuntimeError("proxy exploded"),
        fake_stream("### CHECKPOINT\nnew state"),
    ]
    result = update_checkpoint(client, "m", None, [])
    assert result == "### CHECKPOINT\nnew state"
    assert client.chat.completions.create.call_count == 2


# --- SessionLog --------------------------------------------------------------------------


def test_session_log_appends_typed_jsonl(tmp_path):
    path = str(tmp_path / "session.jsonl")
    log = SessionLog(path)
    log.log_message(msg("user", "hello"))
    log.append({"type": "compaction", "summary": "s"})
    with open(path, encoding="utf-8") as f:
        lines = [json.loads(line) for line in f]
    assert [line["type"] for line in lines] == ["message", "compaction"]
    assert lines[0]["role"] == "user"
    assert "ts" in lines[0]
    assert log.events() == lines


def test_session_log_events_since(tmp_path):
    log = SessionLog(str(tmp_path / "s.jsonl"))
    log.log_message(msg("user", "a"))  # 0
    log.append({"type": "compaction"})  # 1
    log.log_message(msg("user", "b"))  # 2
    assert len(log.events_since(-1)) == 3
    assert len(log.events_since(1)) == 1
    assert log.events_since(2) == []


def test_session_log_reloads_existing_file(tmp_path):
    """A resumed session does not duplicate the previously logged events."""
    path = str(tmp_path / "session.jsonl")
    first = SessionLog(path)
    first.log_message(msg("user", "hello"))
    first.append({"type": "compaction"})
    second = SessionLog(path)  # resumes the same file
    second.log_message(msg("assistant", "world"))
    with open(path, encoding="utf-8") as f:
        lines = [json.loads(line) for line in f]
    assert [e["type"] for e in lines] == ["message", "compaction", "message"]
    assert lines[0]["message"]["content"] == "hello"


def test_session_log_load_skips_damaged_lines(tmp_path):
    path = str(tmp_path / "session.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        f.write('{"type": "message", "message": {"role": "user"}}\n')
        f.write("{broken\n")  # a crashed write: half a JSON line
        f.write("\n")  # an empty line
    log = SessionLog(path)
    assert len(log.events()) == 1


def test_session_log_delete(tmp_path):
    path = str(tmp_path / "session.jsonl")
    log = SessionLog(path)
    log.log_message(msg("user", "hello"))
    log.delete()
    assert not os.path.exists(path)
    assert log.events() == []
    log.delete()  # deleting twice is fine


def test_session_log_missing_file_starts_empty(tmp_path):
    log = SessionLog(str(tmp_path / "does-not-exist.jsonl"))
    assert log.events() == []


# --- replay_messages -------------------------------------------------------------


def test_replay_messages_extracts_only_message_events(tmp_path):
    path = str(tmp_path / "session.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"type": "compaction", "summary": "s"}) + "\n")
        f.write(
            json.dumps(
                {"type": "message", "role": "user", "message": msg("user", "goal")}
            )
            + "\n"
        )
        f.write(json.dumps({"type": "prune", "tool_outputs_pruned": 2}) + "\n")
        f.write(
            json.dumps(
                {
                    "type": "message",
                    "role": "assistant",
                    "message": msg("assistant", "checkpoint"),
                }
            )
            + "\n"
        )
    assert replay_messages(path) == [
        msg("user", "goal"),
        msg("assistant", "checkpoint"),
    ]


def test_replay_messages_skips_broken_lines(tmp_path):
    path = str(tmp_path / "session.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        f.write("{truncated\n")
        f.write("\n")  # an empty line
        f.write(json.dumps({"type": "message", "message": "not a dict"}) + "\n")
        f.write(json.dumps({"type": "message", "message": msg("user", "ok")}) + "\n")
    assert replay_messages(path) == [msg("user", "ok")]


# --- Compactor: budget ---------------------------------------------------------------


def make_compactor(tmp_path, max_context=100, **kwargs):
    log = SessionLog(str(tmp_path / "session.jsonl"))
    return Compactor(fake_client(), "m", max_context, session_log=log, **kwargs)


def test_compactor_tokens_prefers_proxy(tmp_path):
    c = make_compactor(tmp_path)
    assert c.tokens([msg("user", "x")], 555) == 555
    assert c.tokens([msg("user", "x")], None) == estimate_tokens([msg("user", "x")])


def test_compactor_should_compact(tmp_path):
    c = make_compactor(tmp_path, max_context=100)
    assert c.should_compact(90) is True
    # Below 80% but still more than min_remaining (24000) away: compact.
    assert c.should_compact(10) is True
    c2 = make_compactor(tmp_path, max_context=100, min_remaining=5)
    assert c2.should_compact(10) is False
    assert c2.should_compact(90) is True
    assert c2.should_compact(None) is False


def test_compactor_without_max_context_never_compacts(tmp_path):
    c = make_compactor(tmp_path, max_context=None)
    messages = [msg("system", "sys"), msg("user", "goal")]
    assert c.compact(messages, 10**9) is False


def test_compactor_pending_events(tmp_path):
    c = make_compactor(tmp_path)
    c.session_log.log_message(msg("user", "a"))
    c.session_log.log_message(msg("assistant", "b"))
    assert len(c.pending_events()) == 2
    # Without a session log: no events.
    c2 = Compactor(fake_client(), "m", 100)
    assert c2.pending_events() == []


# --- Compactor: compaction ----------------------------------------------------------------


def test_compact_no_op_below_threshold(tmp_path):
    c = make_compactor(tmp_path, max_context=100000)
    messages = [msg("system", "sys"), msg("user", "goal")]
    assert c.compact(messages, 10) is False


def test_compact_prunes_heavy_tool_outputs_first(tmp_path):
    """No LLM call is needed when pruning the old tool outputs suffices."""
    c = make_compactor(tmp_path, max_context=100000)
    messages = [
        msg("system", "sys"),
        msg("user", "goal"),
        msg("assistant", None, tool_calls=[tool_call()]),
        msg("tool", heavy(), tool_call_id="c1"),
        msg("assistant", "a"),
        msg("user", "b"),
        msg("assistant", "c"),
        msg("user", "d"),
    ]
    # The proxy says we are over budget, but after pruning we fit.
    assert c.compact(messages, 90000) is True
    assert "tokens pruned" in messages[3]["content"]
    # No summarization happened.
    c.client.chat.completions.create.assert_not_called()
    # The prune was logged.
    prunes = [e for e in c.session_log.events() if e["type"] == "prune"]
    assert len(prunes) == 1


def test_compact_prune_alone_when_still_over_budget_but_nothing_left(tmp_path):
    """The history is all critical context: only pruning happened."""
    c = make_compactor(tmp_path, max_context=100, min_remaining=5)
    messages = [
        msg("system", "sys"),
        msg("user", heavy()),
    ]
    # Over budget, but nothing beyond the protected head may be removed.
    assert c.compact(messages, 500) is False
    c.client.chat.completions.create.assert_not_called()


def test_compact_prune_sufficient_without_summarization(tmp_path):
    """Pruning old tool outputs can bring the history back into budget."""
    c = make_compactor(tmp_path, max_context=100000)
    messages = [
        msg("system", "sys"),
        msg("user", "goal"),
        msg("assistant", None, tool_calls=[tool_call()]),
        msg("tool", heavy(), tool_call_id="c1"),
        msg("assistant", "a"),
        msg("user", "b"),
        msg("assistant", "c"),
        msg("user", "d"),
    ]
    assert c.compact(messages, 90000) is True
    assert "tokens pruned" in messages[3]["content"]
    c.client.chat.completions.create.assert_not_called()
    prunes = [e for e in c.session_log.events() if e["type"] == "prune"]
    assert len(prunes) == 1


def test_compact_summarizes_and_replaces_history(tmp_path):
    client = fake_client("## Primary Goal\ncheckpoint one")
    c = Compactor(
        client,
        "m",
        100,
        min_remaining=5,
        session_log=SessionLog(str(tmp_path / "s.jsonl")),
    )
    messages = [
        msg("system", "sys"),
        msg("user", "goal"),
        msg("assistant", heavy()),
        msg("assistant", heavy("y")),
        msg("user", "recent 1"),
        msg("assistant", "recent 2"),
        msg("user", "recent 3"),
        msg("assistant", "recent 4"),
    ]
    c.session_log.log_message(messages[0])
    c.session_log.log_message(messages[1])
    shown = []
    assert c.compact(messages, 500, on_summary=shown.append) is True
    # [system_prompt, initial_goal, summary_message, *recent_messages]:
    # the initial user goal (index 1) is never touched; the summary
    # replaces the middle slice.
    assert messages[0]["role"] == "system"
    assert messages[1]["content"] == "goal"
    assert "checkpoint one" in messages[2]["content"]
    assert len(messages) == 7
    assert messages[3]["content"] == "recent 1"
    assert messages[-1]["content"] == "recent 4"
    # The summary was displayed via the callback and remembered for rolling updates.
    # The box shows the kept head (system prompt + initial goal) plus the checkpoint.
    assert shown == ["sys\n\ngoal\n\n## Primary Goal\ncheckpoint one"]
    assert c.previous_summary == "## Primary Goal\ncheckpoint one"
    # The compaction was logged with the events it processed.
    events = c.session_log.events()
    compactions = [e for e in events if e["type"] == "compaction"]
    assert len(compactions) == 1
    # The session log held the 2 initial messages; no earlier compaction
    # exists, so both are processed by this one.
    assert compactions[0]["events_processed"] == 2
    assert compactions[0]["messages_replaced"] == 2
    assert compactions[0]["summary_hash"] == summary_hash(
        "## Primary Goal\ncheckpoint one"
    )
    # The summary message itself is logged, and marks the compaction point.
    assert events[-1]["type"] == "message"
    assert "checkpoint one" in events[-1]["message"]["content"]
    # The compaction event is the second-to-last entry; the compactor
    # points at it as the start of the next "pending" range.
    assert events[c.last_compaction_index]["type"] == "compaction"


def test_compact_keeps_tool_call_groups_intact(tmp_path):
    """The recent-slice boundary never splits an assistant from its tools."""
    c = make_compactor(tmp_path, max_context=100, min_remaining=5)
    messages = [
        msg("system", "sys"),
        msg("user", "goal"),
        msg("assistant", heavy()),
        msg("assistant", heavy("y")),
        msg("assistant", None, tool_calls=[tool_call("c1")]),
        msg("tool", "r1", tool_call_id="c1"),
        msg("assistant", "r"),
    ]
    # keep_recent=4 would start at index 4 (the assistant) - fine.
    # With keep_recent=1 the boundary would be the tool message: extend it.
    # keep_recent=2 would start the window at the tool message (index 5):
    # the boundary must extend back to the assistant message (index 4).
    c.keep_recent = 2
    assert c.compact(messages, 500) is True
    roles = [m["role"] for m in messages]
    assert "tool" in roles
    tool_index = roles.index("tool")
    assert messages[tool_index - 1]["role"] == "assistant"
    assert messages[tool_index - 1]["tool_calls"][0]["id"] == "c1"


def test_compact_empty_summary_keeps_history(tmp_path):
    client = fake_client("   ")
    c = Compactor(client, "m", 100, min_remaining=5)
    messages = [
        msg("system", "sys"),
        msg("user", "goal"),
        msg("assistant", "t1"),
        msg("assistant", "t2"),
    ]
    # Over budget, but an empty checkpoint must not destroy the history.
    assert c.compact(messages, 500) is False
    assert len(messages) == 4
    assert c.previous_summary is None


def test_compact_rolling_update_passes_previous_checkpoint(tmp_path):
    client = fake_client("checkpoint v2")
    c = Compactor(client, "m", 100, min_remaining=5)
    c.previous_summary = "checkpoint v1"
    messages = [
        msg("system", "sys"),
        msg("user", "goal"),
        msg("assistant", heavy()),
        msg("assistant", heavy("y")),
        msg("user", "r1"),
        msg("assistant", "r2"),
        msg("user", "r3"),
        msg("assistant", "r4"),
    ]
    assert c.compact(messages, 500) is True
    # Exactly two chunk calls: the first merges the previous checkpoint,
    # the second (rolling) merges the updated checkpoint of the first.
    calls = client.chat.completions.create.call_args_list
    assert len(calls) == 2
    assert (
        "### PREVIOUS CHECKPOINT:\ncheckpoint v1"
        in calls[0].kwargs["messages"][1]["content"]
    )
    assert (
        "### PREVIOUS CHECKPOINT:\ncheckpoint v2"
        in calls[1].kwargs["messages"][1]["content"]
    )


def test_compact_second_compaction_only_processes_new_events(tmp_path):
    c = make_compactor(tmp_path, max_context=100, min_remaining=5)
    messages = [
        msg("system", "sys"),
        msg("user", "goal"),
        msg("assistant", heavy()),
        msg("assistant", heavy("y")),
        msg("user", "r1"),
        msg("assistant", "r2"),
        msg("user", "r3"),
        msg("assistant", "r4"),
    ]
    # The initial messages are logged first (as main() does).
    c.session_log.log_message(messages[0])
    c.session_log.log_message(messages[1])
    c.compact(messages, 500)
    first_index = c.last_compaction_index
    # New exchanges after the compaction.
    messages.append(msg("user", "next goal bit"))
    c.session_log.log_message(messages[-1])
    messages.append(msg("assistant", "continuing"))
    c.session_log.log_message(messages[-1])
    # Pending: the summary message logged by the first compaction plus the
    # two new exchanges.
    assert len(c.pending_events()) == 3
    messages.append(msg("assistant", "t3"))
    messages.append(msg("assistant", "t4"))
    assert c.compact(messages, 500) is True
    compactions = [e for e in c.session_log.events() if e["type"] == "compaction"]
    assert len(compactions) == 2
    # Only the events between the last compaction and now are processed.
    assert compactions[1]["events_processed"] == 3
    assert c.last_compaction_index > first_index


def test_compact_protects_system_prompt_and_initial_goal(tmp_path):
    c = make_compactor(tmp_path, max_context=100, min_remaining=5)
    messages = [
        msg("system", "the system prompt"),
        msg("user", "the initial goal"),
        msg("assistant", heavy()),
        msg("assistant", heavy("y")),
        msg("user", "r1"),
        msg("assistant", "r2"),
        msg("user", "r3"),
        msg("assistant", "r4"),
    ]
    assert c.compact(messages, 10**6) is True
    assert messages[0]["content"] == "the system prompt"
    assert messages[1]["content"] == "the initial goal"


def test_compact_without_session_log_still_works(tmp_path):
    c = Compactor(fake_client(), "m", 100, min_remaining=5)
    messages = [
        msg("system", "sys"),
        msg("user", "goal"),
        msg("assistant", heavy()),
        msg("assistant", heavy("y")),
        msg("user", "r1"),
        msg("assistant", "r2"),
        msg("user", "r3"),
        msg("assistant", "r4"),
    ]
    assert c.compact(messages, 500) is True
    assert c.last_compaction_index == -1
    assert c.previous_summary == "checkpoint"


# --- maybe_compact -------------------------------------------------------------------


def test_maybe_compact_creates_compactor_and_compacts(tmp_path):
    client = fake_client()
    messages = [
        msg("system", "sys"),
        msg("user", "goal"),
        msg("assistant", heavy()),
        msg("assistant", heavy("y")),
        msg("user", "r1"),
        msg("assistant", "r2"),
        msg("user", "r3"),
        msg("assistant", "r4"),
    ]
    c = Compactor(client, "m", 100, min_remaining=5)
    assert maybe_compact(client, "m", messages, compactor=c, prompt_tokens=500)
    assert "checkpoint" in messages[2]["content"]


def test_maybe_compact_reuses_given_compactor(tmp_path):
    c = Compactor(fake_client(), "m", 100)
    messages = [msg("user", "hi")]
    assert maybe_compact(fake_client(), "m", messages, compactor=c) is False


# --- Compactor: force_compact (the /compact command) -------------------------------


def test_force_compact_ignores_the_budget(tmp_path):
    """A forced compaction summarizes even far below the automatic thresholds."""
    client = fake_client("## Primary Goal\nforced checkpoint")
    c = Compactor(
        client,
        "m",
        100000,
        min_remaining=5,
        keep_recent=2,
        session_log=SessionLog(str(tmp_path / "s.jsonl")),
    )
    messages = [
        msg("system", "sys"),
        msg("user", "goal"),
        msg("assistant", "a1"),
        msg("assistant", "a2"),
        msg("user", "r1"),
        msg("assistant", "r2"),
        msg("user", "r3"),
        msg("assistant", "r4"),
    ]
    # The automatic path would do nothing here (tiny history, huge budget).
    assert c.compact(messages, 10) is False
    shown: list = []
    assert c.force_compact(messages, 10, on_summary=shown.append) is True
    client.chat.completions.create.assert_called_once()
    # The middle slice was replaced by the checkpoint, the recent
    # messages are kept verbatim.
    assert "forced checkpoint" in messages[2]["content"]
    assert messages[-1] == msg("assistant", "r4")
    assert shown and "forced checkpoint" in shown[0]
    # The compaction is logged like an automatic one.
    compactions = [e for e in c.session_log.events() if e["type"] == "compaction"]
    assert len(compactions) == 1


def test_force_compact_refuses_when_nothing_removable(tmp_path):
    """The protected head plus the recent window covers everything: no-op."""
    c = make_compactor(tmp_path, max_context=100000)
    messages = [msg("system", "sys"), msg("user", "goal")]
    assert c.force_compact(messages) is False
    c.client.chat.completions.create.assert_not_called()


def test_force_compact_keeps_history_when_summarization_fails(tmp_path):
    """A permanently failing checkpoint call leaves the history untouched."""
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = RuntimeError("boom")
    with mock.patch.object(retry_module.time, "sleep"):
        c = Compactor(client, "m", 100000)
        messages = [
            msg("system", "sys"),
            msg("user", "goal"),
            msg("assistant", "a1"),
            msg("user", "r1"),
        ]
        assert c.force_compact(messages) is False
    assert messages == [
        msg("system", "sys"),
        msg("user", "goal"),
        msg("assistant", "a1"),
        msg("user", "r1"),
    ]


# --- summary_hash ------------------------------------------------------------------------


def test_summary_hash_is_stable():
    assert summary_hash("abc") == summary_hash("abc")
    assert summary_hash("abc") != summary_hash("abd")
    assert len(summary_hash("x")) == 64


# --- constants ---------------------------------------------------------------------------


def test_constants_sane():
    assert compaction.COMPACT_RATIO == 0.8
    assert compaction.MIN_REMAINING_TOKENS == 24000
    assert compaction.KEEP_RECENT_MESSAGES == 4


# --- coverage corner cases -------------------------------------------------------


def test_safe_boundary_walks_past_nested_tool_group():
    """An assistant preceded by a tool response is not a group origin."""
    messages = [
        msg("user", "a"),
        msg("assistant", None, tool_calls=[tool_call("c1")]),
        msg("tool", "r1", tool_call_id="c1"),
        msg("assistant", None, tool_calls=[tool_call("c2")]),
        msg("tool", "r2", tool_call_id="c2"),
    ]
    # The boundary at 4 walks back to assistant 3, whose predecessor is
    # tool 2 (not an origin boundary), so it stops at 3.
    assert safe_boundary(messages, 4) == 3


def test_truncate_text_char_fallback_short_text_unchanged(monkeypatch):
    monkeypatch.setattr("coding_harness.tokens.get_encoder", lambda: None)
    # count_tokens claims the text is over the limit, but it fits the
    # head+tail char budget: it is left alone.
    monkeypatch.setattr(compaction, "count_tokens", lambda text: 10**6)
    assert truncate_text("b" * 50, 100, 10, 10) == "b" * 50


def test_truncate_text_no_encoder_needed_but_short(monkeypatch):
    # Encoder present, but the text is short enough after re-encoding.
    monkeypatch.setattr(compaction, "count_tokens", lambda text: 10**6)
    assert truncate_text("short", 100, 10, 10) == "short"


def test_session_log_failed_append_rewrites_atomically(tmp_path, monkeypatch):
    """A failed append falls back to the atomic full rewrite (M5)."""
    path = str(tmp_path / "session.jsonl")
    log = SessionLog(path)

    calls = {"n": 0}

    def fail_first_fsync(fd):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("disk full")

    monkeypatch.setattr(os, "fsync", fail_first_fsync)
    # The first append: the plain write fails, the atomic rewrite succeeds.
    log.append(
        {"type": "message", "role": "user", "message": {"role": "user", "content": "a"}}
    )
    assert len(log.events()) == 1
    # The file was rewritten atomically and holds the event.
    assert len(replay_messages(path)) == 1
    # Later appends use the plain write again.
    monkeypatch.setattr(os, "fsync", lambda fd: None)
    log.append(
        {"type": "message", "role": "user", "message": {"role": "user", "content": "b"}}
    )
    assert len(log.events()) == 2
    assert len(replay_messages(path)) == 2


def test_session_log_reopen_when_append_handle_is_gone(tmp_path, monkeypatch):
    """A stale handle (e.g. a rotated file) is reopened and appended (L409)."""
    path = str(tmp_path / "session.jsonl")
    log = SessionLog(path)
    log.append({"type": "message", "role": "user"})
    os.close(log._fd)  # pretend the handle died underneath the log
    monkeypatch.setattr(os, "fsync", lambda fd: 0)
    log.append({"type": "message", "role": "user"})


def test_session_log_lazy_handle_and_truncate_errors(tmp_path):
    """The handle opens lazily; truncate failures keep memory consistent."""
    path = str(tmp_path / "session.jsonl")
    log = SessionLog(path)
    log.append({"type": "message", "role": "user"})
    assert log._fd is not None  # the handle is opened lazily
    # A failing rewrite leaves the in-memory state already truncated.
    with mock.patch.object(log, "_render", side_effect=OSError("read-only")):
        log.truncate_from(0)
    assert log.events() == []
    assert log._fd is None  # an empty log holds no handle
    # Deleting is quiet, twice.
    log.delete()
    log.delete()


def test_compact_empty_summary_after_pruning_keeps_pruned(tmp_path):
    """Pruning happened, then the summary came back empty: history stays."""
    client = fake_client("   ")
    c = Compactor(client, "m", 100, min_remaining=5)
    messages = [
        msg("system", "sys"),
        msg("user", "goal"),
        msg("assistant", None, tool_calls=[tool_call()]),
        msg("tool", heavy(), tool_call_id="c1"),
        msg("assistant", "a " * 400),
        msg("user", "r1"),
        msg("assistant", "r2"),
        msg("user", "r3"),
        msg("assistant", "r4"),
    ]
    # Over budget; pruning helps a little, but the summary is empty.
    assert c.compact(messages, 100000) is True
    assert "tokens pruned" in messages[3]["content"]
    # The history was not replaced (no summary message inserted).
    assert not any(
        "compacted into this checkpoint" in str(m["content"]) for m in messages
    )
    c.client.chat.completions.create.assert_called_once()


def test_compact_reports_permanent_summarization_failure(tmp_path, monkeypatch):
    """Regression of the compaction loop (compaction.log, steps 965-972).

    The summarization call failed permanently (the client's short read
    timeout aborted it mid-generation; the radiance log shows the
    identical ``msgs=2 tools=0`` request ending in ``finish=abort`` at
    exactly the client timeout, on every step). The history stayed over
    budget and the next step triggered the same doomed call again - the
    loop burned a full timeout window on every step. The failure must be
    reported through ``on_failure`` so the caller can surface it (and
    tell the model to keep its steps small) instead of looping silently.
    """
    monkeypatch.setattr(retry_module.time, "sleep", lambda s: None)
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = RuntimeError("proxy exploded")
    c = Compactor(client, "m", 100, min_remaining=5)
    messages = [
        msg("system", "sys"),
        msg("user", "goal"),
        msg("assistant", None, tool_calls=[tool_call()]),
        msg("tool", "small", tool_call_id="c1"),
        msg("assistant", "a " * 400),
        msg("user", "r1"),
        msg("assistant", "r2"),
        msg("user", "r3"),
        msg("assistant", "r4"),
    ]
    failures = []
    # Over budget; the summarization fails permanently.
    assert c.compact(messages, 100000, on_failure=failures.append) is False
    assert len(failures) == 1
    assert "summarization call failed" in failures[0]
    # The history was kept untouched (no summary message inserted).
    assert not any(
        "compacted into this checkpoint" in str(m.get("content")) for m in messages
    )


def test_compact_reports_empty_checkpoint_failure(tmp_path):
    """An empty checkpoint is reported through on_failure too."""
    c = Compactor(fake_client("   "), "m", 100, min_remaining=5)
    messages = [
        msg("system", "sys"),
        msg("user", "goal"),
        msg("assistant", None, tool_calls=[tool_call()]),
        msg("tool", "small", tool_call_id="c1"),
        msg("assistant", "a " * 400),
        msg("user", "r1"),
        msg("assistant", "r2"),
        msg("user", "r3"),
        msg("assistant", "r4"),
    ]
    failures = []
    assert c.compact(messages, 100000, on_failure=failures.append) is False
    assert len(failures) == 1
    assert "empty checkpoint" in failures[0]


def test_checkpoint_call_streams_with_its_own_timeout():
    """The checkpoint call streams with CHECKPOINT_TIMEOUT (per chunk).

    The client-level read timeout is far too short for a checkpoint call
    (a huge prompt + a long generation): a non-streaming call aborts
    mid-generation (radiance: ``finish=abort`` at exactly the client
    timeout), and the failed compaction repeats the identical doomed
    call on every step. The call must stream with its own, longer
    per-chunk timeout so a slow-but-progressing generation finishes.
    """
    client = fake_client("checkpoint text")
    result = update_checkpoint(client, "m", None, [msg("assistant", "turn")])
    assert result == "checkpoint text"
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["stream"] is True
    assert kwargs["timeout"] == compaction.CHECKPOINT_TIMEOUT
    assert compaction.CHECKPOINT_TIMEOUT > 60.0  # longer than CLIENT_TIMEOUT


def _response(content="checkpoint"):
    return fake_stream(content)


def test_summarization_budget_defaults_without_window():
    assert summarization_budget(None) == DEFAULT_TRANSCRIPT_BUDGET
    assert summarization_budget(0) == DEFAULT_TRANSCRIPT_BUDGET


def test_summarization_budget_is_a_quarter_of_the_window():
    assert summarization_budget(262144) == 65536
    # Tiny windows still get a minimal chunk size.
    assert summarization_budget(2048) == 1024


def test_update_checkpoint_chunks_oversized_middle_slice():
    # A transcript that would NOT fit the window is summarized in chunks;
    # each chunk chains onto the checkpoint of the previous one.
    calls = []

    def create(**kwargs):
        calls.append(kwargs["messages"][1]["content"])
        return _response("checkpoint")

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    # Each heavy message is truncated to ~4096 tokens, so a 2048-token
    # budget (8192 // 4) sends one chunk per message.
    messages = [msg("assistant", heavy()) for _ in range(6)]
    summary = update_checkpoint(client, "m", None, messages, 8192)
    assert summary == "checkpoint"
    assert len(calls) == 6
    # First call carries the "no previous checkpoint" marker...
    assert "None (First compaction)" in calls[0]
    # ...the second the rolling checkpoint of the first.
    assert "### PREVIOUS CHECKPOINT:\ncheckpoint" in calls[1]
    # Every request fits the window (system + user payload).
    from coding_harness.tokens import count_tokens

    for call in calls:
        assert count_tokens(COMPACTION_SYSTEM_PROMPT) + count_tokens(call) <= 8192


def test_update_checkpoint_permanent_failure_on_later_chunk(monkeypatch):
    """A failing later chunk yields None (the whole update is dropped)."""
    monkeypatch.setattr(retry_module.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def create(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return _response("checkpoint 1")
        raise RuntimeError("400 boom")  # fails every retry

    client = mock.MagicMock()
    client.chat.completions.create.side_effect = create
    messages = [msg("assistant", heavy()) for _ in range(6)]
    assert update_checkpoint(client, "m", None, messages, 8192) is None


def test_update_checkpoint_single_call_when_slice_fits():
    calls = []

    def create(**kwargs):
        calls.append(kwargs["messages"][1]["content"])
        return _response("checkpoint")

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    messages = [msg("user", "hi"), msg("assistant", "hello")]
    summary = update_checkpoint(client, "m", "old", messages, 262144)
    assert summary == "checkpoint"
    assert len(calls) == 1
    assert "### PREVIOUS CHECKPOINT:\nold" in calls[0]


def test_compact_chunked_summarization_survives_oversized_slice(tmp_path):
    # The failing session: pruning alone is not enough and the whole
    # middle slice does not fit the context window. Chunked, rolling
    # summarization must still produce a checkpoint and compact.
    calls = []

    def create(**kwargs):
        calls.append(kwargs["messages"][1]["content"])
        return _response("## Primary Goal\nbig session")

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    c = Compactor(
        client,
        "m",
        500,
        min_remaining=5,
        keep_recent=2,
        session_log=SessionLog(str(tmp_path / "log.jsonl")),
    )
    # Heavy middle messages + a protected head + recent messages. The
    # whole middle slice (~50k tokens) cannot fit in one request.
    messages = [
        msg("system", "sys"),
        msg("user", "goal"),
        msg("assistant", heavy()),
        msg("user", heavy("u")),
        msg("user", "r1"),
        msg("assistant", "r2"),
    ]
    assert c.compact(messages, 1024) is True
    assert len(calls) >= 2  # chunked, not one oversized request
    assert messages[2]["role"] == "user"  # middle replaced by the checkpoint
    assert "Primary Goal" in str(messages[2]["content"])  # summary kept
    assert messages[-1]["role"] == "assistant"  # recent messages kept
    # The checkpoint is persisted for the next compaction.
    assert c.previous_summary == "## Primary Goal\nbig session"


# --- regression: the proxy-vs-local underestimate (failing session) ----------------


def test_compact_summarizes_when_proxy_still_over_budget(tmp_path):
    """Regression of the failing session.

    The local tiktoken estimate underestimates the real request size: it
    excludes the system prompt, the tools definition and the per-message
    encoding overhead, while the proxy value (the server's exact
    prompt_tokens) includes all of it. When the proxy value is over the
    budget but the post-prune local estimate is under it, pruning alone
    must NOT be treated as sufficient - the next request would still
    exceed the window (HTTP 400) and kill the run. The compaction must
    summarize instead.
    """
    c = make_compactor(tmp_path, max_context=262144, keep_recent=4)
    # ~1000-token tool messages, just below the heavy-prune threshold, so
    # pruning reduces nothing. The local estimate stays under the budget
    # while the proxy value (local + overhead) is over it.
    chunk = "a" * 8000
    messages = [msg("system", "sys prompt"), msg("user", "the goal")]
    for i in range(200):
        messages.append(msg("assistant", tool_calls=[tool_call(f"a{i}")]))
        messages.append(msg("tool", chunk, tool_call_id=f"a{i}"))

    local = estimate_tokens(messages)
    threshold = 262144 * 0.8
    assert local < threshold  # the local estimate is under the budget
    # A proxy value just over the threshold: consistent with the local
    # estimate plus a modest, realistic overhead.
    proxy = threshold + 1
    assert proxy - local <= 262144 // 2  # overhead is consistent

    calls = []

    def create(**kwargs):
        calls.append(kwargs["messages"])
        return fake_stream("## Primary Goal\nrecovered")

    c.client.chat.completions.create.side_effect = create
    assert c.compact(messages, proxy) is True
    # Summarization happened: the middle was replaced by a checkpoint.
    assert calls, "summarization must run when the proxy is over budget"
    assert any(
        "compacted into this checkpoint" in str(m.get("content")) for m in messages
    )
    assert c.previous_summary == "## Primary Goal\nrecovered"


def test_compact_prune_still_sufficient_when_proxy_consistent(tmp_path):
    """The prune-only fast path is preserved when the proxy value agrees
    with the local estimate: pruning alone brings the history into budget
    and no LLM call is made."""
    c = make_compactor(tmp_path, max_context=100000)
    # A proxy value consistent with the local estimate + a small, realistic
    # overhead. It must be over the 80% threshold for compaction to trigger,
    # so the local estimate is padded up to a realistic level.
    overhead = 4000
    # Build a history whose local estimate + overhead is over the threshold.
    big = [msg("system", "sys"), msg("user", "goal")]
    for i in range(60):
        big.append(msg("assistant", None, tool_calls=[tool_call(f"a{i}")]))
        big.append(msg("tool", heavy(), tool_call_id=f"a{i}"))
    local_big = estimate_tokens(big)
    proxy = local_big + overhead
    assert proxy > 100000 * 0.8  # over the threshold: compaction triggers
    assert proxy - local_big <= 100000 // 2  # consistent overhead
    calls = []
    c.client.chat.completions.create.side_effect = lambda **kw: calls.append(kw)
    assert c.compact(big, proxy) is True
    # Pruning reduced the heavy outputs and that was enough: no LLM call.
    assert calls == []
    assert any("pruned" in str(m.get("content")) for m in big if m["role"] == "tool")


def test_compact_inconsistent_proxy_falls_back_to_local(tmp_path):
    """A proxy value wildly inconsistent with the local estimate (an
    overhead beyond half the window) does not describe this history, so
    the local estimate is trusted and the prune-only path is preserved."""
    c = make_compactor(tmp_path, max_context=100000)
    # A history with removable middle messages so compaction can proceed.
    messages = [msg("system", "sys"), msg("user", "goal")]
    for i in range(20):
        messages.append(msg("assistant", None, tool_calls=[tool_call(f"a{i}")]))
        messages.append(msg("tool", heavy(), tool_call_id=f"a{i}"))
    messages.append(msg("assistant", "a"))
    messages.append(msg("user", "b"))
    # An absurd proxy value (far above any plausible overhead): the local
    # estimate after pruning is under budget, so no summarization.
    proxy = 10**6
    calls = []
    c.client.chat.completions.create.side_effect = lambda **kw: calls.append(kw)
    # needs_compaction(10**6, 100000) is True (margin huge), compaction
    # triggers, but the inconsistent proxy is ignored in the post-prune
    # check, so pruning alone suffices.
    assert c.compact(messages, proxy) is True
    assert calls == []


# --- regression: the compaction loop of the failing session ---------------------


def test_compact_prunes_huge_recent_output_when_still_over_budget(tmp_path):
    """Regression of the failing session (the compaction loop).

    The recent slice carried the weight: a huge recent tool output (a
    whole file read) kept the history over the budget while the older
    messages were already pruned to their floor - every compaction pruned
    nothing new and the loop never ended. The iterative recent pruning
    must shrink it (above a much larger threshold) so the history fits.
    """
    c = make_compactor(tmp_path, max_context=16384, min_remaining=2000)
    huge = "y" * 60000  # ~15000 tokens: above HEAVY_RECENT_TOOL_TOKENS
    messages = [
        msg("system", "sys"),
        msg("user", "goal"),
        msg("assistant", None, tool_calls=[tool_call("a0")]),
        msg("tool", "small", tool_call_id="a0"),
        msg("assistant", "mid"),
        msg("user", "r1"),
        msg("assistant", None, tool_calls=[tool_call("b0")]),
        msg("tool", huge, tool_call_id="b0"),
        msg("assistant", "r2"),
        msg("user", "r3"),
        msg("assistant", "r4"),
    ]
    calls = []
    c.client.chat.completions.create.side_effect = lambda **kw: calls.append(kw)
    # Over budget (the proxy value is the local estimate + an overhead):
    # the compaction triggers.
    assert c.compact(messages, estimate_tokens(messages) + 1000) is True
    # The huge recent output was pruned: no LLM call was needed.
    assert calls == [], "the recent pruning must replace the summarization"
    assert count_tokens(messages[7]["content"]) <= compaction.HEAVY_RECENT_TOOL_TOKENS
    assert compaction.PRUNED_MARKER in messages[7]["content"]
    # The history fits the budget now.
    assert not c.should_compact(estimate_tokens(messages))


def test_compact_recent_pruning_keeps_small_recent_outputs(tmp_path):
    """The recent pruning never touches outputs below the large threshold."""
    c = make_compactor(tmp_path, max_context=262144)
    messages = [
        msg("system", "sys"),
        msg("user", "goal"),
        msg("assistant", None, tool_calls=[tool_call("a0")]),
        msg("tool", heavy(), tool_call_id="a0"),
        msg("assistant", "mid"),
        msg("user", "r1"),
        msg("assistant", "r2"),
        msg("tool", "z" * 4000, tool_call_id="r1"),  # ~1000 tokens: kept
        msg("user", "r3"),
        msg("assistant", "r4"),
    ]
    before = messages[7]["content"]
    c.client.chat.completions.create.side_effect = lambda **kw: fake_stream("ck")
    assert c.compact(messages, 10**6) is True
    # The ~1000-token recent output survived the recent pruning.
    assert messages[7]["content"] == before


def test_compact_summarizes_when_recent_pruning_cannot_fit(tmp_path):
    """When even the recent pruning cannot reach the budget, the
    summarization still runs (the recent outputs stay pruned)."""
    c = make_compactor(tmp_path, max_context=4096, min_remaining=5)
    huge = "y" * 40000  # ~10000 tokens
    messages = [
        msg("system", "sys"),
        msg("user", "goal"),
        msg("assistant", None, tool_calls=[tool_call("a0")]),
        msg("tool", "small", tool_call_id="a0"),
        msg("assistant", "mid"),
        msg("assistant", None, tool_calls=[tool_call("b0")]),
        msg("tool", huge, tool_call_id="b0"),
        msg("assistant", "r2"),
        msg("user", "r3"),
    ]
    assert c.compact(messages, 10**6) is True
    # The huge recent output was shrunk...
    assert count_tokens(messages[6]["content"]) <= compaction.HEAVY_RECENT_TOOL_TOKENS
    # ...and the middle was summarized into a checkpoint anyway.
    assert any(
        "compacted into this checkpoint" in str(m.get("content")) for m in messages
    )


def test_compact_recent_pruning_without_max_context_is_a_noop(tmp_path):
    """Without a known window the recent pruning stays inactive.

    (Without a window there is no budget to satisfy, so the recent
    pruning - the only thing that ever prunes recent messages - does
    nothing; the regular heavy-output pruning of the *older* messages
    still applies, as always.)
    """
    c = make_compactor(tmp_path, max_context=None, keep_recent=6)
    huge = "y" * 40000
    messages = [
        msg("system", "sys"),
        msg("user", "goal"),
        msg("assistant", "mid"),
        msg("assistant", None, tool_calls=[tool_call("a0")]),
        msg("tool", huge, tool_call_id="a0"),
        msg("assistant", "r2"),
        msg("tool", "z" * 4000, tool_call_id="r1"),
        msg("user", "r3"),
        msg("assistant", "r4"),
        msg("user", "r5"),
        msg("assistant", "r6"),
    ]
    # With keep_recent=6 the recent slice starts at index 5, so index 6
    # (a ~2000-token tool output, above the regular heavy threshold) is
    # a *recent* message: the regular pruning must not touch it and the
    # recent pruning stays inactive without a known window.
    before = messages[6]["content"]
    c.client.chat.completions.create.side_effect = lambda **kw: fake_stream("ck")
    # A forced compaction: the budget check is skipped, but without a
    # known window no message is ever pruned by the recent pruning.
    assert c.force_compact(messages) is True
    # The recent output survived verbatim.
    assert any(m.get("content") == before for m in messages if m["role"] == "tool")


def test_recent_prune_is_logged(tmp_path):
    """The recent-slice pruning is logged (with its marker)."""
    c = make_compactor(tmp_path, max_context=16384, min_remaining=2000)
    huge = "y" * 60000
    messages = [
        msg("system", "sys"),
        msg("user", "goal"),
        msg("assistant", None, tool_calls=[tool_call("a0")]),
        msg("tool", "small", tool_call_id="a0"),
        msg("assistant", "mid"),
        msg("user", "r1"),
        msg("assistant", None, tool_calls=[tool_call("b0")]),
        msg("tool", huge, tool_call_id="b0"),
        msg("assistant", "r2"),
        msg("user", "r3"),
        msg("assistant", "r4"),
    ]
    calls = []
    c.client.chat.completions.create.side_effect = lambda **kw: calls.append(kw)
    # Over budget: the recent pruning shrinks the huge output and the
    # history fits without any LLM call (the prune event is logged).
    assert c.compact(messages, estimate_tokens(messages) + 1000) is True
    events = c.session_log.events()
    assert any(e.get("type") == "prune" and e.get("recent_slice") for e in events)


# --- the deadline covers the summarization calls ---------------------------------


def test_checkpoint_call_runs_under_the_deadline(monkeypatch):
    """A blocking summarization call is aborted by the step deadline.

    The retry policy would swallow a single attempt, so the failing call
    is the only one (the retry is replaced by a direct call): the
    deadline exception must surface.
    """
    from coding_harness.deadline import DeadlineExceeded

    calls = []

    def create(**kwargs):
        calls.append(1)

        def stream():
            time.sleep(2.0)  # blocks past the deadline
            yield fake_chunk(content="checkpoint")

        return stream()

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    # The retry is replaced by a direct call, so the single failing
    # attempt is the one the deadline must catch.
    monkeypatch.setattr(
        "coding_harness.compaction._retry_request", lambda fn, **kw: fn()
    )
    with pytest.raises(DeadlineExceeded):
        update_checkpoint(
            client,
            "m",
            None,
            [msg("assistant", "x" * 20000)],
            8192,
            deadline=time.monotonic() + 0.1,
        )
    assert len(calls) == 1


def test_update_checkpoint_bounded_rolling_checkpoint():
    """A rolling checkpoint grown beyond the share is compacted
    head-first so the next call's transcript still fits."""
    calls = []

    def create(**kwargs):
        calls.append(kwargs["messages"][1]["content"])
        return fake_stream("checkpoint")

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    # A previous checkpoint far above the checkpoint share of the budget.
    giant = "g" * 100000
    messages = [msg("assistant", heavy())]
    summary = update_checkpoint(client, "m", giant, messages, 8192)
    assert summary == "checkpoint"
    # The giant checkpoint was truncated for the call's payload.
    assert "### PREVIOUS CHECKPOINT:\nggg" in calls[0]
    assert len(calls[0]) < len(giant)


def test_transcript_share_and_checkpoint_share():
    # The checkpoint share is bounded by the budget (the floor kicks in
    # for tiny budgets) and never exceeds it.
    assert checkpoint_share(1024) == 256
    assert checkpoint_share(65536) == 13107
    assert checkpoint_share(65536) < 65536


def test_prune_pass_skips_non_strings_and_placeholders():
    """The iterative prune pass skips non-tool and placeholder messages."""
    from coding_harness.compaction import PRUNED_PLACEHOLDER, _prune_pass

    messages = [
        msg("assistant", "a" * 40000),  # not a tool message
        msg("tool", PRUNED_PLACEHOLDER),  # placeholder: untouched
        msg("tool", None),  # non-string content: untouched
        msg("tool", "short"),  # below the threshold: untouched
    ]
    assert _prune_pass(messages, len(messages), 10, 5, 5) == 0
    assert messages[0]["content"] == "a" * 40000
    assert messages[1]["content"] == PRUNED_PLACEHOLDER
    assert messages[3]["content"] == "short"


def test_truncate_tokens_short_text_unchanged():
    """A text within the limit is returned verbatim."""
    from coding_harness.compaction import _truncate_tokens

    assert _truncate_tokens("short text", 100) == "short text"
