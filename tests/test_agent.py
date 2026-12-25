"""Tests for the agent loop, streaming, CLI parsing and entry point."""

import io
import json
import os
import runpy
import sys
import tempfile
import time
from collections import deque
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest import mock

import pytest
from conftest import (
    fake_client,
    make_chunk,
    make_client,
    make_fragment,
    make_usage,
    tool_contents,
)

from coding_harness import interrupt as interrupt_module
from coding_harness import ui
from coding_harness.compaction import Compactor
from coding_harness.guard import LoopGuard
from coding_harness.interrupt import InterruptRequest
from coding_harness.main import (
    _ask_pending_context,
    _stream_completion,
    main,
    parse_args,
    run_agent,
)
from coding_harness.tools import advertised_tools, tools
from coding_harness.ui import ToolOutput

# --- fake streaming chunks (shared via tests/conftest.py) ------------------


# --- tool definitions -------------------------------------------------------


def test_all_tools_have_implementations():
    from coding_harness.tools import _TOOL_FUNCTIONS

    for tool in tools:
        name = tool["function"]["name"]
        assert name in _TOOL_FUNCTIONS
        schema = tool["function"]["parameters"]
        assert schema["type"] == "object"
        for required in schema.get("required", []):
            assert required in schema["properties"]


# --- run_agent --------------------------------------------------------------


def test_run_agent_finishes_without_tool_calls(capsys):
    client = make_client(
        [
            make_chunk(reasoning="hmm, let me think"),
            make_chunk(content="all done"),
            make_chunk(usage=make_usage(42), with_choice=False),
        ]
    )

    run_agent(client, "test-model", [{"role": "user", "content": "do the task"}])

    out = capsys.readouterr().out
    assert "Step 1" in out
    assert "Done." in out
    # Reasoning and the final message are rendered live.
    assert "hmm, let me think" in out
    assert "all done" in out

    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "test-model"
    # The tests run without a tty: the interactive question tool is not
    # advertised (see tools.advertised_tools).
    assert kwargs["tools"] == advertised_tools(interactive=False)
    assert kwargs["stream"] is True
    assert kwargs["stream_options"] == {"include_usage": True}
    messages = kwargs["messages"]
    assert messages[0]["role"] == "user"
    assert messages[0]["content"] == "do the task"
    # The assistant reply is appended to the history.
    assert client.chat.completions.create.call_count == 1
    last = messages[-1]
    assert last["role"] == "assistant"
    assert last["content"] == "all done"


def test_run_agent_reasoning_fallback_attribute(capsys):
    client = make_client([make_chunk(reasoning="old-style reasoning")])
    run_agent(client, "m", [{"role": "user", "content": "task"}])
    assert "old-style reasoning" in capsys.readouterr().out


def test_run_agent_shows_context_usage(capsys):
    client = make_client(
        [
            make_chunk(tool_calls=[make_fragment(0, "c1", "read_file", "{}")]),
            make_chunk(usage=make_usage(1000), with_choice=False),
        ],
        [make_chunk(content="done")],
    )
    run_agent(client, "m", [{"role": "user", "content": "task"}], max_context=20000)

    out = capsys.readouterr().out
    assert "Step 1" in out
    assert "Step 2 | context 1,000 / 20,000 (5.0%)" in out


def test_run_agent_shows_estimated_context_on_first_step(capsys):
    """Without a proxy value the local estimate feeds the counter."""
    client = make_client([make_chunk(content="done")])
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
    ]
    from coding_harness.compaction import estimate_tokens

    estimate = estimate_tokens(messages)
    run_agent(client, "m", messages, max_context=20000)
    out = capsys.readouterr().out
    assert f"Step 1 | context {estimate:,} / 20,000" in out


def test_run_agent_context_counter_survives_compaction(capsys, tmp_path, monkeypatch):
    """After a compaction the counter is re-estimated, not blanked."""
    from coding_harness.compaction import Compactor, SessionLog

    monkeypatch.chdir(tmp_path)  # the compactor's session log lives here

    # A history with an old, heavy middle slice: the compactor prunes the
    # tool output, summarizes the middle and re-estimates the context.
    heavy = "x" * 8000
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "x" * 200},
        {"role": "assistant", "content": "y" * 200},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": heavy},
        {"role": "user", "content": "r1"},
        {"role": "assistant", "content": "r2"},
    ]
    # The first stream call returns a tool call (so a second step runs),
    # the second returns plain text. The stateless compaction call
    # streams too: it gets a chunk stream carrying the checkpoint.
    streams = iter(
        [
            [make_chunk(tool_calls=[make_fragment(0, "c1", "read_file", "{}")])],
            [make_chunk(content="done")],
        ]
    )
    client = mock.MagicMock()

    def create(**kwargs):
        if kwargs.get("tools"):
            # The agent's streaming request.
            return next(streams)
        # The stateless compaction call (no tools): a chunk stream.
        return iter([make_chunk(content="## Primary Goal\ncheckpoint")])

    client.chat.completions.create.side_effect = create
    log = SessionLog(str(tmp_path / "session.jsonl"))
    compactor = Compactor(client, "m", 500, min_remaining=5, session_log=log)
    with tempfile.TemporaryDirectory() as d:
        old = os.getcwd()
        os.chdir(d)
        try:
            run_agent(client, "m", messages, max_context=500, compactor=compactor)
        finally:
            os.chdir(old)
    import re

    out = capsys.readouterr().out
    plain = re.sub(r"\x1b\[[0-9;]*m", "", out)
    # The compaction box shows the kept system prompt and goal on top.
    assert "context compaction" in plain
    first_box = plain.split("context compaction")[1]
    assert "sys" in first_box
    assert "task" in first_box
    # Step 1 shows the local estimate right away (no proxy value yet).
    assert re.search(r"Step 1 \| context [\d,]+ / 500", plain)
    # Step 2 shows a re-estimated context (not blanked after the reset).
    match = re.search(r"Step 2 \| context ([\d,]+) / 500", plain)
    assert match is not None
    assert int(match.group(1).replace(",", "")) > 0


def test_run_agent_executes_tool_and_feeds_result_back(tmp_path, capsys):
    f = tmp_path / "f.txt"
    f.write_text("hello world", encoding="utf-8")

    client = make_client(
        [
            make_chunk(
                tool_calls=[
                    make_fragment(0, "abc", "read_file", json.dumps({"path": str(f)}))
                ]
            ),
            make_chunk(usage=make_usage(10), with_choice=False),
        ],
        [make_chunk(content="I have read the file.")],
    )

    run_agent(client, "m", [{"role": "user", "content": "task"}])

    out = capsys.readouterr().out
    assert "read_file" in out
    assert "Done." in out

    # The tool result message must be fed back into the conversation history.
    second_messages = client.chat.completions.create.call_args.kwargs["messages"]
    tool_msg = tool_contents(second_messages)[0]
    assert tool_msg["role"] == "tool"
    assert tool_msg["tool_call_id"] == "abc"
    assert "hello world" in tool_msg["content"]
    # The step duration is reported back to the model.
    assert "Step duration:" in tool_msg["content"]
    # The assistant message with tool calls is stored in the history.
    assistant_msg = next(
        m
        for m in second_messages
        if isinstance(m, dict) and m.get("role") == "assistant" and m.get("tool_calls")
    )
    assert assistant_msg["tool_calls"][0]["id"] == "abc"


def test_run_agent_assembles_fragmented_tool_calls(tmp_path, capsys):
    f = tmp_path / "f.txt"
    f.write_text("fragmented", encoding="utf-8")

    client = make_client(
        [
            make_chunk(
                tool_calls=[
                    make_fragment(0, id="call_9", name="read_file", arguments='{"pa')
                ]
            ),
            make_chunk(tool_calls=[make_fragment(0, arguments=f'th": "{f}"}}')]),
        ],
        [make_chunk(content="done")],
    )

    run_agent(client, "m", [{"role": "user", "content": "task"}])

    tool_msg = tool_contents(
        client.chat.completions.create.call_args.kwargs["messages"]
    )[0]
    assert "fragmented" in tool_msg["content"]
    assert tool_msg["tool_call_id"] == "call_9"


def test_run_agent_handles_multiple_tool_calls(tmp_path, capsys):
    other = tmp_path / "g.txt"
    client = make_client(
        [
            make_chunk(
                tool_calls=[
                    make_fragment(
                        0,
                        "1",
                        "write_file",
                        json.dumps({"path": str(other), "content": "new"}),
                    ),
                    make_fragment(
                        1, "2", "read_file", json.dumps({"path": str(other)})
                    ),
                ]
            ),
        ],
        [make_chunk(content="done")],
    )

    run_agent(client, "m", [{"role": "user", "content": "task"}])

    assert other.read_text(encoding="utf-8") == "new"
    tool_messages = tool_contents(
        client.chat.completions.create.call_args.kwargs["messages"]
    )
    assert len(tool_messages) == 2
    assert tool_messages[0]["content"].startswith(f"Successfully wrote to {other}")
    assert tool_messages[1]["content"].startswith("new")


def test_run_agent_invalid_json_arguments(capsys):
    client = make_client(
        [make_chunk(tool_calls=[make_fragment(0, arguments="{not json")])],
        [make_chunk(content="done")],
    )

    messages = [{"role": "user", "content": "task"}]
    run_agent(client, "m", messages)

    # The invalid arguments are fed back to the model as a tool error.
    tool_msg = tool_contents(
        client.chat.completions.create.call_args.kwargs["messages"]
    )[0]
    assert "not valid JSON" in tool_msg["content"]
    assert tool_msg["tool_call_id"] == ""
    # The assistant message keeps the history valid for the proxy: the
    # truncated arguments are replaced by "{}" (an invalid tool_call in
    # the history makes the proxy reject the next request with 400).
    assistant_msg = next(m for m in messages if m.get("role") == "assistant")
    assert assistant_msg["tool_calls"][0]["function"]["arguments"] == "{}"
    json.loads(assistant_msg["tool_calls"][0]["function"]["arguments"])


def test_run_agent_invalid_json_arguments_reaches_next_request(capsys):
    # The two requests the agent sends must both hold a valid history:
    # after a truncated tool-call stream the second request still parses.
    client = make_client(
        [
            make_chunk(
                tool_calls=[make_fragment(0, "c1", "run_shell", '{"command": "ls')]
            )
        ],
        [make_chunk(content="done")],
    )

    run_agent(client, "m", [{"role": "user", "content": "task"}])

    assert client.chat.completions.create.call_count == 2
    second = client.chat.completions.create.call_args.kwargs["messages"]
    assistant_calls = [
        call
        for message in second
        if message.get("role") == "assistant"
        for call in message.get("tool_calls") or []
    ]
    assert assistant_calls
    for call in assistant_calls:
        json.loads(call["function"]["arguments"])


def test_run_agent_reports_unknown_tool(capsys):
    client = make_client(
        [
            make_chunk(
                tool_calls=[make_fragment(0, id="c", name="teleport", arguments="{}")]
            )
        ],
        [make_chunk(content="done")],
    )

    run_agent(client, "m", [{"role": "user", "content": "task"}])

    tool_msg = tool_contents(
        client.chat.completions.create.call_args.kwargs["messages"]
    )[0]
    assert "unknown tool 'teleport'" in tool_msg["content"]


def test_run_agent_reports_step_duration_to_model(tmp_path, capsys):
    f = tmp_path / "f.txt"
    f.write_text("data", encoding="utf-8")
    client = make_client(
        [
            make_chunk(
                tool_calls=[
                    make_fragment(0, "d1", "read_file", json.dumps({"path": str(f)}))
                ]
            ),
        ],
        [make_chunk(content="done")],
    )

    run_agent(client, "m", [{"role": "user", "content": "task"}])

    tool_msg = tool_contents(
        client.chat.completions.create.call_args.kwargs["messages"]
    )[0]
    assert "Step duration:" in tool_msg["content"]


def _late_clock(limit):
    """monotonic stand-in: 0.0 once (for the step start), then ``limit``.

    The first call sets the step start, so the deadline is exceeded from
    the second call onwards.
    """
    state = {"n": 0}

    def fake():
        state["n"] += 1
        return 0.0 if state["n"] == 1 else limit

    return fake


def test_run_agent_cancels_step_when_stream_exceeds_timeout(capsys):
    """A step whose completion stream overruns the deadline is cancelled."""
    client = make_client([make_chunk(content="slow answer")])
    messages = [{"role": "user", "content": "task"}]

    # The spinner is silenced (its background thread would consume
    # time.monotonic calls itself). The clock is always past the deadline
    # (5s), so the step is cancelled as soon as the stream is read.
    with (
        mock.patch.object(ui.CONSOLE, "print"),
        mock.patch.object(ui, "ElapsedSpinner"),
        mock.patch("time.monotonic", side_effect=_late_clock(10.0)),
    ):
        run_agent(client, "m", messages, step_timeout=5.0)

    assert client.chat.completions.create.call_count == 1
    # The cancellation is fed back into the conversation.
    assert messages[-1]["role"] == "user"
    assert "cancelled" in messages[-1]["content"]


def test_run_agent_cancels_step_exceeding_step_timeout(capsys):
    """A step that already exceeds the timeout never starts its tools."""
    client = make_client(
        [
            make_chunk(
                tool_calls=[
                    make_fragment(0, "a", "read_file", "{}"),
                    make_fragment(1, "b", "read_file", "{}"),
                ]
            ),
        ],
    )
    messages = [{"role": "user", "content": "task"}]

    # The clock jumps past the deadline (5s) before the tool loop runs, so
    # no tool is ever started.
    with (
        mock.patch.object(ui.CONSOLE, "print"),
        mock.patch.object(ui, "ElapsedSpinner"),
        mock.patch("time.monotonic", side_effect=_late_clock(100.0)),
    ):
        run_agent(client, "m", messages, step_timeout=5.0)

    assert client.chat.completions.create.call_count == 1
    # No tool was executed; the assistant message with tool calls is stored.
    assert tool_contents(messages) == []
    assert messages[-1]["role"] == "user"
    assert "cancelled" in messages[-1]["content"]


def test_run_tool_call_skipped_when_deadline_passed(capsys):
    """A tool call whose step deadline has passed is not executed."""
    from coding_harness.main import _run_tool_call

    messages: list = []
    with mock.patch("time.monotonic", side_effect=lambda: 100.0):
        _run_tool_call(
            {"id": "x", "function": {"name": "read_file", "arguments": "{}"}},
            messages,
            5.0,
        )
    assert messages == [
        {
            "role": "tool",
            "tool_call_id": "x",
            "content": "Error: read_file was not executed: the step timeout was exceeded.",
        }
    ]


def test_stream_completion_reports_queued_interrupt(capsys):
    """A pending press is queued once per stream; the callback fires once."""
    request = InterruptRequest()
    request.request("")
    client = mock.MagicMock()
    client.chat.completions.create.return_value = iter([make_chunk(content="all done")])
    callbacks = []

    def record():
        callbacks.append(None)

    with _interactive_gate(True):
        content, tool_calls, _, interrupted = _stream_completion(
            client,
            "m",
            [{"role": "user", "content": "task"}],
            interrupt=request,
            on_interrupt=record,
        )
    assert content == "all done"
    assert tool_calls == []
    assert interrupted is True
    assert callbacks == [None]  # on_interrupt() called once, no arguments
    out = capsys.readouterr().out
    assert "Interrupt queued" in out


def test_ask_pending_context_asks_at_safe_point(monkeypatch):
    """With a live terminal the follow-up context is asked right away."""
    request = InterruptRequest()
    request.request("")
    asked = []
    monkeypatch.setattr(
        "coding_harness.main.ask_interruption", lambda req: asked.append(req)
    )
    stdin = mock.Mock()
    stdin.isatty.return_value = True
    monkeypatch.setattr(sys, "stdin", stdin)
    _ask_pending_context(request)
    assert asked == [request]


def test_ask_pending_context_without_terminal_stays_silent(monkeypatch):
    """A piped stdin (no terminal) keeps the press queued, without asking."""
    request = InterruptRequest()
    request.request("")
    asked = []
    monkeypatch.setattr(
        "coding_harness.main.ask_interruption", lambda req: asked.append(req)
    )
    stdin = mock.Mock()
    stdin.isatty.side_effect = ValueError("no stdin")
    monkeypatch.setattr(sys, "stdin", stdin)
    _ask_pending_context(request)
    assert asked == []
    assert request.pending and request.text == ""


def test_ask_pending_context_skips_answered_or_absent():
    """Only an unanswered pending press needs the prompt."""
    answered = InterruptRequest()
    answered.request("extra context")  # answered=True from the start
    asked = []
    with (
        mock.patch(
            "coding_harness.main.ask_interruption", lambda req: asked.append(req)
        ),
        mock.patch("coding_harness.main.sys.stdin.isatty", return_value=True),
    ):
        _ask_pending_context(answered)
        _ask_pending_context(None)  # no press at all
        quiet = InterruptRequest()  # nothing pending
        _ask_pending_context(quiet)
    assert asked == []


def test_run_tool_call_skipped_when_interrupt_pending(capsys):
    """A pending interrupt stops the step before the next tool starts."""
    from coding_harness.main import _run_tool_call

    request = InterruptRequest()
    request.request("extra context")
    messages: list = []
    with mock.patch("coding_harness.tools.execute_tool") as exec_tool:
        action = _run_tool_call(
            {"id": "x", "function": {"name": "read_file", "arguments": "{}"}},
            messages,
            None,
            None,
            None,
            request,
        )
    assert action is None
    exec_tool.assert_not_called()


def test_run_tool_call_fires_on_interrupt_callback():
    """The skipped tool still reports the press to the caller."""
    from coding_harness.main import _run_tool_call

    request = InterruptRequest()
    request.request("")
    calls = []

    def record():
        calls.append(None)

    with mock.patch("coding_harness.tools.execute_tool") as exec_tool:
        action = _run_tool_call(
            {"id": "x", "function": {"name": "read_file", "arguments": "{}"}},
            [],
            None,
            None,
            None,
            request,
            record,
        )
    assert action is None
    exec_tool.assert_not_called()
    assert calls == [None]
    # The queued message is still pending for the caller.
    assert request.pending


def test_run_tool_call_refuses_question_when_non_interactive(capsys):
    """A question call in a non-interactive session is refused, not executed.

    Defense in depth: the question tool is not advertised without --exit
    and a tty, but a model can still emit a call for it - the harness
    answers with an error instead of blocking on an input that never comes.
    """
    from coding_harness.main import _run_tool_call

    messages: list = []
    tool_call = {
        "id": "q1",
        "function": {"name": "question", "arguments": '{"question": "Which?"}'},
    }
    with (
        mock.patch("coding_harness.tools.execute_tool") as exec_tool,
        mock.patch.object(ui.CONSOLE, "print"),
    ):
        _run_tool_call(tool_call, messages, interactive=False)
    exec_tool.assert_not_called()
    assert messages[0]["role"] == "tool"
    assert "question tool is not available" in messages[0]["content"]


def test_run_tool_call_question_disarms_listener(capsys):
    """An interactive question call disarms the interrupt listener.

    The typed answer must be echoed, so the listener is put back into
    cooked mode around the prompt (via the ``listener_disarm`` hook); a
    queued interrupt press is consumed too - the user is answering the
    model's question, the run must not stop at the next tool boundary.
    """
    from coding_harness.main import _run_tool_call

    request = InterruptRequest()
    request.request("")
    calls: list = []

    def fake_execute(name, args, on_interrupt=None, deadline=None):
        calls.append(name)
        # _tool_question calls the hook around every input() read: the
        # listener must be disarmed (cooked mode, echoed answer) before
        # the prompt shows; the deadline keeps running in the background.
        if on_interrupt is not None:
            on_interrupt()
        assert deadline is None or isinstance(deadline, float)
        return ToolOutput(content="the answer")

    messages: list = []
    tool_call = {
        "id": "q2",
        "function": {"name": "question", "arguments": '{"question": "Which?"}'},
    }
    with (
        mock.patch("coding_harness.tools.execute_tool", side_effect=fake_execute),
        mock.patch.object(ui.CONSOLE, "print"),
    ):
        _run_tool_call(
            tool_call,
            messages,
            None,
            None,
            None,
            request,
            interactive=True,
            listener_disarm=lambda: calls.append("disarm"),
        )
    assert calls.count("disarm") >= 1
    assert "question" in calls
    assert calls[0] == "disarm"  # the listener is back to cooked mode first
    assert not request.pending
    assert messages[0]["content"].startswith("the answer")


def test_run_tool_call_question_runs_without_spinner(capsys):
    """The question prompt has no spinner: it would fight the echo.

    The spinner's Live view would repaint over the typed characters (the
    answer appeared character by character, one line only after Enter),
    so the question tool runs without one - the step deadline still
    applies in the background (the tool closes the prompt when it passes).
    """
    from coding_harness.main import _run_tool_call

    spins: list = []

    class SpySpinner:
        def __init__(self, message, **kwargs):
            spins.append(message)

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

    def fake_execute(name, args, on_interrupt=None, deadline=None):
        assert deadline is None or isinstance(deadline, float)
        return ToolOutput(content="the answer")

    messages: list = []
    tool_call = {
        "id": "q4",
        "function": {"name": "question", "arguments": '{"question": "Which?"}'},
    }
    with (
        mock.patch("coding_harness.tools.execute_tool", side_effect=fake_execute),
        mock.patch.object(ui, "ElapsedSpinner", SpySpinner),
        mock.patch.object(ui.CONSOLE, "print"),
    ):
        _run_tool_call(tool_call, messages, interactive=True)
    assert spins == []  # no spinner for the question tool
    assert messages[0]["content"].startswith("the answer")


def test_run_tool_call_question_deadline_closes_prompt(capsys):
    """The step deadline runs during a question: it closes the prompt.

    The question tool has no spinner, so the step deadline keeps running
    in the background: a SIGALRM timer closes the blocking prompt with a
    KeyboardInterrupt when it passes - the question ends like an empty
    one instead of waiting for an answer that may never come.
    """
    import time

    from coding_harness.main import _run_tool_call

    reads: list = []
    deadline = time.monotonic() + 5.0

    def fake_input(prompt=""):
        reads.append(prompt)
        # The read blocks past the deadline: the SIGALRM handler must
        # interrupt it (EINTR) and raise KeyboardInterrupt.
        time.sleep(8.0)
        return "should not be reached"

    messages: list = []
    tool_call = {
        "id": "q5",
        "function": {"name": "question", "arguments": '{"question": "Which?"}'},
    }
    with (
        mock.patch("builtins.input", fake_input),
        mock.patch.object(ui.CONSOLE, "print"),
    ):
        _run_tool_call(
            tool_call,
            messages,
            deadline,
            interactive=True,
        )
    assert len(reads) == 1  # the read started, then was closed by the alarm
    assert messages[0]["content"].startswith("(the user did not answer)")


def test_run_tool_call_question_answer_before_deadline(capsys):
    """A question answered before the deadline is undisturbed."""
    import time

    from coding_harness.main import _run_tool_call

    deadline = time.monotonic() + 5.0

    def fake_input(prompt=""):
        time.sleep(0.1)  # well within the deadline
        return "master"

    messages: list = []
    tool_call = {
        "id": "q6",
        "function": {"name": "question", "arguments": '{"question": "Which?"}'},
    }
    with (
        mock.patch("builtins.input", fake_input),
        mock.patch.object(ui.CONSOLE, "print"),
    ):
        _run_tool_call(
            tool_call,
            messages,
            deadline,
            interactive=True,
        )
    assert messages[0]["content"].startswith("master")


def test_run_tool_call_question_non_interactive_ignores_queued_press(capsys):
    """A queued press still stops the step before a refused question call."""
    from coding_harness.main import _run_tool_call

    request = InterruptRequest()
    request.request("")
    messages: list = []
    tool_call = {
        "id": "q3",
        "function": {"name": "question", "arguments": '{"question": "Which?"}'},
    }
    with (
        mock.patch("coding_harness.tools.execute_tool") as exec_tool,
        mock.patch.object(ui.CONSOLE, "print"),
    ):
        _run_tool_call(tool_call, messages, None, None, None, request)
    exec_tool.assert_not_called()
    assert messages == []
    assert request.pending


def test_run_tool_call_reports_tool_exception(capsys):
    """A tool raising an unexpected exception is reported, not propagated."""
    from coding_harness.main import _run_tool_call

    messages: list = []
    tool_call = {
        "id": "boom",
        "function": {"name": "read_file", "arguments": "{}"},
    }
    with (
        mock.patch.object(ui.CONSOLE, "print"),
        mock.patch(
            "coding_harness.tools.execute_tool", side_effect=RuntimeError("boom")
        ),
    ):
        _run_tool_call(tool_call, messages)
    assert messages[0]["role"] == "tool"
    assert "Error executing read_file: boom" in messages[0]["content"]
    assert "Step duration:" in messages[0]["content"]


def test_run_agent_cancels_midway_between_tool_calls(capsys):
    """The tool loop stops when the deadline passes between two tool calls."""
    client = make_client(
        [
            make_chunk(
                tool_calls=[
                    make_fragment(0, "a", "read_file", "{}"),
                    make_fragment(1, "b", "read_file", "{}"),
                ]
            ),
        ],
    )
    messages = [{"role": "user", "content": "task"}]

    # monotonic: 0 for the step start, the stream check and the first
    # tool call's start/duration checks, then 100 so the second tool call's
    # start check skips it and the loop-end check cancels the step.
    state = {"n": 0}

    def clock():
        state["n"] += 1
        return 0.0 if state["n"] <= 6 else 100.0

    with (
        mock.patch.object(ui.CONSOLE, "print"),
        mock.patch.object(ui, "ElapsedSpinner"),
        mock.patch("time.monotonic", side_effect=clock),
        mock.patch("coding_harness.tools.execute_tool") as exec_mock,
    ):
        exec_mock.return_value = ToolOutput(content="ok")
        run_agent(client, "m", messages, step_timeout=5.0)

    assert client.chat.completions.create.call_count == 1
    # Only the first tool call ran before the cancellation.
    assert exec_mock.call_count == 1
    assert messages[-1]["role"] == "user"
    assert "cancelled" in messages[-1]["content"]


def test_run_agent_retries_transient_failures(capsys):
    """Transient request failures are retried (after sleeping) up to max_retry."""
    import coding_harness.retry as retry_module

    client = mock.MagicMock()
    client.chat.completions.create.side_effect = [
        ConnectionError("boom"),
        ConnectionError("boom"),
        [make_chunk(content="finally")],
    ]
    with (
        mock.patch.object(retry_module.time, "sleep") as sleep_mock,
        mock.patch.object(retry_module, "RETRY_DELAY", 0.0),
    ):
        run_agent(client, "m", [{"role": "user", "content": "task"}])
    assert sleep_mock.call_count == retry_module.MAX_RETRY
    assert "finally" in capsys.readouterr().out


def test_run_agent_gives_up_after_max_retries():
    import coding_harness.retry as retry_module

    client = mock.MagicMock()
    client.chat.completions.create.side_effect = ConnectionError("down")
    with (
        mock.patch.object(retry_module.time, "sleep"),
        mock.patch.object(retry_module, "RETRY_DELAY", 0.0),
        pytest.raises(SystemExit) as exc,
    ):
        run_agent(client, "m", [{"role": "user", "content": "task"}])
    assert exc.value.code == 1
    assert client.chat.completions.create.call_count == retry_module.MAX_RETRY + 1


# --- parse_args -------------------------------------------------------------


def test_parse_args_defaults():
    with mock.patch.object(sys, "argv", ["coding_harness"]):
        args = parse_args()
    assert args.base_url == "http://localhost:9931/v1"
    assert args.model is None
    assert args.prompt is None
    assert args.exit is False
    assert args.step_timeout == 1800.0


def test_parse_args_overrides():
    with mock.patch.object(
        sys, "argv", ["coding_harness", "--base-url", "http://x/v1", "--model", "m"]
    ):
        args = parse_args()
    assert args.base_url == "http://x/v1"
    assert args.model == "m"


def test_parse_args_prompt_and_exit():
    with mock.patch.object(
        sys, "argv", ["coding_harness", "--prompt", "hello", "--exit"]
    ):
        args = parse_args()
    assert args.prompt == "hello"
    assert args.exit is True


def test_parse_args_step_timeout():
    with mock.patch.object(sys, "argv", ["coding_harness", "--step-timeout", "42"]):
        args = parse_args()
    assert args.step_timeout == 42.0


def test_parse_args_help_exits(capsys):
    with (
        mock.patch.object(sys, "argv", ["coding_harness", "--help"]),
        pytest.raises(SystemExit) as exc,
    ):
        parse_args()
    assert exc.value.code == 0
    assert "--base-url" in capsys.readouterr().out


# --- main -------------------------------------------------------------------


class _FakeStdin:
    """Minimal stdin stand-in: ``input()`` calls readline(), not isatty()."""

    def __init__(self, inputs=(), is_tty=False, read_data=""):
        self._inputs = iter(inputs)
        self._is_tty = is_tty
        self._read_data = read_data

    def isatty(self):
        return self._is_tty

    def read(self):
        return self._read_data

    def readline(self):
        try:
            nxt = next(self._inputs)
        except StopIteration:
            raise EOFError("EOF when reading a line") from None
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt + "\n"


def _run_main(argv, models=None, inputs=None, tmp_path=None, has_task_md=False):
    """Run main() with OpenAI and run_agent patched. Returns the mock client.

    ``inputs`` is fed to the follow-up prompt loop (one entry per input();
    exceptions such as EOFError are raised). ``tmp_path`` is used as the
    working directory; ``has_task_md`` makes TASK.md appear to exist there.
    """
    if tmp_path is None:
        tmp_path = tempfile.mkdtemp()
    task_md = os.path.join(str(tmp_path), "TASK.md")
    client = mock.MagicMock()
    client.models.list.return_value = mock.MagicMock(data=models or [])
    stdin = _FakeStdin(inputs=inputs or [])
    with (
        mock.patch.object(sys, "argv", ["coding_harness"] + argv),
        mock.patch.object(sys, "stdin", stdin),
        mock.patch("os.getcwd", return_value=str(tmp_path)),
        mock.patch(
            "os.path.exists",
            lambda p: has_task_md and os.path.abspath(str(p)) == task_md,
        ),
        mock.patch("coding_harness.main.OpenAI", return_value=client),
        mock.patch("coding_harness.main.run_agent") as run_agent_mock,
        # The docker-warning pause is a real 3s sleep; silence it (the
        # dedicated docker tests cover it).
        mock.patch("coding_harness.main.time.sleep"),
    ):
        main()
    return client, run_agent_mock


def test_main_with_explicit_model_resolves_max_context(capsys):
    models = [
        SimpleNamespace(id="other-model", max_model_len=111),
        SimpleNamespace(id="my-model", max_model_len=222),
    ]
    client, run_agent_mock = _run_main(
        ["--model", "my-model", "--prompt", "p"], models=models
    )
    run_agent_mock.assert_called_once()
    assert run_agent_mock.call_args.args[0] is client
    assert run_agent_mock.call_args.args[1] == "my-model"
    assert run_agent_mock.call_args.args[3] == 222
    assert "my-model" in capsys.readouterr().out


def test_main_explicit_model_unknown_to_proxy():
    _run_main(["--model", "ghost", "--prompt", "p"], models=[SimpleNamespace(id="x")])
    # No crash; the context limit simply stays unknown.


def test_main_picks_first_model_and_its_context(capsys):
    first = SimpleNamespace(id="first-model", max_model_len=999)
    _run_main(["--prompt", "p"], models=[first])
    out = capsys.readouterr().out
    assert "first-model" in out
    assert "No model given" in out


def test_main_no_models_exits(tmp_path):
    with (
        mock.patch.object(sys, "argv", ["coding_harness"]),
        mock.patch("os.getcwd", return_value=str(tmp_path)),
        mock.patch(
            "os.path.exists", lambda p: os.path.abspath(str(p)) == str(tmp_path)
        ),
        mock.patch("coding_harness.main.OpenAI") as openai,
    ):
        client = openai.return_value
        client.models.list.return_value = mock.MagicMock(data=[])
        with pytest.raises(SystemExit) as exc:
            main()
    assert exc.value.code == 1


def test_main_configures_openai_client(tmp_path):
    from coding_harness.main import CLIENT_TIMEOUT

    with (
        mock.patch.object(
            sys,
            "argv",
            ["coding_harness", "--base-url", "http://x/v1", "--prompt", "p"],
        ),
        mock.patch.object(sys, "stdin", _FakeStdin()),
        mock.patch("os.getcwd", return_value=str(tmp_path)),
        mock.patch(
            "os.path.exists", lambda p: os.path.abspath(str(p)) == str(tmp_path)
        ),
        mock.patch("coding_harness.main.OpenAI") as openai,
        mock.patch("coding_harness.main.run_agent", return_value=None),
        # The docker-warning pause is a real 3s sleep; silence it (the
        # dedicated docker tests cover it).
        mock.patch("coding_harness.main.time.sleep"),
    ):
        main()
    openai.assert_called_once_with(
        base_url="http://x/v1", api_key="ignored-locally", timeout=CLIENT_TIMEOUT
    )


# --- entry point ------------------------------------------------------------


def test_module_entry_point():
    """`python -m coding_harness` must work (covers __main__.py and main's block)."""
    with (
        mock.patch.object(sys, "argv", ["coding_harness", "--model", "m", "--exit"]),
        mock.patch.object(sys, "stdin", _FakeStdin()),
        mock.patch("coding_harness.main.OpenAI"),
        # The docker-warning pause is a real 3s sleep; silence it (the
        # dedicated docker tests cover it).
        mock.patch("coding_harness.main.time.sleep"),
        mock.patch("coding_harness.main.run_agent") as run_agent_mock,
    ):
        runpy.run_module("coding_harness", run_name="__main__")
    run_agent_mock.assert_called_once()


def test_main_module_executed_as_main(capsys):
    """main.py must be runnable directly (covers its __main__ guard).

    runpy re-executes main.py as a fresh module, so patches applied to the
    original module object do not take effect. We stop at --help to be sure
    no network client is ever created.
    """
    with (
        mock.patch.object(sys, "argv", ["coding_harness", "--help"]),
        pytest.raises(SystemExit),
    ):
        runpy.run_module("coding_harness.main", run_name="__main__")
    assert "--base-url" in capsys.readouterr().out


# --- docker detection -------------------------------------------------------


def test_is_docker_detects_dockerenv(monkeypatch):
    from coding_harness.main import is_docker

    monkeypatch.setattr("os.path.exists", lambda p: str(p) == "/.dockerenv")
    assert is_docker() is True


def test_is_docker_detects_docker_cgroup(monkeypatch):
    from coding_harness.main import is_docker

    monkeypatch.setattr("os.path.exists", lambda p: False)
    monkeypatch.setattr(
        "builtins.open", lambda *a, **kw: io.StringIO("0::/docker/abc123\n")
    )
    assert is_docker() is True


def test_is_docker_detects_containerd_cgroup(monkeypatch):
    from coding_harness.main import is_docker

    monkeypatch.setattr("os.path.exists", lambda p: False)
    monkeypatch.setattr(
        "builtins.open",
        lambda *a, **kw: io.StringIO("12:pids:/kubepods/besteffort/podxyz\n"),
    )
    assert is_docker() is True


def test_is_docker_false_outside_container(monkeypatch):
    from coding_harness.main import is_docker

    monkeypatch.setattr("os.path.exists", lambda p: False)
    monkeypatch.setattr(
        "builtins.open", lambda *a, **kw: io.StringIO("0::/init.scope\n")
    )
    assert is_docker() is False


def test_is_docker_tolerates_missing_cgroup(monkeypatch):
    from coding_harness.main import is_docker

    def boom(*a, **kw):
        raise OSError("no cgroup")

    monkeypatch.setattr("os.path.exists", lambda p: False)
    monkeypatch.setattr("builtins.open", boom)
    assert is_docker() is False


def test_main_warns_outside_docker(capsys):
    models = [SimpleNamespace(id="m", max_model_len=10)]
    with (
        mock.patch.object(sys, "argv", ["coding_harness", "--prompt", "p"]),
        mock.patch.object(sys, "stdin", _FakeStdin()),
        mock.patch("coding_harness.main.OpenAI") as openai,
        mock.patch("coding_harness.main.run_agent"),
        mock.patch("coding_harness.main.is_docker", return_value=False),
        mock.patch("coding_harness.main.time.sleep") as sleep,
    ):
        client = openai.return_value
        client.models.list.return_value = mock.MagicMock(data=models)
        main()
    assert "WARNING: not running inside a Docker container" in capsys.readouterr().out
    # The banner is followed by a short, noticeable delay before the run.
    sleep.assert_called_once_with(3.0)


def test_main_no_banner_inside_docker(capsys):
    models = [SimpleNamespace(id="m", max_model_len=10)]
    with (
        mock.patch.object(sys, "argv", ["coding_harness", "--prompt", "p"]),
        mock.patch.object(sys, "stdin", _FakeStdin()),
        mock.patch("coding_harness.main.OpenAI") as openai,
        mock.patch("coding_harness.main.run_agent"),
        mock.patch("coding_harness.main.is_docker", return_value=True),
        mock.patch("coding_harness.main.time.sleep") as sleep,
    ):
        client = openai.return_value
        client.models.list.return_value = mock.MagicMock(data=models)
        main()
    assert "not running inside a Docker container" not in capsys.readouterr().out
    # Inside Docker there is no warning, hence no delay either.
    sleep.assert_not_called()


# --- prompt handling ---------------------------------------------------------


def _run_main_real(argv, models=None, session_path_value=None):
    """Run main() with OpenAI and run_agent patched (input builtins kept).

    ``session_path`` overrides the location of the session log file
    (None by default, i.e. "no session").
    """
    client = mock.MagicMock()
    client.models.list.return_value = mock.MagicMock(data=models or [])
    with (
        mock.patch.object(sys, "argv", ["coding_harness"] + argv),
        mock.patch("coding_harness.main.OpenAI", return_value=client),
        mock.patch("coding_harness.main.run_agent"),
        # The docker-warning pause is a real 3s sleep; silence it (the
        # dedicated docker tests cover it).
        mock.patch("coding_harness.main.time.sleep"),
        mock.patch(
            "coding_harness.main.session_path",
            return_value=session_path_value,
        ),
    ):
        main()
    return client


def test_ask_prompt_tty_asks_multiline(monkeypatch):
    from coding_harness.main import _ask_prompt

    monkeypatch.setattr(sys, "stdin", _FakeStdin(is_tty=True))
    answers = iter(["line one", "line two", ""])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert _ask_prompt() == "line one\nline two"


def test_ask_prompt_tty_with_session_uses_the_session(monkeypatch):
    """With a session the initial prompt is read through it."""
    from coding_harness.main import _ask_prompt
    from coding_harness.prompt import PromptSession

    monkeypatch.setattr(sys, "stdin", _FakeStdin(is_tty=True))
    session = PromptSession([], mock.MagicMock())
    session._read_lines = lambda prompt, lines: "typed through the session"
    assert _ask_prompt(session) == "typed through the session"


def test_ask_prompt_reads_piped_stdin(monkeypatch):
    from coding_harness.main import _ask_prompt

    monkeypatch.setattr(sys, "stdin", _FakeStdin(read_data="piped prompt"))
    assert _ask_prompt() == "piped prompt"


def test_ask_prompt_empty_stdin_falls_back_to_task_md(monkeypatch, tmp_path):
    from coding_harness.main import _ask_prompt

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "stdin", _FakeStdin(read_data="   "))
    assert _ask_prompt() == ""

    (tmp_path / "TASK.md").write_text("do it", encoding="utf-8")
    assert _ask_prompt() == "Implement TASK.md\n"


def test_main_prompts_interactively_on_tty(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)  # no TASK.md here
    prompts = []

    def fake_input(prompt=""):
        prompts.append(prompt)
        if prompt.startswith("prompt"):
            return "typed task"
        raise EOFError  # ends the interactive loop

    monkeypatch.setattr(sys, "stdin", _FakeStdin(is_tty=True))
    monkeypatch.setattr("builtins.input", fake_input)
    _run_main_real(["--model", "m"], models=[SimpleNamespace(id="m")])
    out = capsys.readouterr().out
    assert prompts and prompts[0].startswith("prompt")
    assert "typed task" in out


def test_main_prompt_from_command_line(capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no TASK.md here
    _, run_agent_mock = _run_main(["--model", "m", "--prompt", "my task"], models=[])
    prompt = run_agent_mock.call_args.args[2][1]["content"]
    assert "my task" in prompt
    assert "Implement TASK.md" not in prompt


def test_main_prompt_mentions_task_md_only_if_present(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "TASK.md").write_text("do it", encoding="utf-8")
    _, run_agent_mock = _run_main(
        ["--model", "m", "--prompt", "x"],
        models=[],
        tmp_path=str(tmp_path),
        has_task_md=True,
    )
    prompt = run_agent_mock.call_args.args[2][1]["content"]
    assert prompt.endswith("Implement TASK.md\nx\n")

    _, run_agent_mock = _run_main(["--model", "m", "--prompt", "x"], models=[])
    prompt = run_agent_mock.call_args.args[2][1]["content"]
    assert "Implement TASK.md" not in prompt


def test_main_run_shell_timeout_in_default_prompt():
    from coding_harness.tools import SHELL_TIMEOUT

    _, run_agent_mock = _run_main(["--model", "m", "--prompt", "p"], models=[])
    prompt = run_agent_mock.call_args.args[2][1]["content"]
    assert f"timeout of {SHELL_TIMEOUT}s" in prompt


def test_main_task_md_runs_without_interaction(monkeypatch, tmp_path, capsys):
    """With TASK.md and no --prompt: run immediately, never ask for a prompt."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "TASK.md").write_text("do it", encoding="utf-8")

    prompts = []

    def fake_input(prompt=""):
        prompts.append(prompt)
        raise EOFError  # ends the follow-up loop

    monkeypatch.setattr("builtins.input", fake_input)
    _, run_agent_mock = _run_main(
        ["--model", "m"],
        models=[SimpleNamespace(id="m")],
        tmp_path=str(tmp_path),
        has_task_md=True,
    )
    prompt = run_agent_mock.call_args.args[2][1]["content"]
    assert prompt.endswith("Implement TASK.md\n")
    # The initial prompt was NOT asked for; only the follow-up loop ran.
    assert prompts == ["> "]
    run_agent_mock.assert_called_once()
    assert "You are an autonomous coding agent" in str(run_agent_mock.call_args)


def test_main_task_md_on_tty_runs_without_prompt_request(monkeypatch, capsys, tmp_path):
    """On a real terminal TASK.md still auto-runs: no ``prompt:`` prompt.

    The startup ``prompt:`` prompt is only asked when the user must
    provide the prompt (no TASK.md, no --prompt) - a terminal session
    with TASK.md starts the run immediately (the regression that
    started this: ``prompt: `` appeared even though TASK.md existed).
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "TASK.md").write_text("do it", encoding="utf-8")

    # A real terminal (tty) - the environment where the bug happened.
    monkeypatch.setattr(sys, "stdin", _FakeStdin(is_tty=True))

    # Every input() call is recorded; a line other than the idle "> "
    # prompt (the "prompt:" request) fails the test.
    def fake_input(prompt=""):
        if not prompt.startswith("> "):
            raise AssertionError(f"unexpected prompt asked: {prompt!r}")
        raise EOFError  # ends the follow-up loop

    monkeypatch.setattr("builtins.input", fake_input)
    _run_main_real(["--model", "m"], models=[])


def test_main_step_timeout_passed_to_run_agent():
    _, run_agent_mock = _run_main(
        ["--model", "m", "--prompt", "p", "--step-timeout", "7"],
        models=[SimpleNamespace(id="m")],
    )
    assert run_agent_mock.call_args.args[4] == 7.0


def test_main_exit_stops_after_first_run(capsys):
    _, run_agent_mock = _run_main(
        ["--model", "m", "--prompt", "p", "--exit"], models=[SimpleNamespace(id="m")]
    )
    run_agent_mock.assert_called_once()
    assert "You are an autonomous coding agent" in str(run_agent_mock.call_args)


def test_main_interactive_follow_up_continues_conversation(capsys):
    _, run_agent_mock = _run_main(
        ["--model", "m", "--prompt", "p"],
        models=[SimpleNamespace(id="m")],
        inputs=["", "fix the bug", "/exit"],
    )
    assert run_agent_mock.call_count == 2
    first_messages = run_agent_mock.call_args_list[0].args[2]
    second_messages = run_agent_mock.call_args_list[1].args[2]
    # Same conversation: the follow-up is appended, not restarted.
    assert second_messages is first_messages
    assert second_messages[-1] == {"role": "user", "content": "fix the bug"}
    # The default prompt was only sent once.
    assert sum(1 for m in second_messages if m["role"] == "system") == 1


def test_main_interactive_unknown_command(capsys):
    _, run_agent_mock = _run_main(
        ["--model", "m", "--prompt", "p"],
        models=[SimpleNamespace(id="m")],
        inputs=["/bogus", "/exit"],
    )
    # Unknown commands do not trigger another agent run.
    run_agent_mock.assert_called_once()
    assert "Unknown command" in capsys.readouterr().out


# --- the /compact command -----------------------------------------------------


def test_force_compaction_compacts_and_resets_the_guard():
    """A forced compaction runs below the budget and clears the guard."""
    from coding_harness.main import _force_compaction

    client = fake_client("checkpoint")
    guard = LoopGuard()
    compactor = Compactor(client, "m", 100000, min_remaining=5, keep_recent=2)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "goal"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "r1"},
        {"role": "assistant", "content": "r2"},
        {"role": "user", "content": "r3"},
        {"role": "assistant", "content": "r4"},
    ]
    assert _force_compaction(compactor, messages, guard) is True
    assert "checkpoint" in messages[2]["content"]
    # The recent window (2 messages) survived verbatim.
    assert messages[-1] == {"role": "assistant", "content": "r4"}
    # The guard was reset (the loop-detection windows are cleared).
    assert guard._actions == deque()
    assert guard._interventions == {}


def test_force_compaction_repairs_incomplete_tool_group():
    """An interrupted step must not survive /compact as an orphan.

    The reported failure: a key press stopped a step mid-tool-group (the
    assistant message keeps its tool_calls, but not every tool response
    was executed). The compaction then kept that broken group verbatim
    in the recent slice, so the *next* request died with HTTP 400:
    "an assistant message that made tool calls cannot be continued".
    Every tool call must have its response after the compaction,
    no matter where the cut lands.
    """
    from coding_harness.main import _force_compaction

    compactor = Compactor(
        fake_client("checkpoint"), "m", 100000, min_remaining=5, keep_recent=2
    )
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "goal"},
        {"role": "assistant", "content": "old"},
        {"role": "user", "content": "old follow-up"},
        # The interrupted step: two tool calls, one response only.
        {
            "role": "assistant",
            "content": "let me check",
            "tool_calls": [
                {
                    "id": "a1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                },
                {
                    "id": "a2",
                    "type": "function",
                    "function": {"name": "run_shell", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "a1", "content": "file content"},
    ]
    assert _force_compaction(compactor, messages) is True
    responded = [m["tool_call_id"] for m in messages if m["role"] == "tool"]
    for call in messages[-3]["tool_calls"]:
        assert call["id"] in responded
    assert messages[-1]["tool_call_id"] == "a2"
    assert messages[-1]["content"].startswith("Error:")
    assert "run_shell" in messages[-1]["content"]


def test_force_compaction_refuses_when_nothing_removable():
    from coding_harness.main import _force_compaction

    compactor = Compactor(fake_client(), "m", 100000)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "goal"},
    ]
    assert _force_compaction(compactor, messages) is False


def test_main_compact_command_forces_compaction(capsys, tmp_path, monkeypatch):
    """/compact compacts the history without another agent run."""
    monkeypatch.chdir(tmp_path)
    real_compactor = Compactor

    def make_compactor(client, model, max_context=None, **kwargs):
        # A small budget so the forced compaction actually fires with the
        # small history of this test.
        kwargs.setdefault("min_remaining", 5)
        kwargs.setdefault("keep_recent", 2)
        return real_compactor(
            fake_client("## Primary Goal\nforced checkpoint"), model, 100, **kwargs
        )

    def fake_run_agent(*args, **kwargs):
        # The mocked agent still leaves a (small) history behind: the
        # system prompt, the initial goal, the tool-call exchange and a
        # couple of turns - enough for a forced compaction to remove the
        # middle slice. The messages list is one of the positional
        # arguments.
        messages = args[2]
        messages.append({"role": "assistant", "content": "turn one"})
        messages.append({"role": "user", "content": "follow up"})
        messages.append({"role": "assistant", "content": "turn two"})

    with (
        mock.patch.object(
            sys, "argv", ["coding_harness", "--model", "m", "--prompt", "p"]
        ),
        mock.patch.object(sys, "stdin", _FakeStdin(is_tty=False)),
        mock.patch(
            "coding_harness.main.OpenAI",
            return_value=mock.MagicMock(
                models=mock.MagicMock(
                    list=mock.Mock(
                        return_value=mock.MagicMock(data=[SimpleNamespace(id="m")])
                    )
                )
            ),
        ),
        mock.patch(
            "coding_harness.main.run_agent", side_effect=fake_run_agent
        ) as run_agent_mock,
        mock.patch("coding_harness.main.session_path", return_value=None),
        mock.patch("coding_harness.main.Compactor", side_effect=make_compactor),
        mock.patch("builtins.input", side_effect=["/compact", "/exit"]),
    ):
        main()
    out = capsys.readouterr().out
    # The forced compaction made a summarization call ...
    assert "Compacted the conversation history" in out
    assert "forced checkpoint" in out
    # ... but never started another agent run.
    run_agent_mock.assert_called_once()


def test_main_compact_command_refused_when_nothing_removable(
    capsys, tmp_path, monkeypatch
):
    """When the history cannot be compacted, the command says so and keeps looping."""
    monkeypatch.chdir(tmp_path)
    real_compactor = Compactor

    def make_compactor(client_, model, max_context=None, **kwargs):
        # keep_recent=10: the recent window reaches back to the protected
        # initial user message, so nothing between head and recent
        # messages can be removed.
        kwargs.setdefault("keep_recent", 10)
        kwargs.setdefault("min_remaining", 5)
        return real_compactor(
            fake_client("## Primary Goal\nforced checkpoint"), model, 100, **kwargs
        )

    with (
        mock.patch.object(
            sys, "argv", ["coding_harness", "--model", "m", "--prompt", "p"]
        ),
        mock.patch.object(sys, "stdin", _FakeStdin(is_tty=False)),
        mock.patch(
            "coding_harness.main.OpenAI",
            return_value=mock.MagicMock(
                models=mock.MagicMock(
                    list=mock.Mock(
                        return_value=mock.MagicMock(data=[SimpleNamespace(id="m")])
                    )
                )
            ),
        ),
        mock.patch("coding_harness.main.run_agent") as run_agent_mock,
        mock.patch("coding_harness.main.session_path", return_value=None),
        mock.patch("coding_harness.main.Compactor", side_effect=make_compactor),
        mock.patch("builtins.input", side_effect=["/compact", "/exit"]),
    ):
        main()
    out = capsys.readouterr().out
    assert "Nothing to compact" in out
    run_agent_mock.assert_called_once()


def _interrupt_with_command(monkeypatch, command, runs=None, inputs=None, on_run=None):
    """Patch main() for a run whose interrupt is answered with ``command``.

    Returns ``(runs, stack)``. The interrupt key is queued during the
    first run; the context prompt (:func:`ask_interruption`, using
    :data:`coding_harness.prompt.CONTEXT_PROMPT`) is patched to answer
    with ``command``, so the queued follow-up text of the interruption
    is ``command``.
    ``runs`` optionally overrides the run list (when the caller patches
    the collaborators after the stack was built); ``inputs`` optionally
    replaces the ``input()`` behaviour of the helper (a callable - used
    directly - or a list of canned answers); ``on_run`` optionally
    replaces the run handler (it must queue the interrupt itself).
    """
    tmp = tempfile.mkdtemp()
    monkeypatch.chdir(tmp)
    if runs is None:
        runs = []

    def default_on_run(n, messages):
        if n == 1:
            # The key press arrives while the first run is active; the
            # follow-up context is asked at the next safe point (the
            # patched prompt below answers with ``command``).
            FakeListener.last_instance._request.request("")
            # The mocked agent leaves a small history behind (like the
            # real one): enough turns for a /compact to remove the
            # middle slice.
            messages.append({"role": "assistant", "content": "turn one"})
            messages.append({"role": "user", "content": "follow up"})
            messages.append({"role": "assistant", "content": "turn two"})

    on_run = on_run or default_on_run

    client = _fake_client()
    stack, _ = _main_env(
        monkeypatch,
        client,
        runs,
        on_run=on_run,
        inputs=inputs if callable(inputs) else (inputs or None),
    )
    # A tty stdin: _ask_pending_context asks for the follow-up context,
    # which is answered by the patched prompt below (not through input).
    stack.enter_context(mock.patch.object(sys, "stdin", _FakeStdin(is_tty=True)))
    stack.enter_context(
        mock.patch(
            "coding_harness.main.InterruptListener",
            lambda request_, on_trigger: FakeListener(request_),
        )
    )
    stack.enter_context(
        mock.patch(
            "coding_harness.main.ask_interruption",
            side_effect=lambda request, lines=None: request.request(command),
        )
    )
    # The press/stopped notices are interactive-only; the fake sys of
    # these tests has no real terminal, so the gate is forced open.
    stack.enter_context(_interactive_gate(True))
    return runs, stack


def test_main_compact_command_at_the_interruption_prompt(capsys, tmp_path, monkeypatch):
    """/compact typed at the interrupt prompt forces a compaction.

    The command is a harness command, not a message for the model: it
    must not be delivered to the conversation (the regression that
    started this: /compact was passed to the model as regular text).
    After the compaction the agent continues right away (the loops keep
    going without the idle prompt - no /continue needed).
    """
    monkeypatch.chdir(tmp_path)
    real_compactor = Compactor
    runs = []

    def make_compactor(client, model, max_context=None, **kwargs):
        # A small budget so the forced compaction actually fires with the
        # small history of this test.
        kwargs.setdefault("min_remaining", 5)
        kwargs.setdefault("keep_recent", 2)
        return real_compactor(
            fake_client("## Primary Goal\nforced checkpoint"), model, 100, **kwargs
        )

    _, stack = _interrupt_with_command(monkeypatch, "/compact", runs=runs)
    stack.enter_context(
        mock.patch("coding_harness.main.Compactor", side_effect=make_compactor)
    )
    with stack:
        main()

    out = capsys.readouterr().out
    # The command was recognized at the interruption prompt ...
    assert "Compacted the conversation history" in out
    assert "forced checkpoint" in out
    # ... and the loops continued right after: the second agent run
    # started without the idle prompt ("compacted" is not a user
    # message), and "/compact" itself is nowhere in the conversation.
    assert len(runs) == 2
    assert not any(
        msg.get("content") == "/compact" for messages in runs for msg in messages
    )
    assert not any(
        msg.get("content") == "compacted" for messages in runs for msg in messages
    )


def test_main_init_command_at_the_interruption_prompt(tmp_path, monkeypatch):
    """/init typed at the interrupt prompt appends the AGENTS.md prompt.

    The command is a harness command (like /compact): it is not delivered
    to the model, but it appends a user message asking the model to
    refresh AGENTS.md, and the agent continues right away (second run).
    """
    from coding_harness.main import INIT_PROMPT

    runs = []
    _, stack = _interrupt_with_command(monkeypatch, "/init", runs=runs)
    with stack:
        main()

    # Two runs happened: the interrupted one and the /init continuation.
    assert len(runs) == 2
    # The second run's history contains the AGENTS.md prompt ...
    assert any(
        msg.get("role") == "user" and msg.get("content") == INIT_PROMPT
        for msg in runs[1]
    )
    # ... and the command itself was never delivered verbatim.
    assert not any(
        msg.get("content") == "/init" for messages in runs for msg in messages
    )


def test_main_init_command_at_the_idle_prompt(tmp_path, monkeypatch):
    """/init typed at the idle prompt continues the agent right away.

    Regression: /init only appended the AGENTS.md refresh prompt and
    returned to the idle "> " prompt, so the command never started a
    run - it appeared to do nothing. It must continue the agent with
    the prompt right away (a second run whose history carries the
    INIT_PROMPT), without delivering the command verbatim.
    """
    from coding_harness.main import INIT_PROMPT

    monkeypatch.chdir(tmp_path)
    runs = []

    def fake_run_agent(client, model, messages, *args, **kwargs):
        runs.append(list(messages))

    with (
        mock.patch.object(
            sys, "argv", ["coding_harness", "--model", "m", "--prompt", "p"]
        ),
        mock.patch.object(sys, "stdin", _FakeStdin(is_tty=False)),
        mock.patch(
            "coding_harness.main.OpenAI",
            return_value=mock.MagicMock(
                models=mock.MagicMock(
                    list=mock.Mock(
                        return_value=mock.MagicMock(data=[SimpleNamespace(id="m")])
                    )
                )
            ),
        ),
        mock.patch("coding_harness.main.run_agent", side_effect=fake_run_agent),
        mock.patch("coding_harness.main.session_path", return_value=None),
        mock.patch("builtins.input", side_effect=["/init", "/exit"]),
    ):
        main()

    # Two runs happened: the initial one and the /init continuation.
    assert len(runs) == 2
    # The second run's history ends with the AGENTS.md refresh prompt ...
    assert runs[1][-1]["role"] == "user"
    assert runs[1][-1]["content"] == INIT_PROMPT
    # ... and the command itself was never delivered verbatim.
    assert not any(
        msg.get("content") == "/init" for messages in runs for msg in messages
    )


def test_main_init_command_from_prompt_line(tmp_path, monkeypatch, capsys):
    """A slash command passed with --prompt is handled, not delivered.

    ``--prompt "/init"`` triggers the same unified command handling as
    the interactive prompt: the AGENTS.md refresh prompt is appended to
    a real conversation (system + user goal) and the agent runs with it;
    the command itself is never delivered to the model verbatim.
    """
    from coding_harness.main import INIT_PROMPT

    monkeypatch.chdir(tmp_path)
    runs = []

    def fake_run_agent(client, model, messages, *args, **kwargs):
        runs.append(list(messages))

    with (
        mock.patch.object(
            sys, "argv", ["coding_harness", "--model", "m", "--prompt", "/init"]
        ),
        mock.patch.object(sys, "stdin", _FakeStdin(is_tty=False)),
        mock.patch(
            "coding_harness.main.OpenAI",
            return_value=mock.MagicMock(
                models=mock.MagicMock(
                    list=mock.Mock(
                        return_value=mock.MagicMock(data=[SimpleNamespace(id="m")])
                    )
                )
            ),
        ),
        mock.patch("coding_harness.main.run_agent", side_effect=fake_run_agent),
        mock.patch("coding_harness.main.session_path", return_value=None),
        mock.patch("coding_harness.main.time.sleep"),
        mock.patch("builtins.input", side_effect=EOFError),
    ):
        main()

    assert len(runs) == 1
    assert runs[0][0]["role"] == "system"
    # The appended user message is the AGENTS.md refresh prompt ...
    assert {"role": "user", "content": INIT_PROMPT} in runs[0]
    # ... and the command itself was never delivered verbatim.
    assert not any(msg.get("content") == "/init" for msg in runs[0])
    # The prompt was displayed to the user (what is happening).
    out = capsys.readouterr().out
    assert "user (/init)" in out


def test_main_exit_command_from_prompt_line_exits(tmp_path, monkeypatch, capsys):
    """``--prompt "/exit"`` leaves immediately: no agent run happens."""
    monkeypatch.chdir(tmp_path)
    run_agent_mock = mock.Mock()
    with (
        mock.patch.object(
            sys, "argv", ["coding_harness", "--model", "m", "--prompt", "/exit"]
        ),
        mock.patch.object(sys, "stdin", _FakeStdin(is_tty=False)),
        mock.patch(
            "coding_harness.main.OpenAI",
            return_value=mock.MagicMock(
                models=mock.MagicMock(
                    list=mock.Mock(
                        return_value=mock.MagicMock(data=[SimpleNamespace(id="m")])
                    )
                )
            ),
        ),
        mock.patch("coding_harness.main.run_agent", run_agent_mock),
        mock.patch("coding_harness.main.session_path", return_value=None),
        mock.patch("coding_harness.main.time.sleep"),
    ):
        main()
    run_agent_mock.assert_not_called()
    # No run happened; the session ended cleanly right after the command.
    capsys.readouterr()


def _run_init_command_typed_at_the_start_prompt(
    monkeypatch, inputs=None, argv_extra=(), with_session=None
):
    """Run main() for ``/init`` (and friends) typed at the ``prompt:`` prompt.

    The first ``input()`` answers the ``prompt:`` prompt with the given
    lines (``inputs``, default ``["/init", ""]``); the follow-up ``> ``
    prompt is answered the same way (its lines come after the
    ``prompt:`` ones); a ``None`` answer (or EOFError) ends the follow-up
    loop. Returns the recorded agent runs and the list of prompts shown.

    The working directory is kept as-is (the autouse conftest fixture
    gives every test its own tmp directory): a TASK.md written by the
    test stays inside it, so the auto-run logic sees it.
    """
    runs = []
    prompts = []
    # The ``prompt:`` read is multi-line: an empty line ends it (the
    # command is decoded from the first line).
    lines = iter(inputs if inputs is not None else ["/init", ""])

    def fake_input(prompt=""):
        prompts.append(prompt)
        try:
            answer = next(lines)
        except StopIteration:
            raise EOFError
        if answer is None:
            raise EOFError
        return answer

    client = mock.MagicMock()
    client.models.list.return_value = mock.MagicMock(
        data=[SimpleNamespace(id="m", max_model_len=10)]
    )
    with (
        mock.patch.object(
            sys,
            "argv",
            ["coding_harness", "--model", "m", *argv_extra],
        ),
        mock.patch.object(sys, "stdin", _FakeStdin(is_tty=True)),
        mock.patch("coding_harness.main.OpenAI", return_value=client),
        mock.patch(
            "coding_harness.main.run_agent",
            side_effect=lambda *a, **kw: runs.append(list(a[2])),
        ),
        mock.patch("coding_harness.main.time.sleep"),
        mock.patch("builtins.input", fake_input),
        mock.patch("coding_harness.main.session_path", return_value=with_session),
    ):
        main()
    return runs, prompts


def test_main_init_typed_at_the_start_prompt(tmp_path, monkeypatch, capsys):
    """``/init`` typed at the ``prompt:`` prompt is a command, not a prompt.

    The unified command handling takes over: the AGENTS.md refresh
    prompt is appended to a real conversation (system + user goal), the
    prompt is displayed, and the agent runs with it - the literal
    ``/init`` is never delivered to the model.
    """
    from coding_harness.main import INIT_PROMPT

    runs, prompts = _run_init_command_typed_at_the_start_prompt(monkeypatch)
    assert len(runs) == 1
    assert runs[0][0]["role"] == "system"
    assert {"role": "user", "content": INIT_PROMPT} in runs[0]
    # The command itself was never delivered verbatim ...
    assert not any(msg.get("content") == "/init" for msg in runs[0])
    # ... and the prompt was shown to the user.
    out = capsys.readouterr().out
    assert "user (/init)" in out
    # The session is interactive: the idle "> " prompt follows (the
    # second "  " line is the multi-line reader's continuation prompt of
    # the START_PROMPT read).
    assert prompts[0].startswith("prompt")
    assert any(p.startswith("> ") for p in prompts)


def test_main_init_typed_at_the_start_prompt_with_task_md(
    tmp_path, monkeypatch, capsys
):
    """TASK.md auto-runs right away: the ``prompt:`` prompt is never shown.

    The startup ``prompt:`` prompt is only asked when the user has to
    provide the prompt; with TASK.md the run starts immediately - so a
    typed ``/init`` never even gets the chance to beat the auto-run
    (the prompt is not shown at all).
    """
    from coding_harness.main import INIT_PROMPT

    monkeypatch.chdir(tmp_path)
    (tmp_path / "TASK.md").write_text("do it", encoding="utf-8")
    # No session file: nothing interrupts the startup with the resume
    # question. The scripted "/init" line is now consumed by the idle
    # "> " follow-up prompt (the ``prompt:`` prompt is never shown), so
    # the next answer (EOF) ends the session - after the /init run.
    runs, prompts = _run_init_command_typed_at_the_start_prompt(
        monkeypatch, inputs=["/init"], with_session=None
    )
    # The ``prompt:`` prompt was never asked: TASK.md ran immediately.
    assert not any(p.startswith("prompt") for p in prompts)
    assert any(p.startswith("> ") for p in prompts)
    # The first run carried the TASK.md goal, not the /init prompt (the
    # second run is the /init command itself, handled at the "> " prompt).
    assert any(
        msg.get("role") == "user" and "Implement TASK.md" in (msg.get("content") or "")
        for msg in runs[0]
    )
    assert not any(msg.get("content") == INIT_PROMPT for msg in runs[0])


def test_main_multiline_start_prompt_is_not_a_command(monkeypatch):
    """A multi-line ``prompt:`` input is a regular prompt, never a command."""
    runs, _ = _run_init_command_typed_at_the_start_prompt(
        monkeypatch, inputs=["/init", "second line", ""]
    )
    assert len(runs) == 1
    # The whole typed text became the user prompt (the command handling
    # did not take over).
    user = runs[0][1]["content"]
    assert user.endswith("/init\nsecond line\n")


def test_main_exit_typed_at_the_start_prompt_ends_without_a_run(monkeypatch):
    """``/exit`` typed at the ``prompt:`` prompt ends the session at once."""
    runs, prompts = _run_init_command_typed_at_the_start_prompt(
        monkeypatch, inputs=["/exit"]
    )
    assert runs == []
    # No idle prompt: the session ended right after the command (the
    # "  " is the multi-line reader's continuation prompt of the
    # START_PROMPT read).
    assert prompts == ["prompt: ", "  "]


def test_main_unknown_command_at_the_start_prompt_returns_to_the_prompt(
    monkeypatch, capsys
):
    """An unknown command at the ``prompt:`` prompt reports and prompts again."""
    runs, prompts = _run_init_command_typed_at_the_start_prompt(
        monkeypatch, inputs=["/bogus", None]
    )
    assert runs == []
    out = capsys.readouterr().out
    assert "Unknown command '/bogus'" in out
    # The session went back to the idle "> " prompt (the command was not
    # delivered to the model).
    assert any(p.startswith("> ") for p in prompts)


def test_main_exit_command_from_prompt_line_with_exit_exits_cleanly(
    tmp_path, monkeypatch, capsys
):
    """``--prompt "/exit" --exit`` ends without a run and without error.

    Covers the ``/exit``-with-``--exit`` branch of the prompt command
    dispatch (the session ends right there).
    """
    monkeypatch.chdir(tmp_path)
    session = _write_session(tmp_path, [("user", "old goal")])
    run_agent_mock = mock.Mock()
    with (
        mock.patch.object(
            sys,
            "argv",
            ["coding_harness", "--model", "m", "--prompt", "/exit", "--exit"],
        ),
        mock.patch.object(sys, "stdin", _FakeStdin(is_tty=False)),
        mock.patch(
            "coding_harness.main.OpenAI",
            return_value=mock.MagicMock(
                models=mock.MagicMock(
                    list=mock.Mock(
                        return_value=mock.MagicMock(data=[SimpleNamespace(id="m")])
                    )
                )
            ),
        ),
        mock.patch("coding_harness.main.run_agent", run_agent_mock),
        mock.patch("coding_harness.main.session_path", return_value=session),
        mock.patch("coding_harness.main.time.sleep"),
    ):
        main()
    run_agent_mock.assert_not_called()
    # A deliberate /exit is not an error: nothing on stderr.
    assert capsys.readouterr().err == ""
    # The clean exit removed the session file.
    assert not os.path.exists(session)


def test_main_unknown_command_from_prompt_line_exits_with_error(
    tmp_path, monkeypatch, capsys
):
    """An unknown command with --exit is a fatal error, not a silent drop."""
    monkeypatch.chdir(tmp_path)
    run_agent_mock = mock.Mock()
    with (
        mock.patch.object(
            sys,
            "argv",
            ["coding_harness", "--model", "m", "--prompt", "/bogus", "--exit"],
        ),
        mock.patch.object(sys, "stdin", _FakeStdin(is_tty=False)),
        mock.patch(
            "coding_harness.main.OpenAI",
            return_value=mock.MagicMock(
                models=mock.MagicMock(
                    list=mock.Mock(
                        return_value=mock.MagicMock(data=[SimpleNamespace(id="m")])
                    )
                )
            ),
        ),
        mock.patch("coding_harness.main.run_agent", run_agent_mock),
        mock.patch("coding_harness.main.session_path", return_value=None),
        mock.patch("coding_harness.main.time.sleep"),
        pytest.raises(SystemExit) as exc,
    ):
        main()
    assert exc.value.code == 1
    run_agent_mock.assert_not_called()
    err = capsys.readouterr().err
    assert "Unknown command '/bogus'" in err or "--exit" in err


def test_main_unknown_command_from_prompt_line_returns_to_prompt(
    tmp_path, monkeypatch, capsys
):
    """Interactively, an unknown --prompt command reports and prompts again."""
    monkeypatch.chdir(tmp_path)
    prompts = []

    def fake_input(prompt=""):
        prompts.append(prompt)
        raise EOFError  # ends the follow-up loop right away

    run_agent_mock = mock.Mock()
    with (
        mock.patch.object(
            sys, "argv", ["coding_harness", "--model", "m", "--prompt", "/bogus"]
        ),
        mock.patch.object(sys, "stdin", _FakeStdin(is_tty=True)),
        mock.patch(
            "coding_harness.main.OpenAI",
            return_value=mock.MagicMock(
                models=mock.MagicMock(
                    list=mock.Mock(
                        return_value=mock.MagicMock(data=[SimpleNamespace(id="m")])
                    )
                )
            ),
        ),
        mock.patch("coding_harness.main.run_agent", run_agent_mock),
        mock.patch("coding_harness.main.session_path", return_value=None),
        mock.patch("coding_harness.main.time.sleep"),
        mock.patch("builtins.input", fake_input),
    ):
        main()
    out = capsys.readouterr().out
    assert "Unknown command '/bogus'" in out
    # The unknown command was not delivered to the model ...
    run_agent_mock.assert_not_called()
    # ... and the session went back to the idle "> " prompt.
    assert "> " in prompts


def test_main_exit_command_at_the_interruption_prompt(tmp_path, monkeypatch):
    """The /exit command typed at the interrupt prompt leaves the loop."""
    runs, stack = _interrupt_with_command(monkeypatch, "/exit")
    # The input() side_effect raises EOFError: without the /exit the loop
    # would show the idle prompt and read the (EOF) input; with it the
    # loop ends right away - either way only the first run happened, but
    # the queued command must not be delivered to the model.
    with stack:
        main()
    assert len(runs) == 1
    assert not any(
        msg.get("content") == "/exit" for messages in runs for msg in messages
    )


def test_main_unknown_command_at_the_interruption_prompt(capsys, tmp_path, monkeypatch):
    """An unknown slash command is reported at the interrupt prompt too.

    It does not continue the agent on its own (only /compact does): the
    run keeps the idle prompt, so only the first run happened here.
    """
    runs, stack = _interrupt_with_command(monkeypatch, "/bogus")
    with stack:
        main()

    out = capsys.readouterr().out
    assert "Unknown command '/bogus'" in out
    # The command was not delivered to the model as a message and did
    # not trigger another agent run.
    assert len(runs) == 1
    assert not any(
        msg.get("content") == "/bogus" for messages in runs for msg in messages
    )


def test_main_compact_at_the_interruption_prompt_continues_without_idle_prompt(
    capsys, monkeypatch
):
    """Regression: /compact at the interrupt prompt continued the loops.

    The reported flow: the run is interrupted, /compact is typed at the
    "interrupt (add context ...)" prompt (then an empty line); the agent
    must continue right away - no idle "> " prompt in between, no
    /continue needed.
    """
    real_compactor = Compactor
    runs = []
    prompted = []
    seen_at_second_run = []

    def make_compactor(client, model, max_context=None, **kwargs):
        kwargs.setdefault("min_remaining", 5)
        kwargs.setdefault("keep_recent", 2)
        return real_compactor(
            fake_client("## Primary Goal\nforced checkpoint"), model, 100, **kwargs
        )

    def on_run(n, messages):
        if n == 1:
            # The key press arrives while the first run is active; the
            # follow-up context is asked at the next safe point (the
            # patched prompt answers with ``/compact``).
            FakeListener.last_instance._request.request("")
            # A small history: enough turns for /compact to remove the
            # middle slice.
            messages.append({"role": "assistant", "content": "turn one"})
            messages.append({"role": "user", "content": "follow up"})
            messages.append({"role": "assistant", "content": "turn two"})
        elif n == 2:
            # The continuation run started right after the compaction:
            # the idle prompt was never shown in between.
            seen_at_second_run.append(list(prompted))

    def fake_input(prompt=""):
        prompted.append(prompt)
        raise EOFError  # end the loop right after the idle prompt

    runs, stack = _interrupt_with_command(
        monkeypatch, "/compact", runs=runs, inputs=fake_input, on_run=on_run
    )
    stack.enter_context(
        mock.patch("coding_harness.main.Compactor", side_effect=make_compactor)
    )
    # The docker-warning pause of main() is a real 3s sleep; silence it
    # (the real sleep is still exercised by the dedicated docker tests).
    stack.enter_context(mock.patch("coding_harness.main.time.sleep"))
    with stack:
        main()

    out = capsys.readouterr().out
    assert "Compacted the conversation history" in out
    # The agent continued right after the compaction: a second run
    # happened without the idle prompt shown in between (the idle prompt
    # only appears after that run finished, and the EOF input ends it).
    assert len(runs) == 2
    assert seen_at_second_run == [[]]
    # The only prompt was the idle one after the continuation run.
    assert prompted == ["> "]


def test_run_command_returns_false_for_plain_text():
    """_run_command reports non-commands (False) to the caller."""
    from coding_harness.main import _run_command

    compactor = Compactor(mock.MagicMock(), "m", 100000)
    assert _run_command("hello", compactor, [], LoopGuard()) is False


def test_main_interactive_eof_exits(capsys):
    _, run_agent_mock = _run_main(
        ["--model", "m", "--prompt", "p"],
        models=[SimpleNamespace(id="m")],
        inputs=[EOFError()],
    )
    run_agent_mock.assert_called_once()
    assert "You are an autonomous coding agent" in str(run_agent_mock.call_args)


def test_main_interactive_keyboard_interrupt_exits(capsys):
    _, run_agent_mock = _run_main(
        ["--model", "m", "--prompt", "p"],
        models=[SimpleNamespace(id="m")],
        inputs=[KeyboardInterrupt()],
    )
    run_agent_mock.assert_called_once()
    assert "You are an autonomous coding agent" in str(run_agent_mock.call_args)


# --- loop detection integration -----------------------------------------------


def make_guard_for_tests():
    from coding_harness.guard import LoopGuard

    return LoopGuard()


def test_run_agent_blocks_identical_tool_call(tmp_path):
    """A repeat that is already a confirmed offense is blocked, not executed.

    The first identical repeat is only a soft warning (the call runs, P5);
    the next one is blocked.
    """
    f = tmp_path / "f.txt"
    f.write_text("content", encoding="utf-8")
    args = json.dumps({"path": str(f)})
    client = make_client(
        [
            make_chunk(tool_calls=[make_fragment(0, "1", "read_file", args)]),
        ],
        [
            make_chunk(tool_calls=[make_fragment(0, "2", "read_file", args)]),
        ],
        [
            make_chunk(tool_calls=[make_fragment(0, "3", "read_file", args)]),
        ],
        [make_chunk(content="done")],
    )
    messages = [{"role": "user", "content": "task"}]
    run_agent(client, "m", messages, loop_guard=make_guard_for_tests())

    tool_messages = tool_contents(messages)
    assert len(tool_messages) == 3
    assert "content" in tool_messages[0]["content"]
    # The second call ran (soft warning), the third was blocked.
    assert "looked like a loop" in tool_messages[1]["content"]
    assert (
        "blocked by the harness because a loop was detected (repeat)"
        in (tool_messages[2]["content"])
    )
    # The intervention was injected into the conversation.
    interventions = [
        m
        for m in messages
        if isinstance(m, dict)
        and m.get("role") == "user"
        and "completely different approach" in str(m.get("content", ""))
    ]
    assert len(interventions) >= 1


def test_run_agent_prunes_context_on_loop(tmp_path):
    """A detected repeat prunes stale tool outputs from the history."""
    f = tmp_path / "f.txt"
    f.write_text("x" * 5000, encoding="utf-8")
    args = json.dumps({"path": str(f)})
    calls = [
        make_chunk(tool_calls=[make_fragment(0, f"c{i}", "read_file", args)])
        for i in range(5)
    ]
    client = make_client(*[[c] for c in calls], [make_chunk(content="done")])
    messages = [{"role": "user", "content": "task"}]
    run_agent(client, "m", messages, loop_guard=make_guard_for_tests())

    pruned = [
        m
        for m in messages
        if m.get("role") == "tool"
        and m.get("content") == "[... earlier tool output pruned ...]"
    ]
    assert pruned, "old tool outputs must be pruned after the loop was flagged"
    # The most recent tool result is never pruned.
    assert (
        "xxxx" in tool_contents(messages)[-1]["content"]
        or "blocked" in (tool_contents(messages)[-1]["content"])
    )


def test_run_agent_error_signature_intervention():
    """Retrying the same failing command past the error limit is blocked (P3).

    The error loop only blocks a *retry* of the same failing action, not
    every subsequent tool call: four different failing commands stay free,
    but retrying one of them after the limit is an error loop.
    """
    err = "Error executing run_shell: boom\nStep duration: 0.1s"
    # Three *different* failing commands hit the error-signature limit
    # without tripping the exact-repeat detector; the fourth call retries
    # the first one, which is now an error loop (P3).
    calls = [
        make_chunk(
            tool_calls=[
                make_fragment(0, f"e{i}", "run_shell", json.dumps({"command": c}))
            ]
        )
        for i, c in enumerate(["make check", "make build", "make test"])
    ]
    for tag in ("retry", "retry2"):
        calls.append(
            make_chunk(
                tool_calls=[
                    make_fragment(
                        0, tag, "run_shell", json.dumps({"command": "make check"})
                    )
                ]
            )
        )
    client = make_client(*[[c] for c in calls], [make_chunk(content="done")])
    messages = [{"role": "user", "content": "task"}]
    with mock.patch(
        "coding_harness.tools.execute_tool",
        side_effect=lambda name, args: ToolOutput(content=err),
    ):
        run_agent(client, "m", messages, loop_guard=make_guard_for_tests())

    blocked = [
        m
        for m in tool_contents(messages)
        if "loop was detected (error)" in m["content"]
    ]
    assert len(blocked) >= 1
    assert any(
        m.get("role") == "user" and "different approach" in str(m.get("content", ""))
        for m in messages
    )


def test_run_agent_locks_edit_tools_after_repeated_loops(tmp_path):
    """After enough edit interventions, editing tools are disabled."""
    f = tmp_path / "f.txt"
    f.write_text("aaa", encoding="utf-8")
    args = json.dumps({"path": str(f), "old_str": "a", "new_str": "b"})
    # The first edit runs, the second is a soft warning (it still runs), the
    # next three are blocked repeats (three interventions -> the reflection
    # lock engages), and the following edits surface the lock as a
    # "reflection" intervention.
    calls = [
        make_chunk(tool_calls=[make_fragment(0, f"e{i}", "edit_file", args)])
        for i in range(7)
    ]
    # A plain text reply ends the reflection (it unlocks the edit tools),
    # so a further step proves the tools are offered again.
    client = make_client(
        *[[c] for c in calls],
        [make_chunk(content="reflection")],
        [make_chunk(content="all done")],
    )
    messages = [{"role": "user", "content": "task"}]
    guard = make_guard_for_tests()
    # The edit always fails with the same error -> repeats + error loop.
    with mock.patch(
        "coding_harness.tools.execute_tool",
        side_effect=lambda name, a: (
            ToolOutput(content="Error executing edit_file: 'old_str' was not found")
            if name == "edit_file"
            else ToolOutput(content="ok")
        ),
    ):
        run_agent(client, "m", messages, loop_guard=guard)

    # The edit tools got disabled at some point ...
    assert any("temporarily disabled" in str(m.get("content", "")) for m in messages)
    # ... the reflection step was text-only ...
    assert not guard.reflection_required()
    # ... and the final step offered the edit tools again: the reflection
    # lock is released as soon as the text-only reply arrived (H1).
    assert not guard.tools_disabled()
    last_tools = client.chat.completions.create.call_args.kwargs["tools"]
    assert "edit_file" in [t["function"]["name"] for t in last_tools]


def capsys_text(messages):
    return "".join(str(m.get("content", "")) for m in messages)


def test_run_agent_reflection_note_and_tool_filtering(tmp_path):
    """While reflection is required, only read-only tools are offered."""
    from coding_harness import guard as guard_module

    guard = make_guard_for_tests()
    # Pre-lock the guard to simulate the reflection state.
    guard._locked_tools |= guard_module.EDIT_TOOLS
    guard._reflection_required = True

    client = make_client([make_chunk(content="my diagnosis")])
    messages = [{"role": "user", "content": "task"}]
    run_agent(client, "m", messages, loop_guard=guard)

    kwargs = client.chat.completions.create.call_args.kwargs
    names = [t["function"]["name"] for t in kwargs["tools"]]
    assert "read_file" in names and "run_shell" in names
    assert (
        "edit_file" not in names
        and "write_file" not in names
        and "multi_edit" not in names
    )
    # The note about disabled tools was injected.
    assert any(
        m.get("role") == "user" and "temporarily disabled" in str(m.get("content", ""))
        for m in messages
    )
    # The text-only reply cleared the reflection requirement and unlocked
    # the edit tools again (the lock lasts only until the reflection).
    assert not guard.reflection_required()
    assert not guard.tools_disabled()


def test_run_agent_without_guard_never_blocks(tmp_path):
    """Without a loop guard the old behaviour is unchanged."""
    f = tmp_path / "f.txt"
    f.write_text("data", encoding="utf-8")
    args = json.dumps({"path": str(f)})
    client = make_client(
        [
            make_chunk(tool_calls=[make_fragment(0, "1", "read_file", args)]),
        ],
        [
            make_chunk(tool_calls=[make_fragment(0, "2", "read_file", args)]),
        ],
        [make_chunk(content="done")],
    )
    run_agent(client, "m", [{"role": "user", "content": "task"}])
    for m in tool_contents(client.chat.completions.create.call_args.kwargs["messages"]):
        assert "blocked by the harness" not in m["content"]


def test_tool_call_state_snapshots_file_hashes(tmp_path):
    from coding_harness.main import _tool_call_state

    f = tmp_path / "f.txt"
    f.write_text("hello", encoding="utf-8")
    state = _tool_call_state(
        "edit_file", json.dumps({"path": str(f), "old_str": "h", "new_str": "H"})
    )
    assert set(state) == {str(f)}
    assert state[str(f)] is not None
    # Missing file: the hash is None.
    state = _tool_call_state(
        "write_file", json.dumps({"path": str(tmp_path / "new.txt"), "content": "x"})
    )
    assert state[str(tmp_path / "new.txt")] is None
    # Read-only tools and bad arguments: no snapshot.
    assert _tool_call_state("read_file", json.dumps({"path": str(f)})) == {}
    assert _tool_call_state("edit_file", "{not json") == {}
    assert _tool_call_state("edit_file", "{}") == {}


def test_run_tool_call_returns_loop_action(tmp_path):
    """_run_tool_call returns the LoopAction when it blocks a call."""
    from coding_harness import guard as guard_module
    from coding_harness.main import _run_tool_call

    g = guard_module.LoopGuard()
    # The first call runs; the second identical repeat is only a soft warning
    # (the call still runs and is recorded, confirming the offense); the
    # third is blocked (P5).
    _run_tool_call(
        {"id": "a", "function": {"name": "read_file", "arguments": "{}"}},
        [],
        loop_guard=g,
    )
    _run_tool_call(
        {"id": "b", "function": {"name": "read_file", "arguments": "{}"}},
        [],
        loop_guard=g,
    )
    messages: list = []
    action = _run_tool_call(
        {"id": "x", "function": {"name": "read_file", "arguments": "{}"}},
        messages,
        loop_guard=g,
    )
    assert action is not None
    assert action.kind == "repeat"
    assert "blocked by the harness" in messages[0]["content"]

    messages2: list = []
    assert (
        _run_tool_call(
            {"id": "y", "function": {"name": "read_file", "arguments": '{"a": 1}'}},
            messages2,
            loop_guard=g,
        )
        is None
    )


def test_run_tool_call_logs_tool_message(tmp_path):
    """Successful tool calls are logged to the session file."""
    from coding_harness.compaction import SessionLog
    from coding_harness.main import _run_tool_call

    log = SessionLog(str(tmp_path / "session.jsonl"))
    messages: list = []
    action = _run_tool_call(
        {
            "id": "z",
            "function": {
                "name": "read_file",
                "arguments": json.dumps({"path": "nonexistent-file.txt"}),
            },
        },
        messages,
        session_log=log,
    )
    assert action is None
    assert messages[-1]["role"] == "tool"
    events = log.events()
    assert [e["type"] for e in events] == ["message"]
    assert events[0]["role"] == "tool"


def test_tool_call_state_non_string_path():
    from coding_harness.main import _tool_call_state

    assert (
        _tool_call_state("write_file", json.dumps({"path": 42, "content": "x"})) == {}
    )
    assert _tool_call_state("edit_file", json.dumps({"old_str": "a"})) == {}
    assert _tool_call_state("write_file", "[1, 2]") == {}


def test_apply_loop_intervention_deduplicates(tmp_path):
    """One intervention per (kind, tool) pair; pruning happens once."""
    from coding_harness.guard import LoopAction
    from coding_harness.main import _apply_loop_intervention

    messages: list = []
    actions = [
        LoopAction("repeat", "first", tool_name="edit_file", prune=True),
        LoopAction("repeat", "dup", tool_name="edit_file", prune=True),
        LoopAction("error", "second", tool_name="run_shell"),
    ]
    _apply_loop_intervention(messages, actions)
    contents = [m["content"] for m in messages]
    assert contents == ["first", "second"]


# --- session log & compaction wiring ------------------------------------------


def test_session_path_returns_cwd_file(monkeypatch, tmp_path):
    from coding_harness.main import SESSION_FILE, session_path

    monkeypatch.chdir(tmp_path)
    assert session_path() == os.path.join(str(tmp_path), SESSION_FILE)


def test_session_path_none_for_unusable_directory(monkeypatch):
    from coding_harness.main import session_path

    # A path whose parent does not exist (and is not a directory).
    monkeypatch.setattr("os.getcwd", lambda: "/nonexistent-dir-for-harness-test/x")
    assert session_path() is None


def test_main_max_context_caps_model_value(capsys, tmp_path):
    """--max-context is combined with the model limit as a minimum."""
    models = [SimpleNamespace(id="my-model", max_model_len=222)]
    _, run_agent_mock = _run_main(
        ["--model", "my-model", "--prompt", "p", "--max-context", "100"],
        models=models,
        tmp_path=tmp_path,
    )
    assert run_agent_mock.call_args.args[3] == 100


def test_main_max_context_without_model_limit(capsys, tmp_path):
    """--max-context alone sets the limit when the model has none."""
    _, run_agent_mock = _run_main(
        ["--model", "ghost", "--prompt", "p", "--max-context", "5000"],
        models=[],
        tmp_path=tmp_path,
    )
    assert run_agent_mock.call_args.args[3] == 5000


def test_main_creates_session_log(tmp_path):
    from coding_harness.main import SESSION_FILE

    path = os.path.join(str(tmp_path), SESSION_FILE)
    seen = []

    def spy(*args, **kwargs):
        # The session file exists while the agent run is going ...
        seen.append(os.path.isfile(path))

    client = mock.MagicMock()
    client.models.list.return_value = mock.MagicMock(
        data=[SimpleNamespace(id="m", max_model_len=10)]
    )
    with (
        mock.patch.object(
            sys, "argv", ["coding_harness", "--model", "m", "--prompt", "p"]
        ),
        mock.patch("os.getcwd", return_value=str(tmp_path)),
        mock.patch("coding_harness.main.OpenAI", return_value=client),
        mock.patch("coding_harness.main.run_agent", side_effect=spy),
        mock.patch("builtins.input", side_effect=EOFError),
    ):
        main()
    assert seen == [True]
    # ... and it is deleted on a clean exit.
    assert not os.path.exists(path)


def test_session_log_kept_after_crash(tmp_path):
    """An aborted run (crash) leaves the session file for a later resume."""

    class Boom(Exception):
        pass

    client = mock.MagicMock()
    client.models.list.return_value = mock.MagicMock(
        data=[SimpleNamespace(id="m", max_model_len=10)]
    )
    with (
        mock.patch.object(
            sys, "argv", ["coding_harness", "--model", "m", "--prompt", "p"]
        ),
        mock.patch("os.getcwd", return_value=str(tmp_path)),
        mock.patch("coding_harness.main.OpenAI", return_value=client),
        mock.patch("coding_harness.main.run_agent", side_effect=Boom),
        pytest.raises(Boom),
    ):
        main()
    from coding_harness.main import SESSION_FILE

    assert os.path.isfile(os.path.join(str(tmp_path), SESSION_FILE))


def test_main_session_log_failure_is_tolerated(tmp_path):
    """A failing session log must never break a run."""
    _run_main(
        ["--model", "m", "--prompt", "p"],
        models=[SimpleNamespace(id="m")],
        tmp_path=tmp_path,
    )
    # Patch SessionLog to fail: main() must still work.
    with mock.patch("coding_harness.main.SessionLog", side_effect=OSError("read-only")):
        _, run_agent_mock = _run_main(
            ["--model", "m", "--prompt", "p"],
            models=[SimpleNamespace(id="m")],
            tmp_path=tempfile.mkdtemp(),
        )
    run_agent_mock.assert_called_once()


def test_run_agent_logs_assistant_message_via_compactor(tmp_path):
    """Assistant messages are logged through the compactor's session log."""
    from coding_harness.compaction import Compactor, SessionLog

    client = make_client([make_chunk(content="all done")])
    log = SessionLog(str(tmp_path / "session.jsonl"))
    compactor = Compactor(client, "m", None, session_log=log)
    messages = [{"role": "user", "content": "task"}]
    run_agent(client, "m", messages, compactor=compactor)
    events = log.events()
    assert any(e["type"] == "message" and e["role"] == "assistant" for e in events)


def test_run_agent_compacts_and_resets_guard(tmp_path):
    """Compaction during a run clears the loop-detection windows."""
    from coding_harness.compaction import Compactor
    from coding_harness.guard import LoopGuard

    client = make_client([make_chunk(content="done")])
    compactor = Compactor(client, "m", 100, min_remaining=5)
    compactor.compact = mock.Mock(return_value=True)
    guard = LoopGuard()
    # A recorded action in the window: it must be cleared by the reset.
    guard.record_result("read_file", "{}", "output")
    assert len(guard._actions) == 1
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
    ]
    run_agent(client, "m", messages, compactor=compactor, loop_guard=guard)
    compactor.compact.assert_called()
    # The guard was reset by the compaction: the window is empty again.
    assert len(guard._actions) == 0


def test_run_tool_call_logs_timeout_message(tmp_path):
    """A timed-out tool call is logged to the session file."""
    import time

    from coding_harness.compaction import SessionLog
    from coding_harness.main import _run_tool_call

    log = SessionLog(str(tmp_path / "session.jsonl"))
    tool_call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "read_file", "arguments": '{"path": "x"}'},
    }
    messages: list = []
    # A deadline in the past: the call is not executed.
    result = _run_tool_call(
        tool_call, messages, deadline=time.monotonic() - 1, session_log=log
    )
    assert result is None
    assert messages[-1]["content"].startswith("Error: read_file was not executed")
    assert [e["type"] for e in log.events()] == ["message"]


# --- session resume ------------------------------------------------------------


def test_confirm_yes_no_default(monkeypatch):
    from coding_harness.main import confirm

    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    assert confirm("Q?", True) is True
    assert confirm("Q?", False) is False


def test_confirm_parses_answers(monkeypatch):
    from coding_harness.main import confirm

    answers = iter(["y", "n", "YES", "no", "q?", "x", "y"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert confirm("Q?", False) is True
    assert confirm("Q?", True) is False
    assert confirm("Q?", False) is True
    assert confirm("Q?", True) is False
    # An invalid answer re-asks; the re-prompt itself is invalid ("q?").
    assert confirm("Q?", True) is True


def test_confirm_eof_or_interrupt_uses_default(monkeypatch):
    from coding_harness.main import confirm

    def raise_eof(prompt=""):
        raise EOFError

    def raise_interrupt(prompt=""):
        raise KeyboardInterrupt

    def raise_oserror(prompt=""):
        raise OSError("stdin closed")

    monkeypatch.setattr("builtins.input", raise_eof)
    assert confirm("Q?", True) is True
    monkeypatch.setattr("builtins.input", raise_interrupt)
    assert confirm("Q?", False) is False
    # A closed stdin must not block: the caller falls back to the default.
    monkeypatch.setattr("builtins.input", raise_oserror)
    assert confirm("Q?", True) is None
    assert confirm("Q?", False) is None


def _write_session(tmp_path, messages):
    """Write ``messages`` as a session file; returns its path."""
    from coding_harness.main import SESSION_FILE

    session = os.path.join(tmp_path, SESSION_FILE)
    with open(session, "w", encoding="utf-8") as f:
        for role, content in messages:
            event = {
                "type": "message",
                "role": role,
                "message": {"role": role, "content": content},
            }
            f.write(json.dumps(event) + "\n")
    return session


def test_resume_session_unusable_stdin_uses_default(monkeypatch, tmp_path):
    """A closed stdin falls back to the answer's default, never blocks."""
    from coding_harness import main as main_module

    monkeypatch.setattr(main_module, "confirm", lambda message, default: None)
    session = _write_session(tmp_path, [("user", "old goal")])
    assert main_module.resume_session(str(session), True) == [
        {"role": "user", "content": "old goal"}
    ]
    assert main_module.resume_session(str(session), False) is None


def test_repair_tool_responses_adds_missing_tools():
    from coding_harness.main import repair_tool_responses

    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                },
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "write_file", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "done"},
    ]
    repair_tool_responses(messages)
    assert len(messages) == 3
    assert messages[-1]["tool_call_id"] == "c2"
    assert messages[-1]["content"].startswith("Error:")
    assert "write_file" in messages[-1]["content"]


def test_repair_tool_responses_leaves_complete_history():
    from coding_harness.main import repair_tool_responses  # re-exported

    messages = [
        {"role": "user", "content": "goal"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read_file"}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "done"},
        {"role": "assistant", "content": "all done"},
    ]
    before = [dict(m) for m in messages]
    repair_tool_responses(messages)
    assert messages == before


def test_repair_tool_call_arguments_replaces_invalid():
    from coding_harness.main import repair_tool_call_arguments

    calls = [
        # truncated mid-string arguments (the failing session's step 502)
        {
            "id": "c1",
            "type": "function",
            "function": {"name": "run_shell", "arguments": '{"command": "ls'},
        },
        # valid JSON arguments pass through untouched
        {
            "id": "c2",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
        },
        # empty arguments are not valid JSON either
        {"id": "c3", "type": "function", "function": {"name": "t", "arguments": ""}},
    ]
    repaired = repair_tool_call_arguments(calls)

    assert repaired[0]["function"]["arguments"] == "{}"
    assert repaired[0]["id"] == "c1"
    assert repaired[0]["function"]["name"] == "run_shell"
    assert repaired[1] is calls[1]
    assert repaired[2]["function"]["arguments"] == "{}"
    for call in repaired:
        json.loads(call["function"]["arguments"])
    # the original calls are not modified
    assert calls[0]["function"]["arguments"] == '{"command": "ls'


def test_repair_tool_call_arguments_tolerates_missing_fields():
    from coding_harness.main import repair_tool_call_arguments

    repaired = repair_tool_call_arguments(
        [{"function": {"arguments": None}}, {}, {"function": None}]
    )
    assert [c["function"]["arguments"] for c in repaired] == ["{}", "{}", "{}"]
    assert [c["id"] for c in repaired] == ["", "", ""]
    assert [c["function"]["name"] for c in repaired] == ["", "", ""]


def test_resume_session_without_file(tmp_path):
    from coding_harness.main import resume_session

    assert resume_session(str(tmp_path / "nope.jsonl"), True) is None


def test_resume_session_declined(monkeypatch):
    from coding_harness import main as main_module

    monkeypatch.setattr(main_module, "confirm", lambda message, default: False)
    assert main_module.resume_session("any-file", True) is None


def test_resume_session_empty_or_unreadable(monkeypatch, tmp_path):
    from coding_harness import main as main_module

    monkeypatch.setattr(main_module, "confirm", lambda message, default: True)
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert main_module.resume_session(str(empty), True) is None
    assert main_module.resume_session(str(tmp_path / "missing.jsonl"), True) is None

    # An unreadable file (OSError) starts a fresh session instead.
    broken = tmp_path / "broken.jsonl"
    broken.write_text("", encoding="utf-8")

    def boom(path):
        raise OSError("read failed")

    monkeypatch.setattr(main_module, "replay_messages", boom)
    assert main_module.resume_session(str(broken), True) is None


def test_resume_session_replays_and_repairs(monkeypatch, tmp_path):
    from coding_harness import main as main_module

    session = tmp_path / "session.jsonl"
    events = [
        {
            "type": "message",
            "role": "system",
            "message": {"role": "system", "content": "sys"},
        },
        {"type": "compaction", "summary": "s"},
        {
            "type": "message",
            "role": "assistant",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "run_shell", "arguments": "{}"},
                    }
                ],
            },
        },
    ]
    session.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    monkeypatch.setattr(main_module, "confirm", lambda message, default: True)
    messages = main_module.resume_session(str(session), True)
    assert [m["role"] for m in messages] == ["system", "assistant", "tool"]
    assert messages[-1]["tool_call_id"] == "c1"


def _write_session(tmp_path, messages):
    """Write ``messages`` as a session file; returns its path."""
    from coding_harness.main import SESSION_FILE

    session = os.path.join(tmp_path, SESSION_FILE)
    with open(session, "w", encoding="utf-8") as f:
        for role, content in messages:
            event = {
                "type": "message",
                "role": role,
                "message": {"role": role, "content": content},
            }
            f.write(json.dumps(event) + "\n")
    return session


def test_main_resume_asks_and_reuses_history(monkeypatch, capsys):
    """An existing session file is offered for resume; 'y' reuses it."""
    tmp_path = tempfile.mkdtemp()
    monkeypatch.chdir(tmp_path)
    session = _write_session(tmp_path, [("system", "sys"), ("user", "old goal")])
    asked = []

    def fake_input(prompt=""):
        asked.append(prompt)
        if prompt.startswith("Resume"):
            return "y"
        if prompt.startswith("> "):
            raise EOFError  # ends the follow-up loop
        return ""  # _ask_prompt(): an empty fresh prompt

    monkeypatch.setattr("builtins.input", fake_input)
    # stdin is a TTY: _ask_prompt() uses input() too (never read()).
    monkeypatch.setattr("sys.stdin", _FakeStdin(is_tty=True))
    _run_main_real(
        ["--model", "m"],
        models=[SimpleNamespace(id="m", max_model_len=10)],
        session_path_value=session,
    )
    assert any(prompt.startswith("Resume previous session?") for prompt in asked)
    # A clean exit deleted the session file.
    assert not os.path.exists(session)


def test_main_resume_declined_starts_fresh(monkeypatch):
    """'n' ignores the old session file and starts a new conversation."""
    tmp_path = tempfile.mkdtemp()
    monkeypatch.chdir(tmp_path)
    session = _write_session(tmp_path, [("user", "old goal")])
    asked = []

    def fake_input(prompt=""):
        asked.append(prompt)
        if prompt.startswith("Resume"):
            return "n"
        if prompt.startswith("> "):
            raise EOFError  # ends the follow-up loop
        return ""  # _ask_prompt(): an empty fresh prompt

    monkeypatch.setattr("builtins.input", fake_input)
    monkeypatch.setattr("sys.stdin", _FakeStdin(is_tty=True))
    _run_main_real(
        ["--model", "m"],
        models=[SimpleNamespace(id="m", max_model_len=10)],
        session_path_value=session,
    )
    assert any(prompt.startswith("Resume previous session?") for prompt in asked)
    # The fresh session is written (and deleted on exit).
    assert not os.path.exists(session)


def test_main_resume_defaults_to_yes_with_exit(monkeypatch):
    """--exit never blocks: the resume question is not even asked.

    The previous session is resumed without any question (a
    non-interactive run can only continue an interrupted task).
    """
    tmp_path = tempfile.mkdtemp()
    monkeypatch.chdir(tmp_path)

    session = _write_session(tmp_path, [("user", "old goal")])
    asked = []

    def fake_input(prompt=""):
        asked.append(prompt)
        raise AssertionError("the resume question must not be asked with --exit")

    monkeypatch.setattr("builtins.input", fake_input)
    monkeypatch.setattr("sys.stdin", _FakeStdin(is_tty=True))
    _run_main_real(
        ["--model", "m", "--exit"],
        models=[SimpleNamespace(id="m", max_model_len=10)],
        session_path_value=session,
    )
    assert not any("Resume" in prompt for prompt in asked)
    # The resumed session ends with a clean exit: the file is deleted.
    assert not os.path.exists(session)


def test_show_summary_prints_panel(capsys):
    from coding_harness.main import _show_summary

    _show_summary("## Primary Goal\nfix it")
    out = capsys.readouterr().out
    assert "context compaction" in out
    assert "fix it" in out


def test_ui_compaction_panel():
    from rich.console import Console

    from coding_harness.ui import compaction_panel

    panel = compaction_panel("checkpoint")
    assert panel.border_style == "cyan"
    console = Console()
    with console.capture() as capture:
        console.print(panel)
    assert "checkpoint" in capture.get()


# --- reliability report fixes --------------------------------------------------


def test_resume_truncates_replayed_events_in_session_log(monkeypatch, tmp_path):
    """A resumed session never holds the conversation twice (M2)."""
    from coding_harness import main as main_module
    from coding_harness.compaction import SessionLog

    session = _write_session(tmp_path, [("system", "sys"), ("user", "old goal")])
    log = SessionLog(session)  # loads the old events, like main() does
    monkeypatch.setattr(main_module, "confirm", lambda message, default: True)
    messages = main_module.resume_session(str(session), True, log)
    assert [m["role"] for m in messages] == ["system", "user"]
    # The log now holds exactly the replayed messages: nothing to replay twice.
    assert [e["type"] for e in log.events()] == ["message", "message"]
    with open(session, encoding="utf-8") as f:
        assert len(f.read().strip().splitlines()) == 2


def test_main_proxy_unreachable_exits_cleanly(tmp_path, capsys):
    """A refused connection is a clear fatal error, not a raw traceback (M3)."""
    import openai

    error = openai.APIConnectionError(request=mock.MagicMock())
    with (
        mock.patch.object(
            sys, "argv", ["coding_harness", "--model", "m", "--prompt", "p"]
        ),
        mock.patch("os.getcwd", return_value=str(tmp_path)),
        mock.patch("coding_harness.main.OpenAI") as openai_cls,
        pytest.raises(SystemExit) as exc,
    ):
        openai_cls.return_value.models.list.side_effect = error
        main()
    assert exc.value.code == 1
    assert "cannot reach the model proxy" in capsys.readouterr().err


def test_parse_args_rejects_non_positive_step_timeout():
    """--step-timeout 0 (or less) bricks the run: it is rejected (L5)."""
    for value in ("0", "-5"):
        with (
            mock.patch.object(sys, "argv", ["coding_harness", "--step-timeout", value]),
            pytest.raises(SystemExit),
        ):
            parse_args()


def test_run_agent_permanent_request_failure_exits_cleanly(tmp_path, capsys):
    """A request failure that survives the retries ends the run cleanly (M3)."""
    client = make_client(*[[RuntimeError("502 proxy exploded")] * 3])
    messages = [{"role": "user", "content": "task"}]
    with (
        mock.patch("coding_harness.retry.time.sleep", lambda s: None),
        pytest.raises(SystemExit) as exc,
    ):
        run_agent(client, "m", messages)
    assert exc.value.code == 1
    assert "model request failed" in capsys.readouterr().err


def test_parse_positive_float_accepts_positive_values():
    from coding_harness.main import parse_positive_float

    assert parse_positive_float("42") == 42.0
    assert parse_positive_float("0.5") == 0.5


def test_resume_session_truncation_failure_is_tolerated(monkeypatch, tmp_path):
    """A failing session-file rewrite during resume must not break the run."""
    from coding_harness import main as main_module
    from coding_harness.compaction import SessionLog

    session = _write_session(tmp_path, [("user", "old goal")])
    log = SessionLog(session)
    monkeypatch.setattr(main_module, "confirm", lambda message, default: True)
    with mock.patch.object(log, "_render", side_effect=OSError("read-only")):
        messages = main_module.resume_session(str(session), True, log)
    assert [m["role"] for m in messages] == ["user"]


def test_run_agent_cancels_at_loop_check_between_tool_calls(capsys):
    """The tool loop's own deadline check cancels the step between calls."""
    client = make_client(
        [
            make_chunk(
                tool_calls=[
                    make_fragment(0, "a", "read_file", "{}"),
                    make_fragment(1, "b", "read_file", "{}"),
                ]
            ),
        ],
    )
    messages = [{"role": "user", "content": "task"}]

    # Clock: 0.0 for the step start, the stream check and the first tool
    # call (start + duration); 100 for the second call's loop check, so the
    # break inside the loop (not _run_tool_call's own check) cancels the step.
    state = {"n": 0}

    def clock():
        state["n"] += 1
        return 0.0 if state["n"] <= 5 else 100.0

    with (
        mock.patch.object(ui.CONSOLE, "print"),
        mock.patch.object(ui, "ElapsedSpinner"),
        mock.patch("time.monotonic", side_effect=clock),
        mock.patch("coding_harness.tools.execute_tool") as exec_mock,
    ):
        exec_mock.return_value = ToolOutput(content="ok")
        run_agent(client, "m", messages, step_timeout=5.0)

    assert client.chat.completions.create.call_count == 1
    assert exec_mock.call_count == 1
    assert messages[-1]["role"] == "user"
    assert "cancelled" in messages[-1]["content"]


@contextmanager
def _interactive_gate(value: bool):
    """Open/close the session interactivity gate for one test.

    The press/stopped notices are shown only in an interactive session
    (no --exit, tty stdin); the gate lives on the interrupt module and
    is set by main(), so the tests set it directly.
    """
    previous = interrupt_module.session_interactive()
    interrupt_module.set_interactive(value)
    try:
        yield
    finally:
        interrupt_module.set_interactive(previous)


def _interrupt_stream(request, text=None, chunks=3):
    """Chunk stream that presses the interrupt key mid-way."""

    def gen():
        for i in range(chunks):
            if i == 1:
                request.request(text if text is not None else "extra context")
            yield make_chunk(content=f"answer {i}")

    return gen()


class FakeListener:
    """Stand-in for the session's interrupt listener.

    ``stop`` simulates a key press: it calls ``press_action`` (a class
    attribute; ``None`` = a plain press that queues an empty interrupt)
    with the request the listener was built with, so the test can queue
    whatever the interrupted run should receive.
    """

    press_action = None
    last_instance = None

    def __init__(self, request, press=None):
        self._request = request
        self._press = press
        self.armed_states = []
        FakeListener.last_instance = self

    def start(self):
        pass

    def arm(self):
        self.armed_states.append(True)

    def disarm(self):
        self.armed_states.append(False)

    def stop(self):
        if self._press is not None:
            self._press()
        elif FakeListener.press_action is not None:
            FakeListener.press_action(self._request)
        else:
            # A plain press without follow-up text.
            self._request.request("")


def test_run_agent_stops_after_interrupted_step(capsys):
    """A key press mid-step ends the run; the message is queued."""

    request = InterruptRequest()
    client = make_client(_interrupt_stream(request))
    messages = [{"role": "user", "content": "hi"}]

    # The interrupted step finished (its reply is kept) ...
    with _interactive_gate(True):
        run_agent(client, "test-model", messages, interrupt=request)

    assert messages[-1]["role"] == "assistant"
    assert messages[-1]["content"] == "answer 0answer 1answer 2"
    # ... and the run returned instead of making a second model call.
    assert client.chat.completions.create.call_count == 1
    # The interruption is queued with its follow-up text (it arrives
    # pre-answered: the context was typed with the press).
    assert request.pending
    assert request.answered
    assert request.text == "extra context"
    out = capsys.readouterr().out
    assert "Interrupt queued" in out


def test_run_agent_interrupt_without_text_stops_run(capsys):
    """An empty follow-up still stops the run after the current step."""

    request = InterruptRequest()
    client = make_client(_interrupt_stream(request, text="", chunks=2))
    messages = [{"role": "user", "content": "hi"}]
    with _interactive_gate(True):
        run_agent(client, "test-model", messages, interrupt=request)

    assert messages[-1]["content"] == "answer 0answer 1"
    assert client.chat.completions.create.call_count == 1
    assert request.pending
    assert request.text == ""


def test_run_agent_asks_pending_context_at_safe_point(capsys):
    """A bare press (no text yet) is asked for its context between steps.

    The follow-up prompt appears only after the step finished, never in
    the middle of the streaming output.
    """

    request = InterruptRequest()
    # A bare press: queued without any follow-up text yet, so the
    # context must be asked at the safe point between steps.
    request.request("")
    client = make_client(
        [make_chunk(content="answer 0"), make_chunk(content="answer 1")]
    )
    messages = [{"role": "user", "content": "hi"}]
    asked = []
    monkey = mock.patch(
        "coding_harness.main.ask_interruption",
        lambda req: asked.append(req) or req.request("typed after the step"),
    )
    # run_agent checks sys.stdin.isatty() for the safe-point prompt (the
    # fake sys needs stdout too - rich probes it when printing).
    import io as _io

    tty = mock.patch(
        "coding_harness.main.sys",
        type(
            "sys",
            (),
            {
                "stdin": type("S", (), {"isatty": lambda self: True})(),
                "stdout": _io.StringIO(),
            },
        )(),
    )
    # The interactive gate of the press/stopped messages: the fake sys
    # has no real stdin, so the gate is patched to "interactive".
    gate = _interactive_gate(True)
    with monkey, tty, gate:
        run_agent(client, "test-model", messages, interrupt=request)

    assert asked == [request]
    assert request.answered
    assert request.text == "typed after the step"
    out = capsys.readouterr().out
    # The press was reported while streaming, the context prompt came
    # only at the safe point (after the step's reply was streamed).
    assert "Interrupt queued" in out
    assert "Stopped after this step" in out


def test_run_agent_interrupt_before_first_chunk(capsys):
    """The key may arrive before the step produces any output."""

    request = InterruptRequest()
    request.request("stop now")  # pressed before streaming even started
    client = make_client(_interrupt_stream(request, text="stop now", chunks=1))
    messages = [{"role": "user", "content": "hi"}]
    with _interactive_gate(True):
        run_agent(client, "test-model", messages, interrupt=request)

    assert messages[-1]["content"] == "answer 0"
    assert client.chat.completions.create.call_count == 1
    assert request.text == "stop now"


def test_run_agent_interrupt_stops_between_tools(tmp_path, capsys):
    """A press during tool execution stops the step at the tool boundary."""

    f = tmp_path / "f.txt"
    f.write_text("hello world", encoding="utf-8")
    request = InterruptRequest()

    def press_after_first_tool(*args, **kwargs):
        # The interrupt arrives while the first tool runs.
        request.request("extra context")
        return ToolOutput(content="ok")

    def tool_stream():
        yield make_chunk(
            tool_calls=[
                make_fragment(0, "a1", "read_file", json.dumps({"path": str(f)})),
                make_fragment(1, "a2", "read_file", json.dumps({"path": str(f)})),
            ]
        )
        yield make_chunk(usage=make_usage(10), with_choice=False)

    client = make_client(iter(tool_stream()))
    messages = [{"role": "user", "content": "task"}]
    with (
        mock.patch(
            "coding_harness.tools.execute_tool", side_effect=press_after_first_tool
        ),
        _interactive_gate(True),
    ):
        run_agent(client, "test-model", messages, interrupt=request)

    out = capsys.readouterr().out
    # The first tool ran, the second one did not start; the step stopped
    # at the tool boundary and the run stopped after it.
    assert out.count("read_file(") == 1
    assert "Stopped after this step" in out
    # The queued message is still pending for the caller.
    assert request.pending
    assert request.text == "extra context"


def test_run_agent_stopped_message_is_interactive_only(tmp_path, capsys):
    """The stopped-after-step message is never shown with --exit.

    The key press messages and the follow-up notice only make sense
    when there is a user to give more context to; in the non-interactive
    mode (--exit) the run stops silently.
    """

    f = tmp_path / "f.txt"
    f.write_text("hello world", encoding="utf-8")
    request = InterruptRequest()

    def press_after_first_tool(*args, **kwargs):
        request.request("extra context")
        return ToolOutput(content="ok")

    def tool_stream():
        yield make_chunk(
            tool_calls=[
                make_fragment(0, "a1", "read_file", json.dumps({"path": str(f)})),
                make_fragment(1, "a2", "read_file", json.dumps({"path": str(f)})),
            ]
        )
        yield make_chunk(usage=make_usage(10), with_choice=False)

    client = make_client(iter(tool_stream()))
    messages = [{"role": "user", "content": "task"}]
    with (
        mock.patch(
            "coding_harness.tools.execute_tool", side_effect=press_after_first_tool
        ),
        _interactive_gate(False),
    ):
        run_agent(client, "test-model", messages, interrupt=request)

    out = capsys.readouterr().out
    assert "Interrupt queued" not in out
    assert "Stopped after this step" not in out
    # The first tool still ran; the run stopped after the step.
    assert out.count("read_file(") == 1
    assert request.pending


def test_run_agent_tool_boundary_message_follows_the_gate(tmp_path, capsys):
    """The tool-boundary press notice appears only in the interactive mode."""

    f = tmp_path / "f.txt"
    f.write_text("hello world", encoding="utf-8")

    def tool_stream():
        yield make_chunk(
            tool_calls=[
                make_fragment(0, "a1", "read_file", json.dumps({"path": str(f)})),
                make_fragment(1, "a2", "read_file", json.dumps({"path": str(f)})),
            ]
        )
        yield make_chunk(usage=make_usage(10), with_choice=False)

    def run_with(gate):
        request = InterruptRequest()
        request.request("stop now")  # queued before the step's tools run
        client = make_client(iter(tool_stream()))
        messages = [{"role": "user", "content": "task"}]
        with (
            mock.patch("coding_harness.tools.execute_tool") as exec_mock,
            _interactive_gate(gate),
        ):
            exec_mock.return_value = ToolOutput(content="ok")
            run_agent(client, "test-model", messages, interrupt=request)
        return capsys.readouterr().out

    out = run_with(True)
    assert "the step stops here" in out
    # The pending press stopped the step before any tool started.
    assert "read_file(" not in out

    out = run_with(False)
    assert "the step stops here" not in out
    assert "Interrupt queued" not in out


def test_stream_completion_interrupt_message_is_interactive_only():
    """The "interrupt queued" notice is not printed in the --exit mode."""
    request = InterruptRequest()
    request.request("stop now")
    client = make_client([make_chunk(content="answer")])
    with _interactive_gate(False):
        content, _calls, _, interrupted = _stream_completion(
            client, "m", [{"role": "user", "content": "task"}], interrupt=request
        )
    assert content == "answer"
    assert interrupted is True


def test_trigger_interrupt_queues_the_press():
    """The key press is only queued; the context is asked at the safe point."""
    from coding_harness import main as main_module

    request = InterruptRequest()
    main_module._trigger_interrupt(request)
    assert request.pending
    assert not request.answered
    assert request.text == ""
    # Without a message yet there is nothing to deliver ...
    assert not request.requested


def _followup_session(monkeypatch, inputs=()):
    """A PromptSession whose reads come from ``inputs`` (the test helper)."""
    from coding_harness.prompt import PromptSession

    answers = iter(inputs)

    def fake_input(prompt=""):
        nxt = next(answers)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt

    monkeypatch.setattr("builtins.input", fake_input)
    return PromptSession([], None)


def test_ask_followup_returns_typed_prompt(monkeypatch):
    """The plain prompt keeps working (no interrupt arrives)."""
    from coding_harness import main as main_module

    session = _followup_session(monkeypatch, ["hello there"])
    assert main_module._ask_followup(session) == "hello there"


def test_ask_followup_keyboard_interrupt_ends_wait(monkeypatch):
    """Ctrl-C while the prompt is shown ends the wait."""
    from coding_harness import main as main_module

    session = _followup_session(monkeypatch, [KeyboardInterrupt()])
    assert main_module._ask_followup(session) is None


def test_ask_followup_eof_returns_none(monkeypatch):
    """A closed stdin ends the wait with None."""
    from coding_harness import main as main_module

    session = _followup_session(monkeypatch, [EOFError("stdin closed")])
    assert main_module._ask_followup(session) is None


def test_ask_followup_oserror_ends_wait(monkeypatch):
    """A closed stdin (OSError) ends the wait."""
    from coding_harness import main as main_module

    session = _followup_session(monkeypatch, [OSError("stdin closed")])
    assert main_module._ask_followup(session) is None


# --- interruption wiring in main (run_agent / _ask_followup / main) ---------


def _fake_client():
    client = mock.MagicMock()
    client.models.list.return_value = mock.MagicMock(
        data=[SimpleNamespace(id="m", max_model_len=10)]
    )
    return client


def _main_env(monkeypatch, client, runs, on_run=None, inputs=None):
    """Patch main()'s collaborators; returns (ExitStack, main module)."""

    from coding_harness import main as main_module

    stack = ExitStack()
    stack.enter_context(
        mock.patch.object(
            sys, "argv", ["coding_harness", "--model", "m", "--prompt", "p"]
        )
    )
    stack.enter_context(mock.patch("coding_harness.main.OpenAI", return_value=client))

    def fake_run_agent(*args, **kwargs):
        messages = args[2] if len(args) > 2 else kwargs.get("messages")
        runs.append(messages)
        if on_run is not None:
            on_run(len(runs), messages)

    stack.enter_context(
        mock.patch("coding_harness.main.run_agent", side_effect=fake_run_agent)
    )
    stack.enter_context(mock.patch("coding_harness.main.time.sleep", lambda s: None))
    if callable(inputs):
        # A callable is used directly as the input() replacement (its
        # return value is the typed prompt, EOFError ends the loop).
        stack.enter_context(mock.patch("builtins.input", new=inputs))
    else:
        stack.enter_context(
            mock.patch("builtins.input", side_effect=inputs if inputs else EOFError)
        )
    return stack, main_module


def _listener_with(request):
    """A listener stand-in whose stop() queues ``request`` (a press)."""

    def press():
        request.request("do it again")

    return FakeListener(request, press)


def test_main_interrupt_continues_with_queued_message(tmp_path, monkeypatch):
    """An interrupt queued during the run continues the conversation."""
    tmp = tempfile.mkdtemp()
    monkeypatch.chdir(tmp)
    runs = []

    def on_run(n, messages):
        if n == 1:
            # The key press arrives while the first run is active.
            FakeListener.last_instance._request.request("do it again")

    client = _fake_client()
    stack, _ = _main_env(monkeypatch, client, runs, on_run=on_run)
    stack.enter_context(
        mock.patch(
            "coding_harness.main.InterruptListener",
            lambda request_, on_trigger: FakeListener(request_),
        )
    )
    with stack:
        main()

    # Two runs happened: the interrupted one and the follow-up one that
    # carried the queued message.
    assert len(runs) == 2
    assert runs[1][-1] == {"role": "user", "content": "do it again"}


def test_main_interrupt_empty_text_consumed_without_followup(tmp_path, monkeypatch):
    """An interrupt with an empty message does not start a new run."""
    tmp = tempfile.mkdtemp()
    monkeypatch.chdir(tmp)
    runs = []

    def on_run(n, messages):
        if n == 1:
            FakeListener.last_instance._request.request("")

    client = _fake_client()
    stack, _ = _main_env(monkeypatch, client, runs, on_run=on_run)
    stack.enter_context(
        mock.patch(
            "coding_harness.main.InterruptListener",
            lambda request_, on_trigger: FakeListener(request_),
        )
    )
    with stack:
        main()

    # Only the first run happened; the empty interrupt was consumed.
    assert len(runs) == 1


def test_main_followup_interrupt_consumes_queued_message(tmp_path, monkeypatch):
    """A queued follow-up is delivered through the prompt loop too."""
    tmp = tempfile.mkdtemp()
    monkeypatch.chdir(tmp)
    runs = []
    prompted = []

    def on_run(n, messages):
        if n == 1:
            FakeListener.last_instance._request.request("queued follow-up")

    client = _fake_client()

    def fake_input(prompt=""):
        prompted.append(prompt)
        raise EOFError  # ends the loop after the first follow-up

    stack, _ = _main_env(monkeypatch, client, runs, on_run=on_run, inputs=fake_input)
    stack.enter_context(
        mock.patch(
            "coding_harness.main.InterruptListener",
            lambda request_, on_trigger: FakeListener(request_),
        )
    )
    with stack:
        main()

    # The queued message was consumed as a follow-up prompt (not typed):
    # the first run was interrupted, the queued message continued it, and
    # the idle prompt was shown once (then EOF ended the loop).
    assert prompted == ["> "]
    assert any(msg.get("content") == "queued follow-up" for run in runs for msg in run)


def test_main_interrupt_during_followup_run_consumed_by_prompt_loop(
    tmp_path, monkeypatch
):
    """An interrupt queued during a follow-up run is consumed by the loop."""
    tmp = tempfile.mkdtemp()
    monkeypatch.chdir(tmp)
    runs = []
    prompted = []

    def on_run(n, messages):
        # Snapshot the last message (main passes the same list object to
        # every run, so the live list would always show the final state).
        lasts.append(list(messages[-1:]))
        # The second run (the follow-up) is interrupted with a message.
        if n == 2:
            FakeListener.last_instance._request.request("third message")

    def fake_input(prompt=""):
        prompted.append(prompt)
        # The first follow-up prompt is answered with a command ...
        if len(prompted) == 1:
            return "keep going"
        # ... after that the loop ends (EOF).
        raise EOFError

    lasts = []
    client = _fake_client()
    stack, _ = _main_env(monkeypatch, client, runs, on_run=on_run, inputs=fake_input)
    stack.enter_context(
        mock.patch(
            "coding_harness.main.InterruptListener",
            lambda request_, on_trigger: FakeListener(request_),
        )
    )
    with stack:
        main()

    # Three runs: the initial one, the follow-up ("keep going"), and the
    # one carrying the interrupt message queued during the follow-up.
    assert len(runs) == 3
    assert lasts[1] == [{"role": "user", "content": "keep going"}]
    assert lasts[2] == [{"role": "user", "content": "third message"}]


def test_main_interrupt_during_prompt_beats_typed_command(tmp_path, monkeypatch):
    """An interrupt queued while the prompt is shown takes over."""
    tmp = tempfile.mkdtemp()
    monkeypatch.chdir(tmp)
    runs = []
    prompted = []

    def fake_input(prompt=""):
        prompted.append(prompt)
        if len(prompted) == 1:
            # The user typed a command, but also pressed the interrupt
            # key while the prompt was shown: the queued message wins.
            FakeListener.last_instance._request.request("queued instead")
            return "typed command"
        raise EOFError

    client = _fake_client()
    stack, _ = _main_env(monkeypatch, client, runs, inputs=fake_input)
    stack.enter_context(
        mock.patch(
            "coding_harness.main.InterruptListener",
            lambda request_, on_trigger: FakeListener(request_),
        )
    )
    with stack:
        main()

    # The typed command was replaced by the queued message.
    assert runs[-1][-1] == {"role": "user", "content": "queued instead"}
    assert not any(msg.get("content") == "typed command" for run in runs for msg in run)


def test_main_followup_command_strips_whitespace(tmp_path, monkeypatch):
    """A follow-up command is stripped before use."""
    tmp = tempfile.mkdtemp()
    monkeypatch.chdir(tmp)
    runs = []

    client = _fake_client()
    prompts = ["  hello there  "]

    def fake_input(prompt=""):
        if prompts:
            return prompts.pop(0)
        raise EOFError

    stack, _ = _main_env(monkeypatch, client, runs, inputs=fake_input)
    with stack:
        main()

    assert runs[-1][-1] == {"role": "user", "content": "hello there"}


def test_main_arms_listener_around_the_run(tmp_path, monkeypatch):
    """The listener is armed for the run and disarmed for the prompt."""
    tmp = tempfile.mkdtemp()
    monkeypatch.chdir(tmp)
    runs = []
    client = _fake_client()
    stack, _ = _main_env(monkeypatch, client, runs)
    states = []

    class RecordingListener(FakeListener):
        def arm(self):
            states.append("arm")
            super().arm()

        def disarm(self):
            states.append("disarm")
            super().disarm()

        def stop(self):
            states.append("stop")
            super().stop()

    stack.enter_context(
        mock.patch(
            "coding_harness.main.InterruptListener",
            lambda request_, on_trigger: RecordingListener(request_, lambda: None),
        )
    )
    with stack:
        main()

    # Armed before the run, disarmed for the (EOF) prompt - the prompt
    # loop disarms once before input() and once more after it - then
    # stopped at exit.
    assert states == ["arm", "disarm", "disarm", "stop"]


# --- the step deadline is a true watchdog for every phase -------------------


def test_stream_open_is_covered_by_the_step_deadline(capsys):
    """The blocking wait for the first chunk honours the step deadline.

    The proxy may stall before the first chunk arrives (the per-request
    CLIENT_TIMEOUT alone is not a watchdog); the deadline guard covers
    the stream open like the chunk loop, so the step is cancelled.
    """

    def open_stream(**kwargs):
        time.sleep(2.0)  # blocks past the deadline
        return iter([])

    client = mock.MagicMock()
    client.chat.completions.create.side_effect = open_stream
    messages = [{"role": "user", "content": "task"}]
    with (
        mock.patch.object(ui.CONSOLE, "print"),
        mock.patch.object(ui, "ElapsedSpinner"),
        pytest.raises(TimeoutError, match="step timeout"),
    ):
        _stream_completion(client, "m", messages, deadline=time.monotonic() + 0.1)


def test_run_agent_cancels_step_when_compaction_exceeds_deadline(capsys):
    """A compaction that overruns the step deadline cancels the step.

    The compaction (pruning + the blocking summarization calls) runs
    under the step deadline: a wedged proxy during compaction must not
    hang the run - the step is cancelled like any other timeout and the
    history is kept untouched.
    """
    from coding_harness.deadline import DeadlineExceeded

    def compact(*args, **kwargs):
        raise DeadlineExceeded("compaction ran past the deadline")

    client = mock.MagicMock()
    compactor = mock.MagicMock()
    compactor.compact.side_effect = compact
    # Two messages: run_agent only compacts histories longer than one.
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
    ]
    with (
        mock.patch.object(ui.CONSOLE, "print"),
        mock.patch.object(ui, "ElapsedSpinner"),
    ):
        run_agent(
            client,
            "m",
            messages,
            max_context=1000,
            step_timeout=5.0,
            compactor=compactor,
        )
    # The cancellation was fed back and the run stopped: no model call.
    assert client.chat.completions.create.call_count == 0
    assert messages[-1]["role"] == "user"
    assert "compaction exceeded the step timeout" in messages[-1]["content"]


def test_run_agent_reports_failed_compaction_to_model(capsys):
    """A failed compaction is reported to the model (the loop regression).

    The compaction's summarization failed permanently (the client's
    short read timeout aborted it mid-generation - radiance: the
    identical ``msgs=2 tools=0`` request ending in ``finish=abort`` at
    exactly the client timeout, on every step). Without the report the
    history stays over budget and the next step triggers the same doomed
    call again (the compaction loop). The model must be told the
    compaction failed (and to keep its steps small) so it does not keep
    inflating the history.
    """
    from coding_harness.compaction import Compactor

    client = mock.MagicMock()
    # One text-only reply: the run finishes after the first step.
    client.chat.completions.create.side_effect = [
        [make_chunk(content="done")],
    ]
    compactor = mock.MagicMock(spec=Compactor)
    compactor.compact.side_effect = lambda *a, **kw: kw["on_failure"](
        "the summarization call failed"
    )
    compactor.session_log = None
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
    ]
    printed = []
    with (
        mock.patch.object(ui.CONSOLE, "print", side_effect=printed.append),
        mock.patch.object(ui, "ElapsedSpinner"),
    ):
        run_agent(
            client,
            "m",
            messages,
            max_context=1000,
            step_timeout=5.0,
            compactor=compactor,
        )
    # The failure note was fed back to the model (before the request).
    notes = [
        m
        for m in messages
        if m.get("role") == "user"
        and "context compaction" in str(m.get("content"))
        and "failed" in str(m.get("content"))
    ]
    assert notes, "the failed compaction must be reported to the model"
    assert "keep your steps small" in notes[0]["content"]
    # The user saw the warning (through the console).
    assert any("Context compaction failed" in str(p) for p in printed), (
        "the user must be warned about the failed compaction"
    )


def test_run_agent_compaction_failure_note_logged_once(capsys, tmp_path):
    """The failure note is logged like every other message (resume-safe)."""
    from coding_harness.compaction import Compactor, SessionLog

    log = SessionLog(str(tmp_path / "session.jsonl"))
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = [
        [make_chunk(content="done")],
    ]
    compactor = mock.MagicMock(spec=Compactor)
    compactor.compact.side_effect = lambda *a, **kw: kw["on_failure"](
        "the summarization call failed"
    )
    compactor.session_log = log
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
    ]
    with (
        mock.patch.object(ui.CONSOLE, "print"),
        mock.patch.object(ui, "ElapsedSpinner"),
    ):
        run_agent(
            client,
            "m",
            messages,
            max_context=1000,
            step_timeout=5.0,
            compactor=compactor,
        )
    logged = [e for e in log.events() if e.get("type") == "message"]
    assert any(
        "context compaction" in str(e.get("message", {}).get("content"))
        and "failed" in str(e.get("message", {}).get("content"))
        for e in logged
    )
