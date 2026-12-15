"""Tests for the pure helper functions of the agent in coding_harness.agent.

The agent loop itself needs a live model; here we test everything that
does not require one: model resolution, context-limit lookup and the
rich renderers, using simple fake clients.
"""

import io
from types import SimpleNamespace
from typing import cast

import pytest
from openai import APIConnectionError
from rich.console import Console
from rich.text import Text

from coding_harness.agent import (
    COMPACT_THRESHOLD_FRACTION,
    DEFAULT_STEP_TIMEOUT,
    MAX_TOOL_LINES,
    RECENT_REQUEST_WINDOW,
    _create_completion_with_retry,
    _format_duration,
    _handle_command,
    _local_compaction,
    _server_compaction,
    _spinner_ticker,
    _stream_completion,
    build_responses_input,
    compact_threshold,
    maybe_compact,
    output_fingerprint,
    parse_tool_arguments,
    prune_before_compaction,
    render_reasoning,
    render_tool_call,
    render_tool_result,
    render_waiting,
    request_fingerprint,
    resolve_context_limit,
    resolve_model,
    run_agent,
    step_header,
    to_responses_items,
    waiting_text,
)
from coding_harness.tools import ToolExecution


class FakeModels:
    def __init__(self, data):
        self.data = data

    def list(self):
        return SimpleNamespace(data=self.data)


class FakeResponses:
    """A fake ``client.responses`` recording every create() call."""

    def __init__(self, output=None, error=None):
        self.output = output if output is not None else []
        self.error = error
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(output=self.output)


def _chat_only_client(data, summary="summary text"):
    """A fake client with only ``chat.completions`` (no Responses API)."""
    client = SimpleNamespace(models=FakeModels(data))
    chat_calls = []

    class Completions:
        def create(self, **kwargs):
            chat_calls.append(kwargs)
            message = SimpleNamespace(content=summary)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client.chat = SimpleNamespace(completions=Completions())
    client.chat_calls = chat_calls
    return client


class FakeClient:
    def __init__(self, data, responses=None):
        self.models = FakeModels(data)
        # Optional fake ``client.responses`` (the Responses API), used by
        # the compaction tests.
        self.responses = responses if responses is not None else FakeResponses()


def model(id_, max_model_len=None):
    extra = {"max_model_len": max_model_len} if max_model_len else {}
    return SimpleNamespace(id=id_, model_extra=extra)


# --- resolve_model ---------------------------------------------------------


def test_resolve_model_explicit_wins():
    client = FakeClient([model("first"), model("second")])
    assert resolve_model(client, "chosen") == "chosen"


def test_resolve_model_picks_first_from_proxy():
    client = FakeClient([model("first"), model("second")])
    assert resolve_model(client, None) == "first"


def test_resolve_model_falls_back_on_empty_list():
    assert resolve_model(FakeClient([]), None) == "local"


def test_resolve_model_falls_back_on_proxy_error():
    class Broken:
        class models:
            @staticmethod
            def list():
                raise ConnectionError("proxy down")

    assert resolve_model(Broken, None) == "local"


# --- resolve_context_limit ---------------------------------------------------


def test_resolve_context_limit_reads_max_model_len():
    client = FakeClient([model("other", 1000), model("mine", 32768)])
    assert resolve_context_limit(client, "mine") == 32768


def test_resolve_context_limit_missing_field_returns_none():
    client = FakeClient([model("mine")])
    assert resolve_context_limit(client, "mine") is None


def test_resolve_context_limit_unknown_model_returns_none():
    client = FakeClient([model("other", 1000)])
    assert resolve_context_limit(client, "mine") is None


def test_resolve_context_limit_proxy_error_returns_none():
    class Broken:
        class models:
            @staticmethod
            def list():
                raise ConnectionError("proxy down")

    assert resolve_context_limit(Broken, "mine") is None


# --- step_header -------------------------------------------------------------


def test_step_header_full():
    text = step_header("gpt-x", 1, 1234, 10000).plain
    assert text == "[Step 1] model=gpt-x context=1,234/10,000 tokens (12.3%)"


def test_step_header_without_context_limit():
    text = step_header("gpt-x", 3, 500, None).plain
    assert text == "[Step 3] model=gpt-x context=500 tokens"


def test_step_header_without_usage():
    text = step_header("gpt-x", 2, None, 1000).plain
    assert text == "[Step 2] model=gpt-x"


def test_step_header_reports_time_left():
    text = step_header("gpt-x", 1, None, None, 1799.6).plain
    assert text == "[Step 1] model=gpt-x timeout=1800s left"


def test_run_agent_counts_steps(capsys, monkeypatch):
    """Every step is labelled with its number, even without a step limit."""
    monkeypatch.setattr(
        "coding_harness.agent._stream_completion",
        _stream_returning(
            ("working", [_tool_call("read_file")]),
            ("all done", []),
        ),
    )
    monkeypatch.setattr(
        "coding_harness.agent.execute_tool",
        lambda name, args: ToolExecution(result="x"),
    )
    run_agent(FakeClient([]), "m", "task")
    out = capsys.readouterr().out
    assert "[Step 1]" in out
    assert "[Step 2]" in out


# --- request_fingerprint ------------------------------------------------------


def test_fingerprint_identical_for_identical_requests():
    a = [{"role": "user", "content": "hi"}]
    b = [{"role": "user", "content": "hi"}]
    assert request_fingerprint(a) == request_fingerprint(b)


def test_fingerprint_ignores_key_order():
    a = [{"role": "user", "content": "hi", "name": None}]
    b = [{"name": None, "content": "hi", "role": "user"}]
    assert request_fingerprint(a) == request_fingerprint(b)


def test_fingerprint_differs_for_different_requests():
    a = [{"role": "user", "content": "hi"}]
    b = [{"role": "user", "content": "hi!"}]
    assert request_fingerprint(a) != request_fingerprint(b)


# --- output_fingerprint -------------------------------------------------------


def test_output_fingerprint_identical_for_identical_outputs():
    calls = [{"id": "1", "name": "read_file", "arguments": "{}"}]
    assert output_fingerprint("hi", calls) == output_fingerprint("hi", list(calls))


def test_output_fingerprint_ignores_key_order():
    a = [{"id": "1", "name": "read_file", "arguments": "{}"}]
    b = [{"arguments": "{}", "name": "read_file", "id": "1"}]
    assert output_fingerprint("hi", a) == output_fingerprint("hi", b)


def test_output_fingerprint_differs_for_different_outputs():
    calls = [{"id": "1", "name": "read_file", "arguments": "{}"}]
    assert output_fingerprint("hi", calls) != output_fingerprint("hi!", calls)
    assert output_fingerprint("hi", calls) != output_fingerprint("hi", [])
    assert output_fingerprint("", []) == output_fingerprint("", [])


def test_recent_request_window_covers_more_than_five():
    # A window of 5 is too small (a model cycling through six or seven
    # alternating steps would slip past it), so the window is larger.
    assert RECENT_REQUEST_WINDOW > 5


def test_default_step_timeout_is_1800():
    assert DEFAULT_STEP_TIMEOUT == 1800.0


# --- render_reasoning --------------------------------------------------------


def plain(renderable: object) -> str:
    """The plain text of a rendered rich object."""
    return cast(Text, renderable).plain


def test_render_reasoning_panel():
    panel = render_reasoning("thinking…")
    assert panel.border_style == "orange1"
    assert plain(panel.renderable) == "thinking…"
    # The title carries markup that only shows once rendered.
    buf = io.StringIO()
    Console(file=buf).print(panel)
    assert "Reasoning" in buf.getvalue()


def test_render_reasoning_short_text_is_unchanged():
    assert plain(render_reasoning("short").renderable) == "short"


def test_render_reasoning_keeps_only_the_newest_part(monkeypatch):
    """Long reasoning keeps scrolling: the newest text stays visible."""
    import coding_harness.agent as agent_mod

    monkeypatch.setattr(agent_mod, "REASONING_MAX_CHARS", 10)
    panel = render_reasoning("a" * 100 + "TAIL")
    shown = plain(panel.renderable)
    assert shown.endswith("TAIL")
    assert shown.startswith("…")
    assert "a" * 100 not in shown
    assert len(shown) <= 11  # ellipsis + the capped tail


def test_render_reasoning_cap_of_zero_shows_everything(monkeypatch):
    import coding_harness.agent as agent_mod

    monkeypatch.setattr(agent_mod, "REASONING_MAX_CHARS", 0)
    long_text = "x" * 1000
    assert plain(render_reasoning(long_text).renderable) == long_text


# --- render_tool_call ----------------------------------------------------------


def test_render_tool_call_plain_result():
    panel = render_tool_call(
        "write_file", {"path": "a.txt"}, ToolExecution(result="ok")
    )
    assert "write_file(" in plain(panel.title)
    assert "ok" in plain(panel.renderable)


def test_render_tool_call_no_output_placeholder():
    panel = render_tool_call("write_file", {}, ToolExecution(result=""))
    assert "(no output)" in plain(panel.renderable)


def test_render_tool_call_caps_long_output():
    long_out = "\n".join(f"line{i}" for i in range(100))
    execution = ToolExecution(result="ignored", stdout=long_out, stderr="e")
    panel = render_tool_call("run_shell", {"command": "seq"}, execution)
    body = plain(panel.renderable)
    # stdout comes first and only the first MAX_TOOL_LINES lines are kept.
    assert "line29" in body
    assert "line30" not in body
    # stderr is rendered after stdout, so it falls inside the hidden part.
    assert "71 more line(s) hidden" in body


def test_render_tool_call_reports_hidden_lines():
    long_out = "\n".join(f"line{i}" for i in range(MAX_TOOL_LINES + 5))
    execution = ToolExecution(result="ignored", stdout=long_out)
    panel = render_tool_call("run_shell", {"command": "seq"}, execution)
    assert "5 more line(s) hidden" in plain(panel.renderable)


def test_render_tool_call_uses_white_border():
    panel = render_tool_call("write_file", {}, ToolExecution(result="ok"))
    assert panel.border_style == "white"


def test_render_tool_call_truncates_long_result():
    long_result = "\n".join(f"line{i}" for i in range(MAX_TOOL_LINES + 10))
    panel = render_tool_call(
        "read_file", {"path": "a.txt"}, ToolExecution(result=long_result)
    )
    body = plain(panel.renderable)
    assert "line29" in body
    assert "line30" not in body
    assert "10 more lines hidden" in body


def test_render_tool_call_result_within_limit_is_full():
    result = "\n".join("short lines")
    panel = render_tool_call("read_file", {}, ToolExecution(result=result))
    assert plain(panel.renderable) == result


# --- render_tool_result (edit diffs with red/green backgrounds) ----------------


def test_render_tool_result_plain_result_has_no_styles():
    body = render_tool_result("hello")
    assert body.plain == "hello"
    assert body._spans == []


def test_render_tool_result_colors_removed_and_added_lines():
    result = "--- replaced ---\n- old line\n+ new line\n  context"
    body = render_tool_result(result, is_edit=True)
    assert body.plain == result
    from coding_harness.agent import DIFF_ADD_STYLE, DIFF_REMOVE_STYLE

    style_map = {}
    for span in body.spans:
        style_map[body.plain[span.start : span.end]] = str(span.style)
    assert style_map.get("- old line") == DIFF_REMOVE_STYLE
    assert style_map.get("+ new line") == DIFF_ADD_STYLE
    assert "red" in DIFF_REMOVE_STYLE or "#7f1d1d" in DIFF_REMOVE_STYLE
    assert "green" in DIFF_ADD_STYLE or "#14532d" in DIFF_ADD_STYLE


def test_render_tool_result_truncates_like_the_tool_panels():
    result = "\n".join(f"line{i}" for i in range(MAX_TOOL_LINES + 10))
    body = render_tool_result(result)
    assert "10 more lines hidden" in body.plain
    assert f"line{MAX_TOOL_LINES + 9}" not in body.plain


def test_render_tool_call_edit_diffs_use_backgrounds():
    from typing import cast

    result = "Successfully edited a.txt:\n--- replaced ---\n- beta\n+ BETA\n---"
    execution = ToolExecution(result=result)
    panel = render_tool_call("edit_file", {"path": "a.txt"}, execution, is_edit=True)
    body = cast(Text, panel.renderable)
    assert "- beta" in plain(body)
    assert "+ BETA" in plain(body)
    # At least one span carries the red and one the green background.
    styles = {str(span.style) for span in body.spans}
    from coding_harness.agent import DIFF_ADD_STYLE, DIFF_REMOVE_STYLE

    assert DIFF_REMOVE_STYLE in styles
    assert DIFF_ADD_STYLE in styles


def test_render_tool_call_non_edit_result_has_no_diff_colors():
    from typing import cast

    from coding_harness.agent import DIFF_ADD_STYLE, DIFF_REMOVE_STYLE

    execution = ToolExecution(result="some output")
    panel = render_tool_call("read_file", {"path": "a.txt"}, execution)
    styles = {str(span.style) for span in cast(Text, panel.renderable).spans}
    assert DIFF_REMOVE_STYLE not in styles
    assert DIFF_ADD_STYLE not in styles


# --- render_waiting (the "waiting for model" spinner) ------------------------


def test_render_waiting_mentions_model():
    status = render_waiting("gpt-x")
    # The spinner's text is the status message.
    assert "gpt-x" in plain(status.status)


def test_format_duration():
    assert _format_duration(65.3) == "1:05"
    assert _format_duration(0.4) == "0:00"
    assert _format_duration(1800) == "30:00"


def test_waiting_text_shows_elapsed_and_countdown():
    text = waiting_text("gpt-x", 5.2, 1794.8).plain
    assert text == "Waiting for model gpt-x… elapsed 0:05 time left 29:54"


def test_waiting_text_without_times():
    assert waiting_text("gpt-x").plain == "Waiting for model gpt-x…"


def test_waiting_text_without_countdown():
    assert waiting_text("gpt-x", 12.0).plain == "Waiting for model gpt-x… elapsed 0:12"


def test_render_waiting_shows_elapsed_and_countdown():
    status = render_waiting("gpt-x", 3.0, 1797.0)
    label = plain(status.status)
    assert "gpt-x" in label
    assert "elapsed 0:03" in label
    assert "time left 29:57" in label


def test_spinner_ticker_updates_and_stops(monkeypatch):
    """The ticker refreshes the label until the stop event is set."""
    import threading
    import time as real_time

    monkeypatch.setattr("coding_harness.agent.SPINNER_TICK_INTERVAL", 0.01)
    updates = []

    class FakeStatus:
        def update(self, text):
            updates.append(text.plain)

    stop = threading.Event()
    # The clock always reports one second into the step.
    monkeypatch.setattr("coding_harness.agent.time.monotonic", lambda: 1.0)
    thread = threading.Thread(
        target=_spinner_ticker,
        args=(FakeStatus(), "m", 0.0, 100.0, stop),
    )
    thread.start()
    # Let the ticker refresh a couple of times, then stop it.
    deadline = real_time.monotonic() + 2
    while not updates and real_time.monotonic() < deadline:
        real_time.sleep(0.01)
    assert updates, "the ticker never refreshed the label"
    stop.set()
    thread.join(timeout=2)
    assert not thread.is_alive()
    assert "elapsed 0:01" in updates[0]
    assert "time left 1:39" in updates[0]


def test_stream_completion_shows_spinner_while_waiting(monkeypatch):
    """The spinner runs during the request and is stopped afterwards."""
    calls = []

    class FakeSpinner:
        def start(self):
            calls.append("start")

        def stop(self):
            calls.append("stop")

    monkeypatch.setattr(
        "coding_harness.agent.render_waiting", lambda model: FakeSpinner()
    )

    class FakeCompletions:
        def create(self, **kwargs):
            calls.append("create")
            return iter(())  # the stream ends without producing anything

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    content, tool_calls, usage = _stream_completion(fake_client, "m", [])
    assert (content, tool_calls, usage) == ("", [], None)
    # The spinner is already running when the request is made, and it is
    # stopped again before returning.
    assert calls == ["start", "create", "stop"]


def test_stream_completion_stops_spinner_on_request_error(monkeypatch):
    """The spinner is stopped even if the request itself fails."""
    calls = []

    class FakeSpinner:
        def start(self):
            calls.append("start")

        def stop(self):
            calls.append("stop")

    monkeypatch.setattr(
        "coding_harness.agent.render_waiting", lambda model: FakeSpinner()
    )

    class FakeCompletions:
        def create(self, **kwargs):
            raise ConnectionError("proxy down")

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    try:
        _stream_completion(fake_client, "m", [])
    except ConnectionError:
        pass
    assert calls == ["start", "stop"]


# --- run_agent loop behaviour (fake client, no model needed) ------------------


def _stream_returning(*responses):
    """Build a fake ``_stream_completion`` returning canned responses.

    Each response is ``(content, tool_calls)``; requests beyond the list
    repeat the last one. Records the messages of every request.
    """
    requested = []

    def fake(client, model, messages, step_timeout=None):
        requested.append(messages)
        idx = min(len(requested) - 1, len(responses) - 1)
        content, tool_calls = responses[idx]
        return content, tool_calls, None

    fake.requested = requested  # ty: ignore[missing-attribute]
    return fake


def _tool_call(name, arguments="{}"):
    return {
        "id": f"call-{name}",
        "name": name,
        "arguments": arguments,
    }


def test_run_agent_stops_when_model_replies_without_tools(capsys, monkeypatch):
    monkeypatch.setattr(
        "coding_harness.agent._stream_completion",
        _stream_returning(("all done", [])),
    )
    run_agent(FakeClient([]), "m", "task")
    assert "Done" in capsys.readouterr().out


def test_run_agent_refuses_repeated_request(capsys, monkeypatch):
    # Force identical request fingerprints to simulate a stuck loop.
    monkeypatch.setattr(
        "coding_harness.agent.request_fingerprint", lambda messages: "same"
    )
    monkeypatch.setattr(
        "coding_harness.agent.output_fingerprint",
        lambda content, tool_calls: f"out-{len(content)}",
    )
    monkeypatch.setattr(
        "coding_harness.agent._stream_completion",
        _stream_returning(("working", [_tool_call("read_file")])),
    )
    monkeypatch.setattr(
        "coding_harness.agent.execute_tool",
        lambda name, args: ToolExecution(result="x"),
    )
    run_agent(FakeClient([]), "m", "task")
    out = capsys.readouterr().out
    # Only the first request runs; the second, identical one is refused.
    assert out.count("Refused") == 1
    assert "identical" in out
    assert "Duplicate request" in out
    assert "Done" not in out


def test_run_agent_refuses_repeated_output(capsys, monkeypatch):
    # The requests differ (the tool results grow the history), but the
    # model keeps producing the identical output: that must be refused too.
    monkeypatch.setattr(
        "coding_harness.agent._stream_completion",
        _stream_returning(("working", [_tool_call("read_file")])),
    )
    monkeypatch.setattr(
        "coding_harness.agent.execute_tool",
        lambda name, args: ToolExecution(result="x"),
    )
    run_agent(FakeClient([]), "m", "task")
    out = capsys.readouterr().out
    # Only the first output runs; the second, identical one is refused.
    assert out.count("Refused") == 1
    assert "identical" in out
    assert "Duplicate output" in out
    assert "Done" not in out


def test_run_agent_allows_alternating_outputs(capsys, monkeypatch):
    # Different outputs must not be refused, even when they repeat across
    # the window (as long as no exact duplicate occurs).
    monkeypatch.setattr(
        "coding_harness.agent._stream_completion",
        _stream_returning(
            ("working", [_tool_call("read_file")]),
            ("still working", [_tool_call("read_file")]),
            ("all done", []),
        ),
    )
    monkeypatch.setattr(
        "coding_harness.agent.execute_tool",
        lambda name, args: ToolExecution(result="x"),
    )
    run_agent(FakeClient([]), "m", "task")
    out = capsys.readouterr().out
    assert "Refused" not in out
    assert "Done" in out


def test_run_agent_executes_tools_then_finishes(capsys, monkeypatch):
    monkeypatch.setattr(
        "coding_harness.agent.execute_tool",
        lambda name, args: ToolExecution(result=f"ran {name}"),
    )
    stream = _stream_returning(
        ("let me look", [_tool_call("read_file")]),
        ("all done", []),
    )
    monkeypatch.setattr("coding_harness.agent._stream_completion", stream)
    run_agent(FakeClient([]), "m", "task")
    out = capsys.readouterr().out
    assert "ran read_file" in out
    assert "Done" in out
    assert "Refused" not in out
    assert len(stream.requested) == 2


def test_run_agent_step_timeout_stops_long_steps(capsys, monkeypatch):
    import time

    def slow_stream(client, model, messages, step_timeout=None):
        time.sleep(0.05)
        return "", [_tool_call("read_file")], None

    monkeypatch.setattr("coding_harness.agent._stream_completion", slow_stream)
    monkeypatch.setattr(
        "coding_harness.agent.execute_tool",
        lambda name, args: ToolExecution(result="x"),
    )
    run_agent(FakeClient([]), "m", "task", step_timeout=0.01)
    out = capsys.readouterr().out
    assert "timed out" in out
    # The tool was never executed because the step had already expired.
    assert "ran " not in out


def test_run_agent_without_task_asks_user_before_first_request(capsys, monkeypatch):
    """No ``--prompt`` and no ``task.md``: the run must not start a model
    request on its own; it asks the user what to do first."""
    stream = _stream_returning(("all done", []))
    monkeypatch.setattr("coding_harness.agent._stream_completion", stream)
    run_agent(
        FakeClient([]),
        "m",
        "header only",
        stdin=io.StringIO("/quit\n"),
        interactive=True,
        has_task=False,
    )
    out = capsys.readouterr().out
    # The session ends on /quit without ever requesting a completion.
    assert stream.requested == []
    assert "Done" in out
    # The user was actually prompted for input.
    assert "You:" in out


def test_run_agent_without_task_runs_follow_up_instruction(capsys, monkeypatch):
    """A follow-up instruction typed at the initial prompt starts the loop."""
    first_request = []
    stream = _stream_returning(("all done", []))
    fake = stream

    def capture(client, model, messages, step_timeout=None):
        first_request.append(list(messages))
        return fake(client, model, messages, step_timeout=step_timeout)

    monkeypatch.setattr("coding_harness.agent._stream_completion", capture)
    run_agent(
        FakeClient([]),
        "m",
        "header only",
        stdin=io.StringIO("fix the tests\n/quit\n"),
        interactive=True,
        has_task=False,
    )
    out = capsys.readouterr().out
    assert len(stream.requested) == 1
    # The typed instruction reached the model as a user message.
    assert first_request[0][-1] == {
        "role": "user",
        "content": "fix the tests",
    }
    assert "Done" in out


def test_run_agent_with_task_starts_without_asking(capsys, monkeypatch):
    """``--prompt`` (or a task.md task): the first step runs immediately."""
    stream = _stream_returning(("all done", []))
    monkeypatch.setattr("coding_harness.agent._stream_completion", stream)
    run_agent(
        FakeClient([]), "m", "do the thing", interactive=True, stdin=io.StringIO()
    )
    out = capsys.readouterr().out
    assert "[Step 1]" in out
    assert len(stream.requested) == 1


# --- context-limit resolution with --max-context-length -----------------------


def test_resolve_context_limit_override_alone():
    client = FakeClient([model("mine", 32768)])
    assert resolve_context_limit(client, "mine", 8192) == 8192


def test_resolve_context_limit_is_min_of_both():
    # The override can never exceed the model's own limit.
    client = FakeClient([model("mine", 32768)])
    assert resolve_context_limit(client, "mine", 999_999) == 32768


def test_resolve_context_limit_override_when_model_has_none():
    client = FakeClient([model("mine")])
    assert resolve_context_limit(client, "mine", 4096) == 4096


def test_resolve_context_limit_invalid_override_ignored():
    client = FakeClient([model("mine", 32768)])
    assert resolve_context_limit(client, "mine", 0) == 32768
    assert resolve_context_limit(client, "mine", None) == 32768


# --- compact_threshold ---------------------------------------------------------


def test_compact_threshold_is_80_percent():
    assert compact_threshold(100_000) == 80_000
    assert COMPACT_THRESHOLD_FRACTION == 0.8


def test_compact_threshold_has_a_minimum_of_1000():
    # The Responses API requires compact_threshold >= 1000.
    assert compact_threshold(500) == 1000


def test_compact_threshold_without_context_limit():
    assert compact_threshold(None) is None
    assert compact_threshold(0) is None


# --- prune_before_compaction ----------------------------------------------------


def test_prune_drops_items_before_compaction():
    history = [
        {"role": "user", "content": "old"},
        {"role": "assistant", "content": "older"},
        {"type": "compaction", "encrypted_content": "blob"},
        {"role": "user", "content": "new"},
    ]
    assert prune_before_compaction(history) == history[2:]


def test_prune_keeps_history_without_compaction_item():
    history = [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]
    assert prune_before_compaction(history) == history


def test_prune_uses_the_most_recent_compaction_item():
    history = [
        {"type": "compaction", "id": "c1"},
        {"role": "user", "content": "mid"},
        {"type": "compaction", "id": "c2"},
        {"role": "user", "content": "end"},
    ]
    assert prune_before_compaction(history) == history[2:]


def test_prune_supports_object_items():
    class Item:
        def __init__(self, type_, content=""):
            self.type = type_
            self.content = content

    history = [Item("message", "old"), Item("compaction"), Item("message", "new")]
    assert prune_before_compaction(history) == history[1:]


def test_prune_empty_history():
    assert prune_before_compaction([]) == []


# --- to_responses_items / build_responses_input --------------------------------


def test_to_responses_items_basic_roles():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    assert to_responses_items(messages) == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]


def test_to_responses_items_tool_flow():
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "a"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "file contents"},
    ]
    items = to_responses_items(messages)
    assert items[0]["tool_calls"][0]["call_id"] == "call-1"
    assert items[1] == {
        "type": "function_call_output",
        "call_id": "call-1",
        "output": "file contents",
    }


def test_to_responses_items_none_content_becomes_empty_string():
    assert to_responses_items([{"role": "assistant", "content": None}]) == [
        {"role": "assistant", "content": ""}
    ]


def test_build_responses_input_prunes_to_compaction_item():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "old"},
        {"type": "compaction", "id": "c1"},
        {"role": "user", "content": "new"},
    ]
    assert build_responses_input(messages) == [
        {"type": "compaction", "id": "c1"},
        {"role": "user", "content": "new"},
    ]


def test_build_responses_input_without_compaction_item():
    messages = [{"role": "user", "content": "hello"}]
    assert build_responses_input(messages) == [{"role": "user", "content": "hello"}]


# --- parse_tool_arguments ------------------------------------------------------


def test_parse_tool_arguments_valid():
    assert parse_tool_arguments('{"a": 1}') == {"a": 1}
    assert parse_tool_arguments("") == {}
    assert parse_tool_arguments(None) == {}


def test_parse_tool_arguments_invalid_json():
    with pytest.raises(ValueError, match="not valid JSON"):
        parse_tool_arguments("{not json")


def test_parse_tool_arguments_rejects_non_object():
    with pytest.raises(ValueError, match="JSON object"):
        parse_tool_arguments("[1, 2]")


# --- model request retries ------------------------------------------------------


def _fake_connection_error():
    """An APIConnectionError without touching the real httpx plumbing."""
    request = SimpleNamespace(headers={}, method="POST", url="http://x")
    return APIConnectionError(request=request)  # ty: ignore[invalid-argument-type]


def test_create_completion_with_retry_retries_transient_errors(monkeypatch):
    """A transient connection error is retried, then succeeds."""
    import coding_harness.agent as agent_mod

    monkeypatch.setattr(agent_mod, "MODEL_RETRY_DELAY", 0.0)
    calls = []

    class Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            if len(calls) < 3:
                raise _fake_connection_error()
            return iter(())

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    stream = _create_completion_with_retry(client, "m", [], None)
    assert list(stream) == []
    assert len(calls) == 3


def test_create_completion_with_retry_gives_up(monkeypatch):
    import coding_harness.agent as agent_mod

    monkeypatch.setattr(agent_mod, "MODEL_RETRY_DELAY", 0.0)
    calls = []

    class Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            raise _fake_connection_error()

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    with pytest.raises(APIConnectionError):
        _create_completion_with_retry(client, "m", [], None)
    # The first attempt plus MODEL_REQUEST_RETRIES retries.
    assert len(calls) == 1 + agent_mod.MODEL_REQUEST_RETRIES


# --- run_agent: invalid tool arguments ------------------------------------------


def test_run_agent_reports_invalid_tool_arguments(capsys, monkeypatch):
    """Bad tool-call JSON is fed back to the model, not crashing the run."""
    calls_seen = []

    def stream(client, model, messages, step_timeout=None):
        calls_seen.append(messages)
        if len(calls_seen) == 1:
            return "ok", [{**_tool_call("read_file"), "arguments": "{not json"}], None
        return "all done", [], None

    monkeypatch.setattr("coding_harness.agent._stream_completion", stream)
    monkeypatch.setattr(
        "coding_harness.agent.execute_tool",
        lambda name, args: ToolExecution(result="x"),
    )
    run_agent(FakeClient([]), "m", "task")
    out = capsys.readouterr().out
    assert "Bad tool call" in out
    assert "Done" in out
    # The error was appended as a tool message for the failed call.
    tool_msgs = [m for m in calls_seen[1] if m.get("role") == "tool"]
    assert tool_msgs and "not executed" in tool_msgs[0]["content"]


# --- run_agent: Ctrl-C ------------------------------------------------------------


def test_run_agent_keyboard_interrupt_stops_cleanly(capsys, monkeypatch):
    """Ctrl-C during the run ends it with a message, not a traceback."""

    def stream(client, model, messages, step_timeout=None):
        raise KeyboardInterrupt

    monkeypatch.setattr("coding_harness.agent._stream_completion", stream)
    run_agent(FakeClient([]), "m", "task")
    assert "Interrupted" in capsys.readouterr().out


# --- fake clients for the compaction paths -------------------------------------


# --- maybe_compact ----------------------------------------------------------------


def test_maybe_compact_below_threshold_does_nothing():
    client = SimpleNamespace(responses=FakeResponses())
    messages = [{"role": "user", "content": "hi"}]
    assert maybe_compact(client, "m", messages, 100_000, 1000) is False


def test_maybe_compact_without_context_limit_does_nothing():
    client = SimpleNamespace(responses=FakeResponses())
    messages = [{"role": "user", "content": "hi"}]
    assert maybe_compact(client, "m", messages, None, 10**9) is False


def test_maybe_compact_uses_token_estimate_without_usage():
    client = SimpleNamespace(responses=FakeResponses())
    messages = [{"role": "user", "content": "x" * 100_000}]
    # No usage reported: the tiktoken estimate of the (large) history must
    # trigger the compaction request (threshold 1000, the minimum).
    assert maybe_compact(client, "m", messages, 1000, None) is False
    assert len(client.responses.calls) == 1
    assert (
        client.responses.calls[0]["context_management"][0]["compact_threshold"] == 1000
    )


# --- _server_compaction -------------------------------------------------------------


def test_server_compaction_appends_and_prunes(capsys):
    compaction = {"type": "compaction", "encrypted_content": "blob"}
    client = SimpleNamespace(responses=FakeResponses(output=[compaction]))
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "old"},
        {"role": "assistant", "content": "older"},
    ]
    assert _server_compaction(client, "m", messages, 800) is True
    assert messages == [compaction]
    call = client.responses.calls[0]
    assert call["model"] == "m"
    assert call["store"] is False
    assert call["context_management"] == [
        {"type": "compaction", "compact_threshold": 800}
    ]
    assert "Compacted" in capsys.readouterr().out


def test_server_compaction_sends_pruned_input(capsys):
    compaction = {"type": "compaction", "id": "c1"}
    client = SimpleNamespace(responses=FakeResponses(output=[compaction]))
    messages = [
        {"role": "user", "content": "first"},
        {"type": "compaction", "id": "old"},
        {"role": "user", "content": "second"},
    ]
    assert _server_compaction(client, "m", messages, 800) is True
    # The request input starts at the existing compaction item ...
    assert client.responses.calls[0]["input"][0] == {"type": "compaction", "id": "old"}
    # ... and afterwards the history is pruned to the new compaction item,
    # which replaces the old one together with everything before it.
    assert messages == [compaction]


def test_server_compaction_keeps_history_without_compaction_item(capsys):
    client = SimpleNamespace(
        responses=FakeResponses(output=[{"role": "assistant", "content": "x"}])
    )
    messages = [{"role": "user", "content": "hi"}]
    assert _server_compaction(client, "m", messages, 800) is False
    assert messages == [{"role": "user", "content": "hi"}]
    out = capsys.readouterr().out
    assert "may not support" in " ".join(out.split())


def test_server_compaction_reports_api_errors(capsys):
    client = SimpleNamespace(
        responses=FakeResponses(error=ConnectionError("proxy down"))
    )
    messages = [{"role": "user", "content": "hi"}]
    assert _server_compaction(client, "m", messages, 800) is False
    assert messages == [{"role": "user", "content": "hi"}]
    assert "failed" in capsys.readouterr().out


def test_server_compaction_handles_object_output_items(capsys):
    class CompactionItem:
        type = "compaction"

    client = SimpleNamespace(responses=FakeResponses(output=[CompactionItem()]))
    messages = [
        {"role": "user", "content": "old"},
        {"role": "assistant", "content": "older"},
    ]
    assert _server_compaction(client, "m", messages, 800) is True
    assert len(messages) == 1
    assert getattr(messages[0], "type", None) == "compaction"


# --- _local_compaction ---------------------------------------------------------------


def test_local_compaction_replaces_old_history_with_summary():
    client = _chat_only_client([], summary="THE SUMMARY")
    messages = [
        {"role": "system", "content": "sys"},
        *({"role": "user", "content": str(i)} for i in range(8)),
    ]
    assert _local_compaction(client, "m", messages) is True
    assert messages[0] == {"role": "system", "content": "sys"}
    assert messages[1]["role"] == "user"
    assert "THE SUMMARY" in messages[1]["content"]
    # system + summary + keep_last (4) messages.
    assert len(messages) == 6
    # The newest messages are preserved verbatim.
    assert messages[-2:] == [
        {"role": "user", "content": "6"},
        {"role": "user", "content": "7"},
    ]


def test_local_compaction_keeps_system_message():
    client = _chat_only_client([], summary="S")
    messages = [
        {"role": "system", "content": "sys"},
        *({"role": "user", "content": str(i)} for i in range(8)),
    ]
    assert _local_compaction(client, "m", messages) is True
    assert messages[0]["role"] == "system"


def test_local_compaction_without_system_message():
    client = _chat_only_client([], summary="S")
    messages = [{"role": "user", "content": str(i)} for i in range(10)]
    assert _local_compaction(client, "m", messages) is True
    assert messages[0]["role"] == "user"
    assert "S" in messages[0]["content"]


def test_local_compaction_short_history_is_untouched():
    client = _chat_only_client([])
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    assert _local_compaction(client, "m", messages) is False
    assert messages == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
    ]
    assert client.chat_calls == []


def test_local_compaction_reports_api_errors(capsys):
    class BrokenCompletions:
        def create(self, **kwargs):
            raise ConnectionError("down")

    client = SimpleNamespace(chat=SimpleNamespace(completions=BrokenCompletions()))
    messages = [{"role": "user", "content": str(i)} for i in range(10)]
    assert _local_compaction(client, "m", messages) is False
    assert "failed" in capsys.readouterr().out


def test_local_compaction_empty_summary_is_ignored():
    client = _chat_only_client([], summary="   ")
    messages = [{"role": "user", "content": str(i)} for i in range(10)]
    assert _local_compaction(client, "m", messages) is False


# --- maybe_compact dispatch -----------------------------------------------------------


def test_maybe_compact_prefers_server_side():
    client = SimpleNamespace(
        responses=FakeResponses(output=[{"type": "compaction"}]),
    )
    messages = [{"role": "user", "content": "hi"}]
    assert maybe_compact(client, "m", messages, 1000, 1000) is True
    assert len(client.responses.calls) == 1


def test_maybe_compact_falls_back_to_local_without_responses_api():
    client = _chat_only_client([], summary="LOCAL SUMMARY")
    messages = [
        {"role": "system", "content": "sys"},
        *({"role": "user", "content": str(i)} for i in range(8)),
    ]
    assert maybe_compact(client, "m", messages, 1000, 1000) is True
    assert "LOCAL SUMMARY" in messages[1]["content"]


def test_maybe_compact_estimate_triggers_when_no_usage():
    client = SimpleNamespace(responses=FakeResponses())
    messages = [{"role": "user", "content": "x" * 100_000}]
    # No prompt_tokens given: the tiktoken estimate must be used, and a
    # tiny threshold must trigger the compaction request.
    assert maybe_compact(client, "m", messages, 10, None) is False
    assert len(client.responses.calls) == 1


# --- /compact command -------------------------------------------------------------------


def test_handle_command_compact_compacts(capsys):
    client = SimpleNamespace(
        responses=FakeResponses(output=[{"type": "compaction"}]),
    )
    messages = [{"role": "user", "content": "hi"}]
    # Context limit 1250 -> threshold 1000; a huge history estimate
    # triggers the compaction.
    import coding_harness.agent as agent_mod

    original = agent_mod.messages_token_estimate

    def huge_estimate(messages) -> int:
        return 10**9

    agent_mod.messages_token_estimate = huge_estimate  # ty: ignore[invalid-assignment]
    try:
        assert _handle_command("/compact", client, "m", messages, 1250) is False
    finally:
        agent_mod.messages_token_estimate = original
    assert "compacted" in capsys.readouterr().out.lower()


def test_handle_command_compact_when_nothing_to_do(capsys):
    client = SimpleNamespace(responses=FakeResponses())
    messages = [{"role": "user", "content": "hi"}]
    # Threshold 1000 with 1 token of usage: nothing happens.
    assert _handle_command("/compact", client, "m", messages, 1000) is False
    out = capsys.readouterr().out
    assert "Nothing to compact" in out
    assert client.responses.calls == []


def test_handle_command_quit(capsys):
    client = SimpleNamespace(responses=FakeResponses())
    assert _handle_command("/quit", client, "m", [], 1000) is True
    assert "Done" in capsys.readouterr().out


def test_handle_command_exit(capsys):
    client = SimpleNamespace(responses=FakeResponses())
    assert _handle_command("/exit", client, "m", [], 1000) is True


def test_handle_command_unknown(capsys):
    client = SimpleNamespace(responses=FakeResponses())
    assert _handle_command("/frobnicate", client, "m", [], 1000) is False
    assert "Unknown command" in capsys.readouterr().out


# --- run_agent integration with compaction ------------------------------------------------


def test_run_agent_compacts_when_context_fills_up(capsys, monkeypatch):
    monkeypatch.setattr(
        "coding_harness.agent._stream_completion",
        _stream_returning(
            ("working", [_tool_call("read_file")]),
            ("all done", []),
        ),
    )
    monkeypatch.setattr(
        "coding_harness.agent.execute_tool",
        lambda name, args: ToolExecution(result="x"),
    )

    # Every request reports a huge prompt usage; with a small context
    # limit the threshold is exceeded and compaction must run.
    def stream_with_usage(client, model, messages, step_timeout=None):
        class Usage:
            prompt_tokens = 100_000

        content, tool_calls, _ = _stream_returning(
            ("working", [_tool_call("read_file")]),
            ("all done", []),
        )(client, model, messages)
        return content, tool_calls, Usage()

    monkeypatch.setattr("coding_harness.agent._stream_completion", stream_with_usage)
    compaction = {"type": "compaction", "encrypted_content": "blob"}
    client = FakeClient(
        [model("m", 100_000)], responses=FakeResponses(output=[compaction])
    )
    run_agent(client, "m", "task", max_context_length=100_000)
    out = capsys.readouterr().out
    assert "Compacted" in out
    # The compaction request carried the 80% threshold of the limit.
    assert (
        client.responses.calls[0]["context_management"][0]["compact_threshold"]
        == 80_000
    )


def test_run_agent_does_not_compact_below_threshold(capsys, monkeypatch):
    monkeypatch.setattr(
        "coding_harness.agent._stream_completion",
        _stream_returning(("all done", [])),
    )
    client = FakeClient([model("m", 1_000_000)], responses=FakeResponses())
    run_agent(client, "m", "task", max_context_length=1_000_000)
    assert "Compacted" not in capsys.readouterr().out
    assert client.responses.calls == []


def test_run_agent_compact_command_via_stdin(capsys, monkeypatch):
    import io

    # Interactive mode: after the task turn, the first stdin line
    # triggers /compact (which compacts because the fake client reports
    # a compaction item and usage is unknown -> the estimate is used
    # with a small threshold).
    stdin = io.StringIO("/compact\n")
    monkeypatch.setattr(
        "coding_harness.agent._stream_completion",
        _stream_returning(("all done", [])),
    )
    monkeypatch.setattr(
        "coding_harness.agent.messages_token_estimate", lambda messages: 10**9
    )
    client = FakeClient(
        [model("m", 10_000)],
        responses=FakeResponses(output=[{"type": "compaction"}]),
    )
    run_agent(client, "m", "task", stdin=stdin, interactive=True)
    out = capsys.readouterr().out
    assert "Conversation compacted" in out
    assert "Done" in out


def test_run_agent_quit_command_via_stdin(capsys, monkeypatch):
    import io

    stdin = io.StringIO("/quit\n")
    called = []

    def stream(client, model, messages):
        called.append(1)
        return "", [], None

    monkeypatch.setattr("coding_harness.agent._stream_completion", stream)
    client = FakeClient([model("m")])
    # Fully interactive session without a task: it begins by asking the
    # user, and /quit ends the run before any model request.
    run_agent(client, "m", "", stdin=stdin, interactive=True, has_task=False)
    assert called == []
    assert "Done" in capsys.readouterr().out


def test_run_agent_non_interactive_never_reads_stdin(capsys, monkeypatch):
    """With --prompt (non-interactive) stdin is never touched, so the
    run cannot block waiting for user input."""
    import io

    monkeypatch.setattr(
        "coding_harness.agent._stream_completion",
        _stream_returning(("all done", [])),
    )
    stdin = io.StringIO("/quit\n")
    run_agent(FakeClient([]), "m", "task", stdin=stdin, interactive=False)
    out = capsys.readouterr().out
    assert "Done" in out
    # The command was never consumed because stdin was never read.
    assert stdin.readline() == "/quit\n"


def test_run_agent_interactive_followup_message(capsys, monkeypatch):
    """Interactive mode: a typed instruction (not starting with /) is
    appended to the conversation and executed as a new turn."""
    import io

    stdin = io.StringIO("do something else\n/quit\n")
    requested = []

    def stream(client, model, messages, step_timeout=None):
        requested.append(
            [m.get("content") for m in messages if m.get("role") == "user"]
        )
        return "ok", [], None

    monkeypatch.setattr("coding_harness.agent._stream_completion", stream)
    run_agent(FakeClient([]), "m", "", stdin=stdin, interactive=True, has_task=False)
    out = capsys.readouterr().out
    assert "You:" in out
    # The follow-up instruction reached the model as a user message.
    assert "do something else" in requested[0]
    assert "Done" in out


def test_run_agent_interactive_after_task_waits_for_user(capsys, monkeypatch):
    """With a task, the task runs first; afterwards the interactive
    loop waits for the user, who ends it with /quit."""
    import io

    monkeypatch.setattr(
        "coding_harness.agent._stream_completion",
        _stream_returning(("all done", [])),
    )
    stdin = io.StringIO("/quit\n")
    run_agent(FakeClient([]), "m", "the task", stdin=stdin, interactive=True)
    out = capsys.readouterr().out
    assert "Done" in out
    assert "You:" in out


def test_run_agent_interactive_eof_ends_session(capsys, monkeypatch):
    """Interactive mode: EOF on stdin (closed session) ends the run."""
    import io

    called = []

    def stream(client, model, messages):
        called.append(1)
        return "", [], None

    monkeypatch.setattr("coding_harness.agent._stream_completion", stream)
    # An empty stdin means immediate EOF.
    run_agent(
        FakeClient([]), "m", "", stdin=io.StringIO(""), interactive=True, has_task=False
    )
    assert called == []
    assert "Done" in capsys.readouterr().out
