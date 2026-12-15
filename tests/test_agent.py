"""Tests for the pure helper functions of the agent in coding_harness.agent.

The agent loop itself needs a live model; here we test everything that
does not require one: model resolution, context-limit lookup and the
rich renderers, using simple fake clients.
"""

import io
from types import SimpleNamespace
from typing import cast

from rich.console import Console
from rich.text import Text

from coding_harness.agent import (
    DEFAULT_STEP_TIMEOUT,
    MAX_TOOL_LINES,
    RECENT_REQUEST_WINDOW,
    _stream_completion,
    render_reasoning,
    render_tool_call,
    render_waiting,
    request_fingerprint,
    resolve_context_limit,
    resolve_model,
    run_agent,
    step_header,
)
from coding_harness.tools import ToolExecution


class FakeModels:
    def __init__(self, data):
        self.data = data

    def list(self):
        return SimpleNamespace(data=self.data)


class FakeClient:
    def __init__(self, data):
        self.models = FakeModels(data)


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
    text = step_header("gpt-x", 1234, 10000).plain
    assert text == "[Step] model=gpt-x context=1,234/10,000 tokens (12.3%)"


def test_step_header_without_context_limit():
    text = step_header("gpt-x", 500, None).plain
    assert text == "[Step] model=gpt-x context=500 tokens"


def test_step_header_without_usage():
    text = step_header("gpt-x", None, 1000).plain
    assert text == "[Step] model=gpt-x"


def test_step_header_reports_time_left():
    text = step_header("gpt-x", None, None, 1799.6).plain
    assert text == "[Step] model=gpt-x timeout=1800s left"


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


def test_recent_request_window_is_five():
    assert RECENT_REQUEST_WINDOW == 5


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


# --- render_waiting (the "waiting for model" spinner) ------------------------


def test_render_waiting_mentions_model():
    status = render_waiting("gpt-x")
    # The spinner's text is the status message.
    assert "gpt-x" in plain(status.status)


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

    def fake(client, model, messages):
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
    assert "Done" not in out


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

    def slow_stream(client, model, messages):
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
