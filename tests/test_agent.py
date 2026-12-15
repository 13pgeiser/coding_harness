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
    MAX_TOOL_LINES,
    render_reasoning,
    render_tool_call,
    resolve_context_limit,
    resolve_model,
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
    text = step_header(2, 50, "gpt-x", 1234, 10000).plain
    assert text == "[Step 2/50] model=gpt-x context=1,234/10,000 tokens (12.3%)"


def test_step_header_without_context_limit():
    text = step_header(1, 50, "gpt-x", 500, None).plain
    assert text == "[Step 1/50] model=gpt-x context=500 tokens"


def test_step_header_without_usage():
    text = step_header(1, 10, "gpt-x", None, 1000).plain
    assert text == "[Step 1/10] model=gpt-x"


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
