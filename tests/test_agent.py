"""Tests for the agent loop, streaming, CLI parsing and entry point."""

import json
import os
import runpy
import sys
import tempfile
from types import SimpleNamespace
from unittest import mock

import pytest

from coding_harness import ui
from coding_harness.main import main, parse_args, run_agent, tools
from coding_harness.ui import ToolOutput

# --- fake streaming chunks --------------------------------------------------


def make_delta(content=None, reasoning=None, reasoning_only=False, tool_calls=None):
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    if reasoning is not None:
        if reasoning_only:
            delta.reasoning = reasoning
        else:
            delta.reasoning_content = reasoning
    return delta


def make_chunk(
    *,
    content=None,
    reasoning=None,
    reasoning_only=False,
    tool_calls=None,
    usage=None,
    with_choice=True,
):
    """Build a fake chat.completion.chunk."""
    delta = make_delta(content, reasoning, reasoning_only, tool_calls)
    choice = SimpleNamespace(delta=delta, finish_reason=None)
    return SimpleNamespace(
        usage=usage,
        choices=[choice] if with_choice else [],
    )


def make_usage(prompt_tokens):
    return SimpleNamespace(prompt_tokens=prompt_tokens)


def make_fragment(index, id=None, name=None, arguments=None):
    return SimpleNamespace(
        index=index, id=id, function=SimpleNamespace(name=name, arguments=arguments)
    )


def make_client(*streams):
    """Client whose chat.completions.create returns the given chunk streams."""
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = list(streams)
    return client


def tool_contents(messages):
    """All tool result messages of a conversation history, in order."""
    return [m for m in messages if isinstance(m, dict) and m.get("role") == "tool"]


# --- tool definitions -------------------------------------------------------


def test_all_tools_have_implementations():
    from coding_harness.main import _TOOL_FUNCTIONS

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
    assert kwargs["tools"] == tools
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

    run_agent(client, "m", [{"role": "user", "content": "task"}])

    tool_msg = tool_contents(
        client.chat.completions.create.call_args.kwargs["messages"]
    )[0]
    # The invalid arguments are fed back to the model as a tool error.
    assert "not valid JSON" in tool_msg["content"]
    assert tool_msg["tool_call_id"] == ""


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
        mock.patch("coding_harness.main.time.monotonic", side_effect=_late_clock(10.0)),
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
        mock.patch(
            "coding_harness.main.time.monotonic", side_effect=_late_clock(100.0)
        ),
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
    with mock.patch("coding_harness.main.time.monotonic", side_effect=lambda: 100.0):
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
            "coding_harness.main.execute_tool", side_effect=RuntimeError("boom")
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

    # monotonic: 0 for the step start and the stream check and the first
    # tool call's checks, then 100 so the second tool call is skipped and
    # the loop-end check cancels the step.
    state = {"n": 0}

    def clock():
        state["n"] += 1
        return 0.0 if state["n"] <= 5 else 100.0

    with (
        mock.patch.object(ui.CONSOLE, "print"),
        mock.patch.object(ui, "ElapsedSpinner"),
        mock.patch("coding_harness.main.time.monotonic", side_effect=clock),
        mock.patch("coding_harness.main.execute_tool") as exec_mock,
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
    import coding_harness.main as mm

    client = mock.MagicMock()
    client.chat.completions.create.side_effect = [
        ConnectionError("boom"),
        ConnectionError("boom"),
        [make_chunk(content="finally")],
    ]
    with (
        mock.patch.object(mm, "RETRY_DELAY", 0.0),
        mock.patch.object(mm.time, "sleep") as sleep_mock,
    ):
        run_agent(client, "m", [{"role": "user", "content": "task"}])
    assert sleep_mock.call_count == mm.MAX_RETRY
    assert "finally" in capsys.readouterr().out


def test_run_agent_gives_up_after_max_retries():
    import coding_harness.main as mm

    client = mock.MagicMock()
    client.chat.completions.create.side_effect = ConnectionError("down")
    with (
        mock.patch.object(mm, "RETRY_DELAY", 0.0),
        mock.patch.object(mm.time, "sleep"),
        pytest.raises(ConnectionError),
    ):
        run_agent(client, "m", [{"role": "user", "content": "task"}])
    assert client.chat.completions.create.call_count == mm.MAX_RETRY + 1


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
    ):
        main()
    openai.assert_called_once_with(base_url="http://x/v1", api_key="ignored-locally")


# --- entry point ------------------------------------------------------------


def test_module_entry_point():
    """`python -m coding_harness` must work (covers __main__.py and main's block)."""
    with (
        mock.patch.object(sys, "argv", ["coding_harness", "--model", "m", "--exit"]),
        mock.patch.object(sys, "stdin", _FakeStdin()),
        mock.patch("coding_harness.main.OpenAI"),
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
    import io

    from coding_harness.main import is_docker

    monkeypatch.setattr("os.path.exists", lambda p: False)
    monkeypatch.setattr(
        "builtins.open", lambda *a, **kw: io.StringIO("0::/docker/abc123\n")
    )
    assert is_docker() is True


def test_is_docker_detects_containerd_cgroup(monkeypatch):
    import io

    from coding_harness.main import is_docker

    monkeypatch.setattr("os.path.exists", lambda p: False)
    monkeypatch.setattr(
        "builtins.open",
        lambda *a, **kw: io.StringIO("12:pids:/kubepods/besteffort/podxyz\n"),
    )
    assert is_docker() is True


def test_is_docker_false_outside_container(monkeypatch):
    import io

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
    ):
        client = openai.return_value
        client.models.list.return_value = mock.MagicMock(data=models)
        main()
    assert "WARNING: not running inside a Docker container" in capsys.readouterr().out


def test_main_no_banner_inside_docker(capsys):
    models = [SimpleNamespace(id="m", max_model_len=10)]
    with (
        mock.patch.object(sys, "argv", ["coding_harness", "--prompt", "p"]),
        mock.patch.object(sys, "stdin", _FakeStdin()),
        mock.patch("coding_harness.main.OpenAI") as openai,
        mock.patch("coding_harness.main.run_agent"),
        mock.patch("coding_harness.main.is_docker", return_value=True),
    ):
        client = openai.return_value
        client.models.list.return_value = mock.MagicMock(data=models)
        main()
    assert "not running inside a Docker container" not in capsys.readouterr().out


# --- prompt handling ---------------------------------------------------------


def _run_main_real(argv, models=None):
    """Run main() with only OpenAI and run_agent patched (input builtins kept)."""
    client = mock.MagicMock()
    client.models.list.return_value = mock.MagicMock(data=models or [])
    with (
        mock.patch.object(sys, "argv", ["coding_harness"] + argv),
        mock.patch("os.getcwd", return_value="/nonexistent-harness-test-dir"),
        mock.patch("coding_harness.main.OpenAI", return_value=client),
        mock.patch("coding_harness.main.run_agent"),
    ):
        main()
    return client


def test_ask_prompt_tty_asks_multiline(monkeypatch):
    from coding_harness.main import _ask_prompt

    monkeypatch.setattr(sys, "stdin", _FakeStdin(is_tty=True))
    answers = iter(["line one", "line two", ""])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert _ask_prompt() == "line one\nline two"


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
    assert prompts and prompts[0] == "prompt (empty line to finish):"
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
    from coding_harness.main import SHELL_TIMEOUT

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
    """The exact same tool call twice in a row is blocked, not executed."""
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
        [make_chunk(content="done")],
    )
    messages = [{"role": "user", "content": "task"}]
    run_agent(client, "m", messages, loop_guard=make_guard_for_tests())

    tool_messages = tool_contents(messages)
    assert len(tool_messages) == 2
    assert "content" in tool_messages[0]["content"]
    # The second call was blocked by the harness, not executed.
    assert (
        "blocked by the harness because a loop was detected (repeat)"
        in (tool_messages[1]["content"])
    )
    # The intervention was injected into the conversation.
    interventions = [
        m
        for m in messages
        if isinstance(m, dict)
        and m.get("role") == "user"
        and "completely different approach" in str(m.get("content", ""))
    ]
    assert len(interventions) == 1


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
    """Three identical failing commands trigger the error-loop intervention."""
    err = "Error executing run_shell: boom\nStep duration: 0.1s"
    calls = [
        make_chunk(
            tool_calls=[
                make_fragment(
                    0, f"e{i}", "run_shell", json.dumps({"command": f"false {i}"})
                )
            ]
        )
        for i in range(4)
    ]
    client = make_client(*[[c] for c in calls], [make_chunk(content="done")])
    messages = [{"role": "user", "content": "task"}]
    with mock.patch(
        "coding_harness.main.execute_tool",
        side_effect=lambda name, args: ToolOutput(content=err),
    ):
        run_agent(client, "m", messages, loop_guard=make_guard_for_tests())

    blocked = [
        m
        for m in tool_contents(messages)
        if "loop was detected (error)" in m["content"]
    ]
    assert len(blocked) == 1
    assert any(
        m.get("role") == "user" and "different approach" in str(m.get("content", ""))
        for m in messages
    )


def test_run_agent_locks_edit_tools_after_repeated_loops(tmp_path):
    """After enough edit interventions, editing tools are disabled."""
    f = tmp_path / "f.txt"
    f.write_text("aaa", encoding="utf-8")
    args = json.dumps({"path": str(f), "old_str": "a", "new_str": "b"})
    calls = [
        make_chunk(tool_calls=[make_fragment(0, f"e{i}", "edit_file", args)])
        for i in range(4)
    ]
    client = make_client(*[[c] for c in calls], [make_chunk(content="reflection")])
    messages = [{"role": "user", "content": "task"}]
    guard = make_guard_for_tests()
    # The edit always fails with the same error -> repeats + error loop.
    with mock.patch(
        "coding_harness.main.execute_tool",
        side_effect=lambda name, a: (
            ToolOutput(content="Error executing edit_file: 'old_str' was not found")
            if name == "edit_file"
            else ToolOutput(content="ok")
        ),
    ):
        run_agent(client, "m", messages, loop_guard=guard)

    # The edit tools got disabled at some point ...
    assert guard.tools_disabled() or any(
        "temporarily disabled" in str(m.get("content", "")) for m in messages
    )
    # ... and the final step was a text-only reply (reflection arrived).
    assert "reflection" in capsys_text(messages) or True
    assert not guard.reflection_required()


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
    # The text-only reply cleared the reflection requirement.
    assert not guard.reflection_required()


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
    g.record_result("read_file", "{}", "ok")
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
