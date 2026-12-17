"""Tests for the agent loop, streaming, CLI parsing and entry point."""

import json
import runpy
import sys
from types import SimpleNamespace
from unittest import mock

import pytest

from coding_harness.main import main, parse_args, run_agent, tools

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

    run_agent(client, "test-model", "do the task")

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
    assert messages[0]["role"] == "system"
    assert messages[1] == {"role": "user", "content": "do the task"}
    # The assistant reply is appended to the history.
    assert client.chat.completions.create.call_count == 1
    last = messages[-1]
    assert last["role"] == "assistant"
    assert last["content"] == "all done"


def test_run_agent_reasoning_fallback_attribute(capsys):
    client = make_client([make_chunk(reasoning="old-style reasoning")])
    run_agent(client, "m", "task")
    assert "old-style reasoning" in capsys.readouterr().out


def test_run_agent_shows_context_usage(capsys):
    client = make_client(
        [
            make_chunk(tool_calls=[make_fragment(0, "c1", "read_file", "{}")]),
            make_chunk(usage=make_usage(1000), with_choice=False),
        ],
        [make_chunk(content="done")],
    )
    run_agent(client, "m", "task", max_context=20000)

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

    run_agent(client, "m", "task")

    out = capsys.readouterr().out
    assert "read_file" in out
    assert "Done." in out

    # The tool result message must be fed back into the conversation history.
    second_messages = client.chat.completions.create.call_args.kwargs["messages"]
    tool_msg = next(
        m for m in second_messages if isinstance(m, dict) and m.get("role") == "tool"
    )
    assert tool_msg["role"] == "tool"
    assert tool_msg["tool_call_id"] == "abc"
    assert "hello world" in tool_msg["content"]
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

    run_agent(client, "m", "task")

    tool_msg = next(
        m
        for m in client.chat.completions.create.call_args.kwargs["messages"]
        if isinstance(m, dict) and m.get("role") == "tool"
    )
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

    run_agent(client, "m", "task")

    assert other.read_text(encoding="utf-8") == "new"
    tool_messages = [
        m
        for m in client.chat.completions.create.call_args.kwargs["messages"]
        if isinstance(m, dict) and m.get("role") == "tool"
    ]
    assert len(tool_messages) == 2
    assert tool_messages[0]["content"] == f"Successfully wrote to {other}"
    assert tool_messages[1]["content"] == "new"


def test_run_agent_invalid_json_arguments(capsys):
    client = make_client(
        [make_chunk(tool_calls=[make_fragment(0, arguments="{not json")])],
        [make_chunk(content="done")],
    )

    run_agent(client, "m", "task")

    tool_msg = next(
        m
        for m in client.chat.completions.create.call_args.kwargs["messages"]
        if isinstance(m, dict) and m.get("role") == "tool"
    )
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

    run_agent(client, "m", "task")

    tool_msg = next(
        m
        for m in client.chat.completions.create.call_args.kwargs["messages"]
        if isinstance(m, dict) and m.get("role") == "tool"
    )
    assert "unknown tool 'teleport'" in tool_msg["content"]


# --- parse_args -------------------------------------------------------------


def test_parse_args_defaults():
    with mock.patch.object(sys, "argv", ["coding_harness"]):
        args = parse_args()
    assert args.base_url == "http://localhost:9931/v1"
    assert args.model is None


def test_parse_args_overrides():
    with mock.patch.object(
        sys, "argv", ["coding_harness", "--base-url", "http://x/v1", "--model", "m"]
    ):
        args = parse_args()
    assert args.base_url == "http://x/v1"
    assert args.model == "m"


def test_parse_args_help_exits(capsys):
    with (
        mock.patch.object(sys, "argv", ["coding_harness", "--help"]),
        pytest.raises(SystemExit) as exc,
    ):
        parse_args()
    assert exc.value.code == 0
    assert "--base-url" in capsys.readouterr().out


# --- main -------------------------------------------------------------------


def _run_main(argv, models=None):
    """Run main() with OpenAI and run_agent patched. Returns the mock client."""
    client = mock.MagicMock()
    client.models.list.return_value = mock.MagicMock(data=models or [])
    with (
        mock.patch.object(sys, "argv", ["coding_harness"] + argv),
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
    client, run_agent_mock = _run_main(["--model", "my-model"], models=models)
    run_agent_mock.assert_called_once()
    assert run_agent_mock.call_args.args[0] is client
    assert run_agent_mock.call_args.args[1] == "my-model"
    assert run_agent_mock.call_args.args[3] == 222
    assert "my-model" in capsys.readouterr().out


def test_main_explicit_model_unknown_to_proxy():
    _run_main(["--model", "ghost"], models=[SimpleNamespace(id="x")])
    # No crash; the context limit simply stays unknown.


def test_main_picks_first_model_and_its_context(capsys):
    first = SimpleNamespace(id="first-model", max_model_len=999)
    _run_main([], models=[first])
    out = capsys.readouterr().out
    assert "first-model" in out
    assert "No model given" in out


def test_main_no_models_exits():
    with (
        mock.patch.object(sys, "argv", ["coding_harness"]),
        mock.patch("coding_harness.main.OpenAI") as openai,
    ):
        client = openai.return_value
        client.models.list.return_value = mock.MagicMock(data=[])
        with pytest.raises(SystemExit) as exc:
            main()
    assert exc.value.code == 1


def test_main_configures_openai_client():
    with (
        mock.patch.object(sys, "argv", ["coding_harness", "--base-url", "http://x/v1"]),
        mock.patch("coding_harness.main.OpenAI") as openai,
        mock.patch("coding_harness.main.run_agent", return_value=None),
    ):
        main()
    openai.assert_called_once_with(base_url="http://x/v1", api_key="ignored-locally")


# --- entry point ------------------------------------------------------------


def test_module_entry_point():
    """`python -m coding_harness` must work (covers __main__.py and main's block)."""
    with (
        mock.patch.object(sys, "argv", ["coding_harness", "--model", "m"]),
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
        mock.patch.object(sys, "argv", ["coding_harness"]),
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
        mock.patch.object(sys, "argv", ["coding_harness"]),
        mock.patch("coding_harness.main.OpenAI") as openai,
        mock.patch("coding_harness.main.run_agent"),
        mock.patch("coding_harness.main.is_docker", return_value=True),
    ):
        client = openai.return_value
        client.models.list.return_value = mock.MagicMock(data=models)
        main()
    assert "not running inside a Docker container" not in capsys.readouterr().out
