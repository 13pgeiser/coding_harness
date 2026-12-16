"""Tests for the agent loop, CLI parsing and entry point in coding_harness.main."""

import json
import runpy
import sys
from unittest import mock

import pytest

from coding_harness.main import main, parse_args, run_agent, tools


def make_response(content=None, tool_calls=None):
    """Build a fake chat.completions response."""
    message = mock.MagicMock()
    message.content = content
    message.tool_calls = tool_calls
    response = mock.MagicMock()
    response.choices = [mock.MagicMock(message=message)]
    return response


def make_tool_call(name, arguments, call_id="call_1"):
    tool_call = mock.MagicMock()
    tool_call.id = call_id
    tool_call.function.name = name
    tool_call.function.arguments = arguments
    return tool_call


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
    client = mock.MagicMock()
    client.chat.completions.create.return_value = make_response(content="all done")

    run_agent(client, "test-model", "do the task")

    assert "[Done]: all done" in capsys.readouterr().out
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "test-model"
    assert kwargs["tools"] == tools
    messages = kwargs["messages"]
    assert messages[0]["role"] == "system"
    assert messages[1] == {"role": "user", "content": "do the task"}
    # The assistant reply is appended to the history.
    assert client.chat.completions.create.call_count == 1


def test_run_agent_executes_tool_and_feeds_result_back(tmp_path, capsys):
    f = tmp_path / "f.txt"
    f.write_text("hello world", encoding="utf-8")

    client = mock.MagicMock()
    client.chat.completions.create.side_effect = [
        make_response(
            tool_calls=[
                make_tool_call(
                    "read_file",
                    json.dumps({"path": str(f)}),
                    call_id="abc",
                )
            ]
        ),
        make_response(content="I have read the file."),
    ]

    run_agent(client, "m", "task")

    out = capsys.readouterr().out
    assert "Calling read_file" in out
    assert "[Done]" in out

    # The tool result message must be fed back into the conversation history.
    second_messages = client.chat.completions.create.call_args.kwargs["messages"]
    tool_msg = next(
        m for m in second_messages if isinstance(m, dict) and m.get("role") == "tool"
    )
    assert tool_msg["role"] == "tool"
    assert tool_msg["tool_call_id"] == "abc"
    assert "hello world" in tool_msg["content"]


def test_run_agent_handles_multiple_tool_calls(tmp_path, capsys):
    f = tmp_path / "f.txt"
    f.write_text("x", encoding="utf-8")
    other = tmp_path / "g.txt"

    client = mock.MagicMock()
    client.chat.completions.create.side_effect = [
        make_response(
            tool_calls=[
                make_tool_call(
                    "write_file",
                    json.dumps({"path": str(other), "content": "new"}),
                    call_id="1",
                ),
                make_tool_call(
                    "read_file",
                    json.dumps({"path": str(other)}),
                    call_id="2",
                ),
            ]
        ),
        make_response(content="done"),
    ]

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
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = [
        make_response(tool_calls=[make_tool_call("read_file", "{not json")]),
        make_response(content="done"),
    ]

    run_agent(client, "m", "task")

    tool_msg = next(
        m
        for m in client.chat.completions.create.call_args.kwargs["messages"]
        if isinstance(m, dict) and m.get("role") == "tool"
    )
    assert "not valid JSON" in tool_msg["content"]
    assert tool_msg["tool_call_id"] == "call_1"


def test_run_agent_reports_unknown_tool(capsys):
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = [
        make_response(tool_calls=[make_tool_call("teleport", "{}")]),
        make_response(content="done"),
    ]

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


def test_main_with_explicit_model(capsys):
    client, run_agent_mock = _run_main(["--model", "my-model"], models=[])
    client.models.list.assert_not_called()
    assert run_agent_mock.call_args.args[0] is client
    assert run_agent_mock.call_args.args[1] == "my-model"
    assert "my-model" in capsys.readouterr().out


def test_main_picks_first_model(capsys):
    first = mock.MagicMock(id="first-model")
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
