"""Tests for the command-line interface in coding_harness.cli."""

import os

from coding_harness import cli
from coding_harness.cli import TOOL_DESCRIPTION, build_prompt, resolve_task


def test_build_prompt_default_task_is_task_md():
    prompt = build_prompt("mymodel")
    assert prompt.endswith("Implement task.md.")


def test_build_prompt_explicit_task():
    prompt = build_prompt("mymodel", "Fix the failing tests")
    assert prompt.endswith("Fix the failing tests")


def test_build_prompt_identifies_agent_and_tools():
    prompt = build_prompt("mymodel")
    assert prompt.startswith("You are mymodel a software engineering agent")
    assert TOOL_DESCRIPTION in prompt


def test_build_prompt_mentions_agents_md_and_cwd():
    prompt = build_prompt("mymodel")
    assert "Read AGENTS.md if it exists." in prompt
    assert os.getcwd() in prompt


def test_build_prompt_sections_are_on_own_lines():
    prompt = build_prompt("mymodel", "Do the thing.")
    lines = prompt.splitlines()
    assert lines[1] == f"The current directory is {os.getcwd()}"
    assert lines[2] == "Read AGENTS.md if it exists."
    assert lines[3] == "Do the thing."


def test_parse_args_defaults(monkeypatch):
    monkeypatch.setattr("sys.argv", ["coding_harness"])
    args = cli.parse_args()
    assert args.base_url == "http://localhost:9931/v1"
    assert args.model is None
    assert args.prompt is None
    assert args.step_timeout == 1800.0
    assert args.max_context_length is None


def test_parse_args_explicit(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "coding_harness",
            "--base-url",
            "http://x:1/v1",
            "--model",
            "m",
            "--prompt",
            "p",
            "--step-timeout",
            "60",
            "--max-context-length",
            "32768",
        ],
    )
    args = cli.parse_args()
    assert args.base_url == "http://x:1/v1"
    assert args.model == "m"
    assert args.prompt == "p"
    assert args.step_timeout == 60.0
    assert args.max_context_length == 32768


# --- resolve_task ---------------------------------------------------------------


def test_resolve_task_explicit_prompt_wins(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "task.md").write_text("do things")
    assert resolve_task("Fix the tests") == "Fix the tests"


def test_resolve_task_uses_task_md_when_present(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "task.md").write_text("do things")
    assert resolve_task(None) == "Implement task.md."


def test_resolve_task_empty_without_task_md(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert resolve_task(None) == ""


# --- main(): interactive vs. non-interactive ------------------------------------


def _fake_main_client(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr("coding_harness.cli.OpenAI", lambda **kwargs: SimpleNamespace())
    monkeypatch.setattr("coding_harness.cli.resolve_model", lambda client, model: "m")


def test_main_with_prompt_is_non_interactive(monkeypatch, capsys):
    calls = []

    def fake_run_agent(*args, **kwargs):
        calls.append((args, kwargs))

    _fake_main_client(monkeypatch)
    monkeypatch.setattr("coding_harness.cli.run_agent", fake_run_agent)
    monkeypatch.setattr(
        "sys.argv",
        ["coding_harness", "--prompt", "do the thing"],
    )
    cli.main()
    assert len(calls) == 1
    assert calls[0][1]["interactive"] is False
    assert "stdin" not in calls[0][1]
    assert "do the thing" in calls[0][0][2]


def test_main_without_prompt_uses_task_md_and_is_non_interactive(monkeypatch, tmp_path):
    calls = []

    def fake_run_agent(*args, **kwargs):
        calls.append((args, kwargs))

    _fake_main_client(monkeypatch)
    monkeypatch.setattr("coding_harness.cli.run_agent", fake_run_agent)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "task.md").write_text("do things")
    monkeypatch.setattr("sys.argv", ["coding_harness"])
    cli.main()
    assert len(calls) == 1
    args, kwargs = calls[0]
    # task.md makes the run non-interactive: it executes the task and
    # exits, without ever prompting the user ("You:").
    assert kwargs["interactive"] is False
    assert "stdin" not in kwargs
    # A task.md task runs immediately: has_task stays at its default.
    assert kwargs.get("has_task", True) is True
    assert args[2] == build_prompt("m", "Implement task.md.")


def test_main_without_prompt_or_task_md_is_fully_interactive(monkeypatch, tmp_path):
    calls = []

    def fake_run_agent(*args, **kwargs):
        calls.append((args, kwargs))

    _fake_main_client(monkeypatch)
    monkeypatch.setattr("coding_harness.cli.run_agent", fake_run_agent)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["coding_harness"])
    cli.main()
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert kwargs["interactive"] is True
    # The session starts without a task; the interactive loop asks the
    # user what to do. has_task=False tells run_agent that the (always
    # non-empty) prompt carries no actual task.
    assert kwargs["has_task"] is False
    assert args[2] == build_prompt("m", "")
    assert "Implement task.md" not in args[2]
