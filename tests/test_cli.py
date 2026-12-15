"""Tests for the command-line interface in coding_harness.cli."""

import os

from coding_harness import cli
from coding_harness.cli import TOOL_DESCRIPTION, build_prompt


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
