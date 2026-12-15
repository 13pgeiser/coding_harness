"""Minimal coding agent harness."""

from coding_harness.agent import resolve_model, run_agent
from coding_harness.tokens import TOOL_OUTPUT_MAX_TOKEN
from coding_harness.tools import execute_tool

__all__ = [
    "TOOL_OUTPUT_MAX_TOKEN",
    "execute_tool",
    "resolve_model",
    "run_agent",
    "tools",
]

# Import the ``coding_harness.tools`` module last: the ``tools`` list it
# exports would otherwise shadow the module as the ``coding_harness.tools``
# attribute, which trips up tooling like pytest's monkeypatch.
from coding_harness import tools
