"""Command-line entry point for the coding agent harness."""

import argparse
import os

from openai import OpenAI

from coding_harness.agent import DEFAULT_STEP_TIMEOUT, resolve_model, run_agent

TOOL_DESCRIPTION = (
    "the tools run_shell (executes shell commands, with a 240 s timeout), "
    "read_file (reads a file, optionally restricted to a 1-based inclusive "
    "line range), write_file (writes or overwrites a file), edit_file "
    "(replaces a unique, exact text block in a file) and multi_edit "
    "(applies several such replacements to one file atomically)"
)


def build_prompt(model: str, prompt: str | None = None) -> str:
    """Compose the prompt sent to the agent.

    The first lines describe the agent, its tools and the environment;
    they are followed by the task, taken from ``--prompt`` or defaulting
    to implementing ``task.md``.
    """
    task = prompt if prompt is not None else "Implement task.md."
    return (
        f"You are {model} a software engineering agent with {TOOL_DESCRIPTION}.\n"
        f"The current directory is {os.getcwd()}\n"
        "Read AGENTS.md if it exists.\n"
        f"{task}"
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Minimal coding agent harness.")
    parser.add_argument(
        "--base-url",
        default="http://localhost:9931/v1",
        help="Base URL of the OpenAI-compatible proxy (default: %(default)s)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name to use. If not given, the first model the proxy "
        "provides is used (falling back to 'local').",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Prompt describing the task. If not given, the agent is asked "
        "to implement task.md.",
    )
    parser.add_argument(
        "--step-timeout",
        type=float,
        default=DEFAULT_STEP_TIMEOUT,
        help="Wall-clock timeout in seconds for a single step (one model "
        "request plus its tool executions), valid for all steps. Use 0 to "
        "disable it (default: %(default)g).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    client = OpenAI(
        base_url=args.base_url,
        api_key="ignored-locally",
    )
    model = resolve_model(client, args.model)
    print(f"Using base_url={args.base_url}, model={model}")
    run_agent(
        client,
        model,
        build_prompt(model, args.prompt),
        step_timeout=args.step_timeout or None,
    )


if __name__ == "__main__":
    main()
