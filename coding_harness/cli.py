"""Command-line entry point for the coding agent harness."""

import argparse
import os
import sys
from pathlib import Path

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


def resolve_task(prompt: str | None) -> str:
    """The task to give the agent when no ``--prompt`` was provided.

    If ``task.md`` exists, the agent is asked to implement it; otherwise
    an empty task is returned (an interactive session without a
    pre-defined task).
    """
    if prompt is not None:
        return prompt
    if Path("task.md").exists():
        return "Implement task.md."
    return ""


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
        help="Prompt describing the task. With --prompt the run is "
        "non-interactive (execute the prompt and exit). Without it, "
        "task.md (if it exists) provides the task, and the run is "
        "likewise non-interactive (execute it and exit); if there is no "
        "task.md either, the run is fully interactive.",
    )
    parser.add_argument(
        "--step-timeout",
        type=float,
        default=DEFAULT_STEP_TIMEOUT,
        help="Wall-clock timeout in seconds for a single step (one model "
        "request plus its tool executions), valid for all steps. Use 0 to "
        "disable it (default: %(default)g).",
    )
    parser.add_argument(
        "--max-context-length",
        type=int,
        default=None,
        help="Override the maximum context length in tokens. The effective "
        "limit is min(this value, the model's max_model_len from the proxy).",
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
    try:
        _run(args, client, model)
    except KeyboardInterrupt:
        # Stop cleanly (no traceback) when the user presses Ctrl-C.
        print("Interrupted.")
        sys.exit(130)


def _run(args, client, model):
    """Dispatch the run mode selected on the command line."""
    if args.prompt is not None:
        # An explicit prompt: non-interactive, execute and exit.
        run_agent(
            client,
            model,
            build_prompt(model, args.prompt),
            step_timeout=args.step_timeout or None,
            max_context_length=args.max_context_length,
            interactive=False,
        )
        return
    task = resolve_task(None)
    if not task:
        # No prompt and no task.md: a fully interactive loop that only
        # ends when the user types /quit or /exit. The session starts by
        # asking the user what to do (has_task=False).
        run_agent(
            client,
            model,
            build_prompt(model, ""),
            step_timeout=args.step_timeout or None,
            max_context_length=args.max_context_length,
            stdin=sys.stdin,
            interactive=True,
            has_task=False,
        )
        return
    # task.md exists: non-interactive, just like --prompt. Execute the
    # task and exit; never wait for the user afterwards.
    run_agent(
        client,
        model,
        build_prompt(model, task),
        step_timeout=args.step_timeout or None,
        max_context_length=args.max_context_length,
        interactive=False,
    )


if __name__ == "__main__":
    main()
