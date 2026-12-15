"""Command-line entry point for the coding agent harness."""

import argparse
import os

from openai import OpenAI

from coding_harness.agent import run_agent, resolve_model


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
    return parser.parse_args()


def main():
    args = parse_args()
    client = OpenAI(
        base_url=args.base_url,
        api_key="ignored-locally",
    )
    model = resolve_model(client, args.model)
    print(f"Using base_url={args.base_url}, model={model}")
    prompt = f'Current directory: {os.getcwd()}\nRead AGENTS.md if it exists. Implement task.md'
    run_agent(client, model, prompt)


if __name__ == "__main__":
    main()