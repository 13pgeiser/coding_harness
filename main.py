import argparse
import json
import os
import subprocess
import sys
from openai import OpenAI

# 1. Define the tools the agent can use
tools = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a shell command (e.g., run python scripts, pytest, ls, git).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The bash command to run"}
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write or overwrite a file with given content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "content": {"type": "string", "description": "Content to write"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"}
                },
                "required": ["path"],
            },
        },
    },
]

# 2. Implement the tool functions locally
def execute_tool(name: str, args: dict) -> str:
    try:
        if name == "run_shell":
            res = subprocess.run(
                args["command"], shell=True, capture_output=True, text=True, timeout=240
            )
            return f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        elif name == "write_file":
            with open(args["path"], "w", encoding="utf-8") as f:
                f.write(args["content"])
            return f"Successfully wrote to {args['path']}"
        elif name == "read_file":
            with open(args["path"], "r", encoding="utf-8") as f:
                return f.read()
        return f"Unknown tool: {name}"
    except Exception as e:
        return f"Error executing {name}: {str(e)}"

# 3. The Agent Loop
def run_agent(client, model, task: str, max_steps: int = 50):
    messages = [
        {
            "role": "system",
            "content": "You are an autonomous coding agent. Use the provided tools to write, test, and debug code until the user's task is fully verified.",
        },
        {"role": "user", "content": task},
    ]

    for step in range(max_steps):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
        )

        msg = response.choices[0].message
        messages.append(msg)

        # If the model didn't call a tool, it's finished and replying to the user
        if not msg.tool_calls:
            print(f"\n[Done]: {msg.content}")
            return

        # Execute every tool the model requested
        for tool_call in msg.tool_calls:
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments)
            print(f"[Step {step+1}] Calling {func_name}({func_args})")

            result = execute_tool(func_name, func_args)

            # Feed the tool output back into the conversation history
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })

    print("\n[Stopped]: Reached maximum steps.")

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

def resolve_model(client, model):
    """If no model was given, use the first model the proxy can provide."""
    if model is not None:
        return model
    try:
        models = client.models.list()
        if models.data:
            return models.data[0].id
    except Exception as e:
        print(f"Could not list models from proxy ({e}); falling back to 'local'.")
    return "local"

if __name__ == "__main__":
    args = parse_args()
    client = OpenAI(
        base_url=args.base_url,
        api_key="ignored-locally",
    )
    model = resolve_model(client, args.model)
    print(f"Using base_url={args.base_url}, model={model}")
    prompt = f'Current directory: {os.getcwd()}\nRead AGENTS.md if it exists. Implement task.md'
    run_agent(client, model, prompt)