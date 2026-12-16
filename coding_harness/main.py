import argparse
import json
import os
import subprocess
import sys
from typing import Any

from openai import OpenAI

# 1. Define the tools the agent can use
tools: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a shell command (e.g., run python scripts, pytest, ls, git).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command to run",
                    }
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
            "description": (
                "Read the contents of a file. Optionally read only a range of lines "
                "(1-based, inclusive) via start_line/end_line."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "start_line": {
                        "type": "integer",
                        "description": "First line to read (1-based, inclusive). "
                        "Defaults to the first line.",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "Last line to read (1-based, inclusive). "
                        "Defaults to the last line of the file.",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Replace an exact string in a file with a new string. The old_str must "
                "match the file content exactly (including whitespace and indentation) "
                "and must occur exactly once; otherwise the edit is refused. Prefer "
                "including enough surrounding context to make old_str unique."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "old_str": {
                        "type": "string",
                        "description": "Exact text to replace (must be unique in the file)",
                    },
                    "new_str": {
                        "type": "string",
                        "description": "Replacement text",
                    },
                },
                "required": ["path", "old_str", "new_str"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "multi_edit",
            "description": (
                "Apply several exact-string replacements to one file in a single call. "
                "Each edit's old_str must match the file content exactly (including "
                "whitespace and indentation). Edits are applied in order and the file "
                "is only written if ALL edits succeed; on the first failure the file "
                "is left untouched and an error describing the failed edit is returned."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "edits": {
                        "type": "array",
                        "description": "List of edits to apply, in order",
                        "items": {
                            "type": "object",
                            "properties": {
                                "old_str": {
                                    "type": "string",
                                    "description": "Exact text to replace",
                                },
                                "new_str": {
                                    "type": "string",
                                    "description": "Replacement text",
                                },
                            },
                            "required": ["old_str", "new_str"],
                        },
                    },
                },
                "required": ["path", "edits"],
            },
        },
    },
]


# 2. Implement the tool functions locally
def _require(args: dict, *names: str) -> None:
    """Raise a clear error if a required argument is missing or not a string."""
    for name in names:
        if name not in args:
            raise ValueError(f"missing required argument '{name}'")
        if not isinstance(args[name], str):
            raise TypeError(f"argument '{name}' must be a string")


def _read_text_file(path: str) -> str:
    """Read a file as UTF-8 text with clear errors for common problems."""
    if os.path.isdir(path):
        raise ValueError(f"'{path}' is a directory, not a file")
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        raise ValueError(f"file not found: '{path}'") from None
    except IsADirectoryError:
        raise ValueError(f"'{path}' is a directory, not a file") from None
    except UnicodeDecodeError:
        raise ValueError(f"file '{path}' is not valid UTF-8 text") from None
    except PermissionError:
        raise ValueError(f"permission denied reading '{path}'") from None


def _to_int(value, name: str) -> int:
    """Coerce a model-provided value to a positive int, or fail clearly."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"argument '{name}' must be an integer")
    try:
        result = int(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"argument '{name}' must be an integer, got: {value!r}"
        ) from None
    if result < 1:
        raise ValueError(f"argument '{name}' must be >= 1, got: {result}")
    return result


def _tool_run_shell(args: dict) -> str:
    _require(args, "command")
    res = subprocess.run(
        args["command"],
        check=False,
        shell=True,
        capture_output=True,
        text=True,
        timeout=240,
    )
    return f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def _tool_write_file(args: dict) -> str:
    _require(args, "path", "content")
    with open(args["path"], "w", encoding="utf-8") as f:
        f.write(args["content"])
    return f"Successfully wrote to {args['path']}"


def _tool_read_file(args: dict) -> str:
    _require(args, "path")
    path = args["path"]
    content = _read_text_file(path)

    start_line = args.get("start_line")
    end_line = args.get("end_line")
    if start_line is None and end_line is None:
        return content

    lines = content.splitlines(keepends=True)
    total = len(lines)
    if total == 0:
        return f"Error: file '{path}' is empty"

    start = 1 if start_line is None else _to_int(start_line, "start_line")
    end = total if end_line is None else _to_int(end_line, "end_line")

    if start > total:
        raise ValueError(
            f"start_line {start} is beyond the end of '{path}' ({total} lines)"
        )
    if end < start:
        raise ValueError(f"end_line {end} must not be smaller than start_line {start}")
    end = min(end, total)

    selected = "".join(lines[start - 1 : end])
    return f"File '{path}', lines {start}-{end} of {total}:\n{selected}"


def _replace_unique(content: str, old_str: str, new_str: str, context: str) -> str:
    """Replace old_str in content, requiring it to occur exactly once."""
    if old_str == "":
        raise ValueError(f"{context}: 'old_str' must not be empty")
    count = content.count(old_str)
    if count == 0:
        raise ValueError(
            f"{context}: 'old_str' was not found in the file. Make sure it matches "
            "the file content exactly, including whitespace and indentation "
            "(read the file first if you are unsure)."
        )
    if count > 1:
        raise ValueError(
            f"{context}: 'old_str' occurs {count} times, so the replacement is "
            "ambiguous. Include more surrounding context so it is unique."
        )
    return content.replace(old_str, new_str, 1)


def _tool_edit_file(args: dict) -> str:
    _require(args, "path", "old_str", "new_str")
    path = args["path"]
    content = _read_text_file(path)
    new_content = _replace_unique(
        content, args["old_str"], args["new_str"], f"edit_file('{path}')"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(new_content)
    return f"Successfully edited {path}"


def _tool_multi_edit(args: dict) -> str:
    _require(args, "path")
    path = args["path"]
    if "edits" not in args:
        raise ValueError("missing required argument 'edits'")
    edits = args["edits"]
    if not isinstance(edits, list) or not edits:
        raise ValueError("argument 'edits' must be a non-empty list of edits")
    for i, edit in enumerate(edits):
        if not isinstance(edit, dict):
            raise TypeError(
                f"edit #{i + 1} must be an object with 'old_str' and 'new_str'"
            )
        _require(edit, "old_str", "new_str")

    content = _read_text_file(path)
    # Apply all edits in memory first; write only if every edit succeeds.
    for i, edit in enumerate(edits):
        content = _replace_unique(
            content,
            edit["old_str"],
            edit["new_str"],
            f"multi_edit('{path}', edit #{i + 1})",
        )
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Successfully applied {len(edits)} edit(s) to {path}"


_TOOL_FUNCTIONS = {
    "run_shell": _tool_run_shell,
    "write_file": _tool_write_file,
    "read_file": _tool_read_file,
    "edit_file": _tool_edit_file,
    "multi_edit": _tool_multi_edit,
}


def execute_tool(name: str, args: dict) -> str:
    try:
        func = _TOOL_FUNCTIONS.get(name)
        if func is None:
            known = ", ".join(_TOOL_FUNCTIONS)
            return f"Error: unknown tool '{name}'. Known tools: {known}"
        if not isinstance(args, dict):
            return f"Error: arguments for '{name}' must be an object"
        return func(args)
    except Exception as e:  # noqa: BLE001 - tool failures are reported back to the model
        return f"Error executing {name}: {e!s}"


# 3. The Agent Loop
def run_agent(client, model, task: str):
    messages = [
        {
            "role": "system",
            "content": "You are an autonomous coding agent. Use the provided tools to write, test, and debug code until the user's task is fully verified.",
        },
        {"role": "user", "content": task},
    ]
    step = 0
    while True:
        step += 1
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
            try:
                func_args = json.loads(tool_call.function.arguments)
            except json.JSONDecodeError:
                func_args = {}
                result = (
                    f"Error: arguments for '{func_name}' are not valid JSON: "
                    f"{tool_call.function.arguments!r}"
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    }
                )
                continue
            print(f"[Step {step}] Calling {func_name}({func_args})")

            result = execute_tool(func_name, func_args)

            # Feed the tool output back into the conversation history
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                }
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="coding_harness", description="Minimal coding agent harness."
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:9931/v1",
        help="Base URL of the OpenAI-compatible proxy (default: %(default)s)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name to use. If not given, the first model provided by the proxy is used.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    client = OpenAI(
        base_url=args.base_url,
        api_key="ignored-locally",
    )

    model = args.model
    if model is None:
        models = client.models.list()
        if not models.data:
            print(
                f"Error: no models provided by proxy at {args.base_url}",
                file=sys.stderr,
            )
            sys.exit(1)
        model = models.data[0].id
        print(f"No model given, using first model provided by proxy: {model}")

    tool_names = [tool["function"]["name"] for tool in tools]
    prompt = f"You are {model}, an expert senior software engineer.\n"
    prompt += "Your goal is to provide accurate, production-ready code and concise technical guidance.\n"
    prompt += f"Current directory: {os.getcwd()}\n"
    prompt += f"You can use the following tools: {', '.join(tool_names)}\n"
    prompt += "Read AGENTS.md if it exists.\n"
    prompt += "Implement TASK.md if it exists.\n"
    print(prompt)
    run_agent(client, model, prompt)


if __name__ == "__main__":
    main()
