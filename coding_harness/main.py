import argparse
import json
import os
import subprocess
import sys
from typing import Any

from openai import OpenAI

from coding_harness import ui
from coding_harness.ui import ToolOutput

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


def _tool_run_shell(args: dict) -> ToolOutput:
    _require(args, "command")
    res = subprocess.run(
        args["command"],
        check=False,
        shell=True,
        capture_output=True,
        text=True,
        timeout=240,
    )
    return ToolOutput(
        content=f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
        display=ui.shell_panel(res.stdout, res.stderr),
    )


def _tool_write_file(args: dict) -> ToolOutput:
    _require(args, "path", "content")
    with open(args["path"], "w", encoding="utf-8") as f:
        f.write(args["content"])
    message = f"Successfully wrote to {args['path']}"
    return ToolOutput(content=message, display=ui.tool_panel(message, "write_file"))


def _tool_read_file(args: dict) -> ToolOutput:
    _require(args, "path")
    path = args["path"]
    content = _read_text_file(path)

    start_line = args.get("start_line")
    end_line = args.get("end_line")
    if start_line is None and end_line is None:
        return ToolOutput(
            content=content,
            display=ui.tool_panel(content, f"read_file: {path}"),
        )

    lines = content.splitlines(keepends=True)
    total = len(lines)
    if total == 0:
        message = f"Error: file '{path}' is empty"
        return ToolOutput(
            content=message, display=ui.error_panel(message, f"read_file: {path}")
        )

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
    return ToolOutput(
        content=f"File '{path}', lines {start}-{end} of {total}:\n{selected}",
        display=ui.tool_panel(selected, f"read_file: {path}"),
    )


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


def _tool_edit_file(args: dict) -> ToolOutput:
    _require(args, "path", "old_str", "new_str")
    path = args["path"]
    content = _read_text_file(path)
    new_content = _replace_unique(
        content, args["old_str"], args["new_str"], f"edit_file('{path}')"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(new_content)
    return ToolOutput(
        content=f"Successfully edited {path}",
        display=ui.render_diff(content, new_content, f"edit_file: {path}"),
    )


def _tool_multi_edit(args: dict) -> ToolOutput:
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

    old_content = _read_text_file(path)
    content = old_content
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
    return ToolOutput(
        content=f"Successfully applied {len(edits)} edit(s) to {path}",
        display=ui.render_diff(old_content, content, f"multi_edit: {path}"),
    )


_TOOL_FUNCTIONS = {
    "run_shell": _tool_run_shell,
    "write_file": _tool_write_file,
    "read_file": _tool_read_file,
    "edit_file": _tool_edit_file,
    "multi_edit": _tool_multi_edit,
}


def execute_tool(name: str, args: dict) -> ToolOutput:
    try:
        func = _TOOL_FUNCTIONS.get(name)
        if func is None:
            known = ", ".join(_TOOL_FUNCTIONS)
            return ToolOutput(
                content=f"Error: unknown tool '{name}'. Known tools: {known}"
            )
        if not isinstance(args, dict):
            return ToolOutput(
                content=f"Error: arguments for '{name}' must be an object"
            )
        return func(args)
    except Exception as e:  # noqa: BLE001 - tool failures are reported back to the model
        return ToolOutput(content=f"Error executing {name}: {e!s}")


# 3. Streaming and tool execution
def _stream_completion(client, model: str, messages: list):
    """Stream one completion, rendering reasoning and the reply live.

    Returns ``(content, tool_calls, prompt_tokens)`` where ``tool_calls`` is
    a list of assembled assistant tool-call dicts.
    """
    reasoning = ""
    content = ""
    tool_calls: dict[int, dict] = {}
    prompt_tokens = None

    spinner = ui.ElapsedSpinner("Waiting for model")
    spinner.start()
    reasoning_live = ui.LiveUpdate(ui.reasoning_panel)
    content_live: ui.LiveUpdate | None = None

    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=tools,
        stream=True,
        stream_options={"include_usage": True},
    )
    try:
        for chunk in stream:
            if chunk.usage is not None:
                prompt_tokens = chunk.usage.prompt_tokens
            for choice in chunk.choices or []:
                delta = choice.delta
                reasoning_delta = getattr(delta, "reasoning_content", None) or getattr(
                    delta, "reasoning", None
                )
                if reasoning_delta:
                    spinner.stop()
                    reasoning += reasoning_delta
                    reasoning_live.update(reasoning)
                if delta.content:
                    spinner.stop()
                    reasoning_live.stop()
                    if content_live is None:
                        content_live = ui.LiveUpdate(
                            lambda text: ui.message_panel(text)
                        )
                    content += delta.content
                    content_live.update(content)
                for fragment in delta.tool_calls or []:
                    spinner.stop()
                    entry = tool_calls.setdefault(
                        fragment.index,
                        {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if fragment.id:
                        entry["id"] = fragment.id
                    function = fragment.function
                    if function is not None:
                        if function.name:
                            entry["function"]["name"] += function.name
                        if function.arguments:
                            entry["function"]["arguments"] += function.arguments
    finally:
        spinner.stop()
        reasoning_live.stop()
        if content_live is not None:
            content_live.stop()

    assembled = [tool_calls[i] for i in sorted(tool_calls)]
    return content or None, assembled, prompt_tokens


def _run_tool_call(tool_call: dict, messages: list) -> None:
    """Execute one assistant tool call and feed the result back into messages."""
    name = tool_call["function"]["name"]
    arguments = tool_call["function"]["arguments"]
    ui.CONSOLE.print(f"{name}({arguments})", markup=False)
    try:
        func_args = json.loads(arguments)
    except json.JSONDecodeError:
        output = ToolOutput(
            content=(f"Error: arguments for '{name}' are not valid JSON: {arguments!r}")
        )
    else:
        with ui.ElapsedSpinner(f"Waiting for {name}"):
            output = execute_tool(name, func_args)

    if output.display is not None:
        ui.CONSOLE.print(output.display)
    else:
        ui.CONSOLE.print(ui.error_panel(output.content, name))

    messages.append(
        {"role": "tool", "tool_call_id": tool_call["id"], "content": output.content}
    )


# 4. The agent loop
def run_agent(client, model, messages: list, max_context: int | None = None) -> None:
    """Run the agent until the model stops calling tools.

    ``messages`` is the conversation history (in place); it is extended with
    the assistant and tool messages so it can be reused for follow-ups.
    """
    step = 0
    context_tokens: int | None = None
    while True:
        step += 1
        title = f"Step {step}"
        if context_tokens is not None and max_context:
            title += (
                f" | context {context_tokens:,} / {max_context:,}"
                f" ({context_tokens / max_context:.1%})"
            )
        ui.CONSOLE.print(f"[bold cyan]{title}[/bold cyan]")

        content, tool_calls, prompt_tokens = _stream_completion(client, model, messages)
        if prompt_tokens is not None:
            context_tokens = prompt_tokens
        messages.append(
            {"role": "assistant", "content": content, "tool_calls": tool_calls or None}
        )

        # If the model didn't call a tool, it's finished and replying to the user
        if not tool_calls:
            ui.CONSOLE.print("[bold green]Done.[/bold green]")
            return

        # Execute every tool the model requested
        for tool_call in tool_calls:
            _run_tool_call(tool_call, messages)


def is_docker() -> bool:
    """Detect whether we are running inside a Docker (or OCI) container."""
    if os.path.exists("/.dockerenv"):
        return True
    try:
        with open("/proc/self/cgroup", "r", encoding="utf-8") as f:
            data = f.read()
    except OSError:
        return False
    return any(marker in data for marker in ("docker", "containerd", "kubepods"))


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
    parser.add_argument(
        "--prompt",
        default=None,
        help="Initial prompt for the agent. If not given, the agent asks for "
        "it interactively (when stdin is a terminal).",
    )
    parser.add_argument(
        "--exit",
        action="store_true",
        help="Exit when the model has finished the task instead of asking "
        "for a follow-up prompt.",
    )
    return parser.parse_args()


def _ask_multiline(prompt: str) -> str:
    """Read a (multi-line) prompt from stdin; an empty line ends the input."""
    lines: list[str] = []
    while True:
        try:
            line = input(prompt if not lines else "... ")
        except EOFError:
            break
        if not line:
            break
        lines.append(line)
    return "\n".join(lines)


def _ask_prompt() -> str:
    """Get the initial prompt: --prompt, interactive input, or TASK.md."""
    if sys.stdin.isatty():
        return _ask_multiline("prompt (empty line to finish):")
    data = sys.stdin.read()
    if data.strip():
        return data
    return "Implement TASK.md\n" if os.path.exists("TASK.md") else ""


def main() -> None:
    args = parse_args()

    client = OpenAI(
        base_url=args.base_url,
        api_key="ignored-locally",
    )

    models = client.models.list()
    max_context = None
    if args.model is None:
        if not models.data:
            print(
                f"Error: no models provided by proxy at {args.base_url}",
                file=sys.stderr,
            )
            sys.exit(1)
        model = models.data[0].id
        max_context = getattr(models.data[0], "max_model_len", None)
        print(f"No model given, using first model provided by proxy: {model}")
    else:
        model = args.model
        for entry in models.data:
            if entry.id == model:
                max_context = getattr(entry, "max_model_len", None)
                break

    tool_names = [tool["function"]["name"] for tool in tools]
    prompt = f"You are {model}, an expert senior software engineer.\n"
    prompt += "Your goal is to provide accurate, production-ready code and concise technical guidance.\n"
    prompt += f"Current directory: {os.getcwd()}\n"
    prompt += f"You can use the following tools: {', '.join(tool_names)}\n"
    prompt += "Read AGENTS.md if it exists.\n"
    if os.path.exists("TASK.md"):
        prompt += "Implement TASK.md\n"

    extra = args.prompt if args.prompt is not None else _ask_prompt()
    if extra:
        prompt += extra + "\n"

    if not is_docker():
        ui.CONSOLE.print(ui.docker_banner())
    ui.CONSOLE.print(prompt)

    messages = [
        {
            "role": "system",
            "content": "You are an autonomous coding agent. Use the provided tools to write, test, and debug code until the user's task is fully verified.",
        },
        {"role": "user", "content": prompt},
    ]
    run_agent(client, model, messages, max_context)

    while not args.exit:
        try:
            command = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not command:
            continue
        if command.startswith("/"):
            if command == "/exit":
                break
            ui.CONSOLE.print(
                f"[red]Unknown command '{command}'. Type /exit to quit.[/red]"
            )
            continue
        messages.append({"role": "user", "content": command})
        run_agent(client, model, messages, max_context)


if __name__ == "__main__":
    main()
