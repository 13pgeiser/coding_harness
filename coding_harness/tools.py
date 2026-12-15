"""Tools available to the agent and their local implementations."""

import subprocess
from dataclasses import dataclass
from typing import Any

from coding_harness.tokens import cap_tool_output

# Lines of context shown around each edit of edit_file/multi_edit in the
# human-friendly diff; "..." replaces the parts further away.
EDIT_CONTEXT_LINES = 3


@dataclass
class ToolExecution:
    """The outcome of a single tool call.

    ``result`` is the text fed back to the model; ``stdout``/``stderr``
    carry the raw streams of ``run_shell`` (``None`` for other tools) so
    the terminal UI can render them with colors.
    """

    result: str
    stdout: str | None = None
    stderr: str | None = None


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
            "name": "edit_file",
            "description": (
                "Replace an exact text block in a file with new text. The old_text "
                "must match the file content exactly (including whitespace) and must "
                "appear exactly once."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "old_text": {
                        "type": "string",
                        "description": "The exact text to replace (must be unique in the file)",
                    },
                    "new_text": {
                        "type": "string",
                        "description": "The text to replace old_text with",
                    },
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "multi_edit",
            "description": (
                "Apply multiple edits to a single file in one call. Each edit "
                "replaces an exact text block; every old_text must appear exactly "
                "once. All edits are validated before any is applied, so the file "
                "is only modified if all edits succeed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "edits": {
                        "type": "array",
                        "description": "The edits to apply, in order",
                        "items": {
                            "type": "object",
                            "properties": {
                                "old_text": {
                                    "type": "string",
                                    "description": "The exact text to replace (must be unique in the file)",
                                },
                                "new_text": {
                                    "type": "string",
                                    "description": "The text to replace old_text with",
                                },
                            },
                            "required": ["old_text", "new_text"],
                        },
                    },
                },
                "required": ["path", "edits"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read the contents of a file. Optionally restrict the output to a "
                "range of lines (1-based, inclusive)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "start_line": {
                        "type": "integer",
                        "description": "First line to read (1-based, inclusive). Defaults to the first line.",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "Last line to read (1-based, inclusive). Defaults to the last line.",
                    },
                },
                "required": ["path"],
            },
        },
    },
]


# 2. Implement the tool functions locally
def _edit_text(content: str, old_text: str, new_text: str, context: str) -> str:
    """Replace old_text with new_text exactly once, or raise ValueError."""
    count = content.count(old_text)
    if count == 0:
        raise ValueError(
            f"{context}: old_text not found in file. "
            "Read the file first and use its exact content, including whitespace."
        )
    if count > 1:
        raise ValueError(
            f"{context}: old_text matches {count} locations in the file; "
            "it must be unique. Include more surrounding context to disambiguate."
        )
    return content.replace(old_text, new_text, 1)


def _format_diff(content: str, old_text: str, new_text: str, label: str = "") -> str:
    """Render one replacement as a human-friendly snippet.

    Shows up to ``EDIT_CONTEXT_LINES`` surrounding lines from ``content``
    as context, marks the replaced block with ``-`` lines and the
    replacement with ``+`` lines; ``...`` stands for skipped context.
    """
    pos = content.find(old_text)
    if pos < 0:  # should not happen; the edit itself already succeeded
        return label
    lines = content.splitlines()
    start = content.count("\n", 0, pos)
    end = start + old_text.count("\n")  # index of the last replaced line
    parts: list[str] = []
    if label:
        parts.append(label)
    parts.append("--- replaced ---")
    if start > EDIT_CONTEXT_LINES:
        parts.append("  ...")
    parts.extend(
        f"  {line}" for line in lines[max(0, start - EDIT_CONTEXT_LINES) : start]
    )
    parts.extend(f"- {line}" for line in lines[start : end + 1])
    parts.extend(f"+ {line}" for line in new_text.splitlines())
    after = lines[end + 1 :]
    parts.extend(f"  {line}" for line in after[:EDIT_CONTEXT_LINES])
    if len(after) > EDIT_CONTEXT_LINES:
        parts.append("  ...")
    parts.append("---")
    return "\n".join(parts)


def _handle_edit_file(args: dict) -> str:
    path = args["path"]
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    updated = _edit_text(
        content, args["old_text"], args["new_text"], f"edit_file on {path}"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(updated)
    return (
        f"Successfully edited {path}:\n"
        f"{_format_diff(content, args['old_text'], args['new_text'])}"
    )


def _handle_multi_edit(args: dict) -> str:
    path = args["path"]
    edits = args["edits"]
    if not edits:
        raise ValueError("multi_edit requires at least one edit.")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    # Validate and apply all edits in memory first; only write if every edit works.
    diffs = []
    for i, edit in enumerate(edits):
        new_content = _edit_text(
            content,
            edit["old_text"],
            edit["new_text"],
            f"multi_edit edit #{i + 1} on {path}",
        )
        diffs.append(
            _format_diff(content, edit["old_text"], edit["new_text"], f"edit #{i + 1}:")
        )
        content = new_content
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Successfully applied {len(edits)} edit(s) to {path}:\n" + "\n".join(diffs)


def _handle_read_file(args: dict) -> str:
    with open(args["path"], "r", encoding="utf-8") as f:
        lines = f.readlines()
    start = args.get("start_line")
    end = args.get("end_line")
    if start is None and end is None:
        return "".join(lines)
    total = len(lines)
    first = 1 if start is None else int(start)
    last = total if end is None else int(end)
    if first < 1:
        raise ValueError(f"start_line must be >= 1, got {first}.")
    if last < first:
        raise ValueError(f"end_line ({last}) must be >= start_line ({first}).")
    selected = lines[first - 1 : last]
    # Label each returned line with its number so ranges are easy to reference.
    return "".join(f"{first + i}: {line}" for i, line in enumerate(selected))


def execute_tool(name: str, args: dict) -> ToolExecution:
    """Run one tool and return its outcome.

    The ``result`` (the text fed back to the model) is always capped to
    ``TOOL_OUTPUT_MAX_TOKEN`` tokens; ``stdout``/``stderr`` keep the raw
    streams for the terminal UI, which applies its own line cap.
    """
    try:
        if name == "run_shell":
            res = subprocess.run(
                args["command"],
                check=False,
                shell=True,
                capture_output=True,
                text=True,
                timeout=240,
            )
            result = f"STDOUT:\n{res.stdout}STDERR:\n{res.stderr}"
            return ToolExecution(
                result=cap_tool_output(result),
                stdout=res.stdout,
                stderr=res.stderr,
            )
        elif name == "write_file":
            with open(args["path"], "w", encoding="utf-8") as f:
                f.write(args["content"])
            return ToolExecution(result=f"Successfully wrote to {args['path']}")
        elif name == "edit_file":
            return ToolExecution(result=cap_tool_output(_handle_edit_file(args)))
        elif name == "multi_edit":
            return ToolExecution(result=cap_tool_output(_handle_multi_edit(args)))
        elif name == "read_file":
            return ToolExecution(result=cap_tool_output(_handle_read_file(args)))
        return ToolExecution(result=f"Unknown tool: {name}")
    except Exception as e:  # noqa: BLE001 - report any tool failure to the model
        return ToolExecution(result=cap_tool_output(f"Error executing {name}: {e!s}"))
