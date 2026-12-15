"""Tools available to the agent and their local implementations."""

import os
import signal
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Any

from coding_harness.tokens import cap_tool_output

# Lines of context shown around each edit of edit_file/multi_edit in the
# human-friendly diff; "..." replaces the parts further away.
EDIT_CONTEXT_LINES = 3

# Wall-clock timeout (seconds) for a single run_shell command. On timeout
# the whole process tree started by the command is killed (SIGKILL to the
# command's process group), so no process is left dangling in the
# background.
SHELL_TIMEOUT = 240.0

# read_file reads at most this many characters of a file; huge files are
# truncated (tool output is capped to TOOL_OUTPUT_MAX_TOKEN anyway, so
# reading more would only waste memory).
MAX_FILE_READ_CHARS = 4_000_000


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
def _kill_process_tree(proc: subprocess.Popen) -> None:
    """Best-effort: kill the entire process tree started by ``proc``.

    ``run_shell`` starts the command in its own process group, so a
    single SIGKILL to the group takes the shell, its children and any
    grandchildren with it, leaving no dangling process behind. On
    platforms without process groups a plain terminate is issued.
    """
    try:
        if hasattr(os, "killpg"):
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                # The group is already gone (the command finished on its
                # own in the meantime): nothing to kill.
                pass
        else:  # pragma: no cover - Windows has no process groups
            proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except Exception:  # noqa: BLE001, S110 - the child is already gone
            pass  # a dead child cannot be killed; that is fine


def _run_shell(command: str) -> ToolExecution:
    """Run one shell command, killing the whole process tree on timeout.

    The command runs in its own process group (its own session), with
    stdout and stderr redirected to separate temporary files. On timeout
    the *entire* process group is SIGKILLed and every process is reaped
    with ``wait()``, so a timed-out command can never leave a dangling
    process behind. If the temporary files cannot be created, the command
    still runs (with pipes and the classic timeout semantics).
    """
    try:
        # The temp files are opened here (not in a ``with`` block) on
        # purpose: they must stay open for the lifetime of the child
        # process and are closed explicitly in the ``finally`` below.
        tmp_out = tempfile.TemporaryFile()  # noqa: SIM115
        tmp_err = tempfile.TemporaryFile()  # noqa: SIM115
    except OSError:
        tmp_out = tmp_err = None  # type: ignore[assignment]
    if tmp_out is None or tmp_err is None:
        proc = subprocess.Popen(
            command,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    else:
        try:
            proc = subprocess.Popen(
                command,
                shell=True,
                stdout=tmp_out,
                stderr=tmp_err,
                # The command (and everything it spawns) gets its own
                # process group so the whole tree can be killed at once.
                start_new_session=True,
            )
        except Exception:
            if tmp_out is not None:
                tmp_out.close()
            if tmp_err is not None:
                tmp_err.close()
            raise
    timed_out = False
    try:
        try:
            proc.wait(timeout=SHELL_TIMEOUT)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_process_tree(proc)
            proc.wait()
        if tmp_out is not None and tmp_err is not None:
            tmp_out.seek(0)
            tmp_err.seek(0)
            stdout = tmp_out.read().decode("utf-8", errors="replace")
            stderr = tmp_err.read().decode("utf-8", errors="replace")
        else:
            # Pipes (the fallback path) yield bytes; decode defensively.
            out, err = proc.communicate()
            stdout = (
                out.decode("utf-8", "replace")
                if isinstance(out, bytes)
                else (out or "")
            )
            stderr = (
                err.decode("utf-8", "replace")
                if isinstance(err, bytes)
                else (err or "")
            )
        code = proc.returncode
    finally:
        if tmp_out is not None:
            tmp_out.close()
        if tmp_err is not None:
            tmp_err.close()
    exit_note = f"\nexit code: {code}" if code not in (0, None) else ""
    if timed_out:
        note = (
            f"\nCommand timed out after {SHELL_TIMEOUT:g}s; the whole "
            "process tree was killed."
        )
        stderr = f"{stderr}{note}\n"
        result = (
            f"STDOUT:\n{stdout}STDERR:\n{stderr}"
            f"{exit_note}\nThe command timed out after {SHELL_TIMEOUT:g}s "
            "and was killed (all its child processes too)."
        )
        return ToolExecution(
            result=cap_tool_output(result), stdout=stdout, stderr=stderr
        )
    result = f"STDOUT:\n{stdout}STDERR:\n{stderr}{exit_note}"
    return ToolExecution(result=cap_tool_output(result), stdout=stdout, stderr=stderr)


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
    Never raises: an unsatisfiable request degrades to the label instead
    of crashing the agent.
    """
    if not isinstance(old_text, str) or not isinstance(new_text, str):
        # Non-string values cannot be located or rendered; report that
        # clearly instead of crashing.
        return label or "--- replaced (non-string edit text) ---"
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


def _validate_text(value: Any, what: str) -> str:
    """Ensure ``value`` is a string, or raise a clear error."""
    if not isinstance(value, str):
        raise ValueError(  # noqa: TRY004 - the message is fed back to the model
            f"{what} must be a string, got {type(value).__name__}."
        )
    return value


def _atomic_write(path: str, content: str) -> None:
    """Write ``content`` to ``path`` atomically.

    The new content is written to a temporary file in the same directory
    and then moved over the target, so an interrupted write can never
    leave a half-written file behind.
    """
    directory = os.path.dirname(os.path.abspath(path))
    # The context manager deliberately does NOT delete the file on exit
    # (delete=False): os.replace() moves it onto the target afterwards,
    # and a failure path unlinks it explicitly.
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=directory,
        prefix=".coding_harness_tmp_",
        delete=False,
    ) as tmp:
        tmp_name = tmp.name
        try:
            tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            os.unlink(tmp_name)
            raise
    os.replace(tmp_name, path)


def _handle_edit_file(args: dict) -> str:
    path = _validate_text(args["path"], "path")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    updated = _edit_text(
        content, args["old_text"], args["new_text"], f"edit_file on {path}"
    )
    _atomic_write(path, updated)
    return (
        f"Successfully edited {path}:\n"
        f"{_format_diff(content, args['old_text'], args['new_text'])}"
    )


def _handle_multi_edit(args: dict) -> str:
    path = _validate_text(args["path"], "path")
    edits = args["edits"]
    if not isinstance(edits, list):
        raise ValueError(  # noqa: TRY004 - the message is fed back to the model
            f"edits must be a list, got {type(edits).__name__}."
        )
    if not edits:
        raise ValueError("multi_edit requires at least one edit.")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    # Validate and apply all edits in memory first; only write if every edit works.
    diffs = []
    for i, edit in enumerate(edits):
        if not isinstance(edit, dict):
            raise ValueError(  # noqa: TRY004 - fed back to the model
                f"multi_edit edit #{i + 1} must be an object."
            )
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
    _atomic_write(path, content)
    return f"Successfully applied {len(edits)} edit(s) to {path}:\n" + "\n".join(diffs)


def _handle_read_file(args: dict) -> str:
    with open(args["path"], "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    truncated = False
    if len("".join(lines)) > MAX_FILE_READ_CHARS:
        # Keep only as many whole lines as fit into the character budget.
        budget = 0
        keep = 0
        for i, line in enumerate(lines):
            budget += len(line)
            if budget > MAX_FILE_READ_CHARS:
                keep = i
                break
            keep = i + 1
        lines = lines[:keep]
        truncated = True
    start = args.get("start_line")
    end = args.get("end_line")
    if start is None and end is None:
        text = "".join(lines)
        if truncated:
            text += (
                f"\n... (file truncated to the first {len(lines)} lines, "
                f"over {MAX_FILE_READ_CHARS} characters; use start_line/end_line)"
            )
        return text
    total = len(lines)
    try:
        first = 1 if start is None else int(start)
        last = total if end is None else int(end)
    except (TypeError, ValueError):
        raise ValueError(
            f"start_line and end_line must be integers, got {start!r} and {end!r}."
        ) from None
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
            return _run_shell(_validate_text(args.get("command"), "command"))
        elif name == "write_file":
            path = _validate_text(args.get("path"), "path")
            _atomic_write(path, _validate_text(args.get("content"), "content"))
            return ToolExecution(result=f"Successfully wrote to {path}")
        elif name == "edit_file":
            return ToolExecution(result=cap_tool_output(_handle_edit_file(args)))
        elif name == "multi_edit":
            return ToolExecution(result=cap_tool_output(_handle_multi_edit(args)))
        elif name == "read_file":
            return ToolExecution(result=cap_tool_output(_handle_read_file(args)))
        return ToolExecution(result=f"Unknown tool: {name}")
    except Exception as e:  # noqa: BLE001 - report any tool failure to the model
        return ToolExecution(result=cap_tool_output(f"Error executing {name}: {e!s}"))
