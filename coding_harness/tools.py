"""The agent's tool implementations and their JSON schemas.

Six tools can be offered to the model (see :data:`tools`): ``run_shell``,
``write_file``, ``read_file``, ``edit_file``, ``multi_edit`` and
``question``. The ``question`` tool is interactive-only: it is dropped
from the advertised list when the run is non-interactive (``--exit`` or
no tty), see :func:`advertised_tools`. Every tool maps its arguments to
a :class:`coding_harness.ui.ToolOutput`: ``content`` is fed back to the
model, ``display`` is the rich renderable shown to the human.
"""

import ctypes
import json
import os
import select
import signal
import subprocess
import sys
import threading
import time
from typing import Any

from coding_harness import guard as guard_module
from coding_harness import ui
from coding_harness.atomic import write_atomic
from coding_harness.tokens import cap_tokens

# Timeout for a single run_shell command (seconds).
SHELL_TIMEOUT = 240
# Upper bound for the pipe drain after the process group was killed (seconds).
# If a process escaped the group (setsid/daemon) and still holds the pipe,
# communicate() would block forever; this bounds that.
DRAIN_TIMEOUT = 5
# Maximum number of tokens of tool output fed back to the model.
MAX_TOOL_TOKEN = 16384

# The path parameter is shared by four of the five file tools.
_PATH_PARAM = {"type": "string", "description": "File path"}


def _fn(name: str, description: str, properties: dict, required: list) -> dict:
    """Build one OpenAI function-tool definition (shared JSON skeleton)."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


# 1. Define the tools the agent can use
tools: list[dict[str, Any]] = [
    _fn(
        "run_shell",
        "Execute a shell command (e.g., run python scripts, pytest, ls, git).",
        {"command": {"type": "string", "description": "The bash command to run"}},
        ["command"],
    ),
    _fn(
        "write_file",
        "Write or overwrite a file with given content.",
        {
            "path": _PATH_PARAM,
            "content": {"type": "string", "description": "Content to write"},
        },
        ["path", "content"],
    ),
    _fn(
        "read_file",
        "Read the contents of a file. Optionally read only a range of lines "
        "(1-based, inclusive) via start_line/end_line.",
        {
            "path": _PATH_PARAM,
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
        ["path"],
    ),
    _fn(
        "edit_file",
        "Replace an exact string in a file with a new string. The old_str must "
        "match the file content exactly (including whitespace and indentation) "
        "and must occur exactly once; otherwise the edit is refused. Prefer "
        "including enough surrounding context to make old_str unique.",
        {
            "path": _PATH_PARAM,
            "old_str": {
                "type": "string",
                "description": "Exact text to replace (must be unique in the file)",
            },
            "new_str": {"type": "string", "description": "Replacement text"},
        },
        ["path", "old_str", "new_str"],
    ),
    _fn(
        "multi_edit",
        "Apply several exact-string replacements to one file in a single call. "
        "Each edit's old_str must match the file content exactly (including "
        "whitespace and indentation). Edits are applied in order and the file "
        "is only written if ALL edits succeed; on the first failure the file "
        "is left untouched and an error describing the failed edit is returned.",
        {
            "path": _PATH_PARAM,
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
        ["path", "edits"],
    ),
    _fn(
        "question",
        "Ask the user a question and wait for the answer (interactive "
        "sessions only). Use it sparingly: ask about things the repository "
        "cannot answer - undocumented conventions, missing prerequisites, "
        "requirements decisions - and prefer one short batch of questions "
        "over several rounds.",
        {
            "question": {
                "type": "string",
                "description": "The question to ask the user",
            },
        },
        ["question"],
    ),
]

# The name of the interactive-only question tool.
QUESTION_TOOL = "question"


def interactive_available() -> bool:
    """Whether the session can interact with the user (stdin is a tty).

    The question tool is offered to the model only then: without a
    terminal (``--exit`` runs, piped stdin) there is nobody to answer,
    so the tool would deadlock the run.
    """
    try:
        return bool(sys.stdin.isatty())
    except (OSError, ValueError, AttributeError):
        return False


def advertised_tools(interactive: bool | None = None) -> list:
    """The tool list advertised to the model for this session.

    The interactive-only ``question`` tool is dropped when the session is
    non-interactive (``--exit`` or no tty - ``interactive`` may be passed
    explicitly, e.g. by the tests). The full :data:`tools` list is
    returned unchanged (same object) when every tool is advertised.
    """
    if interactive is None:
        interactive = interactive_available()
    if interactive and all(t["function"]["name"] in _TOOL_FUNCTIONS for t in tools):
        # Keep the original list object as long as every advertised tool
        # has a runtime handler (a caller-supplied list may omit one).
        return tools
    return [t for t in tools if t["function"]["name"] != QUESTION_TOOL]


def tool_names(tools_list: list | None = None) -> list[str]:
    """The names of the tools (in schema order)."""
    return [
        tool["function"]["name"]
        for tool in (tools if tools_list is None else tools_list)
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


def _tool_run_shell(args: dict) -> ui.ToolOutput:
    """Run a shell command in its own process group.

    On timeout the whole process group is SIGKILLed, so no dangling child
    processes are left behind. Partial output written before the timeout is
    still reported; non-zero exit codes are included in the result. The pipe
    drain after the kill is bounded (:data:`DRAIN_TIMEOUT`), because a
    process that escaped the group (``setsid``/daemonized) can keep the pipe
    open and would otherwise hang the timeout path forever.
    """
    _require(args, "command")
    proc = subprocess.Popen(
        args["command"],
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,  # own process group: nothing dangles behind
    )
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=SHELL_TIMEOUT)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_process_group(proc)
        try:
            stdout, stderr = proc.communicate(timeout=DRAIN_TIMEOUT)
        except subprocess.TimeoutExpired:
            # A process outside the group (setsid/daemon) still holds the
            # pipe open. Give up on the unread tail, detach and close the
            # pipes so the (already killed) command cannot linger, and
            # report what was read before.
            partial = _drain_after_kill(proc)
            stderr = (partial or "") + (
                f"Command timed out after {SHELL_TIMEOUT}s and a detached "
                "process kept the output pipe open; the unread output tail "
                "was discarded."
            )
            return _shell_output(proc, "", stderr, timed_out=True)
        stderr = (stderr or "") + f"Command timed out after {SHELL_TIMEOUT}s."
    return _shell_output(proc, stdout, stderr, timed_out=timed_out)


def _drain_after_kill(proc: subprocess.Popen) -> str:
    """Best-effort non-blocking read of the remaining pipe output.

    Only used when the killed command's pipes stay open (an escaped process
    holds them): read whatever is buffered without blocking, then detach
    the pipes so the harness never waits on them again.
    """
    chunks: list[str] = []
    for pipe in (proc.stdout, proc.stderr):
        if pipe is None:
            continue
        try:
            ready, _, _ = select.select([pipe], [], [], 0.1)
            if ready:
                chunks.append(pipe.read() or "")
        except (OSError, ValueError):
            pass
    for pipe in (proc.stdout, proc.stderr):
        if pipe is not None:
            try:
                pipe.close()
            except OSError:
                pass
    return "".join(chunks)


def _shell_output(
    proc: subprocess.Popen, stdout: str | None, stderr: str | None, *, timed_out: bool
) -> ui.ToolOutput:
    """Build the tool output of a finished (or timed-out) run_shell call."""
    content = f"STDOUT:\n{stdout or ''}\nSTDERR:\n{stderr or ''}"
    if proc.returncode != 0:
        content += f"\nExit code: {proc.returncode}"
    return ui.ToolOutput(
        content=content,
        display=ui.shell_panel(stdout or "", stderr or "", timed_out=timed_out),
    )


def _kill_process_group(proc: subprocess.Popen) -> None:
    """SIGKILL the whole process group led by ``proc``; reap the direct child."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    proc.wait()


def _write_atomic(path: str, content: str) -> None:
    """Write a file atomically (see :func:`coding_harness.atomic.write_atomic`)."""
    write_atomic(path, content)


def _tool_write_file(args: dict) -> ui.ToolOutput:
    _require(args, "path", "content")
    _write_atomic(args["path"], args["content"])
    message = f"Successfully wrote to {args['path']}"
    return ui.ToolOutput(content=message, display=ui.tool_panel(message, "write_file"))


def _tool_read_file(args: dict) -> ui.ToolOutput:
    _require(args, "path")
    path = args["path"]
    content = _read_text_file(path)

    start_line = args.get("start_line")
    end_line = args.get("end_line")
    if start_line is None and end_line is None:
        return ui.ToolOutput(
            content=content,
            display=ui.tool_panel(content, f"read_file: {path}"),
        )

    lines = content.splitlines(keepends=True)
    total = len(lines)
    if total == 0:
        message = f"Error: file '{path}' is empty"
        return ui.ToolOutput(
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
    return ui.ToolOutput(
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


def _tool_edit_file(args: dict) -> ui.ToolOutput:
    _require(args, "path", "old_str", "new_str")
    path = args["path"]
    content = _read_text_file(path)
    new_content = _replace_unique(
        content, args["old_str"], args["new_str"], f"edit_file('{path}')"
    )
    _write_atomic(path, new_content)
    return ui.ToolOutput(
        content=f"Successfully edited {path}",
        display=ui.render_diff(content, new_content, f"edit_file: {path}"),
    )


def _tool_multi_edit(args: dict) -> ui.ToolOutput:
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
    _write_atomic(path, content)
    return ui.ToolOutput(
        content=f"Successfully applied {len(edits)} edit(s) to {path}",
        display=ui.render_diff(old_content, content, f"multi_edit: {path}"),
    )


def _inject_keyboard_interrupt(thread_id: int) -> bool:
    """Raise ``KeyboardInterrupt`` into thread ``thread_id`` (best effort).

    Used to close a blocking prompt when no signal is available: an
    exception raised in another thread only kills that thread, so the
    injection goes through the CPython async-exception API instead. It
    fires at the next bytecode boundary of the target thread. Returns
    True when the exception was injected.
    """
    try:
        count = ctypes.pythonapi.PyThreadState_SetAsyncExc(
            ctypes.c_long(thread_id), ctypes.py_object(KeyboardInterrupt)
        )
    except (OSError, AttributeError):
        return False
    if count == 0:
        return False
    if count > 1:
        # Should not happen (one thread id), but undo the partial set.
        ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_long(thread_id), None)
    return True


def _raise_on_alarm(signum, frame):
    """The SIGALRM handler: close a blocking prompt like a Ctrl-C."""
    raise KeyboardInterrupt


def _read_answer_line(prompt: str, deadline: float | None = None) -> str:
    """Read one answer line, cancelled at ``deadline``.

    The deadline runs in the background: a SIGALRM timer (interrupting
    the blocking ``input()`` via EINTR) closes the prompt with a
    ``KeyboardInterrupt`` when it passes - the question then ends like an
    empty one. Where no signal is available (a non-main thread, Windows),
    a watchdog thread injects the ``KeyboardInterrupt`` into the reading
    thread instead (best effort: it fires at its next bytecode boundary).
    """
    if deadline is None:
        return input(prompt)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise KeyboardInterrupt
    try:
        old_handler = signal.signal(signal.SIGALRM, _raise_on_alarm)
    except (ValueError, OSError, AttributeError):
        old_handler = None  # not the main thread (or no SIGALRM): fall back
    if old_handler is not None:
        try:
            signal.setitimer(signal.ITIMER_REAL, remaining)
            return input(prompt)
        finally:
            # ITIMER_REAL is one-shot, so cancel-then-restore is safe even
            # if the alarm fired in between.
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)
    # Fallback: a watchdog thread injects the KeyboardInterrupt into the
    # reading thread when the deadline passes. The timer is cancelled as
    # soon as the read ends, so the join below never waits for nothing.
    stopped = threading.Event()
    fired = threading.Event()
    target = threading.get_ident()

    def _watch():
        if stopped.wait(timeout=remaining):
            return
        fired.set()
        _inject_keyboard_interrupt(target)

    watchdog = threading.Thread(target=_watch, daemon=True)
    watchdog.start()
    try:
        return input(prompt)
    finally:
        stopped.set()
        if not fired.is_set():
            # The read ended before the deadline: no injection to wait
            # for, the watchdog exits on its own.
            watchdog.join(timeout=0)
        else:
            watchdog.join(timeout=1.0)


def question_prompt() -> str:
    """The prompt shown when the model asks a question via the tool."""
    return "question (your answer goes to the model, empty line to finish): "


def _tool_question(
    args: dict, on_interrupt=None, deadline: float | None = None
) -> ui.ToolOutput:
    """Ask the user a question (interactive sessions only) and wait.

    The answer is read as multi-line free text: empty lines end the
    input. The question is shown in a violet box (like a model message)
    and the answer is fed back to the model verbatim. There is no
    spinner around the prompt on purpose: the caller runs the tool
    without one, so the terminal echoes the typing character by character
    (the caller disarms the interrupt listener around the prompt, putting
    the terminal back into cooked mode).

    ``on_interrupt`` is called before every ``input()`` read (the caller
    restores the terminal there). ``deadline`` (the ``time.monotonic()``
    value at which the step is cancelled) runs in the background: it
    closes the blocking prompt with a ``KeyboardInterrupt`` when it
    passes - the question ends like an empty one.
    """
    _require(args, "question")
    question = args["question"]
    ui.CONSOLE.print(ui.message_panel(question, title="question"))
    lines: list[str] = []
    prompt = question_prompt()
    while True:
        if on_interrupt is not None:
            on_interrupt()
        try:
            line = _read_answer_line(prompt, deadline)
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            break
        lines.append(line)
    answer = "\n".join(lines)
    if answer:
        ui.CONSOLE.print(ui.tool_panel(answer, "question: user answer"))
    return ui.ToolOutput(content=answer or "(the user did not answer)")


_TOOL_FUNCTIONS = {
    "run_shell": _tool_run_shell,
    "write_file": _tool_write_file,
    "read_file": _tool_read_file,
    "edit_file": _tool_edit_file,
    "multi_edit": _tool_multi_edit,
    QUESTION_TOOL: _tool_question,
}

# The question tool is the only one that reads user input: ``execute_tool``
# passes the interrupt hook to this handler only (the other handlers take
# the arguments alone). The set keeps the type checker happy about the
# mixed handler signatures.
_INPUT_TOOLS = frozenset({QUESTION_TOOL})


def _cap_content(content: str) -> str:
    """Limit tool output fed back to the model to MAX_TOOL_TOKEN tokens."""
    return cap_tokens(content, MAX_TOOL_TOKEN)


def execute_tool(
    name: str, args: dict, on_interrupt=None, deadline=None
) -> ui.ToolOutput:
    """Run one tool; the hooks reach the input-reading tools.

    ``on_interrupt`` (optional) is called before every ``input()`` read of
    a tool that asks the user something (currently only ``question``): the
    caller can disarm its terminal handling there, so the answer is typed
    in the terminal's normal (cooked) mode with echo. ``deadline``
    (optional, ``time.monotonic()``) is the caller's step deadline: it
    closes a blocking question prompt when it passes.
    """
    try:
        func = _TOOL_FUNCTIONS.get(name)
        if func is None:
            known = ", ".join(_TOOL_FUNCTIONS)
            return ui.ToolOutput(
                content=f"Error: unknown tool '{name}'. Known tools: {known}"
            )
        if not isinstance(args, dict):
            return ui.ToolOutput(
                content=f"Error: arguments for '{name}' must be an object"
            )
        if on_interrupt is not None or deadline is not None:
            if name in _INPUT_TOOLS:
                output = _tool_question(args, on_interrupt, deadline)
            else:
                output = func(args)
        else:
            output = func(args)
    except Exception as e:  # noqa: BLE001 - tool failures are reported back to the model
        return ui.ToolOutput(content=f"Error executing {name}: {e!s}")
    output.content = _cap_content(output.content)
    return output


def _tool_call_state(name: str, arguments: str) -> dict[str, str | None]:
    """Snapshot the hashes of files a tool call is about to touch.

    Only file-modifying tools are snapshotted (their arguments name the
    path); files that cannot be read yield None for that path.
    """
    if name not in guard_module.EDIT_TOOLS:
        return {}
    try:
        args = json.loads(arguments)
        path = args["path"]
        if not isinstance(path, str):
            return {}
    except (json.JSONDecodeError, ValueError, KeyError, TypeError):
        return {}
    return {path: guard_module.hash_file(path)}
