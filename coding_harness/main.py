import argparse
import json
import os
import signal
import subprocess
import sys
import time
from typing import Any

import openai
from openai import OpenAI

from coding_harness import guard as guard_module
from coding_harness import ui
from coding_harness.atomic import write_atomic
from coding_harness.compaction import (
    Compactor,
    SessionLog,
    estimate_tokens,
    replay_messages,
)
from coding_harness.tokens import count_tokens as _count_tokens
from coding_harness.tokens import get_encoder
from coding_harness.ui import ToolOutput

# Timeout for a single run_shell command (seconds).
SHELL_TIMEOUT = 240
# Maximum number of tokens of tool output fed back to the model.
MAX_TOOL_TOKEN = 16384
# Retry settings for transient model request failures.
MAX_RETRY = 2
RETRY_DELAY = 5.0
# Connection/read timeout (seconds) for the OpenAI client itself: a wedged
# proxy must not hang the run indefinitely (the streaming loop enforces
# the much shorter per-step deadline on top of it).
CLIENT_TIMEOUT = 60.0
# Name of the session file the conversation exchanges are logged to.
SESSION_FILE = ".coding_harness_session.jsonl"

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
    """Run a shell command in its own process group.

    On timeout the whole process group is SIGKILLed, so no dangling child
    processes are left behind. Partial output written before the timeout is
    still reported; non-zero exit codes are included in the result.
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
        stdout, stderr = proc.communicate()
        stderr = (stderr or "") + f"Command timed out after {SHELL_TIMEOUT}s."
    content = f"STDOUT:\n{stdout or ''}\nSTDERR:\n{stderr or ''}"
    if proc.returncode != 0:
        content += f"\nExit code: {proc.returncode}"
    return ToolOutput(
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


def _tool_write_file(args: dict) -> ToolOutput:
    _require(args, "path", "content")
    _write_atomic(args["path"], args["content"])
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
    _write_atomic(path, new_content)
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
    _write_atomic(path, content)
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


def _cap_content(content: str) -> str:
    """Limit tool output fed back to the model to MAX_TOOL_TOKEN tokens.

    The tail is kept (the most recent output matters most).
    """
    if MAX_TOOL_TOKEN <= 0:
        return content
    if _count_tokens(content) <= MAX_TOOL_TOKEN:
        return content
    encoder = get_encoder()
    if encoder is None:
        kept = max(0, len(content) - MAX_TOOL_TOKEN * 4)
    else:
        ids = encoder.encode(content)
        kept = "".join(encoder.decode(ids[-MAX_TOOL_TOKEN:]))
    return f"[... output truncated to {MAX_TOOL_TOKEN} tokens ...]\n{kept}"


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
        output = func(args)
    except Exception as e:  # noqa: BLE001 - tool failures are reported back to the model
        return ToolOutput(content=f"Error executing {name}: {e!s}")
    output.content = _cap_content(output.content)
    return output


# 3. Streaming and tool execution
def _iter_completion_stream(client, model: str, messages: list, tools_list=None):
    """Open the completion stream, retrying transient failures."""
    for attempt in range(MAX_RETRY + 1):
        try:
            return client.chat.completions.create(
                model=model,
                messages=messages,
                tools=tools_list if tools_list is not None else tools,
                stream=True,
                stream_options={"include_usage": True},
            )
        except Exception:
            if attempt >= MAX_RETRY:
                raise
            time.sleep(RETRY_DELAY)


def _stream_completion(
    client, model: str, messages: list, deadline: float | None = None, tools_list=None
):
    """Stream one completion, rendering reasoning and the reply live.

    Returns ``(content, tool_calls, prompt_tokens)`` where ``tool_calls`` is
    a list of assembled assistant tool-call dicts. If ``deadline`` (a
    ``time.monotonic()`` value) passes while streaming, the step is
    cancelled with a ``TimeoutError``.
    """
    reasoning = ""
    content = ""
    tool_calls: dict[int, dict] = {}
    prompt_tokens = None

    spinner = ui.ElapsedSpinner("Waiting for model")
    spinner.start()
    reasoning_live = ui.LiveUpdate(ui.reasoning_panel)
    content_live: ui.LiveUpdate | None = None

    stream = _iter_completion_stream(client, model, messages, tools_list)
    try:
        for chunk in stream:
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError("step timeout exceeded")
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


def _run_tool_call(
    tool_call: dict,
    messages: list,
    deadline: float | None = None,
    loop_guard: guard_module.LoopGuard | None = None,
    session_log: SessionLog | None = None,
) -> guard_module.LoopAction | None:
    """Execute one assistant tool call and feed the result back into messages.

    ``deadline`` is the ``time.monotonic()`` value at which the step is
    cancelled; if it has already passed, the tool is not started at all.
    The elapsed duration of the step is reported back to the model.

    ``loop_guard`` (the referee) checks the call for loops *before*
    execution: when a loop is detected, the call is blocked and the tool
    message carries the intervention instead of the tool result. The
    detected LoopAction is returned (None when the tool ran normally).
    """
    name = tool_call["function"]["name"]
    arguments = tool_call["function"]["arguments"]
    ui.CONSOLE.print(f"{name}({arguments})", markup=False)
    start = time.monotonic()
    if deadline is not None and start > deadline:
        message = {
            "role": "tool",
            "tool_call_id": tool_call["id"],
            "content": (
                f"Error: {name} was not executed: the step timeout was exceeded."
            ),
        }
        messages.append(message)
        if session_log is not None:
            session_log.log_message(message)
        return None
    action: guard_module.LoopAction | None = None
    try:
        func_args = json.loads(arguments)
    except json.JSONDecodeError:
        output = ToolOutput(
            content=(f"Error: arguments for '{name}' are not valid JSON: {arguments!r}")
        )
    else:
        state = _tool_call_state(name, arguments)
        action = (
            loop_guard.check(name, arguments, state) if loop_guard is not None else None
        )
        if action is not None:
            output = ToolOutput(
                content=(
                    f"Error: {name} was blocked by the harness because a loop "
                    f"was detected ({action.kind}).\n{action.message}"
                ),
                display=ui.error_panel(
                    action.message, f"loop detected ({action.kind})"
                ),
            )
        else:
            with ui.ElapsedSpinner(f"Waiting for {name}"):
                try:
                    output = execute_tool(name, func_args)
                except Exception as e:  # noqa: BLE001 - e.g. a tool-internal timeout
                    output = ToolOutput(content=f"Error executing {name}: {e!s}")
            if loop_guard is not None:
                # The raw tool output (without the step duration) is what
                # the detectors compare; durations must not mask loops.
                loop_guard.record_result(name, arguments, output.content, state)
    duration = time.monotonic() - start
    output.content += f"\nStep duration: {duration:.1f}s"

    if output.display is not None:
        ui.CONSOLE.print(output.display)
    else:
        ui.CONSOLE.print(ui.error_panel(output.content, name))

    messages.append(
        {"role": "tool", "tool_call_id": tool_call["id"], "content": output.content}
    )
    if session_log is not None:
        session_log.log_message(messages[-1])
    return action


def _show_summary(summary: str) -> None:
    """Display the complete compaction checkpoint in a rich box."""
    ui.CONSOLE.print(ui.compaction_panel(summary))


# 4. The agent loop
def run_agent(
    client,
    model,
    messages: list,
    max_context: int | None = None,
    step_timeout: float = 1800.0,
    loop_guard: guard_module.LoopGuard | None = None,
    compactor: Compactor | None = None,
) -> None:
    """Run the agent until the model stops calling tools.

    ``messages`` is the conversation history (in place); it is extended with
    the assistant and tool messages so it can be reused for follow-ups.
    Any step that takes longer than ``step_timeout`` seconds is cancelled.

    ``loop_guard`` (the referee) watches the tool calls for loops and
    repetitions; when one is detected, an intervention message is injected,
    stale tool outputs may be pruned and the file-modifying tools are
    temporarily disabled to force a reflection.

    ``compactor`` performs client-side context compaction: before every
    model request the history is measured against the token budget and
    compacted (heavy tool outputs pruned, older turns summarized) when it
    is about to exceed the context window.
    """
    step = 0
    context_tokens: int | None = None
    if compactor is None and max_context:
        # A budget without an explicit compactor: measure and compact with
        # a default one (no session log).
        compactor = Compactor(client, model, max_context)
    tools_list = tools
    if loop_guard is not None and loop_guard.reflection_required():
        # The reflection lock engaged: the model must reply with text only.
        tools_list = guard_module.tools_parameter(tools, loop_guard)
        messages.append({"role": "user", "content": guard_module.loop_tools_note()})
    while True:
        step_start = time.monotonic()
        deadline = step_start + step_timeout
        step += 1

        # Client-side compaction: keep the history within the budget before
        # the request goes out. The proxy's prompt_tokens of the previous
        # response is the best estimate (the last message is not yet
        # encoded by the proxy, so it is excluded); on the first request -
        # and after a compaction, which resets it - the local tiktoken
        # estimate of the whole history is used, so the context counter
        # and the compaction check are always up to date.
        estimate = context_tokens
        if estimate is None and max_context:
            # No proxy value yet: the local estimate of the whole history
            # feeds both the context counter and the compaction check.
            estimate = estimate_tokens(messages)
        if (
            compactor is not None
            and len(messages) > 1
            and compactor.compact(messages, estimate, on_summary=_show_summary)
        ):
            # We restart "fresh": the loop-detection windows are cleared.
            if loop_guard is not None:
                loop_guard.reset()
            # The compacted history can be measured locally right away.
            estimate = estimate_tokens(messages)
        context_tokens = estimate

        title = f"Step {step}"
        if context_tokens is not None and max_context:
            title += (
                f" | context {context_tokens:,} / {max_context:,}"
                f" ({context_tokens / max_context:.1%})"
            )
        ui.CONSOLE.print(f"[bold cyan]{title}[/bold cyan]")

        cancelled = False
        try:
            content, tool_calls, prompt_tokens = _stream_completion(
                client, model, messages, deadline, tools_list
            )
        except TimeoutError:
            cancelled = True
        except Exception as e:  # noqa: BLE001 - the request failed for good
            print(f"Error: model request failed after retries: {e}", file=sys.stderr)
            ui.CONSOLE.print(
                "[bold red]Model request failed; stopping the run.[/bold red]"
            )
            sys.exit(1)

        if not cancelled:
            if prompt_tokens is not None:
                context_tokens = prompt_tokens
            messages.append(
                {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": tool_calls or None,
                }
            )
            if compactor is not None and compactor.session_log is not None:
                compactor.session_log.log_message(messages[-1])

            # If the model didn't call a tool, it's finished and replying to the user
            if not tool_calls:
                if loop_guard is not None and loop_guard.reflection_required():
                    # The text-only reflection arrived: editing is allowed
                    # again from the next step on.
                    loop_guard.clear_reflection()
                ui.CONSOLE.print("[bold green]Done.[/bold green]")
                return

            # Execute every tool the model requested, until the step deadline
            actions: list[guard_module.LoopAction] = []
            for tool_call in tool_calls:
                if time.monotonic() > deadline:
                    cancelled = True
                    break
                action = _run_tool_call(
                    tool_call,
                    messages,
                    deadline,
                    loop_guard,
                    compactor.session_log if compactor else None,
                )
                if action is not None:
                    actions.append(action)
            if actions and not cancelled:
                if loop_guard is not None:
                    for action in actions:
                        loop_guard.note_intervention(action)
                _apply_loop_intervention(messages, actions)
            if time.monotonic() > deadline:
                cancelled = True

        if cancelled:
            duration = time.monotonic() - step_start
            message = (
                f"Step {step} exceeded the step timeout of "
                f"{step_timeout:.0f}s and was cancelled after {duration:.1f}s."
            )
            ui.CONSOLE.print(ui.error_panel(message, f"Step {step}"))
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Step {step} was cancelled because it exceeded the "
                        f"step timeout of {step_timeout:.0f}s. Continue the "
                        "task, e.g. with shorter steps."
                    ),
                }
            )
            # The step was cancelled; stop here instead of looping forever.
            return


def _apply_loop_intervention(
    messages: list, actions: list[guard_module.LoopAction]
) -> None:
    """Inject one intervention per detected loop into the conversation.

    Additionally, when any detector asks for pruning, stale tool outputs are
    replaced by placeholders so the model can focus on the original goal.
    """
    seen: set[tuple[str, str | None]] = set()
    prune = False
    for action in actions:
        if (action.kind, action.tool_name) in seen:
            continue
        seen.add((action.kind, action.tool_name))
        guard_module.inject_intervention(messages, action)
        prune = prune or action.prune
    if prune:
        guard_module.prune_context(messages)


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


def parse_positive_float(value: str) -> float:
    """Argparse type: a number strictly greater than zero."""
    result = float(value)
    if result <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive number, got: {value}")
    return result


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
    parser.add_argument(
        "--step-timeout",
        type=parse_positive_float,
        default=1800.0,
        help="Cancel any agent step that takes longer than this many "
        "seconds (default: %(default)s).",
    )
    parser.add_argument(
        "--max-context",
        type=int,
        default=None,
        help="Maximum context window in tokens for client-side "
        "compaction. The effective limit is min(given value, model "
        "value); helps testing the compaction algorithm with small "
        "local models.",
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


def session_path() -> str | None:
    """Path of the session log file, or None when the directory is unusable."""
    path = os.path.join(os.getcwd(), SESSION_FILE)
    directory = os.path.dirname(path)
    if not os.path.isdir(directory):
        return None
    return path


def repair_tool_responses(messages: list) -> None:
    """Fix an assistant tool call whose tool responses never got logged.

    When a run is aborted *during* tool execution, the session log ends
    with an assistant message carrying ``tool_calls`` whose ``tool``
    responses are missing; inference servers reject such a history. Every
    missing response is completed with an error message, so the replayed
    history is valid again.
    """
    responded: set = {
        m.get("tool_call_id")
        for m in messages
        if isinstance(m, dict) and m.get("role") == "tool"
    }
    for message in messages:
        if not (isinstance(message, dict) and message.get("role") == "assistant"):
            continue
        for call in message.get("tool_calls") or []:
            call_id = call.get("id")
            if call_id is None or call_id in responded:
                continue
            responded.add(call_id)
            name = (call.get("function") or {}).get("name", "the tool")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": (
                        f"Error: the result of {name} was never recorded: the "
                        "previous run was interrupted during tool execution. "
                        "Re-run the call if you still need its result."
                    ),
                }
            )


def confirm(message: str, default: bool) -> bool | None:
    """Ask a yes/no question; the answer of ``default`` ends an empty reply.

    ``None`` means "no usable stdin" (e.g. a closed pipe): the caller
    falls back to ``default`` without blocking on the question.
    """
    suffix = "[Y/n]" if default else "[y/N]"
    while True:
        try:
            answer = input(f"{message} {suffix} ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return default
        except (OSError, ValueError):
            # No usable stdin (a closed pipe): never block on the question.
            return None
        if not answer:
            # An empty reply takes the default.
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("Please answer 'y' or 'n'.")


def resume_session(
    path: str | None, default: bool, session_log: SessionLog | None = None
) -> list | None:
    """Ask whether to resume the session at ``path``; return its messages.

    None when there is no session file, the user declined, the file is
    unreadable or it holds no usable messages (a fresh session is started
    in all those cases). ``session_log`` (the log that loaded the file)
    is reset to the replayed history, so the replayed messages are not
    logged again and the session file never holds the conversation twice.
    """
    if path is None or not os.path.exists(path):
        return None
    answer = confirm("Resume previous session?", default)
    if answer is None:
        answer = default
    if not answer:
        return None
    try:
        messages = replay_messages(path)
    except OSError:
        messages = []
    if not messages:
        return None
    repair_tool_responses(messages)
    if session_log is not None:
        kept = [
            event
            for event in session_log.events()
            if event.get("type") == "message" and event.get("message") in messages
        ]
        session_log.truncate_from(len(kept))
    return messages


def main() -> None:
    args = parse_args()

    client = OpenAI(
        base_url=args.base_url,
        api_key="ignored-locally",
        timeout=CLIENT_TIMEOUT,
    )

    try:
        models = client.models.list()
    except (openai.APIConnectionError, openai.APIStatusError) as e:
        print(
            f"Error: cannot reach the model proxy at {args.base_url}: {e}",
            file=sys.stderr,
        )
        sys.exit(1)
    max_context = None
    loop_guard = guard_module.LoopGuard()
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

    # Client-side compaction: the effective limit is min(--max-context,
    # the model's max_model_len); --max-context mainly helps to test the
    # compaction algorithm with small local models.
    if args.max_context is not None:
        max_context = (
            min(args.max_context, max_context)
            if max_context is not None
            else args.max_context
        )

    # The conversation exchanges are logged to a session file in the
    # current directory (best effort: a failing log must never break a run).
    session_log: SessionLog | None = None
    path = session_path()
    if path is not None:
        try:
            session_log = SessionLog(path)
        except OSError:
            session_log = None

    # An existing session file: offer to resume it (the default is "yes"
    # for --exit, so a non-interactive TASK.md-style run never blocks).
    system_prompt = "You are an autonomous coding agent. Use the provided tools to write, test, and debug code until the user's task is fully verified."
    initial_messages: list | None = None
    task_md = os.path.exists("TASK.md")
    extra = ""
    if session_log is not None:
        initial_messages = resume_session(path, args.exit, session_log)
    if initial_messages is not None:
        messages = initial_messages
        ui.CONSOLE.print("[bold cyan]Resumed previous session.[/bold cyan]")
    else:
        tool_names = [tool["function"]["name"] for tool in tools]
        prompt = f"You are {model}, an expert senior software engineer.\n"
        prompt += "Your goal is to provide accurate, production-ready code and concise technical guidance.\n"
        prompt += f"Current directory: {os.getcwd()}\n"
        prompt += f"You can use the following tools: {', '.join(tool_names)}\n"
        prompt += f"Note: run_shell commands are executed with a timeout of {SHELL_TIMEOUT}s.\n"
        prompt += "Read AGENTS.md if it exists.\n"

        task_md_exists = os.path.exists("TASK.md")
        if task_md_exists and args.prompt is None:
            # No explicit prompt: run TASK.md right away, without interaction.
            prompt += "Implement TASK.md\n"
            extra = ""
        else:
            if task_md_exists:
                prompt += "Implement TASK.md\n"
            extra = args.prompt if args.prompt is not None else _ask_prompt()
            if extra:
                prompt += extra + "\n"

        if not is_docker():
            ui.CONSOLE.print(ui.docker_banner())
        ui.CONSOLE.print(prompt)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        if session_log is not None:
            session_log.log_message(messages[0])
            session_log.log_message(messages[1])
    compactor = Compactor(client, model, max_context, session_log=session_log)
    run_agent(
        client,
        model,
        messages,
        max_context,
        args.step_timeout,
        loop_guard,
        compactor,
    )

    # Follow-up prompts continue the same conversation (unless --exit).
    # The loop is entered when the run was interactive (TASK.md or a prompt
    # was used) or when a previous session was resumed.
    interactive = initial_messages is not None or bool(task_md or extra)
    while not args.exit and interactive:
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
        if compactor is not None and compactor.session_log is not None:
            compactor.session_log.log_message(messages[-1])
        run_agent(
            client,
            model,
            messages,
            max_context,
            step_timeout=args.step_timeout,
            loop_guard=loop_guard,
            compactor=compactor,
        )

    # A clean exit: the session file is removed (an interrupted run -
    # crash, Ctrl-C, SIGTERM - leaves it behind for the next start).
    if session_log is not None:
        session_log.delete()


if __name__ == "__main__":
    main()
