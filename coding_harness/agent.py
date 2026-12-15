"""The agent loop with a rich terminal UI."""

import hashlib
import json
import time

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.status import Status
from rich.text import Text

from coding_harness.tools import ToolExecution, execute_tool, tools

console = Console()

# Tool output is capped to this many lines; any further lines are hidden
# and a message reports how many were hidden. ``None`` or ``0`` means the
# output is shown in full.
MAX_TOOL_LINES = 30

# Wall-clock timeout for a single step (model request plus its tool
# executions). ``None`` or ``0`` disables the timeout entirely.
DEFAULT_STEP_TIMEOUT = 1800.0

# Number of recent requests kept for duplicate detection: a model request
# identical to any of the last ones means the agent is stuck in a loop.
RECENT_REQUEST_WINDOW = 5


class StepTimeout(Exception):
    """Raised when a single step exceeds its wall-clock timeout."""


def _truncate_lines(text: str) -> str:
    """Cut ``text`` down to at most MAX_TOOL_LINES lines.

    The last visible line is replaced by a note reporting how many lines
    were hidden. ``None`` or ``0`` for MAX_TOOL_LINES disables truncation.
    """
    if not MAX_TOOL_LINES:
        return text
    lines = text.splitlines()
    if len(lines) <= MAX_TOOL_LINES:
        return text
    hidden = len(lines) - MAX_TOOL_LINES
    visible = "\n".join(lines[:MAX_TOOL_LINES])
    return f"{visible}\n... ({hidden} more lines hidden)"


def resolve_context_limit(client, model):
    """Find the model's maximum context length via the proxy's OpenAI API.

    The proxy reports a ``max_model_len`` field for each model; returns
    ``None`` when it cannot be determined.
    """
    try:
        for m in client.models.list().data:
            if m.id == model:
                extra = m.model_extra or {}
                limit = extra.get("max_model_len")
                if limit:
                    return int(limit)
    except Exception as e:  # noqa: BLE001 - any proxy failure just hides the limit
        console.print(f"Could not read context limit from proxy ({e}).")
    return None


def step_header(model, prompt_tokens, context_limit, time_left=None):
    """Render the `[Step]` line with model, context usage and time left."""
    header = Text()
    header.append("[Step]", style="bold cyan")
    header.append(f" model={model}", style="dim")
    if time_left is not None:
        header.append(
            f" timeout={time_left:.0f}s left",
            style="dim",
        )
    if prompt_tokens is not None:
        if context_limit is not None:
            header.append(
                f" context={prompt_tokens:,}/{context_limit:,} tokens"
                f" ({prompt_tokens / context_limit:.1%})",
                style="bold yellow",
            )
        else:
            header.append(f" context={prompt_tokens:,} tokens", style="bold yellow")
    return header


def render_reasoning(reasoning: str) -> Panel:
    """The orange box that shows the model's live reasoning."""
    return Panel(
        Text(reasoning, style="orange1", end=""),
        title="[orange1]Reasoning[/orange1]",
        border_style="orange1",
        title_align="left",
    )


def render_tool_call(name: str, args: dict, execution: ToolExecution) -> Panel:
    """Boxed view of one tool call.

    stdout is shown in green and stderr in red; the result is capped to
    MAX_TOOL_LINES lines (all lines when MAX_TOOL_LINES is None or 0).
    """
    title = Text.assemble(
        (f"{name}(", "bold"), (json.dumps(args), "dim"), (")", "bold")
    )
    body = Text()
    lines = []
    if execution.stdout:
        lines.extend((line, "green") for line in execution.stdout.splitlines())
    if execution.stderr:
        lines.extend((line, "red") for line in execution.stderr.splitlines())
    hidden = 0
    if MAX_TOOL_LINES and len(lines) > MAX_TOOL_LINES:
        hidden = len(lines) - MAX_TOOL_LINES
        lines = lines[:MAX_TOOL_LINES]
    for i, (line, style) in enumerate(lines):
        if i:
            body.append("\n")
        body.append(line or " ", style=style)
    if hidden:
        body.append(
            f"\n… {hidden} more line(s) hidden (output capped at {MAX_TOOL_LINES} lines)",
            style="dim italic",
        )
    if not lines and not hidden:
        body.append(
            _truncate_lines(execution.result or "(no output)"),
            style="dim",
        )
    return Panel(body, title=title, title_align="left", border_style="white")


def render_waiting(model: str) -> Status:
    """The spinner shown while waiting for the model's response."""
    return Status(
        Text(f"Waiting for model {model}…", style="cyan"),
        console=console,
        spinner="dots",
        spinner_style="cyan",
    )


def _stream_completion(client, model, messages):
    """Stream one completion from the model.

    A spinner is shown while waiting for the model to answer; the
    reasoning is displayed live in an orange box as it flows (replacing
    the spinner). Returns ``(content, tool_calls, usage)`` where
    ``tool_calls`` is a list of dicts with ``id``, ``name`` and
    ``arguments`` keys.
    """
    content_parts = []
    reasoning_parts = []
    tool_calls: dict = {}
    usage = None
    spinner = render_waiting(model)
    spinner.start()
    live = None
    try:
        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
            stream=True,
            stream_options={"include_usage": True},
        )
        for chunk in stream:
            if chunk.usage is not None:
                usage = chunk.usage
                continue
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            reasoning = getattr(delta, "reasoning_content", None)
            if reasoning:
                reasoning_parts.append(reasoning)
                if live is None:
                    spinner.stop()
                    live = Live(
                        render_reasoning(""),
                        console=console,
                        refresh_per_second=20,
                    )
                    live.start()
                else:
                    live.update(render_reasoning("".join(reasoning_parts)))
            if delta.content:
                content_parts.append(delta.content)
            for tc in delta.tool_calls or []:
                entry = tool_calls.setdefault(
                    tc.index, {"id": "", "name": "", "arguments": ""}
                )
                if tc.id:
                    entry["id"] = tc.id
                if tc.function:
                    if tc.function.name:
                        entry["name"] = tc.function.name
                    if tc.function.arguments:
                        entry["arguments"] += tc.function.arguments
    finally:
        spinner.stop()
    if live is not None:
        live.stop()
        if not console.is_terminal:
            # When piping, the live display does not stay on screen, so
            # print the final reasoning box explicitly (on a real terminal
            # the live frame remains after stop, so avoid a duplicate).
            console.print(render_reasoning("".join(reasoning_parts)))
    return (
        "".join(content_parts),
        list(tool_calls.values()),
        usage,
    )


def request_fingerprint(messages) -> str:
    """A stable hash of the request payload for duplicate detection.

    The conversation history (without the trailing system/user context
    noise) is serialised deterministically and hashed, so two requests
    can be compared for exact equality.
    """
    payload = json.dumps(
        messages,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run_agent(
    client,
    model,
    task: str,
    step_timeout: float | None = DEFAULT_STEP_TIMEOUT,
):
    """Run the agent loop until the model replies without tool calls.

    There is no step limit; instead each step (one model request plus the
    tool executions it triggers) must finish within ``step_timeout``
    seconds, and requests that repeat one of the last ``RECENT_REQUEST_WINDOW``
    requests are refused so the agent cannot loop endlessly.
    """
    context_limit = resolve_context_limit(client, model)
    messages = [
        {
            "role": "system",
            "content": "You are an autonomous coding agent. Use the provided tools to write, test, and debug code until the user's task is fully verified.",
        },
        {"role": "user", "content": task},
    ]
    prompt_tokens = None
    recent_fingerprints: list[str] = []

    while True:
        step_start = time.monotonic()

        def _remaining(_start=step_start) -> float | None:
            """Seconds left for this step; None means no timeout."""
            if not step_timeout or step_timeout <= 0:
                return None
            return max(0.0, step_timeout - (time.monotonic() - _start))

        fingerprint = request_fingerprint(messages)
        if fingerprint in recent_fingerprints:
            console.print(
                Panel(
                    "[bold red]Refused:[/bold red] this request is identical to one "
                    f"of the last {RECENT_REQUEST_WINDOW} requests. The agent appears "
                    "to be stuck in a loop, so the operation was refused to avoid "
                    "endless repetition.",
                    title="Duplicate request",
                    border_style="red",
                )
            )
            return

        console.print(step_header(model, prompt_tokens, context_limit, _remaining()))
        content, tool_calls, usage = _stream_completion(client, model, messages)
        if usage is not None:
            prompt_tokens = usage.prompt_tokens

        if content:
            console.print(Panel(content, title="Response", border_style="magenta"))

        assistant_msg = {"role": "assistant", "content": content or None}
        if tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {"name": tc["name"], "arguments": tc["arguments"]},
                }
                for tc in tool_calls
            ]
        messages.append(assistant_msg)

        # Remember this request (the state it was sent from) for duplicate
        # detection, keeping only the most recent window of them.
        recent_fingerprints.append(fingerprint)
        del recent_fingerprints[:-RECENT_REQUEST_WINDOW]

        # If the model didn't call a tool, it's finished and replying to the user
        if not tool_calls:
            console.print("[bold green][Done][/bold green]")
            return

        remaining = _remaining()
        if remaining is not None and remaining <= 0:
            console.print(
                f"[bold red][Stopped][/bold red]: Step timed out "
                f"after {step_timeout:g}s."
            )
            return

        # Execute every tool the model requested
        for tc in tool_calls:
            remaining = _remaining()
            if remaining is not None and remaining <= 0:
                console.print(
                    f"[bold red][Stopped][/bold red]: Step timed out "
                    f"after {step_timeout:g}s."
                )
                return
            func_args = json.loads(tc["arguments"] or "{}")
            execution = execute_tool(tc["name"], func_args)
            console.print(render_tool_call(tc["name"], func_args, execution))
            # Feed the tool output back into the conversation history
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": execution.result,
                }
            )


def resolve_model(client, model):
    """If no model was given, use the first model the proxy can provide."""
    if model is not None:
        return model
    try:
        models = client.models.list()
        if models.data:
            return models.data[0].id
    except Exception as e:  # noqa: BLE001 - any proxy failure should fall back
        console.print(
            f"Could not list models from proxy ({e}); falling back to 'local'."
        )
    return "local"
