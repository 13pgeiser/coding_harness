"""The agent loop with a rich terminal UI."""

import hashlib
import json
import time

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.status import Status
from rich.text import Text

from coding_harness.tokens import messages_token_estimate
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

# Server-side compaction is triggered once the prompt reaches this
# fraction of the context limit (0 disables it).
COMPACT_THRESHOLD_FRACTION = 0.8

# Fallback context limit (tokens) used when neither ``--max-context-length``
# nor the proxy's ``max_model_len`` gives a value; server-side compaction
# only runs when a limit is known.
DEFAULT_CONTEXT_LIMIT = 131_072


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


def resolve_context_limit(client, model, max_context_length=None):
    """Find the effective maximum context length in tokens.

    The proxy reports a ``max_model_len`` field for each model; ``None``
    is returned when it cannot be determined. ``max_context_length``
    (e.g. from ``--max-context-length``) can override the value, but the
    effective limit is always ``min(provided value, model's value)`` when
    the model reports one.
    """
    model_limit = None
    try:
        for m in client.models.list().data:
            if m.id == model:
                extra = m.model_extra or {}
                limit = extra.get("max_model_len")
                if limit:
                    model_limit = int(limit)
    except Exception as e:  # noqa: BLE001 - any proxy failure just hides the limit
        console.print(f"Could not read context limit from proxy ({e}).")
    if max_context_length and max_context_length > 0:
        if model_limit is None:
            return int(max_context_length)
        return min(int(max_context_length), model_limit)
    return model_limit


def compact_threshold(context_limit) -> int | None:
    """The token threshold that triggers server-side compaction.

    ``COMPACT_THRESHOLD_FRACTION`` of the effective context limit; the
    Responses API requires a minimum of 1000 tokens. ``None`` (unknown
    context limit) disables server-side compaction.
    """
    if not context_limit:
        return None
    return max(1000, int(context_limit * COMPACT_THRESHOLD_FRACTION))


def prune_before_compaction(history):
    """Drop all history items before the most recent compaction item.

    Server-side compaction replaces everything up to and including the
    ``compaction`` item, which carries the encrypted compacted state.
    Returns the tail of ``history`` starting at that item, or ``history``
    unchanged when it contains no compaction item.
    """
    for i in range(len(history) - 1, -1, -1):
        item = history[i]
        item_type = (
            item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
        )
        if item_type == "compaction":
            return history[i:]
    return history


def _item_type(item) -> str | None:
    """The ``type`` of a history item (dict or object), if any."""
    if isinstance(item, dict):
        return item.get("type")
    return getattr(item, "type", None)


def to_responses_items(messages) -> list:
    """Convert a chat message list to Responses API input items.

    Tool results become ``function_call_output`` items keyed by their
    tool-call id; assistant messages carry their ``function_call`` items
    so that the outputs can be matched to them.
    """
    items: list = []
    for message in messages:
        # Compaction items (chat dicts or Responses API objects) pass
        # through unchanged; they carry the compacted state.
        item_type = _item_type(message)
        if item_type == "compaction":
            items.append(message)
            continue
        role = message.get("role")
        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message.get("tool_call_id"),
                    "output": message.get("content") or "",
                }
            )
            continue
        content = message.get("content")
        input_message: dict = {"role": role, "content": content or ""}
        tool_calls = message.get("tool_calls")
        if tool_calls:
            input_message["tool_calls"] = [
                {
                    "type": "function_call",
                    "call_id": tc["id"],
                    "name": tc["function"]["name"],
                    "arguments": tc["function"]["arguments"],
                }
                for tc in tool_calls
            ]
        items.append(input_message)
    return items


def build_responses_input(messages) -> list:
    """The input sent for server-side compaction requests.

    Converts the chat history to Responses API items and prunes it to
    the most recent compaction item (if any), so only the compacted
    state plus what came after it is sent.
    """
    return prune_before_compaction(to_responses_items(messages))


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


def _server_compaction(client, model, messages, threshold):
    """Run one server-side compaction pass via the Responses API.

    Sends the (pruned) conversation with ``context_management`` enabled;
    when the server returns a ``compaction`` item it is appended to the
    chat history and the history is pruned to it, replacing everything
    before it. Any proxy failure is reported and leaves the history
    untouched. Returns ``True`` when a compaction item was produced.
    """
    try:
        response = client.responses.create(
            model=model,
            input=build_responses_input(messages),
            store=False,
            context_management=[
                {"type": "compaction", "compact_threshold": threshold},
            ],
        )
    except Exception as e:  # noqa: BLE001 - a failed compaction is not fatal
        console.print(f"[bold yellow]Server-side compaction failed:[/bold yellow] {e}")
        return False
    output_items = list(getattr(response, "output", None) or [])
    if any(_item_type(item) == "compaction" for item in output_items):
        messages.extend(output_items)
        tail = prune_before_compaction(messages)
        dropped = len(messages) - len(tail)
        messages[:] = tail
        console.print(
            Panel(
                f"Server-side compaction replaced the first {dropped} history "
                "item(s) with a compacted state item.",
                title="[bold yellow]Compacted[/bold yellow]",
                border_style="yellow",
            )
        )
        return True
    console.print(
        "[dim]Server-side compaction did not produce a compaction item; "
        "the proxy may not support it, so continuing without compaction.[/dim]"
    )
    return False


def _local_compaction(client, model, messages, keep_last=4):
    """Fallback compaction for proxies without Responses compaction.

    Summarises the oldest part of the conversation with a plain chat
    completion and replaces that part with the summary (the system
    message is always kept). Returns ``True`` when a summary was
    produced. Any failure leaves the history untouched.
    """
    if len(messages) <= keep_last + 2:
        return False
    head = messages[:-keep_last]
    # Never summarise away the system message.
    if head and head[0].get("role") == "system":
        head = head[1:]
    if not head:
        return False
    transcript = json.dumps(
        [{"role": m.get("role"), "content": m.get("content")} for m in head],
        ensure_ascii=False,
    )
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You compress conversation history for a coding agent. "
                        "Summarise the transcript concisely but completely: keep "
                        "all facts, decisions, file names, code snippets and "
                        "open tasks needed to continue the work. Answer with the "
                        "summary only."
                    ),
                },
                {"role": "user", "content": transcript},
            ],
        )
    except Exception as e:  # noqa: BLE001 - a failed compaction is not fatal
        console.print(f"[bold yellow]Local compaction failed:[/bold yellow] {e}")
        return False
    summary = (completion.choices[0].message.content or "").strip()
    if not summary:
        return False
    system = messages[:1] if messages[0].get("role") == "system" else []
    messages[:] = (
        system
        + [
            {
                "role": "user",
                "content": "[Compacted conversation summary]\n" + summary,
            }
        ]
        + messages[-keep_last:]
    )
    console.print(
        Panel(
            "The oldest part of the conversation was replaced with a summary "
            "(the proxy does not support server-side compaction).",
            title="[bold yellow]Compacted[/bold yellow]",
            border_style="yellow",
        )
    )
    return True


def maybe_compact(client, model, messages, context_limit, prompt_tokens):
    """Compact the conversation when it grows past the threshold.

    Uses server-side compaction (the Responses API with
    ``context_management``) once the context usage reaches
    ``compact_threshold(context_limit)``; falls back to a local
    summary-based compaction when the proxy does not support the
    Responses API. ``prompt_tokens`` is the reported usage of the last
    request (tiktoken is used as an estimate when it is unavailable).
    Returns ``True`` when the history was compacted.
    """
    threshold = compact_threshold(context_limit)
    if threshold is None:
        return False
    usage = prompt_tokens
    if usage is None:
        usage = messages_token_estimate(messages)
    if usage < threshold:
        return False
    if hasattr(client, "responses"):
        return _server_compaction(client, model, messages, threshold)
    return _local_compaction(client, model, messages)


def _handle_command(command: str, client, model, messages, context_limit) -> bool:
    """Handle a user command; returns False to keep running, True to quit."""
    if command in ("/quit", "/exit"):
        console.print("[bold green][Done][/bold green]")
        return True
    if command == "/compact":
        if maybe_compact(client, model, messages, context_limit, None):
            console.print("[bold green]Conversation compacted.[/bold green]")
        else:
            console.print(
                "[yellow]Nothing to compact[/yellow] (the conversation is below "
                "the compaction threshold or compaction is not available)."
            )
        return False
    if not command:
        # An empty line carries no command (e.g. the user just pressed
        # Enter); ignore it silently.
        return False
    console.print(f"Unknown command: {command} (try /compact or /quit)")
    return False


def _poll_user_command(client, model, messages, context_limit, stdin, interactive):
    """Handle one line of user input between steps.

    Returns ``True`` to end the run, ``False`` to continue, or ``"message"``
    when the user typed a follow-up instruction that was appended to the
    conversation (interactive mode only).
    """
    if not interactive:
        # Non-interactive runs never wait for the user; a provided stdin
        # is only drained so that stray commands do not block.
        if stdin is None or stdin.closed:
            return False
        line = stdin.readline()
        if not line:
            return False
        return _handle_command(line.strip(), client, model, messages, context_limit)
    # Interactive mode: prompt for input and wait for the user.
    if stdin is None or stdin.closed:
        console.print("[bold green][Done][/bold green]")
        return True
    console.print("[bold cyan]You:[/bold cyan] ", end="")
    line = stdin.readline()
    if not line:
        console.print("[bold green][Done][/bold green]")
        return True
    command = line.strip()
    if not command:
        # Just an empty line; ask again.
        return False
    if command.startswith("/"):
        return _handle_command(command, client, model, messages, context_limit)
    # Free text is a follow-up instruction for the agent.
    messages.append({"role": "user", "content": command})
    return "message"


def run_agent(
    client,
    model,
    task: str,
    step_timeout: float | None = DEFAULT_STEP_TIMEOUT,
    max_context_length: int | None = None,
    stdin=None,
    interactive: bool = False,
):
    """Run the agent loop until the model replies without tool calls.

    There is no step limit; instead each step (one model request plus the
    tool executions it triggers) must finish within ``step_timeout``
    seconds, and requests that repeat one of the last ``RECENT_REQUEST_WINDOW``
    requests are refused so the agent cannot loop endlessly.

    When the context usage reaches ``compact_threshold`` of the effective
    context limit (``min(max_context_length, proxy's max_model_len)``),
    the conversation is compacted (server-side via the Responses API,
    falling back to a local summary).

    In interactive mode the loop waits for user input between steps:
    ``/compact`` compacts the conversation, ``/quit`` and ``/exit`` end
    the run (EOF does too), and any other line is treated as a follow-up
    instruction appended to the conversation. Non-interactive runs never
    wait for the user: they finish as soon as the model replies without
    tool calls.
    """
    context_limit = resolve_context_limit(client, model, max_context_length)
    messages = [
        {
            "role": "system",
            "content": "You are an autonomous coding agent. Use the provided tools to write, test, and debug code until the user's task is fully verified.",
        },
    ]
    if task:
        messages.append({"role": "user", "content": task})
    prompt_tokens = None
    recent_fingerprints: list[str] = []
    # Whether the user should be prompted for input before the next step.
    # In interactive mode this starts true when there is no task to run,
    # so the session begins by asking what to do.
    awaiting_input = interactive and not task

    while True:
        # In interactive mode, wait for user input between steps; in
        # non-interactive runs never block on the user.
        if interactive and awaiting_input:
            poll = _poll_user_command(
                client, model, messages, context_limit, stdin, interactive=True
            )
            if poll is True:
                return
            if poll is not False:
                # A follow-up message was appended; run the next step.
                awaiting_input = False
            else:
                # /compact was handled (or an empty line was entered);
                # ask the user again.
                continue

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

        # If the model didn't call a tool, this turn is finished. Non-
        # interactive runs end here; interactive ones wait for the user.
        if not tool_calls:
            console.print("[bold green][Done][/bold green]")
            if interactive:
                awaiting_input = True
                continue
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

        # Compact the conversation when the context grows too large.
        maybe_compact(client, model, messages, context_limit, prompt_tokens)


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
