import argparse
import json
import os
import sys
import time

import openai
from openai import OpenAI

from coding_harness import guard as guard_module
from coding_harness import interrupt as interrupt_module
from coding_harness import prompt as prompt_module
from coding_harness import tools as tools_module
from coding_harness import ui
from coding_harness.compaction import (
    Compactor,
    SessionLog,
    estimate_tokens,
    repair_tool_responses,
    replay_messages,
)
from coding_harness.deadline import DeadlineExceeded, deadline_guard
from coding_harness.guard import LoopGuard
from coding_harness.guard import tools_parameter as guard_tools_parameter
from coding_harness.interrupt import (
    InterruptListener,
    InterruptRequest,
    ask_interruption,
    key_hint,
)
from coding_harness.prompt import (
    ACTION_CONTINUE_RUN,
    ACTION_EXIT,
    ACTION_TEXT,
    PromptSession,
)

# The /init command appends this prompt; the unified prompt handling
# (the command decoding and the prompts themselves) lives in
# coding_harness.prompt - the re-export keeps ``main.INIT_PROMPT``
# working for the tests and external readers.
INIT_PROMPT = prompt_module.INIT_PROMPT
from coding_harness.retry import retry_request as _retry_request
from coding_harness.tools import (
    SHELL_TIMEOUT,
    _tool_call_state,
    advertised_tools,
    tool_names,
    tools,
)
from coding_harness.ui import ToolOutput

# Connection/read timeout (seconds) for the OpenAI client itself: a wedged
# proxy must not hang the run indefinitely (the streaming loop enforces
# the much shorter per-step deadline on top of it).
CLIENT_TIMEOUT = 60.0
# Name of the session file the conversation exchanges are logged to.
SESSION_FILE = ".coding_harness_session.jsonl"
# Pause (seconds) after the "not inside a Docker container" warning banner,
# so the red warning is actually noticeable before the run starts.
DOCKER_WARNING_DELAY = 3.0
# Shown when a queued interrupt press stopped the run after its step.
# It is never displayed in the non-interactive mode (--exit): there is
# no user to give more context to.
STOPPED_MESSAGE = (
    "[yellow]Stopped after this step. "
    "Enter follow-up text, a /command or /continue to resume.[/yellow]"
)


# 3. Streaming and tool execution
def _open_stream(client, model: str, messages: list, tools_list):
    """Open the completion stream (one attempt; retried by the caller)."""
    return client.chat.completions.create(
        model=model,
        messages=messages,
        tools=tools_list,
        stream=True,
        stream_options={"include_usage": True},
    )


def _iter_completion_stream(client, model: str, messages: list, tools_list=None):
    """Open the completion stream, retrying transient failures.

    ``tools_list`` defaults to the full :data:`~coding_harness.tools.tools`
    list; :func:`run_agent` passes the session's advertised tools (the
    interactive-only question tool is dropped for non-interactive runs).
    """
    return _retry_request(
        lambda: _open_stream(client, model, messages, tools_list or tools)
    )


def _stream_completion(
    client,
    model: str,
    messages: list,
    deadline: float | None = None,
    tools_list=None,
    interrupt: InterruptRequest | None = None,
    on_interrupt=None,
):
    """Stream one completion, rendering reasoning and the reply live.

    Returns ``(content, tool_calls, prompt_tokens)`` where ``tool_calls``
    is a list of assembled assistant tool-call dicts. If ``deadline`` (a
    ``time.monotonic()`` value) passes while streaming, the step is
    cancelled with a ``TimeoutError``.

    When ``interrupt`` is given, every chunk checks whether the interrupt
    key was pressed (the listener queues the request); once queued, the
    step keeps streaming to completion - the queued follow-up continues
    the conversation after the step - but the press is reported so the
    caller can stop the run right after this step. ``on_interrupt`` (when
    given) is called once per press so the caller can ask for the follow-up
    context as soon as the safe point arrives.
    """
    reasoning = ""
    content = ""
    tool_calls: dict[int, dict] = {}
    prompt_tokens = None
    interrupted = False
    press_reported = False

    # The interruption hint is shown while the run can be stopped (an
    # interactive session on a terminal): the listener only reads keys
    # from a tty, so a press can only ever arrive there.
    hint = (
        (lambda message: ui.interrupt_hint(key_hint()))
        if interrupt is not None and key_hint() is not None
        else None
    )
    spinner = ui.ElapsedSpinner("Waiting for model", hint=hint)
    spinner.start()
    reasoning_live = ui.LiveUpdate(ui.reasoning_panel)
    content_live: ui.LiveUpdate | None = None

    # The whole stream is covered by the step deadline: the blocking
    # wait for the first chunk (the proxy may stall there - the
    # per-request CLIENT_TIMEOUT alone is not a watchdog) and the chunk
    # loop alike. A passed deadline raises TimeoutError like the chunk
    # check inside the loop, so the step is cancelled as usual.
    try:
        with deadline_guard(deadline):
            stream = _iter_completion_stream(client, model, messages, tools_list)
            for chunk in stream:
                if deadline is not None and time.monotonic() > deadline:
                    raise TimeoutError("step timeout exceeded")
                if interrupt is not None and not press_reported and interrupt.pending:
                    # The interrupt key was pressed: this step still runs to
                    # completion, but the run stops right after it so the
                    # queued follow-up can continue the conversation. The
                    # follow-up context is asked at the next safe point, not
                    # here (a prompt during the stream would tangle with the
                    # live output).
                    interrupted = True
                    press_reported = True
                    # Only in the interactive mode: with --exit (or a piped
                    # stdin) there is nobody to give more context to.
                    if interrupt_module.session_interactive():
                        ui.CONSOLE.print(
                            "[yellow]Interrupt queued: the run stops after "
                            "this step.[/yellow]"
                        )
                    if on_interrupt is not None:
                        on_interrupt()
                if chunk.usage is not None:
                    prompt_tokens = chunk.usage.prompt_tokens
                for choice in chunk.choices or []:
                    delta = choice.delta
                    reasoning_delta = getattr(
                        delta, "reasoning_content", None
                    ) or getattr(delta, "reasoning", None)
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
    except DeadlineExceeded as exc:
        # The blocking stream (the wait for the first chunk included) ran
        # past the step deadline: the step is cancelled like any other
        # step timeout.
        raise TimeoutError("step timeout exceeded") from exc
    finally:
        spinner.stop()
        reasoning_live.stop()
        if content_live is not None:
            content_live.stop()

    assembled = [tool_calls[i] for i in sorted(tool_calls)]
    return content or None, assembled, prompt_tokens, interrupted


def _trigger_interrupt(request: InterruptRequest) -> None:
    """Handle one interrupt key press from the background listener.

    The press is only *queued* - the follow-up context is asked at the
    next safe point (between steps), never in the middle of the
    streaming step, so the typed prompt never races against the live
    output.
    """
    request.request("")


def _show_stopped_message() -> None:
    """Note the run stopped after the step; interactive sessions only.

    The follow-up loop resumes the conversation with the queued message
    (or ``/continue`` when the press carried no text); in the
    non-interactive mode (--exit) nothing is shown - there is nobody to
    give more context to.
    """
    if interrupt_module.session_interactive():
        ui.CONSOLE.print(STOPPED_MESSAGE)


def _run_tool_call(
    tool_call: dict,
    messages: list,
    deadline: float | None = None,
    loop_guard: guard_module.LoopGuard | None = None,
    session_log: SessionLog | None = None,
    interrupt: InterruptRequest | None = None,
    on_interrupt=None,
    interactive: bool = False,
    listener_disarm=lambda: None,
) -> guard_module.LoopAction | None:
    """Execute one assistant tool call and feed the result back into messages.

    ``deadline`` is the ``time.monotonic()`` value at which the step is
    cancelled; if it has already passed, the tool is not started at all.
    The elapsed duration of the step is reported back to the model.

    ``interrupt`` (when given) is checked before the tool starts: a
    pending interrupt from an earlier tool call of the same step stops
    the step at the next safe point instead of starting another tool.

    ``interactive`` marks a session that can talk to the user (no
    ``--exit`` and a tty stdin): only then is the interactive-only
    question tool accepted at runtime. ``listener_disarm`` (a callable)
    restores the terminal's cooked mode around the question prompt, so
    the typed answer is echoed.

    ``deadline`` (the ``time.monotonic()`` value at which the step is
    cancelled) keeps running in the background while a question waits
    for the answer - the question tool runs without a spinner (it would
    fight the echoed typing), so the deadline is handed to the tool: it
    closes the blocking prompt with a ``KeyboardInterrupt`` when the
    deadline passes and the question ends like an empty one.

    ``loop_guard`` (the referee) checks the call for loops *before*
    execution: when a loop is detected, the call is blocked and the tool
    message carries the intervention instead of the tool result. The
    detected LoopAction is returned (None when the tool ran normally).
    """
    if interrupt is not None and interrupt.pending:
        name = tool_call["function"]["name"]
        if name == tools_module.QUESTION_TOOL and interactive:
            # The model asked the user a question: a queued interrupt
            # press does not stop the step here - the user is answering
            # the question right now. The press is consumed and the
            # listener disarmed around the prompt (the typed answer must
            # be echoed); the run continues with the answer.
            interrupt.take()
            listener_disarm()
        else:
            # An interrupt was queued during an earlier tool of this
            # step: the step stops here (before starting the next tool),
            # so the queued follow-up can continue the conversation.
            # Only in the interactive mode (no press message with
            # --exit): the listener only reads keys from a tty.
            if interrupt_module.session_interactive():
                ui.CONSOLE.print(
                    "[yellow]Interrupt queued: the step stops here; the "
                    "queued message continues the conversation.[/yellow]"
                )
            if on_interrupt is not None:
                on_interrupt()
            return None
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
        # A soft warning (P5) does not block: the call runs and its result is
        # recorded, so the offense is confirmed for the *next* repeat. Only a
        # confirmed loop (repeat / error / oscillation / reflection) blocks.
        blocking = action is not None and action.kind != "warning"
        if blocking:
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
            if name == tools_module.QUESTION_TOOL and not interactive:
                # Defense in depth: the question tool is not advertised for
                # non-interactive sessions (--exit or no tty), but a model
                # can still emit a call for it - refuse it instead of
                # deadlocking the run on an answer that never comes.
                output = ToolOutput(
                    content=(
                        "Error: the question tool is not available in this "
                        "session (it is non-interactive: --exit or no "
                        "terminal). Finish the task with the remaining "
                        "tools and state any open questions in your reply."
                    )
                )
            elif name == tools_module.QUESTION_TOOL:
                # The question tool waits for the user: no spinner here
                # (its Live view would repaint over the echoed typing, so
                # the answer appeared character by character, one line
                # only after Enter). The step deadline still runs in the
                # background: the tool closes the blocking prompt with a
                # KeyboardInterrupt when it passes (the question ends
                # like an empty one).
                output = tools_module.execute_tool(
                    name,
                    func_args,
                    on_interrupt=listener_disarm,
                    deadline=deadline,
                )
            else:
                with ui.ElapsedSpinner(f"Waiting for {name}"):
                    try:
                        output = tools_module.execute_tool(name, func_args)
                    except Exception as e:  # noqa: BLE001 - e.g. a tool-internal timeout
                        output = ToolOutput(content=f"Error executing {name}: {e!s}")
            if loop_guard is not None:
                # The raw tool output (without the step duration) is what
                # the detectors compare; durations must not mask loops.
                loop_guard.record_result(name, arguments, output.content, state)
            if action is not None:
                # A soft warning: surface it to the model, but the call ran.
                output.content = (
                    f"{output.content}\n\n{action.message}\n"
                    f"(this call looked like a loop; if it is intentional, "
                    f"continue, otherwise stop and try a completely different "
                    f"approach, or ask the user for help)"
                )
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


def _compact_started() -> None:
    """Note shown when a compaction really starts.

    Compaction (pruning + possibly chunked summarization calls) can take a
    while; the message tells the user the harness is working instead of
    looking stuck.
    """
    ui.CONSOLE.print("[cyan]Compaction in progress...[/cyan]")


def _compact_failed(reason: str) -> None:
    """Warn the user when a compaction's summarization failed.

    Without this the failure is silent: the history stays over budget and
    the next step triggers the same doomed summarization again (the
    compaction loop - every step burning a full timeout window on the
    failed call, the run too slow to be usable).
    """
    ui.CONSOLE.print(
        f"[yellow]Context compaction failed: {reason}. The history is "
        "kept untouched; the next request may exceed the context "
        "window.[/yellow]"
    )


def _compact_failed_message(reason: str, step: int) -> dict:
    """The model-facing note of a failed compaction.

    Fed back to the model so it knows the context could not be compacted
    and should keep its steps small (the history grows until the next
    successful compaction).
    """
    return {
        "role": "user",
        "content": (
            f"The context compaction before step {step} failed: {reason}. "
            "The conversation history is kept as it is - please keep your "
            "steps small (short tool outputs, no huge file rewrites) so "
            "the history stays within the context window."
        ),
    }


def _ask_pending_context(interrupt: InterruptRequest | None) -> None:
    """Ask for the follow-up context of a queued key press, once.

    Called at the next safe point after a press (between steps): with a
    usable terminal the extra context is asked right there (an empty
    reply is fine - ``/continue`` at the prompt then resumes the agent
    with no extra text); without a terminal (a piped stdin or --exit)
    the request stays queued silently. The slash commands work here too
    (``/compact``, ``/exit``, ``/continue``): they are handled by the
    caller and never delivered to the model.
    """
    # Only a press that has not been answered yet needs the prompt; a
    # run without a press (or an already-answered one) stays silent.
    if interrupt is None or interrupt.answered or not interrupt.pending:
        return
    try:
        interactive = sys.stdin.isatty()
    except (OSError, ValueError, AttributeError):
        interactive = False
    if interactive:
        ask_interruption(interrupt)
    else:
        interrupt.ask_context()


def _force_compaction(compactor: Compactor, messages: list, loop_guard=None) -> bool:
    """Handle the ``/compact`` command: compact the history right now.

    Note: ``/compact`` at the interruption prompt continues the agent
    right away (``"continue-run"``); at the idle ``> `` prompt it only
    reports the compaction and stays idle (``"continue"`` - only
    ``/init`` starts a run from there). See
    :meth:`coding_harness.prompt.PromptSession.handle_command`.

    The automatic thresholds play no role (the user forces the
    compaction); the automatic compaction still triggers on its own when
    the user does nothing. Returns True when the history was compacted.
    """
    compacted = compactor.force_compact(
        messages, on_summary=_show_summary, on_start=_compact_started
    )
    if compacted and loop_guard is not None:
        # We restart "fresh": the loop-detection windows are cleared
        # (the same reset the automatic compaction performs).
        loop_guard.reset()
    return compacted


# The public name the unified prompt layer calls (prompt.PromptSession);
# the underscore alias above keeps the established test import working.
force_compaction = _force_compaction


# 4. The agent loop
def run_agent(
    client,
    model,
    messages: list,
    max_context: int | None = None,
    step_timeout: float = 1800.0,
    loop_guard: guard_module.LoopGuard | None = None,
    compactor: Compactor | None = None,
    interrupt: InterruptRequest | None = None,
    interactive: bool | None = None,
    listener_disarm=lambda: None,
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

    ``interrupt`` (an :class:`~coding_harness.interrupt.InterruptRequest`)
    makes the run stoppable: the current step always finishes, then the
    run returns without asking for the follow-up prompt (the queued
    message - if any - continues the conversation via the caller). A key
    press queued during the step is asked for its follow-up context at
    the next safe point (via ``interrupt.ask_context``), so the prompt
    never races against the live streaming output.

    ``interactive`` marks a session that can talk to the user (no
    ``--exit`` and a tty stdin); ``None`` detects the tty itself. Only an
    interactive session has the question tool advertised (and accepts it
    at runtime). ``listener_disarm`` (a callable) is invoked before the
    question tool reads its answer, so the caller can restore the
    terminal's cooked mode (echoed input) around the prompt.
    """
    step = 0
    context_tokens: int | None = None
    if compactor is None and max_context:
        # A budget without an explicit compactor: measure and compact with
        # a default one (no session log).
        compactor = Compactor(client, model, max_context)
    # The interactive-only question tool is advertised only when the
    # session can interact with the user (not --exit, tty stdin).
    if interactive is None:
        interactive = tools_module.interactive_available()
    tools_list = advertised_tools(interactive)
    if loop_guard is not None and loop_guard.reflection_required():
        # The reflection lock engaged: the model must reply with text only.
        tools_list = guard_tools_parameter(tools, loop_guard)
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
        compaction_cancelled = False
        compaction_failed = None

        def _note_compaction_failure(reason: str, step: int = step) -> None:
            nonlocal compaction_failed
            _compact_failed(reason)
            compaction_failed = _compact_failed_message(reason, step)

        try:
            if (
                compactor is not None
                and len(messages) > 1
                # The compaction runs under the step deadline: its pruning
                # and (chunked) summarization calls are blocking LLM
                # requests too, so the watchdog must cover them - a wedged
                # proxy during compaction used to hang the run forever.
                and compactor.compact(
                    messages,
                    estimate,
                    on_summary=_show_summary,
                    on_start=_compact_started,
                    deadline=deadline,
                    on_failure=_note_compaction_failure,
                )
            ):
                # We restart "fresh": the loop-detection windows are cleared.
                if loop_guard is not None:
                    loop_guard.reset()
                # The compacted history can be measured locally right away.
                estimate = estimate_tokens(messages)
        except DeadlineExceeded:
            # The compaction ran past the step deadline: the step is
            # cancelled like any other step timeout (the history is kept
            # untouched - the cancelled summarization changed nothing).
            compaction_cancelled = True
        if not compaction_cancelled and compaction_failed is not None:
            # A failed compaction (the summarization failed permanently):
            # the history is kept, so the next step would trigger the same
            # doomed summarization again (the compaction loop). The model
            # is told - it keeps its steps small until the next successful
            # compaction (the note is logged like every other message).
            messages.append(compaction_failed)
            if compactor is not None and compactor.session_log is not None:
                compactor.session_log.log_message(compaction_failed)
        if compaction_cancelled:
            duration = time.monotonic() - step_start
            message = (
                f"Step {step} exceeded the step timeout of "
                f"{step_timeout:.0f}s during compaction and was cancelled "
                f"after {duration:.1f}s."
            )
            ui.CONSOLE.print(ui.error_panel(message, f"Step {step}"))
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Step {step} was cancelled because the context "
                        f"compaction exceeded the step timeout of "
                        f"{step_timeout:.0f}s. Continue the task, e.g. with "
                        "shorter steps."
                    ),
                }
            )
            return
        context_tokens = estimate

        title = f"Step {step}"
        if context_tokens is not None and max_context:
            title += (
                f" | context {context_tokens:,} / {max_context:,}"
                f" ({context_tokens / max_context:.1%})"
            )
        ui.CONSOLE.print(f"[bold cyan]{title}[/bold cyan]")

        cancelled = False
        interrupted = False
        try:
            content, tool_calls, prompt_tokens, interrupted = _stream_completion(
                client, model, messages, deadline, tools_list, interrupt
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
            # Tool calls whose streamed arguments are not valid JSON must
            # not enter the history as-is: the proxy rejects a history
            # containing them (HTTP 400) and the run would die. The model
            # still sees the "arguments are not valid JSON" error as the
            # tool response of the call, so it can retry with valid ones.
            messages.append(
                {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": repair_tool_call_arguments(tool_calls) or None,
                }
            )
            if compactor is not None and compactor.session_log is not None:
                compactor.session_log.log_message(messages[-1])

            # If the model didn't call a tool, it's finished and replying to the user
            if not tool_calls:
                if interrupted:
                    # An interrupt was queued during this text-only step:
                    # ask for the follow-up context now (the safe point
                    # between steps), then stop the run here so the queued
                    # message (or /continue) can continue the conversation.
                    _ask_pending_context(interrupt)
                    _show_stopped_message()
                    return
                if loop_guard is not None and loop_guard.reflection_required():
                    # The text-only reflection arrived: editing is allowed
                    # again from the next step on.
                    loop_guard.clear_reflection()
                ui.CONSOLE.print("[bold green]Done.[/bold green]")
                return

            # Execute every tool the model requested, until the step
            # deadline. A pending interrupt (queued mid-step) stops the
            # step at the next tool boundary: the tools already run are
            # kept, no further tool starts.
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
                    interrupt,
                    on_interrupt=lambda: _ask_pending_context(interrupt),
                    interactive=interactive,
                    listener_disarm=listener_disarm,
                )
                if action is not None:
                    actions.append(action)
                if interrupt is not None and interrupt.pending:
                    # A queued press stops the step at this tool
                    # boundary: remember it and stop after the last
                    # tool result was fed back (the safe point).
                    interrupted = True
                    break
            if actions and not cancelled:
                if loop_guard is not None:
                    for action in actions:
                        loop_guard.note_intervention(action)
                _apply_loop_intervention(messages, actions)
            if time.monotonic() > deadline:
                cancelled = True

        if interrupted:
            # The interrupt key was pressed during this step: the step
            # itself has finished, so the follow-up context is asked now
            # (the safe point) and the run stops here - the queued
            # follow-up (if any) continues the conversation.
            _ask_pending_context(interrupt)
            _show_stopped_message()
            return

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


def _ask_prompt(session: PromptSession | None = None) -> str:
    """Get the initial prompt: --prompt, interactive input, or TASK.md.

    With a ``session`` (the unified interactive prompt layer, used when
    the run is not ``--exit``) the initial prompt is read through it;
    otherwise the prompt comes from the piped stdin (or TASK.md).
    """
    if sys.stdin.isatty():
        if session is not None:
            return session.read_start_prompt()
        return prompt_module.read_lines_until_blank(
            prompt_module.START_PROMPT, read_line=prompt_module.read_line
        )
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


def repair_tool_call_arguments(tool_calls: list) -> list:
    """Copies of ``tool_calls`` whose arguments are valid JSON.

    A truncated or malformed model stream can end an assistant tool call
    with incomplete arguments (e.g. ``{"command": "ls``); feeding such a
    message back makes the proxy reject the whole history with HTTP 400
    (``tool_calls[0].function.arguments is not JSON``), which no retry
    can fix. The arguments of an invalid call are therefore replaced by
    ``{}`` in the conversation history, so the next request is valid;
    the model still gets the "arguments are not valid JSON" error as
    the tool response of the call.
    """
    repaired = []
    for call in tool_calls:
        function = call.get("function") or {}
        arguments = function.get("arguments") or ""
        try:
            json.loads(arguments)
        except (json.JSONDecodeError, TypeError):
            repaired.append(
                {
                    "id": call.get("id", ""),
                    "type": call.get("type", "function"),
                    "function": {"name": function.get("name", ""), "arguments": "{}"},
                }
            )
        else:
            repaired.append(call)
    return repaired


def confirm(message: str, default: bool) -> bool | None:
    """Ask a yes/no question; the answer of ``default`` ends an empty reply.

    ``None`` means "no usable stdin" (e.g. a closed pipe): the caller
    falls back to ``default`` without blocking on the question.
    """
    return _ConfirmSession().confirm(message, default)


class _ConfirmSession(PromptSession):
    """The minimal session behind :func:`confirm` (no history needed)."""

    def __init__(self):
        super().__init__([], None)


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
    # The resume question is never asked in the non-interactive mode
    # (--exit): the previous session is simply resumed there (it is the
    # only way a non-interactive run can continue an interrupted task).
    answer = True if default else confirm("Resume previous session?", default)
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


def _ask_followup(session: PromptSession) -> str | None:
    """Wait for the next follow-up prompt; None when stdin is closed.

    Thin wrapper over :meth:`PromptSession.read_followup` (the unified
    interactive prompt handling): the session reads the ``> `` prompt and
    turns a closed stdin / Ctrl-C into None.
    """
    return session.read_followup()


def _run_command(
    command: str,
    compactor: Compactor,
    messages: list,
    loop_guard: guard_module.LoopGuard | None,
    idle: bool = False,
) -> str | bool:
    """Handle one slash command from the interactive prompt.

    Thin wrapper over :meth:`PromptSession.handle_command` (the unified
    command decoding and handling): the session decodes the command and
    reports ``"continue"`` (keep the loop going - at the idle ``> ``
    prompt), ``"continue-run"`` (keep going *and* run the agent again
    right away, without the idle prompt: ``/init`` at either prompt;
    ``/compact`` only at the interruption prompt, not at the idle one),
    ``"exit"`` (leave the loop) or ``False`` (the command was not a
    slash command at all - the caller treats it as a regular follow-up
    prompt).

    ``idle`` marks the idle ``> `` prompt (the run already finished
    and nothing is queued): ``/compact`` there only reports the
    compaction and stays idle - the automatic compaction keeps working
    when the user does nothing. At the interruption prompt
    (``idle=False``) ``/compact`` and ``/init`` both continue the
    agent right away.

    Commands are accepted wherever an interactive prompt is read: the
    idle ``> `` prompt *and* the follow-up context of an interrupted
    run (the "interrupt (add context...)" prompt), so ``/compact`` and
    friends work there too instead of being delivered to the model.
    """
    session = PromptSession(
        messages,
        compactor,
        loop_guard,
        session_log=compactor.session_log,
    )
    action = session.handle_command(command, idle=idle)
    return False if action == ACTION_TEXT else action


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
    loop_guard = LoopGuard()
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
    interrupt = InterruptRequest()
    # The question tool is offered only when the session can interact
    # with the user: not with --exit and not without a tty.
    interactive = not args.exit and tools_module.interactive_available()
    # The press/stopped notices are shown only in this interactive mode;
    # the gate lives on the interrupt module (the run reads it).
    interrupt_module.set_interactive(interactive)
    # One listener serves the whole session. It is armed (cbreak mode on,
    # on this thread - a background setup would race against the first
    # key press and SIGINT-abort the run) around every phase where an
    # interrupt is possible, and disarmed whenever the terminal is needed
    # normally (prompts, questions, exit).
    listener = InterruptListener(interrupt, lambda raw: _trigger_interrupt(interrupt))
    listener.start()
    # The unified interactive prompt handling (never used with --exit):
    # every prompt of the session - the initial one, the idle "> "
    # prompt and the follow-up context of a queued interrupt press - is
    # read through it, and every slash command is decoded and handled
    # there too. The compactor (and its session log) is attached below,
    # once it is built.
    # The initial prompt is a command prompt too: a single line starting
    # with "/" typed at it is a slash command (the unified command
    # handling), not a message for the model.
    prompt_session = PromptSession(
        [],
        None,
        loop_guard,
        interactive=not args.exit,
        disarm=listener.disarm,
        commands=True,
    )
    if session_log is not None:
        initial_messages = resume_session(path, args.exit, session_log)

    # A slash command given as the initial prompt - passed with
    # --prompt *or* typed at the interactive ``prompt:`` prompt - is a
    # harness command, not a message for the model: it goes through the
    # same unified command handling as the other prompts, so e.g.
    # ``--prompt "/init"`` (or ``/init`` at the ``prompt:`` prompt)
    # refreshes AGENTS.md right away. The command never becomes part of
    # the user prompt; the command itself is handled once the
    # conversation exists (``_dispatch_prompt_command`` below). A
    # multi-line typed prompt is never a command (only a single line
    # starting with "/" is), so it stays the regular initial prompt.
    command = None
    typed_prompt: str | None = None
    if args.prompt is not None and prompt_module.decode_command(args.prompt):
        command = args.prompt.strip()
    elif (
        args.prompt is None
        # TASK.md auto-runs right away: the ``prompt:`` prompt is only
        # asked when the user has to provide the prompt (no TASK.md).
        and not task_md
        and not args.exit
        and initial_messages is None
        and sys.stdin.isatty()
    ):
        typed_prompt = prompt_session.read_start_prompt()
        if "\n" not in typed_prompt and prompt_module.decode_command(typed_prompt):
            # A single line starting with "/": the unified command
            # handling takes over (it is never delivered to the model).
            command = typed_prompt.strip()
            typed_prompt = None

    if initial_messages is not None:
        messages = initial_messages
        ui.CONSOLE.print("[bold cyan]Resumed previous session.[/bold cyan]")
    else:
        prompt = f"You are {model}, an expert senior software engineer.\n"
        prompt += "Your goal is to provide accurate, production-ready code and concise technical guidance.\n"
        prompt += f"Current directory: {os.getcwd()}\n"
        prompt += (
            "You can use the following tools: "
            + ", ".join(tool_names(advertised_tools(interactive)))
            + "\n"
        )
        prompt += f"Note: run_shell commands are executed with a timeout of {SHELL_TIMEOUT}s.\n"
        prompt += "Read AGENTS.md if it exists.\n"

        if command is not None:
            # The initial input was a slash command: it is handled
            # below, never delivered to the model as the prompt.
            extra = ""
        elif args.prompt is not None:
            # --prompt takes precedence; if TASK.md also exists,
            # "Implement TASK.md" is still appended.
            if task_md:
                prompt += "Implement TASK.md\n"
            extra = args.prompt
        elif task_md:
            # No --prompt and TASK.md exists: run TASK.md right away.
            prompt += "Implement TASK.md\n"
            extra = ""
        elif typed_prompt is not None:
            # The initial prompt was typed at the interactive
            # ``prompt:`` prompt (already read above).
            extra = typed_prompt
        else:
            # Neither --prompt nor TASK.md: ask the user for the prompt.
            extra = _ask_prompt(prompt_session)
        if extra:
            prompt += extra + "\n"

        if not is_docker():
            ui.CONSOLE.print(ui.docker_banner())
            # Small deliberate pause so the red warning stands out and the
            # user can abort before commands run directly on the host.
            time.sleep(DOCKER_WARNING_DELAY)
        ui.CONSOLE.print(prompt)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        if session_log is not None:
            session_log.log_message(messages[0])
            session_log.log_message(messages[1])
    compactor = Compactor(client, model, max_context, session_log=session_log)
    # The prompt layer now works on the real conversation and its log.
    prompt_session.messages = messages
    prompt_session.compactor = compactor
    prompt_session.session_log = session_log

    def _run_agent() -> bool:
        """Run the agent on the current history (always returns True).

        The listener is armed around the run (the interrupt keys work
        while it waits for the model and executes tools) and disarmed
        when it ends, so the terminal is back to cooked mode for the
        next prompt.
        """
        listener.arm()
        try:
            run_agent(
                client,
                model,
                messages,
                max_context,
                args.step_timeout,
                loop_guard=loop_guard,
                compactor=compactor,
                interrupt=interrupt,
                interactive=interactive,
                listener_disarm=listener.disarm,
            )
        finally:
            listener.disarm()
        return True

    def _dispatch_prompt_command() -> bool:
        """Handle a slash command passed with ``--prompt``.

        The command is a harness command, not a message for the model:
        it goes through the same unified command handling as the
        interactive prompts, so e.g. ``--prompt "/init"`` refreshes
        AGENTS.md right away. Returns False when the session must end
        without ever running the agent (an ``/exit``-like command, an
        unknown command reported to the user - and any command with
        ``--exit`` that cannot run there, which is a fatal error).
        """
        text = (command or "").strip()
        action = prompt_session.handle_command(text, idle=True)
        if action == prompt_module.ACTION_CONTINUE_RUN:
            # /init (and a forced /compact): the agent continues right
            # away with the appended prompt - the run below picks the
            # conversation up.
            return _run_agent()
        if action == prompt_module.ACTION_EXIT:
            return False
        if args.exit:
            # A non-interactive run cannot serve a command that does not
            # continue it (an unknown command, /exit, a plain /compact):
            # a clear fatal error instead of silently dropping the prompt.
            print(
                f"Error: '{text}' cannot run in the non-interactive mode (--exit).",
                file=sys.stderr,
            )
            sys.exit(1)
        # Interactive: the command was handled (or reported as unknown);
        # the follow-up loop below takes over from here - the command
        # itself was never delivered to the model. ``extra`` marks the
        # run as interactive (the follow-up loop is entered right away).
        nonlocal extra
        extra = True
        return True

    if command is not None:
        if not _dispatch_prompt_command():
            # The command ended the session (an ``/exit``): a clean
            # exit - the listener is stopped and any session file is
            # removed like at the end of a regular run.
            listener.stop()
            if session_log is not None:
                session_log.delete()
            return
    else:
        listener.arm()
        try:
            run_agent(
                client,
                model,
                messages,
                max_context,
                args.step_timeout,
                loop_guard,
                compactor,
                interrupt=interrupt,
                interactive=interactive,
                listener_disarm=listener.disarm,
            )
        finally:
            listener.disarm()

    def _handle_command(command: str, idle: bool = False) -> str | None:
        """Handle a slash command through the prompt layer.

        Returns the action the :class:`~coding_harness.prompt.PromptSession`
        reported (``"continue"``, ``"continue-run"``, ``"exit"``), or
        None when the text is not a slash command at all (the caller
        treats it as a regular follow-up prompt).
        """
        action = prompt_session.handle_command(command, idle=idle)
        return None if action == ACTION_TEXT else action

    def _continue_with_queued_message() -> bool:
        """Continue the conversation with the queued interrupt message.

        A queued press whose follow-up context was never asked is asked
        here (the idle prompt is the safe point); True when the press
        carried a non-empty message that was consumed (delivered to the
        model or handled as a command - the follow-up loop keeps going
        either way).
        """
        _ask_pending_context(interrupt)
        pending, text = interrupt.take()
        if not pending:
            return False
        if not text:
            # An empty press only stopped the run: nothing to continue.
            return True
        if prompt_module.decode_command(text) is not None:
            # A slash command typed at the interruption prompt (or
            # queued by a listener): handle it here - the command must
            # not be delivered to the model as a regular message.
            # ``/exit`` ends the whole follow-up loop (exit_requested);
            # ``/compact`` continues the agent right away (the loops
            # keep going after the compaction, without the idle prompt).
            action = _handle_command(text.strip())
            if action == ACTION_EXIT:
                nonlocal exit_requested
                exit_requested = True
                return True
            if action == ACTION_CONTINUE_RUN:
                return _run_agent()
            return True
        prompt_session.add_user_message(text)
        return _run_agent()

    # A /exit typed at the interruption prompt (a queued message) ends
    # the session right here, without ever showing the idle prompt.
    exit_requested = False
    while not args.exit and interrupt.requested:
        # The run was interrupted (an ESC press): continue the
        # conversation with the queued message right away - the command
        # case sets exit_requested, and the consumed press ends this
        # loop on its own.
        _continue_with_queued_message()

    # Follow-up prompts continue the same conversation (unless --exit).
    # The loop is entered when the run was interactive (TASK.md or a prompt
    # was used) or when a previous session was resumed. A /exit typed at
    # an idle prompt sets ``exit_requested``, which ends the loop.
    # A command dispatched from the initial prompt (``command``) keeps
    # the session interactive too (the follow-up loop is entered even
    # when the command itself replaced the prompt).
    # When TASK.md exists and no --prompt is given, the session is
    # interactive (the agent runs TASK.md and then asks for follow-up
    # prompts unless --exit is given).
    interactive_session = (
        initial_messages is not None
        or task_md
        or extra is not None
        or command is not None
    )
    while not args.exit and interactive_session and not exit_requested:
        # A queued press (during the run or an empty one) is consumed
        # here: its message - if any - continues the conversation
        # instead of the idle prompt. A queued command is handled
        # right here (it is never delivered to the model); a queued
        # /exit ends the loop without an idle prompt.
        if _continue_with_queued_message():
            continue
        # The idle prompt: the prompt layer disarms the listener (the
        # terminal goes back to cooked mode, no spinner around it) and
        # reads the "> " line; the step timeout keeps running in the
        # background (nothing of the run is armed while it waits).
        command = _ask_followup(prompt_session)
        if _continue_with_queued_message():
            # An interrupt arrived while the prompt was shown: continue
            # with its (possibly empty) message.
            continue
        if command is None:
            # The prompt was closed (EOF): leave the loop.
            break
        if not command:
            continue
        action = _handle_command(command, idle=True)
        if action == ACTION_EXIT:
            exit_requested = True
            break
        if action == ACTION_CONTINUE_RUN:
            # The command asked for a run right away (/init): the agent
            # continues with the appended prompt, no idle prompt in
            # between.
            _run_agent()
            continue
        if action:
            # A slash command (handled by the prompt layer): continue.
            continue
        prompt_session.add_user_message(command)
        _run_agent()

    # A clean exit: the session file is removed (an interrupted run -
    # crash, Ctrl-C, SIGTERM - leaves it behind for the next start).
    listener.stop()
    if session_log is not None:
        session_log.delete()


if __name__ == "__main__":
    main()
