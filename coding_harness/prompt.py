"""Unified handling of the user input of an interactive session.

Every prompt of an interactive session (no ``--exit``) - the initial
prompt, the follow-up ``> `` prompt, the follow-up context of a queued
interrupt press and the yes/no questions (the resume confirmation) - is
read and decoded through this module:

* :func:`decode_command` decides whether a line is a slash command;
  :meth:`PromptSession.handle_command` runs it (``/exit``, ``/compact``,
  ``/init``) and reports what to do next (:data:`ACTION_EXIT`,
  :data:`ACTION_CONTINUE`, :data:`ACTION_CONTINUE_RUN`, or
  :data:`ACTION_TEXT` for a regular follow-up message).
* :meth:`PromptSession.read_followup` is the ``> `` prompt;
  :meth:`PromptSession.read_context` reads the follow-up context of a
  queued interrupt press (the slash commands work there too).

While a prompt is shown the spinner (if any) is stopped - its Live view
would repaint over the echoed typing - but the step timeout keeps
running in the background: the blocking read of a prompt that can
wait forever (the question tool's answer) is closed by a background
deadline timer (:func:`read_lines_until_blank` with a ``deadline``),
never by touching the caller's timeout logic.
"""

import ctypes
import signal
import threading
import time

from coding_harness import ui
from coding_harness.compaction import SessionLog

# The prompt of the /init command: it asks the model to (re)create and
# keep AGENTS.md up to date.
INIT_PROMPT = """\
Refresh or create `AGENTS.md`

 — improve it in place, preserving verified guidance, cutting fluff,
 and reconciling with the current code.

**Investigate:**

- Start with the highest-value sources — README, manifests,
  workspace/lockfiles, build/test/lint/typecheck config, CI and
  pre-commit config, existing instruction files (AGENTS.md,
  CLAUDE.md, cursor/copilot rules), and repo-local OpenCode config.
  Only if still unclear, read a few representative files showing
  how the system is wired. Trust executable config over prose docs.

**Extract:**

- Only facts an agent would otherwise miss — exact and non-obvious
  commands (including single-test/focused verification and required
  ordering), package/monorepo boundaries and real entrypoints,
  toolchain quirks (codegen, migrations, artifacts, env loading),
  test prerequisites and quirks, and constraints worth carrying over
  from existing instruction files.

**Questions:**

- Ask only for things the repo cannot answer (undocumented conventions,
  branch/PR/release expectations, missing prerequisites) — one short
  batch max, via the question tool.

**Writing rules:**

- Keep only high-signal, repo-specific content: commands agents would
  guess wrong, non-obvious architecture notes, deviations from
  framework defaults, setup/env gotchas, references to authoritative
  instruction sources. Omit generic advice, tutorials, exhaustive trees,
  obvious conventions, unverifiable claims, and content better placed
  elsewhere. When in doubt, omit. Short sections and bullets; scale
  length to repo complexity.
"""

# The idle follow-up prompt.
FOLLOWUP_PROMPT = "> "
# The follow-up context prompt of a queued interrupt press.
CONTEXT_PROMPT = "interrupt (add context or /command, empty line to finish): "
# The initial prompt asked on a live terminal (no --prompt, no TASK.md).
START_PROMPT = "prompt: "

# The actions :meth:`PromptSession.handle_command` reports back.
ACTION_EXIT = "exit"
ACTION_CONTINUE = "continue"
ACTION_CONTINUE_RUN = "continue-run"
ACTION_TEXT = "text"


def decode_command(command: str) -> str | None:
    """The name of a slash command, or None for a regular message.

    A leading ``/`` marks a command; everything up to the first
    whitespace is its name (``/exit`` -> ``"exit"``). Any line without
    the slash is plain text (None).
    """
    command = command.strip()
    if not command.startswith("/"):
        return None
    return command[1:].split(None, 1)[0]


def read_line(prompt: str) -> str:
    """Read one prompt line with the built-in ``input()``.

    Raises whatever ``input()`` raises (EOFError, KeyboardInterrupt,
    OSError); the callers turn them into "the prompt ended".
    """
    return input(prompt)


def _raise_on_alarm(signum, frame):
    """The SIGALRM handler: close a blocking prompt like a Ctrl-C."""
    raise KeyboardInterrupt


def _read_line_deadline(prompt: str, deadline: float) -> str:
    """Read one prompt line, closed at ``deadline`` (a monotonic time).

    The deadline runs in the background: a SIGALRM timer (interrupting
    the blocking read via EINTR) closes the prompt with a
    ``KeyboardInterrupt`` when it passes - the question then ends like
    an empty one. Where no signal is available (a non-main thread,
    Windows), a watchdog thread injects the ``KeyboardInterrupt`` into
    the reading thread instead (best effort: it fires at its next
    bytecode boundary).
    """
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
            return read_line(prompt)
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
        inject_keyboard_interrupt(target)

    watchdog = threading.Thread(target=_watch, daemon=True)
    watchdog.start()
    try:
        return read_line(prompt)
    finally:
        stopped.set()
        if not fired.is_set():
            # The read ended before the deadline: no injection to wait
            # for, the watchdog exits on its own.
            watchdog.join(timeout=0)
        else:
            watchdog.join(timeout=1.0)


def _read_lines_default(prompt: str, lines: list[str]) -> str:
    """The default multi-line reader: the shared implementation.

    Reads lines through the built-in ``input()`` (via :func:`read_line`)
    until an empty line ends the input; EOF / Ctrl-C simply end it (the
    text typed so far is kept). ``lines`` collects the typed lines and
    the joined text is returned. The shared implementation of every
    multi-line prompt (the initial prompt, the question tool's answer,
    the interrupt context).
    """
    while True:
        try:
            line = read_line(prompt if not lines else "  ")
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            break
        lines.append(line)
    return "\n".join(lines)


def read_lines_until_blank(
    prompt: str,
    lines: list[str] | None = None,
    read_line=read_line,
    deadline: float | None = None,
) -> str:
    """Read multi-line free text; an empty line ends the input.

    The typed lines are collected into ``lines`` (created when omitted)
    and joined with newlines; EOF / Ctrl-C / a passed ``deadline`` simply
    end the input (the text typed so far is kept). ``read_line`` (an
    optional callable, ``str -> str``) replaces the built-in ``input()``
    (used by the tests).
    """
    if lines is None:
        lines = []
    while True:
        try:
            if deadline is not None:
                line = _read_line_deadline(prompt, deadline)
            else:
                line = read_line(prompt)
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            break
        lines.append(line)
    return "\n".join(lines)


class PromptSession:
    """The interactive user-input session (never used with ``--exit``).

    ``messages`` is the conversation history (modified in place by
    ``/init``); ``loop_guard`` is the loop referee (its detection window
    is cleared by ``/compact``); ``session_log`` (optional) receives the
    user messages appended here. ``disarm`` (optional callable) restores
    the terminal's cooked mode before a prompt is shown, so the typed
    input is echoed (and no spinner is around while the prompt waits).
    ``read_lines`` (optional callable, ``(prompt, lines) -> str``)
    replaces the shared multi-line reader; it is called with the prompt
    and the list of typed lines, so it can end the input itself (an
    empty line does). The default reads through the built-in ``input()``.
    ``commands`` makes the ``prompt:`` prompt a *command* prompt: a
    single line starting with ``/`` is decoded and handled as a slash
    command instead of being delivered to the model as the initial
    prompt (the unified command handling - ``/init`` typed at the
    ``prompt:`` prompt works like ``--prompt "/init"``).
    """

    def __init__(
        self,
        messages: list,
        compactor,
        loop_guard=None,
        *,
        interactive: bool = True,
        session_log: SessionLog | None = None,
        disarm=lambda: None,
        commands: bool = False,
    ):
        self.messages = messages
        self.compactor = compactor
        self.loop_guard = loop_guard
        self.interactive = interactive
        self.session_log = session_log
        self._disarm = disarm
        self.commands = commands
        # The shared multi-line reader (the ``prompt:``-style prompts):
        # ``read_lines(prompt, lines)`` returns the typed text; an empty
        # line (or EOF / Ctrl-C) ends the input.
        self._read_lines = _read_lines_default

    # --- reading ----------------------------------------------------------

    def _prepare(self) -> None:
        """Get the terminal back to cooked mode for the prompt.

        The spinner is not running while a prompt is shown (its Live
        view would fight the echoed typing) - the caller only shows a
        prompt between steps - but the step timeout keeps running in
        the background, so the caller's deadline is never touched here.
        """
        self._disarm()

    def read_followup(self) -> str | None:
        """The idle ``> `` prompt; None when stdin is closed.

        A closed stdin (EOFError / OSError) or a Ctrl-C ends the wait
        with None (the caller leaves the loop); an empty line returns
        "" (the caller simply prompts again).
        """
        if not self.interactive:
            return None
        self._prepare()
        try:
            return read_line(FOLLOWUP_PROMPT).strip()
        except (EOFError, KeyboardInterrupt, OSError):
            return None

    def read_context(self) -> str:
        """Read the follow-up context of a queued interrupt press.

        Multi-line free text; an empty line (or EOF / Ctrl-C) ends it.
        Slash commands are *not* decoded here - the caller decodes the
        result with :meth:`handle_command`, so ``/compact`` and friends
        work at this prompt too.
        """
        self._prepare()
        return self._read_lines(CONTEXT_PROMPT, [])

    def read_start_prompt(self) -> str:
        """The initial prompt on a live terminal (multi-line).

        With ``commands`` a single line starting with ``/`` is a slash
        command, not a prompt: it is returned as-is and the caller
        decodes it with :meth:`handle_command` (a single line cannot be
        told from a multi-line prompt until it is complete, so the whole
        line is taken and decoded afterwards).
        """
        self._prepare()
        text = self._read_lines(START_PROMPT, [])
        # With ``commands`` a single line starting with "/" is a slash
        # command (the caller decodes it with :meth:`handle_command`);
        # a multi-line prompt is never one.
        if self.commands and "\n" not in text and decode_command(text) is not None:
            return text.strip()
        return text

    def confirm(self, message: str, default: bool) -> bool | None:
        """Ask a yes/no question; the answer of ``default`` ends an empty reply.

        None means "no usable stdin" (e.g. a closed pipe): the caller
        falls back to ``default`` without blocking on the question.
        """
        self._prepare()
        suffix = "[Y/n]" if default else "[y/N]"
        while True:
            try:
                answer = read_line(f"{message} {suffix} ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                return default
            except (OSError, ValueError):
                # No usable stdin (a closed pipe): never block on it.
                return None
            if not answer:
                # An empty reply takes the default.
                return default
            if answer in ("y", "yes"):
                return True
            if answer in ("n", "no"):
                return False
            print("Please answer 'y' or 'n'.")

    # --- delivery and commands ---------------------------------------------

    def add_user_message(self, text: str) -> None:
        """Append a user message to the conversation and log it."""
        message = {"role": "user", "content": text}
        self.messages.append(message)
        if self.session_log is not None:
            self.session_log.log_message(message)

    def handle_command(self, command: str, *, idle: bool = False) -> str:
        """Handle one slash command; return the next action.

        ``idle`` marks the idle ``> `` prompt (the run already finished
        and nothing is queued): ``/compact`` there only reports the
        compaction and returns :data:`ACTION_CONTINUE` - the automatic
        compaction keeps working when the user does nothing. At the
        context prompt (``idle=False``) ``/compact`` and ``/init`` both
        return :data:`ACTION_CONTINUE_RUN` (the agent continues right
        away, no idle prompt in between). ``/continue`` is a no-op at
        every prompt (it only resumes after a mistaken ESC press).
        """
        name = decode_command(command)
        if name is None:
            return ACTION_TEXT
        if name == "exit":
            return ACTION_EXIT
        if name == "continue":
            # /continue is a no-op: it only resumes the conversation
            # after a mistaken ESC press (no extra context to deliver).
            return ACTION_CONTINUE
        if name == "compact":
            self._compact()
            return ACTION_CONTINUE if idle else ACTION_CONTINUE_RUN
        if name == "init":
            # Ask the model to (re)create AGENTS.md right away: the
            # prompt is appended to the history, so both the idle prompt
            # and the context prompt continue the agent with it. The
            # prompt itself is shown in a panel, so the user sees what
            # is about to be sent to the model (what is happening).
            self.add_user_message(INIT_PROMPT)
            ui.CONSOLE.print(ui.message_panel(INIT_PROMPT, title="user (/init)"))
            return ACTION_CONTINUE_RUN
        ui.CONSOLE.print(f"[red]Unknown command '/{name}'. Type /exit to quit.[/red]")
        return ACTION_CONTINUE

    def _compact(self) -> None:
        """/compact: force a compaction of the history right now.

        The user forces the compaction (the automatic thresholds play no
        role); the automatic compaction still triggers on its own when
        the user does nothing. ``main.force_compaction`` (the public
        name of ``main._force_compaction``) does the work and resets the
        loop-detection window; the import is local so this module stays
        importable on its own.
        """
        from coding_harness.main import force_compaction

        if force_compaction(self.compactor, self.messages, self.loop_guard):
            ui.CONSOLE.print("[cyan]Compacted the conversation history.[/cyan]")
        else:
            ui.CONSOLE.print(
                "[yellow]Nothing to compact: the history is too "
                "short, or it is all critical context.[/yellow]"
            )


def inject_keyboard_interrupt(thread_id: int) -> bool:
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
