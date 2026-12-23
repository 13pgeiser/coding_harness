"""Interrupt support: queue a follow-up message while the agent runs.

The run can be interrupted with ESC to give the model more context: the
press is *queued* (not acted on immediately), the run stops after the
current step (at the next safe point, between steps or tool calls) and
the queued text continues the conversation. Ctrl-C "just" stops the
running tool: it is left to the terminal (ISIG stays on), so the
KeyboardInterrupt it raises is handled by the normal input() prompts.

The key press is picked up by a background listener thread that puts the
terminal into cbreak mode (no line buffering, no echo). The cbreak mode
must be armed on the main thread *before* the run can be interrupted -
a background thread would race against the first key press.
:meth:`InterruptListener.arm` does exactly that;
:meth:`InterruptListener.disarm` restores the cooked mode whenever the
terminal is needed normally (``input()`` prompts, program exit).
"""

import os
import select
import sys
import threading

from coding_harness import prompt as prompt_module

try:
    import termios
    import tty
except ImportError:  # pragma: no cover - not available on every platform
    termios = None
    tty = None

# The interruption keys shown next to the spinner.
KEY_HINT = "ESC"
# Poll interval (seconds) of the background key listener.
POLL_INTERVAL = 0.05
# The session interactivity gate: True while the session can talk to the
# user (an interactive prompt, no --exit). main() sets it for the whole
# run; the press/stopped notices are shown only when it is True.
_INTERACTIVE = False


def set_interactive(value: bool) -> None:
    """Open/close the session interactivity gate for the press notices."""
    global _INTERACTIVE
    _INTERACTIVE = bool(value)


def session_interactive() -> bool:
    """The session interactivity gate (set by :func:`coding_harness.main`)."""
    return _INTERACTIVE


class InterruptRequest:
    """The interruption signal: one queued message plus its stop request.

    ``pending`` is the key press itself (the run must stop after the
    current step); ``answered`` records whether the follow-up context was
    already read (``ask_context``) - until then the press is only queued
    and the extra context is asked at the next safe point, so the prompt
    never races against the streaming step.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.pending = False
        self.answered = False
        self.text: str | None = None

    @property
    def requested(self) -> bool:
        """True when a queued follow-up message waits to be delivered."""
        with self.lock:
            return self.text is not None and self.text != ""

    def request(self, text: str = "") -> None:
        """Queue a key press; ``text`` is its follow-up (empty: none yet)."""
        with self.lock:
            self.pending = True
            self.answered = bool(text)
            self.text = text

    def ask_context(self) -> None:
        """Mark the follow-up context as handled (an empty reply included).

        The press keeps the run stopping after the current step; the
        caller delivers the message (when there is one) at the next safe
        point instead of interrupting the streaming step right away.
        """
        with self.lock:
            self.answered = True

    def take(self) -> tuple[bool, str | None]:
        """Remove and return the pending press ``(pending, text)``."""
        with self.lock:
            pending, text = self.pending, self.text
            self.pending = False
            self.answered = False
            self.text = None
            return pending, text


class InterruptListener:
    """Background watcher for the interrupt key press.

    ``on_trigger`` is called from the listener thread when the key is
    pressed. ``armed`` (a shared boolean, False while the terminal is
    used normally) makes the listener skip its polls without being
    stopped, so one listener can serve a whole session.
    """

    def __init__(self, request: InterruptRequest, on_trigger):
        self.request = request
        self.on_trigger = on_trigger
        self.armed = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._saved = None  # the cooked-mode attributes, while armed

    def start(self) -> None:
        """Start the listener thread (idempotent)."""
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the listener thread and restore the cooked mode."""
        self._stop.set()
        self.armed.clear()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def arm(self) -> None:
        """Make the interrupt keys work from now on (called on the main
        thread: the terminal is switched to cbreak mode right here, so a
        key press can never race against a still-pending setup and abort
        the run with SIGINT)."""
        if termios is None or self.armed.is_set():
            self.armed.set()
            return
        raw = sys.stdin
        try:
            if not raw.isatty():
                # No terminal to read keys from: the run stays
                # non-interruptible (e.g. a piped stdin in CI).
                return
            fd = raw.fileno()
            old = termios.tcgetattr(fd)
            new = list(old)
            # cbreak: no line buffering, no echo. ISIG stays *on*: a
            # Ctrl-C press "just" stops the running tool (the SIGINT it
            # raises is handled by the normal input() prompts), while a
            # lone ESC press is queued by the listener to stop after
            # the current step.
            if tty is not None:
                tty.cfmakecbreak(new)
            termios.tcsetattr(fd, termios.TCSADRAIN, new)
        except (OSError, ValueError, AttributeError):
            return
        self._saved = old
        self.armed.set()

    def disarm(self) -> None:
        """Restore the cooked mode (the terminal is needed normally
        again, e.g. for an ``input()`` prompt or before exiting)."""
        self.armed.clear()
        saved, self._saved = self._saved, None
        if termios is None or saved is None:
            return
        raw = sys.stdin
        try:
            if not raw.isatty():
                return
            termios.tcsetattr(raw.fileno(), termios.TCSADRAIN, saved)
        except (OSError, ValueError, AttributeError):
            pass

    def _run(self) -> None:
        """The listener loop: poll the keys while armed, until stopped."""
        raw = sys.stdin
        while not self._stop.is_set():
            if not self.armed.is_set():
                self._stop.wait(POLL_INTERVAL)
                continue
            try:
                if not raw.isatty():
                    return
            except (OSError, ValueError, AttributeError):
                return
            key = None
            try:
                key = _read_key(raw)
            except (OSError, ValueError, AttributeError):
                # The stdin vanished: stop watching quietly.
                return
            if key is not None:
                # Back to cooked mode while the follow-up context (if
                # any) is read; arm() re-arms cbreak when the run waits
                # for the next safe point.
                self.disarm()
                self.on_trigger(raw)


def key_hint() -> str | None:
    """The interruption keys shown next to the spinner (None: not a TTY).

    The keys are only readable while the run owns the terminal, so the
    hint is shown for interactive sessions only (the session gate must
    be open - not with --exit).
    """
    if not _INTERACTIVE:
        return None
    try:
        return KEY_HINT if sys.stdin.isatty() else None
    except (OSError, ValueError, AttributeError):
        return None


def _read_key(raw) -> str | None:
    """Read one key press from ``raw`` (a cbreak-mode stdin).

    Returns ``"esc"`` or None when nothing arrived within
    ``POLL_INTERVAL``. A lone ESC press (exactly one ``\\x1b`` byte) is
    told from an escape sequence (arrow keys and friends, which arrive as
    several bytes in one read) by the length of the received bytes. A
    Ctrl-C byte never shows up here: ISIG stays on, so the terminal
    turns it into a SIGINT instead of queueing it as a key press.
    """
    if not select.select([raw], [], [], POLL_INTERVAL)[0]:
        return None
    data = os.read(raw.fileno(), 16)
    if data == b"\x1b":  # lone ESC press
        return "esc"
    return None


def _ask_message(lines: list[str], prompt: str) -> str:
    """Read the follow-up text: empty lines end the input."""
    while True:
        try:
            line = input(prompt)
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            break
        lines.append(line)
    return "\n".join(lines)


def ask_interruption(request: InterruptRequest, lines: list[str] | None = None) -> str:
    """Queue an interruption: stop after the current step, with this text.

    The follow-up context is asked first (an empty reply is fine - the
    request then only stops the run after the current step, and
    ``/continue`` at the prompt resumes the agent with no extra text).
    The prompt is read on the terminal the press arrived on, not the
    process stdin (a press on a piped-stdin session must never block a
    prompt). ``lines`` optionally collects the typed lines (used by the
    tests); the prompt actually shown is returned.
    """
    prompt = prompt_module.CONTEXT_PROMPT
    text = _ask_message(lines if lines is not None else [], prompt)
    request.request(text)
    request.ask_context()
    return prompt
