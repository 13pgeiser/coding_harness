"""Rich terminal UI: panels, live reasoning view, elapsed spinner and diffs."""

import difflib
import os
import sys
import threading
import time
from dataclasses import dataclass
from typing import Literal, Self

from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.panel import Panel
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

# Maximum number of lines shown per tool output. 0 means "show everything".
MAX_TOOL_LINES = 50


def _color_system() -> Literal["auto", "256", "truecolor"]:
    """The rich color system to use for the UI console.

    On a real terminal, force at least 256 colors (truecolor when
    ``COLORTERM`` advertises it): with a bare ``TERM`` (e.g. ``xterm``
    without ``COLORTERM``) rich detects only the 16 basic ANSI colors
    and downgrades hex styles to them - and some terminals remap the
    basic "yellow" (color 3) to brown (Solarized-style palettes), while
    their 256-color entries render correctly (the reasoning text
    already relies on that). Off a terminal (piped stdout, e.g. in the
    tests) keep rich's auto-detection, which stays colorless.
    """
    if not sys.stdout.isatty():
        return "auto"
    if os.environ.get("COLORTERM", "").strip().lower() in ("truecolor", "24bit"):
        return "truecolor"
    return "256"


CONSOLE = Console(color_system=_color_system())


@dataclass
class ToolOutput:
    """Result of a tool execution.

    ``content`` is fed back to the model, ``display`` is an optional rich
    renderable shown to the human in the terminal.
    """

    content: str
    display: RenderableType | None = None


def tail_lines(lines: list, limit: int) -> tuple[list, int]:
    """Keep the last ``limit`` lines (most recent output matters most).

    Returns ``(kept, hidden)``; a ``limit`` of 0 or less means "no limit".
    """
    if limit and len(lines) > limit:
        return lines[-limit:], len(lines) - limit
    return lines, 0


def format_capped(text: str, style: str = "") -> Text:
    """Render ``text`` as a Text limited to MAX_TOOL_LINES lines.

    The last lines are kept (most recent output matters most); when lines had
    to be dropped, a dim note telling how many lines are hidden is prepended.
    If MAX_TOOL_LINES is 0, all lines are displayed.
    """
    lines, hidden = tail_lines(text.splitlines(), MAX_TOOL_LINES)
    body = Text("\n".join(lines), style=style)
    if hidden:
        return Text.assemble((f"[... {hidden} more line(s) hidden]\n", "dim"), body)
    return body


def render_diff(old: str, new: str, title: str) -> Panel:
    """Unified diff panel: removed lines on red, added lines on green."""
    diff_lines = list(
        difflib.unified_diff(
            old.splitlines(),
            new.splitlines(),
            fromfile=f"a/{title}",
            tofile=f"b/{title}",
            lineterm="",
        )
    )
    diff_lines, hidden = tail_lines(diff_lines, MAX_TOOL_LINES)

    text = Text()
    if hidden:
        text.append(f"[... {hidden} more line(s) hidden]\n", style="dim")
    for line in diff_lines:
        if line.startswith(("+++", "---")):
            style = None
        elif line.startswith("+"):
            style = "black on green"
        elif line.startswith("-"):
            style = "white on red"
        else:
            style = None
        text.append(line + "\n", style=style)
    return Panel(text, title=title, border_style="white", title_align="left")


def reasoning_panel(text: str) -> Panel:
    """Orange/yellow panel showing the latest reasoning lines.

    The reasoning lines are shown as they arrive (they are never re-wrapped,
    so no word is split across lines); only the last lines that fit into
    the terminal window are kept, so the box scrolls smoothly with the
    growing stream instead of jumping around. A dim hint marks that more
    content is (or was) above the visible window.
    """
    max_lines = max(1, CONSOLE.height - 6)
    lines, hidden = tail_lines(text.splitlines(), max_lines)
    body = Text("\n".join(lines), style="orange1")
    if hidden > 0:
        body = Text.assemble(
            (f"[... {hidden} earlier line(s) hidden]\n", "dim orange1"), body
        )
    return Panel(
        body,
        # Truecolor hex, not the ANSI name: some terminals remap the
        # basic "yellow" (color 3) to brown (e.g. Solarized palettes),
        # while fixed colors like this render exactly.
        title="reasoning",
        border_style="#ffff55",
        title_align="left",
    )


def message_panel(content: str, title: str = "model") -> Panel:
    """Vivid violet panel around a message from the model."""
    return Panel(
        Text(content), title=title, border_style="dark_violet", title_align="left"
    )


def compaction_panel(content: str, title: str = "context compaction") -> Panel:
    """Cyan box around a compaction checkpoint summary."""
    return Panel(Text(content), title=title, border_style="cyan", title_align="left")


def docker_banner() -> Panel:
    """Red banner shown when the agent is not running inside a container."""
    return Panel(
        Text(
            "WARNING: not running inside a Docker container!\n"
            "Tool commands execute directly on this machine.",
            style="bold red",
        ),
        title="warning",
        border_style="red",
        title_align="left",
    )


def tool_panel(content: str, title: str) -> Panel:
    """White box around a plain tool result (capped to MAX_TOOL_LINES)."""
    return Panel(
        format_capped(content), title=title, border_style="white", title_align="left"
    )


def error_panel(content: str, title: str) -> Panel:
    """White box with the error message in red."""
    return Panel(
        Text(content, style="red"),
        title=title,
        border_style="white",
        title_align="left",
    )


def shell_panel(
    stdout: str, stderr: str, title: str = "run_shell", timed_out: bool = False
) -> Panel:
    """White box around shell output: stdout in green, stderr in red."""
    parts: list[RenderableType] = []
    if timed_out:
        parts.append(Text("timed out", style="bold red"))
    if stdout:
        parts.append(Text("stdout", style="bold green"))
        parts.append(format_capped(stdout, "green"))
    if stderr:
        parts.append(Text("stderr", style="bold red"))
        parts.append(format_capped(stderr, "red"))
    if not parts:
        parts.append(Text("(no output)", style="dim"))
    return Panel(Group(*parts), title=title, border_style="white", title_align="left")


def interrupt_hint(keys: str | None) -> str:
    """Rich markup hint shown next to the spinner while the run stops.

    It announces that pressing ``keys`` (e.g. ``ESC``) stops the run
    after the current step so more context can be given; the text is
    rendered yellow (see :class:`ElapsedSpinner`). The hex color is
    used instead of the ANSI name "yellow": some terminals remap the
    basic color 3 to brown (e.g. Solarized palettes), while this
    fixed truecolor renders exactly.
    """
    return f"[#ffff55]({keys}: stop after this step to add more context)[/]"


class ElapsedSpinner:
    """Spinner in a Live view that counts the elapsed waiting time.

    ``hint`` (an optional renderable built from the spinner's message) is
    rendered to the right of the elapsed time - the interruption notice
    uses it to tell the user that the run can be stopped.
    """

    def __init__(
        self,
        message: str,
        console: Console | None = None,
        interval: float = 0.1,
        hint=None,
    ):
        self._message = message
        self._console = console or CONSOLE
        self._interval = interval
        self._hint_factory = hint
        self._stop = threading.Event()
        self._live: Live | None = None
        self._thread: threading.Thread | None = None
        self._started_at = 0.0
        # One spinner instance for the whole run: its frame phase is anchored
        # at the first render, so the animation actually advances between
        # refreshes (a fresh instance per update would always render its
        # first frame and the spinner would never appear to spin).
        self._spinner: Spinner | None = None

    def _renderable(self):
        """The spinner with the current elapsed time (frame keeps spinning).

        The optional hint (an interruption notice built by the caller's
        hint factory, e.g. :func:`interrupt_hint`) is rendered to the
        right of the elapsed time in its own style; the factory may use
        rich markup (e.g. the yellow interruption hint) or plain text.

        The elapsed time and the hint are laid out in a grid table next
        to the spinner frame instead of being concatenated into one
        ``Text``: ``Spinner.render`` assembles its (cyan-styled) frame
        with the text via ``Text.assemble``, and rich 15 leaks that
        frame style into every styled span of the text (the yellow hint
        would render cyan-on-top-of-yellow, looking dim brown). Table
        cells keep their own styles, so the hint renders pure yellow.
        """
        elapsed = f"{self._message} ({time.monotonic() - self._started_at:.1f}s)"
        text: RenderableType
        if self._hint_factory is not None:
            hint = self._hint_factory(self._message)
            markup = isinstance(hint, str) and hint.startswith("[")
            hint_text = (
                Text.from_markup(hint) if markup else Text(hint, style="#ffff55")
            )
            table = Table.grid(padding=(0, 2))
            table.add_row(
                Text(elapsed, style="cyan"),
                hint_text,
            )
            text = table
        else:
            text = Text(elapsed, style="cyan")
        if self._spinner is None:
            self._spinner = Spinner("dots", text, style="cyan")
        else:
            self._spinner.update(text=text)
        # The hint text (None without a hint factory) is kept on the
        # spinner so the tests can assert on its style (the grid-table
        # layout hides the cells inside rich's internal storage).
        self.hint_text = hint_text if self._hint_factory is not None else None
        return self._spinner

    def _tick(self) -> None:
        while not self._stop.wait(self._interval):
            if self._live is not None:
                self._live.update(self._renderable())

    def start(self) -> None:
        if self._live is not None:
            return
        self._stop.clear()
        self._started_at = time.monotonic()
        self._spinner = None
        self._live = Live(
            self._renderable(),
            console=self._console,
            refresh_per_second=10,
        )
        self._thread = threading.Thread(target=self._tick, daemon=True)
        self._thread.start()
        self._live.start()

    def stop(self) -> None:
        if self._live is None:
            return
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=self._interval * 50)
        self._live.stop()
        self._live = None

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()


class LiveUpdate:
    """Live view whose renderable is rebuilt from the accumulated text.

    ``factory`` maps the accumulated text to a renderable (e.g. a panel);
    it is re-created on every update so the box can keep scrolling.
    """

    def __init__(self, factory, console: Console | None = None):
        self._factory = factory
        self._console = console or CONSOLE
        self._live: Live | None = None

    def update(self, text: str) -> None:
        renderable = self._factory(text)
        if self._live is None:
            self._live = Live(renderable, console=self._console)
            self._live.start()
        else:
            self._live.update(renderable)

    def stop(self) -> None:
        """End the live view, leaving the last renderable on the screen."""
        if self._live is not None:
            self._live.stop()
            self._live = None
