"""Rich terminal UI: panels, live reasoning view, elapsed spinner and diffs."""

import difflib
import threading
import time
from dataclasses import dataclass
from typing import Self

from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.panel import Panel
from rich.spinner import Spinner
from rich.text import Text

# Maximum number of lines shown per tool output. 0 means "show everything".
MAX_TOOL_LINES = 50

CONSOLE = Console()


@dataclass
class ToolOutput:
    """Result of a tool execution.

    ``content`` is fed back to the model, ``display`` is an optional rich
    renderable shown to the human in the terminal.
    """

    content: str
    display: RenderableType | None = None


def format_capped(text: str, style: str = "") -> Text:
    """Render ``text`` as a Text limited to MAX_TOOL_LINES lines.

    The last lines are kept (most recent output matters most); when lines had
    to be dropped, a dim note telling how many lines are hidden is prepended.
    If MAX_TOOL_LINES is 0, all lines are displayed.
    """
    lines = text.splitlines()
    hidden = 0
    if MAX_TOOL_LINES and len(lines) > MAX_TOOL_LINES:
        hidden = len(lines) - MAX_TOOL_LINES
        lines = lines[-MAX_TOOL_LINES:]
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
    hidden = 0
    if MAX_TOOL_LINES and len(diff_lines) > MAX_TOOL_LINES:
        hidden = len(diff_lines) - MAX_TOOL_LINES
        diff_lines = diff_lines[-MAX_TOOL_LINES:]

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

    Only the last lines that fit into the terminal window are kept, so the
    box keeps scrolling with the live reasoning stream.
    """
    lines = text.splitlines()
    max_lines = max(1, CONSOLE.height - 6)
    hidden = 0
    if len(lines) > max_lines:
        hidden = len(lines) - max_lines
        lines = lines[-max_lines:]
    body = Text("\n".join(lines), style="orange1")
    if hidden:
        body = Text.assemble(
            (f"[... {hidden} earlier line(s) hidden]\n", "dim orange1"), body
        )
    return Panel(body, title="reasoning", border_style="yellow", title_align="left")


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


class ElapsedSpinner:
    """Spinner in a Live view that counts the elapsed waiting time."""

    def __init__(
        self,
        message: str,
        console: Console | None = None,
        interval: float = 0.1,
    ):
        self._message = message
        self._console = console or CONSOLE
        self._interval = interval
        self._stop = threading.Event()
        self._live: Live | None = None
        self._thread: threading.Thread | None = None
        self._started_at = 0.0

    def _text(self) -> str:
        return f"{self._message} ({time.monotonic() - self._started_at:.1f}s)"

    def _tick(self) -> None:
        while not self._stop.wait(self._interval):
            if self._live is not None:
                self._live.update(Spinner("dots", self._text(), style="cyan"))

    def start(self) -> None:
        if self._live is not None:
            return
        self._stop.clear()
        self._started_at = time.monotonic()
        self._live = Live(
            Spinner("dots", self._text(), style="cyan"),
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
        if self._live is not None:
            self._live.stop()
            self._live = None
