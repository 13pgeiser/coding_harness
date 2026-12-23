"""Tests for the rich terminal UI helpers in coding_harness.ui."""

import io
import time

from rich.console import Console
from rich.panel import Panel
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from coding_harness import ui


def make_console(height=25, width=80):
    return Console(file=io.StringIO(), height=height, width=width, force_terminal=False)


# --- format_capped ----------------------------------------------------------


def test_color_system_piped_stdout_stays_auto(monkeypatch):
    """Off a terminal (piped stdout) rich's auto-detection is kept."""
    monkeypatch.setattr(ui.sys.stdout, "isatty", lambda: False)
    monkeypatch.setenv("COLORTERM", "truecolor")
    assert ui._color_system() == "auto"


def test_color_system_terminal_forces_256(monkeypatch):
    """On a terminal without COLORTERM at least 256 colors are forced."""
    monkeypatch.setattr(ui.sys.stdout, "isatty", lambda: True)
    monkeypatch.delenv("COLORTERM", raising=False)
    assert ui._color_system() == "256"


def test_color_system_terminal_with_colorterm_is_truecolor(monkeypatch):
    """On a terminal advertising COLORTERM, truecolor is used."""
    monkeypatch.setattr(ui.sys.stdout, "isatty", lambda: True)
    monkeypatch.setenv("COLORTERM", "TrueColor")
    assert ui._color_system() == "truecolor"


def test_format_capped_short_text_unchanged():
    text = ui.format_capped("line1\nline2\n", "green")
    assert text.plain == "line1\nline2"
    assert text.style == "green"


def test_format_capped_keeps_tail_and_reports_hidden(monkeypatch):
    monkeypatch.setattr(ui, "MAX_TOOL_LINES", 3)
    text = ui.format_capped("a\nb\nc\nd\ne")
    assert "2 more line(s) hidden" in text.plain
    assert text.plain.endswith("c\nd\ne")


def test_format_capped_zero_means_all_lines(monkeypatch):
    monkeypatch.setattr(ui, "MAX_TOOL_LINES", 0)
    lines = "\n".join(f"line{i}" for i in range(200))
    text = ui.format_capped(lines)
    assert "hidden" not in text.plain
    assert text.plain.count("\n") == 199


# --- render_diff ------------------------------------------------------------


def test_render_diff_removed_red_added_green():
    panel = ui.render_diff("keep\nremoved\nkeep2", "keep\nadded\nkeep2", "f.txt")
    assert isinstance(panel, Panel)
    assert panel.border_style == "white"
    text = panel.renderable
    assert "-removed" in text.plain
    assert "+added" in text.plain
    styles = [str(span.style) for span in text.spans if span.style]
    assert "white on red" in styles
    assert "black on green" in styles


def test_render_diff_capped(monkeypatch):
    monkeypatch.setattr(ui, "MAX_TOOL_LINES", 5)
    old = "\n".join(f"line{i}" for i in range(20))
    new = "\n".join(f"LINE{i}" for i in range(20))
    panel = ui.render_diff(old, new, "big.txt")
    text = panel.renderable
    assert "more line(s) hidden" in text.plain
    assert text.plain.count("\n") <= 6


def test_render_diff_no_changes():
    panel = ui.render_diff("same", "same", "x")
    assert panel.renderable.plain == ""


# --- reasoning_panel --------------------------------------------------------


def test_reasoning_panel_colors(monkeypatch):
    monkeypatch.setattr(ui, "CONSOLE", make_console())
    panel = ui.reasoning_panel("thinking...")
    # Truecolor hex, not the ANSI name: some terminals remap the basic
    # "yellow" (color 3) to brown (e.g. Solarized palettes).
    assert panel.border_style == "#ffff55"
    assert panel.renderable.style == "orange1"
    assert panel.renderable.plain == "thinking..."


def test_reasoning_panel_keeps_latest_lines(monkeypatch):
    monkeypatch.setattr(ui, "CONSOLE", make_console(height=10))
    # height 10 -> max_lines = 4
    lines = "\n".join(f"reason {i}" for i in range(10))
    panel = ui.reasoning_panel(lines)
    assert "6 earlier line(s) hidden" in panel.renderable.plain
    assert panel.renderable.plain.endswith("reason 7\nreason 8\nreason 9")


# --- message / tool / error panels ------------------------------------------


def test_message_panel_violet():
    panel = ui.message_panel("hello")
    assert panel.border_style == "dark_violet"
    assert panel.renderable.plain == "hello"


def test_tool_panel_caps_content(monkeypatch):
    monkeypatch.setattr(ui, "MAX_TOOL_LINES", 2)
    panel = ui.tool_panel("a\nb\nc\nd", "read_file: f.txt")
    assert panel.border_style == "white"
    assert "2 more line(s) hidden" in panel.renderable.plain


def test_error_panel_red_text():
    panel = ui.error_panel("boom", "run_shell")
    assert panel.renderable.style == "red"


# --- shell_panel ------------------------------------------------------------


def test_shell_panel_stdout_green_stderr_red():
    panel = ui.shell_panel("out line", "err line")
    group = panel.renderable
    plain = "\n".join(str(part.plain) for part in group.renderables)
    assert "out line" in plain
    assert "err line" in plain
    styles = [str(getattr(part, "style", "")) for part in group.renderables]
    assert "green" in styles
    assert "red" in styles


def test_shell_panel_stderr_only():
    panel = ui.shell_panel("", "only error")
    plain = "\n".join(str(part.plain) for part in panel.renderable.renderables)
    assert "only error" in plain
    assert "stdout" not in plain


def test_shell_panel_no_output():
    panel = ui.shell_panel("", "")
    assert "(no output)" in str(panel.renderable.renderables[0].plain)


def test_shell_panel_marks_timeout():
    panel = ui.shell_panel("partial", "", timed_out=True)
    plain = "\n".join(str(part.plain) for part in panel.renderable.renderables)
    assert "timed out" in plain
    assert "partial" in plain


# --- ElapsedSpinner ---------------------------------------------------------


def test_spinner_counts_elapsed_time():
    spinner = ui.ElapsedSpinner(
        "Waiting for model", console=make_console(), interval=0.01
    )
    spinner.start()
    try:
        time.sleep(0.15)
        renderable = spinner._live._renderable
        assert isinstance(renderable, Spinner)
        assert renderable.text.plain.startswith("Waiting for model (")
        assert renderable.text.plain.endswith("s)")
    finally:
        spinner.stop()
    assert spinner._live is None


def test_spinner_start_is_idempotent_and_stop_without_start_is_noop():
    spinner = ui.ElapsedSpinner("x", console=make_console(), interval=0.01)
    spinner.stop()  # not started: no-op
    spinner.start()
    live = spinner._live
    spinner.start()  # already running: no-op
    assert spinner._live is live
    spinner.stop()


def test_spinner_context_manager():
    with ui.ElapsedSpinner("ctx", console=make_console(), interval=0.01) as spinner:
        assert spinner._live is not None
    assert spinner._live is None


def test_spinner_with_hint_shows_both_texts():
    """The hint is rendered next to the elapsed time (in its own style)."""
    spinner = ui.ElapsedSpinner(
        "Waiting for model",
        console=make_console(),
        interval=0.01,
        hint=lambda message: ui.interrupt_hint("ESC"),
    )
    spinner.start()
    try:
        renderable = spinner._live._renderable
        # The elapsed time and the hint are grid-table cells next to
        # the spinner frame (see ElapsedSpinner._renderable); the hint
        # text is also kept on the spinner for inspection.
        assert isinstance(renderable.text, Table)
        assert spinner.hint_text is not None
        assert "ESC" in spinner.hint_text.plain
        assert "stop after this step" in spinner.hint_text.plain
    finally:
        spinner.stop()


def test_spinner_hint_keeps_its_markup_style():
    """A markup hint (the yellow interruption notice) keeps its style."""
    console = make_console()
    spinner = ui.ElapsedSpinner(
        "Waiting for model",
        console=console,
        interval=0.01,
        hint=lambda message: ui.interrupt_hint("ESC"),
    )
    spinner._renderable()
    styles = {span.style for span in spinner.hint_text.spans}
    # Truecolor hex, not the ANSI name "yellow" (see interrupt_hint).
    assert "#ffff55" in styles
    # The markup was consumed: no tag leaks into the text.
    assert "[#ffff55]" not in spinner.hint_text.plain


def test_spinner_plain_hint_stays_yellow():
    """A plain (non-markup) hint keeps the default yellow styling."""
    spinner = ui.ElapsedSpinner(
        "Waiting for model",
        console=make_console(),
        interval=0.01,
        hint=lambda message: "plain hint",
    )
    spinner._renderable()
    assert spinner.hint_text.plain == "plain hint"
    assert spinner.hint_text.style == "#ffff55"


def test_interrupt_hint_text():
    hint = ui.interrupt_hint("ESC")
    assert hint == "[#ffff55](ESC: stop after this step to add more context)[/]"


# --- LiveUpdate -------------------------------------------------------------


def test_live_update_rebuilds_renderable_and_stops_once():
    console = make_console()
    live = ui.LiveUpdate(lambda text: Panel(Text(text)), console=console)
    live.update("first")
    assert isinstance(live._live._renderable, Panel)
    live.update("second")
    assert live._live._renderable.renderable.plain == "second"
    live.stop()
    assert live._live is None
    live.stop()  # no-op


def test_tool_output_dataclass():
    output = ui.ToolOutput(content="hi")
    assert output.content == "hi"
    assert output.display is None


def test_docker_banner_is_red():
    panel = ui.docker_banner()
    assert isinstance(panel, Panel)
    assert panel.border_style == "red"
    assert "Docker" in panel.renderable.plain
    assert str(panel.renderable.style) == "bold red"
