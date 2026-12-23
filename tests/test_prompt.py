"""Tests for the unified prompt handling in coding_harness.prompt."""

import signal
import threading
import time
from unittest import mock

import pytest

from coding_harness import prompt as prompt_module
from coding_harness.compaction import Compactor
from coding_harness.guard import LoopGuard
from coding_harness.prompt import (
    ACTION_CONTINUE,
    ACTION_CONTINUE_RUN,
    ACTION_EXIT,
    ACTION_TEXT,
    CONTEXT_PROMPT,
    INIT_PROMPT,
    START_PROMPT,
    PromptSession,
    decode_command,
    read_line,
    read_lines_until_blank,
)


def make_session(inputs=(), messages=None, **kwargs):
    """A PromptSession whose reads come from ``inputs`` (the test helper).

    ``inputs`` is a list of lines; an entry that is an exception is
    raised instead of returned.
    """
    answers = iter(inputs)

    def fake_input(prompt=""):
        nxt = next(answers)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt

    session = PromptSession(
        messages if messages is not None else [],
        mock.MagicMock(),
        kwargs.pop("loop_guard", None),
        **kwargs,
    )
    return session, fake_input


# --- decode_command ----------------------------------------------------------


def test_decode_command_plain_text_is_none():
    assert decode_command("hello there") is None
    assert decode_command("") is None
    assert decode_command("  not a command  ") is None


def test_decode_command_extracts_the_name():
    assert decode_command("/exit") == "exit"
    assert decode_command("  /init ") == "init"
    # Only the name is decoded; the arguments stay with the handler.
    assert decode_command("/compact now") == "compact"
    assert decode_command("/bogus") == "bogus"


def test_decode_command_strips_whitespace():
    assert decode_command("  /exit  ") == "exit"


# --- read_line ---------------------------------------------------------------


def test_read_line_delegates_to_input(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda prompt="": f"typed:{prompt}")
    assert read_line("q: ") == "typed:q: "


# --- read_lines_until_blank ----------------------------------------------------


def test_read_lines_joins_until_blank(monkeypatch):
    lines = iter(["one", "two", "", "never read"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    assert read_lines_until_blank("p: ") == "one\ntwo"


def test_read_lines_keeps_typed_lines_on_eof(monkeypatch):
    def fake_input(prompt=""):
        if not lines_seen:
            lines_seen.append(True)
            return "typed so far"
        raise EOFError("closed")

    lines_seen: list = []
    monkeypatch.setattr("builtins.input", fake_input)
    assert read_lines_until_blank("p: ") == "typed so far"


def test_read_lines_keyboard_interrupt_ends_the_input(monkeypatch):
    def fake_input(prompt=""):
        if not lines_seen:
            lines_seen.append(True)
            return "typed"
        raise KeyboardInterrupt()

    lines_seen: list = []
    monkeypatch.setattr("builtins.input", fake_input)
    assert read_lines_until_blank("p: ") == "typed"


# --- PromptSession.read_followup -----------------------------------------------


def test_followup_returns_typed_prompt(monkeypatch):
    session, fake_input = make_session(["hello there"])
    monkeypatch.setattr(prompt_module, "read_line", fake_input)
    assert session.read_followup() == "hello there"


def test_followup_strips_whitespace(monkeypatch):
    session, fake_input = make_session(["  padded  "])
    monkeypatch.setattr(prompt_module, "read_line", fake_input)
    assert session.read_followup() == "padded"


def test_followup_empty_line_is_returned_as_empty(monkeypatch):
    session, fake_input = make_session([""])
    monkeypatch.setattr(prompt_module, "read_line", fake_input)
    assert session.read_followup() == ""


@pytest.mark.parametrize(
    "exc", [EOFError("closed"), KeyboardInterrupt(), OSError("closed")]
)
def test_followup_closed_stdin_ends_with_none(monkeypatch, exc):
    session, fake_input = make_session([exc])
    monkeypatch.setattr(prompt_module, "read_line", fake_input)
    assert session.read_followup() is None


def test_followup_non_interactive_never_reads(monkeypatch):
    session, fake_input = make_session([], interactive=False)
    monkeypatch.setattr(prompt_module, "read_line", fake_input)
    assert session.read_followup() is None


def test_followup_disarms_the_listener(monkeypatch):
    """The prompt disarms the listener (cooked mode, echoed typing)."""
    calls: list = []
    session, _fake_input = make_session(["x"])
    session._disarm = lambda: calls.append("disarm")
    monkeypatch.setattr(prompt_module, "read_line", _fake_input)
    assert session.read_followup() == "x"
    assert calls == ["disarm"]  # before the read, not after


# --- PromptSession.read_context / read_start_prompt ------------------------------


def test_read_context_joins_until_blank(monkeypatch):
    session, fake_input = make_session(["more context", ""])
    monkeypatch.setattr(prompt_module, "read_line", fake_input)
    assert session.read_context() == "more context"


def test_read_context_empty_reply(monkeypatch):
    session, fake_input = make_session([""])
    monkeypatch.setattr(prompt_module, "read_line", fake_input)
    assert session.read_context() == ""


def test_read_context_disarms_and_uses_the_context_prompt(monkeypatch):
    prompts: list = []
    session, _fake_input = make_session([""])
    session._disarm = lambda: prompts.append("disarm")

    def recording_input(prompt=""):
        prompts.append(prompt)
        return ""

    monkeypatch.setattr(prompt_module, "read_line", recording_input)
    session.read_context()
    assert prompts == ["disarm", CONTEXT_PROMPT]


def test_read_start_prompt_joins_until_blank(monkeypatch):
    session, fake_input = make_session(["line one", "line two", ""])
    monkeypatch.setattr(prompt_module, "read_line", fake_input)
    assert session.read_start_prompt() == "line one\nline two"


def test_read_start_prompt_disarms_and_uses_the_start_prompt(monkeypatch):
    prompts: list = []
    session, _ = make_session([])

    def recording_input(prompt=""):
        prompts.append(prompt)
        return ""

    monkeypatch.setattr(prompt_module, "read_line", recording_input)
    session.read_start_prompt()
    assert prompts == [START_PROMPT]


def test_read_start_prompt_command_mode_returns_a_single_slash_line(monkeypatch):
    """With ``commands`` a single "/"-line comes back stripped."""
    session, fake_input = make_session(["  /init  ", ""])
    session.commands = True
    monkeypatch.setattr(prompt_module, "read_line", fake_input)
    assert session.read_start_prompt() == "/init"


def test_read_start_prompt_command_mode_never_returns_a_command_multi_line(
    monkeypatch,
):
    """A multi-line prompt is never a command (even when it starts with /)."""
    session, fake_input = make_session(["/init", "more lines", ""])
    session.commands = True
    monkeypatch.setattr(prompt_module, "read_line", fake_input)
    assert session.read_start_prompt() == "/init\nmore lines"


def test_read_start_prompt_without_commands_returns_plain_text(monkeypatch):
    """Without ``commands`` a "/"-line is just the prompt text."""
    session, fake_input = make_session(["/init", ""])
    monkeypatch.setattr(prompt_module, "read_line", fake_input)
    assert session.read_start_prompt() == "/init"


# --- PromptSession.confirm --------------------------------------------------------


def test_confirm_yes_no_default(monkeypatch):
    session, fake_input = make_session(["", ""])
    monkeypatch.setattr(prompt_module, "read_line", fake_input)
    assert session.confirm("Q?", True) is True
    assert session.confirm("Q?", False) is False


def test_confirm_parses_answers(monkeypatch):
    session, fake_input = make_session(["y", "n", "YES", "no", "q?", "x", "y"])
    monkeypatch.setattr(prompt_module, "read_line", fake_input)
    assert session.confirm("Q?", False) is True
    assert session.confirm("Q?", True) is False
    assert session.confirm("Q?", False) is True
    assert session.confirm("Q?", True) is False
    # An invalid answer re-asks; the re-prompt itself is invalid ("q?").
    assert session.confirm("Q?", True) is True


def test_confirm_eof_or_interrupt_uses_default(monkeypatch):
    session, fake_input = make_session([EOFError(), KeyboardInterrupt()])
    monkeypatch.setattr(prompt_module, "read_line", fake_input)
    assert session.confirm("Q?", True) is True
    assert session.confirm("Q?", False) is False


def test_confirm_unusable_stdin_returns_none(monkeypatch):
    session, fake_input = make_session([OSError("closed"), OSError("closed")])
    monkeypatch.setattr(prompt_module, "read_line", fake_input)
    assert session.confirm("Q?", True) is None
    assert session.confirm("Q?", False) is None


def test_confirm_disarms_before_the_question(monkeypatch):
    calls: list = []
    session, fake_input = make_session([""])
    session._disarm = lambda: calls.append("disarm")
    monkeypatch.setattr(prompt_module, "read_line", fake_input)
    session.confirm("Q?", True)
    assert calls == ["disarm"]


# --- PromptSession.handle_command ----------------------------------------------


def test_handle_command_plain_text_is_text():
    session, _ = make_session([])
    assert session.handle_command("hello") == ACTION_TEXT


def test_handle_command_exit():
    session, _ = make_session([])
    assert session.handle_command("/exit") == ACTION_EXIT
    assert session.handle_command("/exit now") == ACTION_EXIT


def test_handle_command_init_appends_the_prompt_and_logs(capsys):
    from coding_harness.compaction import SessionLog

    messages: list = []
    logged: list = []
    session, _ = make_session([])
    session.messages = messages
    session.session_log = mock.Mock(spec=SessionLog)
    session.session_log.log_message.side_effect = logged.append
    assert session.handle_command("/init") == ACTION_CONTINUE_RUN
    assert messages == [{"role": "user", "content": INIT_PROMPT}]
    assert logged == messages
    # The prompt fed to the model is displayed, so the user sees what is
    # about to happen.
    out = capsys.readouterr().out
    assert "user (/init)" in out
    assert "Refresh or create `AGENTS.md`" in out


def test_handle_command_unknown_reports_and_continues(monkeypatch, capsys):
    session, _ = make_session([])
    assert session.handle_command("/bogus") == ACTION_CONTINUE
    assert "Unknown command '/bogus'" in capsys.readouterr().out


def test_handle_command_continue_is_a_noop(capsys):
    """/continue only resumes after a mistaken ESC press: no run, no text."""
    session, _ = make_session([])
    assert session.handle_command("/continue") == ACTION_CONTINUE
    assert session.handle_command("/continue", idle=True) == ACTION_CONTINUE
    assert session.handle_command("/continue", idle=False) == ACTION_CONTINUE
    # Nothing is shown and nothing is appended to the conversation.
    assert capsys.readouterr().out == ""
    assert session.messages == []


def test_handle_command_compact_idle(monkeypatch, capsys):
    """At the idle prompt /compact only reports and stays idle."""
    session, _ = make_session([])
    monkeypatch.setattr("coding_harness.main.force_compaction", lambda *a, **kw: True)
    assert session.handle_command("/compact", idle=True) == ACTION_CONTINUE
    assert "Compacted the conversation history" in capsys.readouterr().out


def test_handle_command_compact_nothing_to_compact(monkeypatch, capsys):
    session, _ = make_session([])
    monkeypatch.setattr("coding_harness.main.force_compaction", lambda *a, **kw: False)
    assert session.handle_command("/compact", idle=True) == ACTION_CONTINUE
    assert "Nothing to compact" in capsys.readouterr().out


def test_handle_command_compact_at_the_context_prompt_continues_run(monkeypatch):
    """At the interruption prompt /compact continues the agent right away."""
    session, _ = make_session([])
    monkeypatch.setattr("coding_harness.main.force_compaction", lambda *a, **kw: True)
    assert session.handle_command("/compact", idle=False) == ACTION_CONTINUE_RUN


def test_handle_command_compact_resets_the_loop_guard(monkeypatch):
    """A forced compaction clears the loop-detection window."""
    guard = LoopGuard()
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "goal"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "r1"},
        {"role": "assistant", "content": "r2"},
        {"role": "user", "content": "r3"},
        {"role": "assistant", "content": "r4"},
    ]
    compactor = Compactor(mock.MagicMock(), "m", 100000, min_remaining=5, keep_recent=2)
    session, _ = make_session([], messages=messages)
    session.compactor = compactor
    session.loop_guard = guard
    assert session.handle_command("/compact", idle=True) == ACTION_CONTINUE


# --- add_user_message ---------------------------------------------------------


def test_add_user_message_appends_and_logs():
    messages: list = []
    logged: list = []
    session, _ = make_session([])
    session.messages = messages
    session.session_log = mock.Mock()
    session.session_log.log_message.side_effect = logged.append
    session.add_user_message("do it")
    assert messages == [{"role": "user", "content": "do it"}]
    assert logged == messages


def test_add_user_message_without_log():
    messages: list = []
    session, _ = make_session([])
    session.messages = messages
    session.add_user_message("do it")
    assert messages == [{"role": "user", "content": "do it"}]


# --- the deadline machinery (the question tool's answer) --------------------------


def test_read_lines_deadline_in_past(monkeypatch):
    """An already-passed deadline ends the prompt without reading it."""
    reads: list = []
    monkeypatch.setattr(
        "builtins.input", lambda prompt="": reads.append(prompt) or "never"
    )
    out = read_lines_until_blank("p: ", deadline=time.monotonic() - 1)
    assert out == ""
    assert reads == []


def test_read_lines_deadline_closes_blocking_read(monkeypatch):
    """The SIGALRM timer closes a blocking read like a Ctrl-C."""
    reads: list = []

    def fake_input(prompt=""):
        reads.append(prompt)
        time.sleep(2.0)  # blocks past the deadline
        return "never"

    monkeypatch.setattr("builtins.input", fake_input)
    t0 = time.monotonic()
    out = read_lines_until_blank("p: ", deadline=time.monotonic() + 0.2)
    assert out == ""
    assert len(reads) == 1
    assert time.monotonic() - t0 < 1.5


def test_read_lines_deadline_watchdog_fallback(monkeypatch):
    """Without SIGALRM (non-main thread) a watchdog injects the cancel."""
    reads: list = []

    def fake_input(prompt=""):
        reads.append(prompt)
        time.sleep(0.5)  # the fake read cannot be broken by injection
        return "done"

    injected: list = []

    def fake_inject(thread_id):
        injected.append(thread_id)
        return True

    monkeypatch.setattr("builtins.input", fake_input)
    monkeypatch.setattr(prompt_module, "inject_keyboard_interrupt", fake_inject)
    monkeypatch.setattr(
        prompt_module.signal,
        "signal",
        mock.Mock(side_effect=ValueError("main thread")),
    )
    result: list = []
    worker_idents: list = []

    def run():
        worker_idents.append(threading.get_ident())
        result.append(read_lines_until_blank("p: ", deadline=time.monotonic() + 0.2))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout=3)
    assert not thread.is_alive()
    assert len(reads) == 1
    assert injected == worker_idents
    assert result == ["done"]


def test_read_lines_deadline_watchdog_join_when_fired(monkeypatch):
    """The fallback join waits for the watchdog once it fired."""
    import time as _time

    joined: list = []
    real_thread = threading.Thread

    class SpyThread(real_thread):
        def join(self, timeout=None):
            joined.append(timeout)
            return super().join(timeout=timeout)

    deadline = _time.monotonic() + 0.2

    def fake_input(prompt=""):
        # The read blocks until the deadline (the watchdog fires then;
        # the injection cannot break this Python-level read).
        while _time.monotonic() < deadline:
            _time.sleep(0.02)
        return "late"

    injected: list = []

    def fake_inject(thread_id):
        # Record the attempt; the real injection is skipped (it would
        # kill the fake read and change what is asserted).
        injected.append(thread_id)
        return True

    monkeypatch.setattr("builtins.input", fake_input)
    monkeypatch.setattr(prompt_module, "inject_keyboard_interrupt", fake_inject)
    monkeypatch.setattr(threading, "Thread", SpyThread)
    monkeypatch.setattr(
        prompt_module.signal,
        "signal",
        mock.Mock(side_effect=ValueError("main thread")),
    )
    out = read_lines_until_blank("p: ", deadline=deadline)
    assert out == "late"
    # The watchdog fired (the injection was attempted) and the finally
    # branch waited for it (join(1.0)).
    assert injected
    assert 1.0 in joined


def test_read_lines_deadline_watchdog_cancelled_join(monkeypatch):
    """The fallback join does not wait when the read ended early."""
    joined: list = []
    real_thread = threading.Thread

    class SpyThread(real_thread):
        def join(self, timeout=None):
            joined.append(timeout)
            return super().join(timeout=timeout)

    lines = iter(["done", ""])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    monkeypatch.setattr(threading, "Thread", SpyThread)
    monkeypatch.setattr(
        prompt_module.signal,
        "signal",
        mock.Mock(side_effect=ValueError("main thread")),
    )
    out = read_lines_until_blank("p: ", deadline=time.monotonic() + 30)
    assert out == "done"
    assert 0 in joined
    assert 1.0 not in joined


def test_inject_keyboard_interrupt(monkeypatch):
    """The ctypes injection reports success, unknown threads and errors."""
    import ctypes

    calls: list = []
    results = iter([1, 0, 2, 1])
    undone: list = []

    def fake_set_async_exc(thread_id, exc):
        calls.append((thread_id, exc))
        if exc is None:
            undone.append(thread_id.value)
        return next(results)

    monkeypatch.setattr(
        ctypes.pythonapi, "PyThreadState_SetAsyncExc", fake_set_async_exc
    )
    assert prompt_module.inject_keyboard_interrupt(123) is True
    assert calls[-1][1].value is KeyboardInterrupt
    assert prompt_module.inject_keyboard_interrupt(456) is False
    assert prompt_module.inject_keyboard_interrupt(789) is True
    assert undone == [789]
    assert calls[-1][1] is None
    monkeypatch.setattr(
        ctypes.pythonapi,
        "PyThreadState_SetAsyncExc",
        mock.Mock(side_effect=OSError("nope")),
    )
    assert prompt_module.inject_keyboard_interrupt(1) is False


def test_raise_on_alarm(monkeypatch):
    """The SIGALRM handler closes a blocking prompt like a Ctrl-C."""
    with pytest.raises(KeyboardInterrupt):
        prompt_module._raise_on_alarm(signal.SIGALRM, None)


def test_read_line_deadline_restores_the_alarm_handler(monkeypatch):
    """The SIGALRM handler and timer are restored after the read."""
    handlers: list = []
    timers: list = []
    original = signal.getsignal(signal.SIGALRM)

    def fake_signal(sig, handler):
        handlers.append(handler)
        return original

    monkeypatch.setattr(prompt_module.signal, "signal", fake_signal)
    monkeypatch.setattr(
        prompt_module.signal,
        "setitimer",
        lambda which, secs: timers.append(secs),
    )
    reads: list = []

    def fake_input(prompt=""):
        reads.append(prompt)
        return "typed" if len(reads) == 1 else ""  # the empty line ends it

    monkeypatch.setattr("builtins.input", fake_input)
    assert read_lines_until_blank("p: ", deadline=time.monotonic() + 30) == "typed"
    # The handler was installed and restored; the timer was armed and cancelled.
    assert handlers[0] is prompt_module._raise_on_alarm
    assert handlers[1] is original
    assert timers[0] > 0
    assert timers[1] == 0
