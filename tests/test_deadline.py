"""Tests for the shared step-deadline watchdog machinery."""

import signal
import threading
import time
from unittest import mock

import pytest

from coding_harness import deadline as deadline_module
from coding_harness.deadline import (
    DeadlineExceeded,
    deadline_guard,
    inject_exception,
)


def test_guard_none_deadline_runs_unprotected():
    """No deadline: the section runs untouched."""
    with deadline_guard(None):
        assert True


def test_guard_past_deadline_runs_unprotected():
    """An already-passed deadline is the caller's check, not a crash."""
    with deadline_guard(time.monotonic() - 1):
        assert True


def test_guard_fires_on_a_blocking_section():
    """A section that outlives the deadline is aborted (SIGALRM path)."""
    with pytest.raises(DeadlineExceeded), deadline_guard(time.monotonic() + 0.1):
        time.sleep(1.0)


def test_guard_restores_the_alarm_handler():
    """The SIGALRM handler and the timer are restored afterwards."""
    original = signal.getsignal(signal.SIGALRM)
    timers: list = []
    with (
        mock.patch.object(
            deadline_module.signal, "setitimer", lambda which, secs: timers.append(secs)
        ),
        deadline_guard(time.monotonic() + 30),
    ):
        assert signal.getsignal(signal.SIGALRM) is not original
    assert signal.getsignal(signal.SIGALRM) is original
    # The timer is armed for the remaining time and cancelled at the end.
    assert timers and timers[0] > 0 and timers[-1] == 0


def test_guard_watchdog_fallback_without_signals(monkeypatch):
    """Without SIGALRM a watchdog thread injects the exception."""
    injected: list = []
    monkeypatch.setattr(
        deadline_module.signal,
        "signal",
        mock.Mock(side_effect=ValueError("main thread")),
    )
    monkeypatch.setattr(
        deadline_module,
        "inject_exception",
        lambda tid, exc: injected.append((tid, exc)) or True,
    )
    result: list = []

    def run():
        # The fake read cannot be broken by an injection (Python level),
        # so the section ends on its own - the watchdog must still be
        # cancelled cleanly.
        with deadline_guard(time.monotonic() + 5):
            time.sleep(0.3)
            result.append("done")

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout=3)
    assert not thread.is_alive()
    assert result == ["done"]
    assert injected == []  # the section ended before the deadline


def test_guard_watchdog_fallback_injects_on_timeout(monkeypatch):
    """The fallback watchdog injects DeadlineExceeded when it fires.

    The real injection is observed through a wrapper (the guarded thread
    blocks past the deadline; the injected exception ends it at its next
    bytecode boundary), so the whole fallback path - the watchdog, the
    injection and the join in the guarded thread - is exercised.
    """
    real_inject = deadline_module.inject_exception
    injected = threading.Event()

    def spy_inject(tid, exc):
        assert exc is DeadlineExceeded
        injected.set()
        return real_inject(tid, exc)

    monkeypatch.setattr(
        deadline_module.signal,
        "signal",
        mock.Mock(side_effect=ValueError("main thread")),
    )
    monkeypatch.setattr(deadline_module, "inject_exception", spy_inject)
    outcome: list = []

    def run():
        try:
            with deadline_guard(time.monotonic() + 0.1):
                time.sleep(1.0)  # the deadline passes inside the section
            outcome.append("no raise")
        except DeadlineExceeded:
            outcome.append("injected")

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout=3)
    assert not thread.is_alive()
    assert injected.is_set()
    assert outcome == ["injected"]


def test_inject_exception_reports_success_and_failures(monkeypatch):
    """The injection reports success, unknown threads and errors."""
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
    assert inject_exception(123, DeadlineExceeded) is True
    assert calls[-1][1].value is DeadlineExceeded
    assert inject_exception(456, DeadlineExceeded) is False
    assert inject_exception(789, DeadlineExceeded) is True
    assert undone == [789]
    assert calls[-1][1] is None
    monkeypatch.setattr(
        ctypes.pythonapi,
        "PyThreadState_SetAsyncExc",
        mock.Mock(side_effect=OSError("nope")),
    )
    assert inject_exception(1, DeadlineExceeded) is False


def test_raise_on_alarm():
    """The SIGALRM handler raises DeadlineExceeded."""
    with pytest.raises(DeadlineExceeded):
        deadline_module._raise_on_alarm(signal.SIGALRM, None)


def test_guard_watchdog_injects_when_no_signals(monkeypatch):
    """The fallback watchdog injects the exception into the thread.

    The signal setup fails (a non-main thread), so the watchdog thread
    takes over; the real injection fires at the section's next bytecode
    boundary and the section ends with DeadlineExceeded.
    """
    import threading

    monkeypatch.setattr(
        deadline_module.signal,
        "signal",
        mock.Mock(side_effect=ValueError("main thread")),
    )
    outcome: list = []

    def run():
        try:
            with deadline_guard(time.monotonic() + 0.1):
                time.sleep(1.0)  # the deadline passes inside the section
            outcome.append("no raise")
        except DeadlineExceeded:
            outcome.append("injected")

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout=3)
    assert not thread.is_alive()
    assert outcome == ["injected"]
