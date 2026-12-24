"""The shared step-deadline watchdog machinery.

Every blocking phase of a step (the streaming model request, the context
compaction - pruning and its chunked summarization calls - and the
prompt reads that can wait forever) runs under a deadline derived from
``--step-timeout``: a real alarm timer (SIGALRM interrupting the blocking
call, socket reads included, via EINTR) raises :exc:`DeadlineExceeded`
when the deadline passes, so no phase can stall the run indefinitely
(the 1800s default is a true watchdog for *every* phase, not only for
the streaming loop's chunk checks).

Where no signal is available (a non-main thread, Windows) a watchdog
thread injects the exception into the guarded thread instead (best
effort: it fires at its next bytecode boundary) - the same fallback the
prompt reads have always used.
"""

from __future__ import annotations

import contextlib
import ctypes
import signal
import threading
import time


class DeadlineExceeded(Exception):
    """A blocking section ran past its deadline (a ``time.monotonic()`` value)."""


def inject_exception(thread_id: int, exc_type: type) -> bool:
    """Raise ``exc_type`` into thread ``thread_id`` (best effort).

    An exception raised in another thread only kills that thread, so the
    injection goes through the CPython async-exception API instead. It
    fires at the next bytecode boundary of the target thread. Returns
    True when the exception was injected.
    """
    try:
        count = ctypes.pythonapi.PyThreadState_SetAsyncExc(
            ctypes.c_long(thread_id), ctypes.py_object(exc_type)
        )
    except (OSError, AttributeError):
        return False
    if count == 0:
        return False
    if count > 1:
        # Should not happen (one thread id), but undo the partial set.
        ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_long(thread_id), None)
    return True


def _raise_on_alarm(signum, frame):
    """The SIGALRM handler of a deadline guard: end the section."""
    raise DeadlineExceeded


@contextlib.contextmanager
def deadline_guard(deadline: float | None = None):
    """Abort the wrapped blocking section when ``deadline`` passes.

    A passed deadline raises :exc:`DeadlineExceeded` inside the guarded
    block, so even a blocking LLM request that never returns its first
    chunk cannot stall the run forever. A ``deadline`` of None (or
    already passed at entry) runs the section unprotected: a missing
    deadline is never a cancellation, and an already-passed one is the
    caller's check to make.
    """
    if deadline is None:
        yield
        return
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        yield
        return
    try:
        old_handler = signal.signal(signal.SIGALRM, _raise_on_alarm)
    except (ValueError, OSError, AttributeError):
        old_handler = None  # not the main thread (or no SIGALRM): fall back
    if old_handler is not None:
        try:
            signal.setitimer(signal.ITIMER_REAL, remaining)
            yield
        finally:
            # ITIMER_REAL is one-shot, so cancel-then-restore is safe even
            # if the alarm fired in between.
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)
        return
    # Fallback: a watchdog thread injects the exception when the deadline
    # passes. The timer is cancelled as soon as the section ends, so the
    # join below never waits for nothing.
    stopped = threading.Event()
    fired = threading.Event()
    target = threading.get_ident()
    watchdog = None  # bound by the fallback below

    def _watch():
        if stopped.wait(timeout=remaining):
            return
        fired.set()
        inject_exception(target, DeadlineExceeded)

    watchdog = threading.Thread(target=_watch, daemon=True)
    watchdog.start()
    try:
        yield
    finally:
        stopped.set()
        if not fired.is_set():
            # The section ended before the deadline: no injection to wait
            # for, the watchdog exits on its own.
            watchdog.join(timeout=0)
        else:
            watchdog.join(timeout=1.0)
