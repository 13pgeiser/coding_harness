"""Tests for the interruption support in coding_harness.interrupt."""

import threading
import time

import pytest

from coding_harness import interrupt as interrupt_mod
from coding_harness.interrupt import (
    InterruptListener,
    InterruptRequest,
    _read_key,
    ask_interruption,
    key_hint,
)


class FakeRaw:
    """A stdin stand-in for the key listener: serves pre-set bytes.

    ``chunks`` are the byte strings handed out by one ``os.read()`` each;
    ``select`` reports readability (once, or always).
    """

    def __init__(self, chunks=(), readable=True, is_tty=True, fail=False):
        self._chunks = list(chunks)
        self._readable = readable
        self._is_tty = is_tty
        self._fail = fail

    def isatty(self):
        if self._fail:
            raise OSError("stdin closed")
        return self._is_tty

    def fileno(self):
        if self._fail:
            raise OSError("stdin closed")
        return 0

    def read_chunk(self, count):
        if self._fail:
            raise OSError("stdin closed")
        if self._chunks:
            return self._chunks.pop(0)[:count] or b""
        return b""


class FakeSelect:
    """Stand-in for ``select``: decides which fd look readable."""

    def __init__(self, readable):
        self._readable = readable

    def __call__(self, fds, w, x, timeout):
        ready = [fd for fd in fds if self._readable(fd)]
        return ready, [], []


class FakeTermios:
    """A termios stand-in that records the attribute exchanges.

    ``fail_set`` makes every tcsetattr raise; ``fail_set_after`` makes
    it raise only from the Nth call on (so arm() can succeed and the
    failure happens at disarm time).
    """

    TCSADRAIN = 1
    ISIG = 0o1  # any distinct bit; the fake attribute list is just a list

    def __init__(self, fail_set=False, fail_set_after=None):
        self.calls = []
        self._fail_set = fail_set
        self._fail_set_after = fail_set_after

    def tcgetattr(self, fd):
        self.calls.append(("get", fd))
        # arm() only touches index 3 (the lflag: ISIG and friends), which
        # must be an int; the other entries are never inspected.
        return [0, 0, 0, 0, [], []]

    def tcsetattr(self, fd, when, attrs):
        self.calls.append(("set", fd, tuple(attrs)))
        sets = sum(1 for call in self.calls if call[0] == "set")
        if self._fail_set:
            raise OSError("no terminal")
        if self._fail_set_after is not None and sets >= self._fail_set_after:
            raise OSError("no terminal")


@pytest.fixture
def fake_os(monkeypatch):
    """Replace the listener's os/select access with a fake raw stdin."""
    raw = FakeRaw(chunks=[b"\x03"])

    class FakeOS:
        def read(self, fd, count):
            return raw.read_chunk(count)

    class FakeSelectModule:
        def select(self, fds, w, x, timeout):
            return FakeSelect(lambda fd: fd is raw)(fds, w, x, timeout)

    monkeypatch.setattr(interrupt_mod, "sys", type("sys", (), {"stdin": raw})())
    monkeypatch.setattr(interrupt_mod, "os", FakeOS())
    monkeypatch.setattr(interrupt_mod, "select", FakeSelectModule())
    return raw


def make_listener(
    monkeypatch, termios=None, tty=None, chunks=(b"\x1b",), real_thread=False
):
    """A listener wired to a fake raw stdin and (optional) fake termios."""
    raw = FakeRaw(chunks=list(chunks))

    class FakeOS:
        def read(self, fd, count):
            return raw.read_chunk(count)

    class FakeSelectModule:
        def select(self, fds, w, x, timeout):
            return FakeSelect(lambda fd: fd is raw)(fds, w, x, timeout)

    monkeypatch.setattr(interrupt_mod, "sys", type("sys", (), {"stdin": raw})())
    monkeypatch.setattr(interrupt_mod, "os", FakeOS())
    monkeypatch.setattr(interrupt_mod, "select", FakeSelectModule())
    if termios is not None:
        monkeypatch.setattr(interrupt_mod, "termios", termios)
    if tty is not None:
        monkeypatch.setattr(interrupt_mod, "tty", tty)
    if not real_thread:
        # Deterministic: the listener loop runs synchronously on start().
        monkeypatch.setattr(interrupt_mod.threading, "Thread", DummyThread)
    triggered = []
    listener = InterruptListener(
        InterruptRequest(), lambda raw_: triggered.append(raw_)
    )
    return listener, raw, triggered


def poll_until(predicate, timeout=2.0):
    """Wait (on the main thread) until ``predicate`` holds or timeout."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


class DummyThread:
    """A thread stand-in: start() is a no-op; the tests drive the
    listener loop themselves via ``listener._run()`` (deterministic - a
    synchronous start() would run the loop before arm() is called and
    never return)."""

    def __init__(self, target, args=(), daemon=None):
        self._target = target
        self._args = args
        self.daemon = daemon

    def start(self):
        pass

    def join(self, timeout=None):
        pass

    def is_alive(self):
        return False


# --- InterruptRequest -------------------------------------------------------


def test_interrupt_request_starts_empty():
    request = InterruptRequest()
    assert not request.requested
    assert request.text is None
    assert request.take() == (False, None)


def test_interrupt_request_stores_and_clears():
    request = InterruptRequest()
    request.request("more context")
    assert request.requested
    assert request.take() == (True, "more context")
    assert not request.requested
    assert request.take() == (False, None)


# --- key_hint ---------------------------------------------------------------


def test_key_hint_on_tty(monkeypatch):
    # The hint needs the session gate open (an interactive session).
    monkeypatch.setattr(interrupt_mod, "_INTERACTIVE", True)
    monkeypatch.setattr(interrupt_mod.sys, "stdin", FakeRaw(is_tty=True), raising=False)
    assert key_hint() == interrupt_mod.KEY_HINT
    assert interrupt_mod.KEY_HINT == "ESC"


def test_key_hint_without_interactive_session(monkeypatch):
    """With --exit (the gate closed) no hint is shown, even on a tty."""
    monkeypatch.setattr(interrupt_mod, "_INTERACTIVE", False)
    monkeypatch.setattr(interrupt_mod.sys, "stdin", FakeRaw(is_tty=True), raising=False)
    assert key_hint() is None


def test_key_hint_without_tty(monkeypatch):
    monkeypatch.setattr(interrupt_mod, "_INTERACTIVE", True)
    monkeypatch.setattr(
        interrupt_mod, "sys", type("sys", (), {"stdin": FakeRaw(is_tty=False)})()
    )
    assert key_hint() is None


def test_key_hint_broken_stdin(monkeypatch):
    monkeypatch.setattr(interrupt_mod, "_INTERACTIVE", True)
    monkeypatch.setattr(
        interrupt_mod, "sys", type("sys", (), {"stdin": FakeRaw(fail=True)})()
    )
    assert key_hint() is None


# --- ask_interruption -------------------------------------------------------


def test_ask_interruption_queues_typed_lines(monkeypatch):
    request = InterruptRequest()
    lines = []
    prompts = []

    def fake_input(prompt=""):
        prompts.append(prompt)
        return "extra" if len(lines) < 1 else ""

    monkeypatch.setattr("builtins.input", fake_input)
    prompt = ask_interruption(request, lines)
    assert lines == ["extra"]
    assert request.pending
    assert request.answered
    assert request.text == "extra"
    assert request.requested
    from coding_harness import prompt as prompt_module

    # The shared context prompt is used (shown for every typed line).
    assert prompt == prompt_module.CONTEXT_PROMPT
    assert prompts == [prompt_module.CONTEXT_PROMPT, prompt_module.CONTEXT_PROMPT]


def test_ask_interruption_empty_reply_still_requests(monkeypatch):
    request = InterruptRequest()
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    ask_interruption(request)
    assert request.pending
    assert request.answered
    assert request.text == ""
    # An empty reply is not a follow-up message to deliver.
    assert not request.requested


def test_ask_interruption_eof_keeps_typed_lines(monkeypatch):
    request = InterruptRequest()
    lines = []

    def fake_input(prompt=""):
        if not lines:
            return "first"
        raise EOFError("stdin closed")

    monkeypatch.setattr("builtins.input", fake_input)
    ask_interruption(request, lines)
    assert lines == ["first"]
    assert request.text == "first"
    assert request.answered


def test_ask_interruption_keyboard_interrupt_keeps_typed_lines(monkeypatch):
    request = InterruptRequest()
    lines = []

    def fake_input(prompt=""):
        if not lines:
            return "first"
        raise KeyboardInterrupt()

    monkeypatch.setattr("builtins.input", fake_input)
    ask_interruption(request, lines)
    assert lines == ["first"]
    assert request.text == "first"
    assert request.answered


# --- _read_key --------------------------------------------------------------


def test_read_key_timeout_returns_none(monkeypatch, fake_os):
    fake_os._chunks = []
    assert _read_key(fake_os) is None


def test_read_key_ctrl_c_is_not_a_key_press(fake_os):
    """A Ctrl-C byte never arrives as a key press (ISIG turns it into a signal)."""
    fake_os._chunks = [b"\x03"]
    assert _read_key(fake_os) is None


def test_read_key_lone_esc(fake_os):
    fake_os._chunks = [b"\x1b", b"\x03"]
    assert _read_key(fake_os) == "esc"


def test_read_key_escape_sequence_is_ignored(monkeypatch, fake_os):
    # ESC followed by sequence bytes: not a plain ESC press.
    monkeypatch.setattr(
        interrupt_mod, "select", type("m", (), {"select": FakeSelect(lambda fd: True)})
    )
    fake_os._chunks = [b"\x1b[A"]
    assert _read_key(fake_os) is None


def test_read_key_plain_chars_are_ignored(monkeypatch, fake_os):
    fake_os._chunks = [b"hello"]
    assert _read_key(fake_os) is None


def test_read_key_oserror_propagates(monkeypatch, fake_os):
    # The listener loop catches it; _read_key itself lets it through.
    monkeypatch.setattr(
        interrupt_mod,
        "os",
        type(
            "os",
            (),
            {
                "read": staticmethod(
                    lambda fd, n: (_ for _ in ()).throw(OSError("gone"))
                )
            },
        )(),
    )
    with pytest.raises(OSError):
        _read_key(fake_os)


def test_read_key_no_key_within_poll_interval(monkeypatch, fake_os):
    # select() reports nothing readable: no key press arrived.
    monkeypatch.setattr(
        interrupt_mod,
        "select",
        type("m", (), {"select": staticmethod(lambda fds, w, x, t: ([], [], []))})(),
    )
    assert _read_key(fake_os) is None


# --- InterruptListener.arm / disarm ------------------------------------------


def test_arm_sets_cbreak_on_the_calling_thread(monkeypatch):
    """The cbreak mode is armed synchronously (no race with SIGINT)."""
    termios = FakeTermios()
    listener, _raw, _ = make_listener(
        monkeypatch, termios=termios, tty=type("tty", (), {"cfmakecbreak": None})
    )
    # cfmakecbreak is called on a list; emulate the real module function.
    monkeypatch.setattr(
        interrupt_mod.tty, "cfmakecbreak", lambda attrs: attrs.clear(), raising=True
    )
    listener.arm()
    assert listener.armed.is_set()
    kinds = [call[0] for call in termios.calls]
    assert kinds == ["get", "set"]  # read the attributes, then arm cbreak


def test_arm_without_termios_module(monkeypatch):
    monkeypatch.setattr(interrupt_mod, "termios", None)
    listener, _, _ = make_listener(monkeypatch)
    listener.arm()
    assert listener.armed.is_set()


def test_arm_on_piped_stdin_does_nothing(monkeypatch):
    listener, raw, _ = make_listener(monkeypatch, termios=FakeTermios())
    raw._is_tty = False
    listener.arm()
    assert not listener.armed.is_set()


def test_arm_error_leaves_it_disarmed(monkeypatch):
    class BadTermios:
        TCSADRAIN = 1

        @staticmethod
        def tcgetattr(fd):
            raise OSError("no terminal")

        @staticmethod
        def tcsetattr(fd, when, attrs):
            raise OSError("no terminal")

    listener, _, _ = make_listener(monkeypatch, termios=BadTermios())
    listener.arm()
    assert not listener.armed.is_set()


def test_disarm_restores_the_saved_attributes(monkeypatch):
    termios = FakeTermios()
    listener, _raw, _ = make_listener(monkeypatch, termios=termios)
    monkeypatch.setattr(
        interrupt_mod.tty, "cfmakecbreak", lambda attrs: None, raising=True
    )
    listener.arm()
    listener.disarm()
    assert not listener.armed.is_set()
    # The cooked attributes saved at arm time are restored at disarm.
    assert ("set", 0, (0, 0, 0, 0, [], [])) in termios.calls


def test_disarm_without_arm_is_quiet(monkeypatch):
    termios = FakeTermios()
    listener, _, _ = make_listener(monkeypatch, termios=termios)
    listener.disarm()
    assert termios.calls == []


def test_disarm_error_is_swallowed(monkeypatch):
    # arm() succeeds (first set), the restore at disarm time fails.
    termios = FakeTermios(fail_set_after=2)
    listener, _, _ = make_listener(monkeypatch, termios=termios)
    monkeypatch.setattr(
        interrupt_mod.tty, "cfmakecbreak", lambda attrs: None, raising=True
    )
    listener.arm()
    assert listener.armed.is_set()
    listener.disarm()  # must not raise
    assert not listener.armed.is_set()


def test_disarm_on_piped_stdin(monkeypatch):
    """disarm() on a non-tty stdin returns quietly (no exception)."""
    termios = FakeTermios()
    listener, raw, _ = make_listener(monkeypatch, termios=termios)
    monkeypatch.setattr(
        interrupt_mod.tty, "cfmakecbreak", lambda attrs: None, raising=True
    )
    listener.arm()
    raw._is_tty = False  # the terminal vanished without arm() noticing
    listener.disarm()  # must not raise, must not call tcsetattr
    sets = [call for call in termios.calls if call[0] == "set"]
    assert len(sets) == 1  # only the arm-time cbreak setup


def test_listener_loop_exits_on_piped_stdin(monkeypatch):
    """_run() returns when the stdin is not a tty (no exception)."""
    listener, raw, triggered = quiet_listener(monkeypatch)
    listener.start()
    listener.arm()
    raw._is_tty = False  # isatty() says False without raising
    listener._run()
    assert triggered == []


def test_disarm_without_termios_module(monkeypatch):
    monkeypatch.setattr(interrupt_mod, "termios", None)
    listener, _, _ = make_listener(monkeypatch)
    listener.disarm()


def test_arm_on_broken_stdin(monkeypatch):
    listener, raw, _ = make_listener(monkeypatch, termios=FakeTermios())
    raw._fail = True
    listener.arm()
    assert not listener.armed.is_set()


class NoReadSelect:
    """select stand-in that never reports readability (idle polls)."""

    def select(self, fds, w, x, timeout):
        return [], [], []


def quiet_listener(monkeypatch, chunks=()):
    """A listener whose polls never see a key (deterministic loops)."""
    raw = FakeRaw(chunks=list(chunks))

    class FakeOS:
        def read(self, fd, count):
            return raw.read_chunk(count)

    monkeypatch.setattr(interrupt_mod, "sys", type("sys", (), {"stdin": raw})())
    monkeypatch.setattr(interrupt_mod, "os", FakeOS())
    monkeypatch.setattr(interrupt_mod, "select", NoReadSelect())
    # A fake termios so arm() succeeds (the real one fails on pytest's
    # non-tty stdin, which would leave the listener disarmed forever).
    monkeypatch.setattr(interrupt_mod, "termios", FakeTermios())
    monkeypatch.setattr(interrupt_mod, "tty", None)
    monkeypatch.setattr(interrupt_mod, "threading", _QuietThreadModule())
    triggered = []
    listener = InterruptListener(
        InterruptRequest(), lambda raw_: triggered.append(raw_)
    )
    return listener, raw, triggered


class _QuietThreadModule:
    """threading stand-in whose Thread runs the target synchronously."""

    Thread = DummyThread
    Event = threading.Event
    Lock = threading.Lock


# --- InterruptListener background thread -------------------------------------


def test_listener_triggers_on_esc(monkeypatch):
    """An armed listener picks up a lone ESC press and calls the trigger."""
    termios = FakeTermios()
    raw = FakeRaw(chunks=[b"\x1b"])

    class FakeOS:
        def read(self, fd, count):
            return raw.read_chunk(count)

    class KeySelect:
        def select(self, fds, w, x, timeout):
            # The key is readable exactly once, then the polls go idle.
            if raw._chunks:
                return [0], [], []
            return [], [], []

    monkeypatch.setattr(interrupt_mod, "sys", type("sys", (), {"stdin": raw})())
    monkeypatch.setattr(interrupt_mod, "os", FakeOS())
    monkeypatch.setattr(interrupt_mod, "select", KeySelect())
    monkeypatch.setattr(interrupt_mod, "termios", termios)
    monkeypatch.setattr(
        interrupt_mod.tty, "cfmakecbreak", lambda attrs: None, raising=True
    )
    monkeypatch.setattr(interrupt_mod, "threading", _QuietThreadModule())
    triggered = []

    listener = InterruptListener(
        InterruptRequest(),
        lambda raw_: (triggered.append(raw_), listener._stop.set()),
    )
    listener.start()
    listener.arm()
    listener._run()
    assert triggered == [raw]
    # The trigger ran in cooked mode and the loop exited on the stop flag.
    assert not listener.armed.is_set()


def test_listener_ignores_keys_while_disarmed(monkeypatch):
    """A key pressed while the terminal is in cooked mode is not read."""
    listener, _raw, triggered = quiet_listener(monkeypatch, chunks=(b"\x1b",))
    listener.start()
    # Not armed: the loop polls idly until the stop flag ends it.
    listener._stop.set()
    listener._run()
    assert triggered == []


def test_listener_stops_on_stop_event(monkeypatch):
    listener, _, triggered = quiet_listener(monkeypatch)
    listener._stop.set()
    listener._run()
    assert triggered == []


def test_listener_start_is_idempotent(monkeypatch):
    listener, _, _ = quiet_listener(monkeypatch)
    listener.start()
    thread = listener._thread
    listener.start()
    assert listener._thread is thread
    listener.stop()
    assert listener._thread is None


def test_listener_loop_exits_when_stdin_vanishes(monkeypatch):
    listener, raw, triggered = quiet_listener(monkeypatch)
    listener.start()
    listener.arm()  # arm first (working stdin) ...
    raw._fail = True  # ... then the stdin vanishes
    listener._run()  # the first poll fails on isatty() and returns
    assert triggered == []


def test_listener_loop_survives_read_errors(monkeypatch):
    def boom(raw_):
        raise OSError("stdin vanished")

    monkeypatch.setattr(interrupt_mod, "_read_key", boom)
    listener, _, _ = quiet_listener(monkeypatch)
    listener.start()
    listener.arm()
    # The read error ends the loop quietly.
    listener._run()


def test_listener_triggers_repeatedly(monkeypatch):
    """After a trigger the listener keeps watching (re-arm by the run)."""
    termios = FakeTermios()
    raw = FakeRaw(chunks=[b"\x1b", b"\x1b", b"\x1b"])
    seen_reads = []

    class FakeOS:
        def read(self, fd, count):
            return raw.read_chunk(count)

    class KeySelect:
        def select(self, fds, w, x, timeout):
            # Keys readable while there are any; then idle polls.
            if raw._chunks:
                return [0], [], []
            return [], [], []

    monkeypatch.setattr(interrupt_mod, "sys", type("sys", (), {"stdin": raw})())
    monkeypatch.setattr(interrupt_mod, "os", FakeOS())
    monkeypatch.setattr(interrupt_mod, "select", KeySelect())
    monkeypatch.setattr(interrupt_mod, "termios", termios)
    monkeypatch.setattr(
        interrupt_mod.tty, "cfmakecbreak", lambda attrs: None, raising=True
    )
    monkeypatch.setattr(interrupt_mod, "threading", _QuietThreadModule())

    def on_trigger(raw_):
        seen_reads.append(raw_)
        if len(seen_reads) == 2:
            listener._stop.set()
        else:
            # The run re-arms the listener for the next step; without
            # the re-arm the loop would idle in the disarmed branch.
            listener.arm()

    listener = InterruptListener(InterruptRequest(), on_trigger)
    listener.start()
    listener.arm()
    listener._run()
    assert len(seen_reads) == 2


def test_listener_disarms_on_trigger(monkeypatch):
    """The trigger runs in cooked mode (the follow-up question works)."""
    termios = FakeTermios()
    raw = FakeRaw(chunks=[b"\x1b"])
    states = []

    class FakeOS:
        def read(self, fd, count):
            return raw.read_chunk(count)

    class KeySelect:
        def select(self, fds, w, x, timeout):
            if raw._chunks:
                return [0], [], []
            return [], [], []

    monkeypatch.setattr(interrupt_mod, "sys", type("sys", (), {"stdin": raw})())
    monkeypatch.setattr(interrupt_mod, "os", FakeOS())
    monkeypatch.setattr(interrupt_mod, "select", KeySelect())
    monkeypatch.setattr(interrupt_mod, "termios", termios)
    monkeypatch.setattr(
        interrupt_mod.tty, "cfmakecbreak", lambda attrs: None, raising=True
    )
    monkeypatch.setattr(interrupt_mod, "threading", _QuietThreadModule())

    def on_trigger(raw_):
        states.append(listener.armed.is_set())
        listener._stop.set()

    listener = InterruptListener(InterruptRequest(), on_trigger)
    listener.start()
    listener.arm()
    listener._run()
    assert states == [False]


def test_listener_arm_after_trigger_rearms(monkeypatch):
    """The run re-arms the listener for the next step."""
    termios = FakeTermios()
    listener, _raw, _ = make_listener(monkeypatch, termios=termios)
    monkeypatch.setattr(
        interrupt_mod.tty, "cfmakecbreak", lambda attrs: None, raising=True
    )
    listener.start()
    listener.arm()
    listener.disarm()
    listener.arm()
    assert listener.armed.is_set()


def test_listener_real_thread_starts_and_stops(monkeypatch):
    """The real background thread is a daemon and stops on stop()."""
    listener, _, _ = make_listener(monkeypatch, termios=FakeTermios(), real_thread=True)
    listener.start()
    thread = listener._thread
    assert thread.daemon
    listener.stop()
    assert not thread.is_alive()
