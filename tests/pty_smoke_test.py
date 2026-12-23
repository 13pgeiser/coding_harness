"""Pty smoke test: Ctrl-C during a mocked run must queue an interrupt,
not kill the process with SIGINT. Run: python tests/pty_smoke_test.py
"""

import os
import pty
import re
import select
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRIVER = os.path.join(ROOT, "tests", "_pty_driver.py")


def read_until(fd, patterns, timeout=30.0):
    deadline = time.monotonic() + timeout
    buf = ""
    while time.monotonic() < deadline:
        r, _, _ = select.select([fd], [], [], 0.2)
        if not r:
            continue
        try:
            data = os.read(fd, 4096)
        except OSError:
            break
        if not data:
            break
        buf += data.decode("utf-8", "replace")
        for name, pat in patterns.items():
            if re.search(pat, buf):
                return name, buf
    return None, buf


def main():
    master, slave = pty.openpty()
    pid = os.fork()
    if pid == 0:
        os.close(master)
        os.setsid()
        import fcntl
        import termios

        fcntl.ioctl(slave, termios.TIOCSCTTY, 0)
        os.dup2(slave, 0)
        os.dup2(slave, 1)
        os.dup2(slave, 2)
        os.execv(sys.executable, [sys.executable, DRIVER])
    os.close(slave)

    try:
        name, _ = read_until(master, {"spinner": r"Waiting for model"})
        assert name == "spinner", "spinner never appeared"
        os.write(master, b"\x03")  # Ctrl-C mid-stream

        # The run must NOT die: the listener asks for the follow-up
        # context (input()), then the step finishes and the run stops.
        name, buf = read_until(
            master,
            {
                "context": r"interrupt \(add context or /command, empty line to finish\)",
                "died": r"KeyboardInterrupt|Traceback",
            },
            timeout=20.0,
        )
        assert name == "context", f"expected context prompt, got {name!r}"
        assert "Traceback" not in buf
        os.write(master, b"more context\n")  # the follow-up text
        os.write(master, b"\n")  # empty line ends the input

        name, buf = read_until(
            master,
            {
                "stopped": r"Stopped after this step",
                "died": r"KeyboardInterrupt|Traceback",
            },
            timeout=20.0,
        )
        if name != "stopped":
            with open("/tmp/pty_buf.txt", "w") as fh:
                fh.write(buf)
        assert name == "stopped", f"expected graceful stop, got {name!r}: {buf[-400:]}"

        # The follow-up prompt appears; /exit leaves cleanly.
        name, _ = read_until(master, {"prompt": r">\s*$"}, timeout=15.0)
        assert name == "prompt"
        os.write(master, b"/exit\n")
        _, status = os.waitpid(pid, 0)
        code = os.waitstatus_to_exitcode(status)
        assert code == 0, f"exit code {code}"
        print("PTY SMOKE TEST PASSED")
    finally:
        try:
            os.close(master)
        except OSError:
            pass
        try:
            os.kill(pid, 9)
            os.waitpid(pid, 0)
        except (OSError, ChildProcessError):
            pass


if __name__ == "__main__":
    main()
