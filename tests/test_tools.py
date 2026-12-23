"""Tests for the low-level helpers and tool implementations in coding_harness.tools."""

import subprocess
import sys
import time
from unittest import mock

import pytest
from rich.panel import Panel

import coding_harness.tools as tools_module
from coding_harness import prompt as prompt_module
from coding_harness.tokens import count_tokens
from coding_harness.tools import (
    _cap_content,
    _kill_process_group,
    _read_text_file,
    _replace_unique,
    _require,
    _to_int,
    _tool_edit_file,
    _tool_multi_edit,
    _tool_read_file,
    _tool_run_shell,
    _tool_write_file,
    _write_atomic,
    execute_tool,
)
from coding_harness.ui import ToolOutput

# --- _require ---------------------------------------------------------------


def test_require_passes_for_strings():
    _require({"a": "x", "b": "y"}, "a", "b")  # no exception


def test_require_missing_argument():
    with pytest.raises(ValueError, match="missing required argument 'a'"):
        _require({}, "a")


def test_require_non_string_argument():
    with pytest.raises(TypeError, match="argument 'a' must be a string"):
        _require({"a": 42}, "a")


def test_require_accepts_empty_string():
    _require({"a": ""}, "a")  # empty strings are still strings


# --- _read_text_file --------------------------------------------------------


def test_read_text_file_ok(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("hello\nworld\n", encoding="utf-8")
    assert _read_text_file(str(p)) == "hello\nworld\n"


def test_read_text_file_missing(tmp_path):
    with pytest.raises(ValueError, match="file not found"):
        _read_text_file(str(tmp_path / "nope.txt"))


def test_read_text_file_is_directory(tmp_path):
    with pytest.raises(ValueError, match="is a directory"):
        _read_text_file(str(tmp_path))


def test_read_text_file_not_utf8(tmp_path):
    p = tmp_path / "bin.dat"
    p.write_bytes(b"\xff\xfe\x00invalid utf-8")
    with pytest.raises(ValueError, match="not valid UTF-8"):
        _read_text_file(str(p))


def test_read_text_file_permission_denied(tmp_path):
    p = tmp_path / "secret.txt"
    p.write_text("secret", encoding="utf-8")
    with (
        mock.patch("builtins.open", side_effect=PermissionError("nope")),
        pytest.raises(ValueError, match="permission denied"),
    ):
        _read_text_file(str(p))


def test_read_text_file_isadirectory_error(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("x", encoding="utf-8")
    # Defensive branch: open() raising IsADirectoryError for a non-directory path.
    with (
        mock.patch("builtins.open", side_effect=IsADirectoryError),
        pytest.raises(ValueError, match="is a directory"),
    ):
        _read_text_file(str(p))


# --- _to_int ----------------------------------------------------------------


@pytest.mark.parametrize("value,expected", [(1, 1), ("5", 5), (3.0, 3), (7.9, 7)])
def test_to_int_valid(value, expected):
    assert _to_int(value, "x") == expected


@pytest.mark.parametrize("value", [True, False, None, [1], {"a": 1}, object()])
def test_to_int_wrong_type(value):
    with pytest.raises(TypeError, match="must be an integer"):
        _to_int(value, "x")


@pytest.mark.parametrize("value", ["abc", "1.5", "", "0x1"])
def test_to_int_unparseable_string(value):
    with pytest.raises(ValueError, match="must be an integer"):
        _to_int(value, "x")


@pytest.mark.parametrize("value", [0, -1, "0", "-3"])
def test_to_int_out_of_range(value):
    with pytest.raises(ValueError, match="must be >= 1"):
        _to_int(value, "x")


# --- _tool_run_shell --------------------------------------------------------


def test_run_shell_success():
    out = _tool_run_shell({"command": "echo hello"})
    assert isinstance(out, ToolOutput)
    assert "STDOUT:\nhello\n" in out.content
    assert "STDERR:\n" in out.content
    assert isinstance(out.display, Panel)


def test_run_shell_captures_stderr_and_exit_code():
    out = _tool_run_shell({"command": "echo oops >&2; exit 3"})
    assert "oops" in out.content
    assert "Exit code: 3" in out.content


def test_run_shell_missing_command():
    with pytest.raises(ValueError, match="missing required argument 'command'"):
        _tool_run_shell({})


def test_run_shell_non_string_command():
    with pytest.raises(TypeError, match="must be a string"):
        _tool_run_shell({"command": 42})


class FakeProc:
    pid = 4242
    returncode = -9

    def __init__(self):
        self._first_call = True

    def communicate(self, timeout=None):
        if self._first_call:
            # First call: the command does not finish in time.
            self._first_call = False
            raise subprocess.TimeoutExpired(cmd="sleep", timeout=timeout)
        return "partial output", "boom"

    def wait(self):
        return self.returncode


def test_run_shell_timeout_kills_process_group(monkeypatch):
    """On timeout the whole process group is SIGKILLed and partial output is kept."""
    killed = []
    monkeypatch.setattr(
        tools_module.subprocess,
        "Popen",
        lambda *a, **kw: FakeProc(),
    )
    monkeypatch.setattr(
        tools_module.os, "killpg", lambda pid, sig: killed.append((pid, sig))
    )
    out = _tool_run_shell({"command": "sleep 1000"})
    assert killed == [(4242, tools_module.signal.SIGKILL)]
    assert "partial output" in out.content
    assert "timed out after" in out.content
    assert "Exit code: -9" in out.content
    assert "timed out" in str(out.display.renderable.renderables[0].plain)


def test_run_shell_timeout_kill_tolerates_gone_group(monkeypatch):
    """A process group that is already gone must not break the timeout path."""

    def boom(pid, sig):
        raise ProcessLookupError("already gone")

    monkeypatch.setattr(
        tools_module.subprocess,
        "Popen",
        lambda *a, **kw: FakeProc(),
    )
    monkeypatch.setattr(tools_module.os, "killpg", boom)
    out = _tool_run_shell({"command": "sleep 1000"})
    assert "timed out after" in out.content


def test_timeout_drain_is_bounded_and_flagged(monkeypatch):
    """A detached process holding the pipe must not hang the timeout path."""
    proc = mock.MagicMock()
    proc.returncode = -9
    proc.communicate.side_effect = [
        subprocess.TimeoutExpired("sleep", tools_module.SHELL_TIMEOUT),
        subprocess.TimeoutExpired("sleep", tools_module.DRAIN_TIMEOUT),
    ]
    proc.stdout = proc.stderr = None
    monkeypatch.setattr(tools_module.subprocess, "Popen", lambda *a, **kw: proc)
    monkeypatch.setattr(tools_module, "_kill_process_group", lambda p: None)
    drain = mock.Mock(return_value="leftover tail")
    monkeypatch.setattr(tools_module, "_drain_after_kill", drain)
    out = _tool_run_shell({"command": "sleep 1000"})
    drain.assert_called_once_with(proc)
    assert "detached" in out.content and "discarded" in out.content
    assert "leftover tail" in out.content
    assert out.content.count("Command timed out") == 1


def test_drain_after_kill_closes_pipes():
    """_drain_after_kill must close the pipes even if select/read fails."""
    proc = mock.MagicMock()
    proc.stdout = mock.Mock()
    proc.stderr = mock.Mock()
    proc.stdout.read.side_effect = OSError("closed")
    proc.stderr.read.return_value = "tail"
    with mock.patch.object(tools_module.select, "select", return_value=([], [], [])):
        out = tools_module._drain_after_kill(proc)
    assert out == ""  # nothing ready -> nothing read
    proc.stdout.close.assert_called_once()
    proc.stderr.close.assert_called_once()


def test_drain_after_kill_reads_ready_pipes():
    """Buffered output that is ready is read; pipes still get closed."""
    proc = mock.MagicMock()
    proc.stdout = mock.Mock()
    proc.stderr = mock.Mock()
    proc.stdout.read.return_value = "tail "
    # A pipe that dies between select and read must not break the drain.
    proc.stderr.read.side_effect = ValueError("I/O operation on closed file")
    with mock.patch.object(
        tools_module.select, "select", return_value=([proc.stdout, proc.stderr], [], [])
    ):
        out = tools_module._drain_after_kill(proc)
    assert out == "tail "
    proc.stdout.close.assert_called_once()
    proc.stderr.close.assert_called_once()


def test_drain_after_kill_tolerates_closed_pipes():
    """None pipes are skipped; a failing close is swallowed."""
    proc = mock.MagicMock()
    proc.stdout = None
    proc.stderr = mock.Mock()
    proc.stderr.close.side_effect = OSError("already gone")
    with mock.patch.object(tools_module.select, "select", return_value=([], [], [])):
        out = tools_module._drain_after_kill(proc)
    assert out == ""


def test_kill_process_group_tolerates_errors():
    proc = mock.MagicMock()
    with mock.patch.object(
        tools_module.os, "killpg", side_effect=PermissionError
    ) as kill:
        _kill_process_group(proc)
    kill.assert_called_once()
    proc.wait.assert_called_once()


def test_run_shell_uses_shell_and_timeout():
    with mock.patch("coding_harness.tools.subprocess.Popen") as popen:
        proc = popen.return_value
        proc.communicate.return_value = ("out", "")
        proc.returncode = 0
        _tool_run_shell({"command": "true"})
    args, kwargs = popen.call_args
    assert args[0] == "true"
    assert kwargs["shell"] is True
    assert kwargs["start_new_session"] is True
    assert proc.communicate.call_args.kwargs["timeout"] == tools_module.SHELL_TIMEOUT


# --- _tool_write_file -------------------------------------------------------


def test_write_file_creates_file(tmp_path):
    p = tmp_path / "out.txt"
    out = _tool_write_file({"path": str(p), "content": "data"})
    assert p.read_text(encoding="utf-8") == "data"
    assert out.content == f"Successfully wrote to {p}"
    assert isinstance(out.display, Panel)


def test_write_file_overwrites(tmp_path):
    p = tmp_path / "out.txt"
    p.write_text("old", encoding="utf-8")
    _tool_write_file({"path": str(p), "content": "new"})
    assert p.read_text(encoding="utf-8") == "new"


def test_write_file_missing_args(tmp_path):
    with pytest.raises(ValueError, match="missing required argument 'content'"):
        _tool_write_file({"path": str(tmp_path / "x")})


def test_write_file_bad_path_raises(tmp_path):
    with pytest.raises(OSError):
        _tool_write_file(
            {"path": str(tmp_path / "no" / "such" / "dir" / "f.txt"), "content": "x"}
        )


# --- _write_atomic ----------------------------------------------------------


def test_write_atomic_replaces_content(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("old", encoding="utf-8")
    _write_atomic(str(p), "new")
    assert p.read_text(encoding="utf-8") == "new"


def test_write_atomic_leaves_no_temp_file(tmp_path):
    p = tmp_path / "f.txt"
    _write_atomic(str(p), "data")
    assert [x.name for x in tmp_path.iterdir()] == ["f.txt"]


def test_write_atomic_cleans_up_on_write_error(tmp_path):
    p = tmp_path / "f.txt"
    with (
        mock.patch("os.fsync", side_effect=RuntimeError("fsync failed")),
        pytest.raises(RuntimeError, match="fsync"),
    ):
        _write_atomic(str(p), "data")
    assert not p.exists()
    assert list(tmp_path.iterdir()) == []


# --- _tool_read_file --------------------------------------------------------


@pytest.fixture()
def numbered_file(tmp_path):
    p = tmp_path / "numbers.txt"
    p.write_text("line1\nline2\nline3\nline4\nline5\n", encoding="utf-8")
    return str(p)


def test_read_file_full(numbered_file):
    out = _tool_read_file({"path": numbered_file})
    assert out.content == "line1\nline2\nline3\nline4\nline5\n"
    assert isinstance(out.display, Panel)


def test_read_file_range(numbered_file):
    out = _tool_read_file({"path": numbered_file, "start_line": 2, "end_line": 4})
    assert "lines 2-4 of 5" in out.content
    assert "line2\nline3\nline4" in out.content


def test_read_file_start_only(numbered_file):
    out = _tool_read_file({"path": numbered_file, "start_line": 4})
    assert "line4\nline5" in out.content


def test_read_file_end_only(numbered_file):
    out = _tool_read_file({"path": numbered_file, "end_line": 2})
    assert "line1\nline2" in out.content


def test_read_file_string_line_numbers(numbered_file):
    out = _tool_read_file({"path": numbered_file, "start_line": "2", "end_line": "3"})
    assert "line2\nline3" in out.content


def test_read_file_end_beyond_eof_clamped(numbered_file):
    out = _tool_read_file({"path": numbered_file, "start_line": 4, "end_line": 999})
    assert "lines 4-5 of 5" in out.content
    assert "line5" in out.content


def test_read_file_start_beyond_eof(numbered_file):
    with pytest.raises(ValueError, match="beyond the end"):
        _tool_read_file({"path": numbered_file, "start_line": 99})


def test_read_file_end_before_start(numbered_file):
    with pytest.raises(ValueError, match="must not be smaller than start_line"):
        _tool_read_file({"path": numbered_file, "start_line": 4, "end_line": 2})


def test_read_file_invalid_line_number(numbered_file):
    with pytest.raises(ValueError, match="must be an integer"):
        _tool_read_file({"path": numbered_file, "start_line": "abc"})


def test_read_file_line_zero(numbered_file):
    with pytest.raises(ValueError, match="must be >= 1"):
        _tool_read_file({"path": numbered_file, "start_line": 0})


def test_read_file_empty_file(tmp_path):
    p = tmp_path / "empty.txt"
    p.write_text("", encoding="utf-8")
    assert _tool_read_file({"path": str(p)}).content == ""
    out = _tool_read_file({"path": str(p), "start_line": 1})
    assert "is empty" in out.content
    assert isinstance(out.display, Panel)


def test_read_file_missing_path():
    with pytest.raises(ValueError, match="missing required argument 'path'"):
        _tool_read_file({})


def test_read_file_missing_file():
    with pytest.raises(ValueError, match="file not found"):
        _tool_read_file({"path": "/definitely/does/not/exist.txt"})


# --- _replace_unique --------------------------------------------------------


def test_replace_unique_ok():
    assert _replace_unique("abc", "b", "B", "ctx") == "aBc"


def test_replace_unique_empty_old_str():
    with pytest.raises(ValueError, match="must not be empty"):
        _replace_unique("abc", "", "x", "ctx")


def test_replace_unique_not_found():
    with pytest.raises(ValueError, match="was not found"):
        _replace_unique("abc", "z", "x", "ctx")


def test_replace_unique_ambiguous():
    with pytest.raises(ValueError, match="occurs 3 times"):
        _replace_unique("a a a", "a", "b", "ctx")


# --- _tool_edit_file --------------------------------------------------------


def test_edit_file_ok(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("hello world", encoding="utf-8")
    out = _tool_edit_file({"path": str(p), "old_str": "world", "new_str": "there"})
    assert p.read_text(encoding="utf-8") == "hello there"
    assert out.content == f"Successfully edited {p}"
    # The display must be a diff of the change.
    diff = str(out.display.renderable.plain)
    assert "-hello world" in diff
    assert "+hello there" in diff


def test_edit_file_not_found_leaves_file_unchanged(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="was not found"):
        _tool_edit_file({"path": str(p), "old_str": "nope", "new_str": "x"})
    assert p.read_text(encoding="utf-8") == "hello"


def test_edit_file_ambiguous_leaves_file_unchanged(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("aa aa", encoding="utf-8")
    with pytest.raises(ValueError, match="ambiguous"):
        _tool_edit_file({"path": str(p), "old_str": "aa", "new_str": "b"})
    assert p.read_text(encoding="utf-8") == "aa aa"


def test_edit_file_missing_args(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required argument 'new_str'"):
        _tool_edit_file({"path": str(p), "old_str": "x"})


# --- _tool_multi_edit -------------------------------------------------------


def test_multi_edit_ok(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    out = _tool_multi_edit(
        {
            "path": str(p),
            "edits": [
                {"old_str": "alpha", "new_str": "ALPHA"},
                {"old_str": "beta", "new_str": "BETA"},
            ],
        }
    )
    assert p.read_text(encoding="utf-8") == "ALPHA\nBETA\ngamma\n"
    assert "2 edit(s)" in out.content
    assert isinstance(out.display, Panel)


def test_multi_edit_edits_applied_in_order(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("a", encoding="utf-8")
    _tool_multi_edit(
        {
            "path": str(p),
            "edits": [
                {"old_str": "a", "new_str": "b"},
                {"old_str": "b", "new_str": "c"},
            ],
        }
    )
    assert p.read_text(encoding="utf-8") == "c"


def test_multi_edit_atomic_on_failure(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("one two three", encoding="utf-8")
    with pytest.raises(ValueError, match="edit #2"):
        _tool_multi_edit(
            {
                "path": str(p),
                "edits": [
                    {"old_str": "one", "new_str": "1"},
                    {"old_str": "missing", "new_str": "x"},
                ],
            }
        )
    # First edit must NOT have been written.
    assert p.read_text(encoding="utf-8") == "one two three"


def test_multi_edit_empty_edits_list(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty list"):
        _tool_multi_edit({"path": str(p), "edits": []})


def test_multi_edit_edits_not_a_list(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty list"):
        _tool_multi_edit({"path": str(p), "edits": "oops"})


def test_multi_edit_missing_edits(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required argument 'edits'"):
        _tool_multi_edit({"path": str(p)})


def test_multi_edit_edit_not_an_object(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("x", encoding="utf-8")
    with pytest.raises(TypeError, match="edit #1 must be an object"):
        _tool_multi_edit({"path": str(p), "edits": ["nope"]})


def test_multi_edit_edit_missing_keys(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required argument 'new_str'"):
        _tool_multi_edit({"path": str(p), "edits": [{"old_str": "x"}]})


# --- execute_tool -----------------------------------------------------------


def test_execute_tool_reports_os_errors(tmp_path):
    p = tmp_path / "no" / "such" / "dir"
    out = execute_tool("write_file", {"path": str(p / "f.txt"), "content": "x"})
    assert out.content.startswith("Error executing write_file:")
    assert out.display is None


def test_execute_tool_unknown_tool():
    out = execute_tool("teleport", {})
    assert "unknown tool 'teleport'" in out.content
    assert "run_shell" in out.content


def test_execute_tool_non_dict_args():
    out = execute_tool("run_shell", "not a dict")
    assert "arguments for 'run_shell' must be an object" in out.content


def test_execute_tool_converts_exceptions_to_error_string():
    out = execute_tool("read_file", {"path": "/no/such/file"})
    assert out.content.startswith("Error executing read_file:")
    assert "file not found" in out.content


# --- token capping ----------------------------------------------------------


def test_cap_content_leaves_short_content_unchanged():
    assert _cap_content("hello world") == "hello world"


def test_cap_content_keeps_tail_when_too_long(monkeypatch):
    monkeypatch.setattr(tools_module, "MAX_TOOL_TOKEN", 10)
    text = "word " * 1000
    capped = _cap_content(text)
    assert capped.startswith("[... output truncated to 10 tokens ...]\n")
    assert count_tokens(capped.split("\n", 1)[1]) <= 10


def test_cap_content_zero_means_no_limit(monkeypatch):
    monkeypatch.setattr(tools_module, "MAX_TOOL_TOKEN", 0)
    assert _cap_content("a" * 100000) == "a" * 100000


def test_cap_content_fallback_without_encoder(monkeypatch):
    monkeypatch.setattr(tools_module, "MAX_TOOL_TOKEN", 5)
    monkeypatch.setattr(
        "coding_harness.tokens.tiktoken.get_encoding",
        mock.Mock(side_effect=ValueError("x")),
    )
    capped = _cap_content("a" * 100)
    assert capped.startswith("[... output truncated to 5 tokens ...]\n")
    assert len(capped.split("\n", 1)[1]) <= 80


def test_count_tokens_fallback_without_encoder(monkeypatch):
    monkeypatch.setattr(
        "coding_harness.tokens.tiktoken.get_encoding",
        mock.Mock(side_effect=ValueError("x")),
    )
    assert count_tokens("abcd") == 1


def test_cap_content_encoder_none(monkeypatch):
    """The encoder-less char fallback still caps the output to its budget."""
    monkeypatch.setattr(tools_module, "MAX_TOOL_TOKEN", 5)
    monkeypatch.setattr(
        "coding_harness.tokens.tiktoken.get_encoding",
        mock.Mock(side_effect=ValueError("x")),
    )
    capped = _cap_content("a" * 100)
    assert capped.startswith("[... output truncated to 5 tokens ...]\n")


# --- the question tool -------------------------------------------------------


def _answer_iter(monkeypatch, answers):
    """Feed the question tool a fixed list of input() lines.

    The last line must be empty: an empty line ends the answer.
    """
    it = iter(answers)
    monkeypatch.setattr("builtins.input", lambda prompt: next(it))


def test_question_schema_is_advertised():
    schema = next(t for t in tools_module.tools if t["function"]["name"] == "question")
    assert schema["function"]["parameters"]["required"] == ["question"]


def test_tool_question_returns_answer(monkeypatch):
    """The typed answer is fed back to the model verbatim."""
    _answer_iter(monkeypatch, ["first line", ""])
    out = tools_module._tool_question({"question": "Which branch?"})
    assert out.content == "first line"


def test_tool_question_missing_answer(monkeypatch):
    """An immediate empty line (or EOF) means the user did not answer."""
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    out = tools_module._tool_question({"question": "Which branch?"})
    assert out.content == "(the user did not answer)"
    monkeypatch.setattr(
        "builtins.input", mock.Mock(side_effect=EOFError("done reading"))
    )
    out = tools_module._tool_question({"question": "Which branch?"})
    assert out.content == "(the user did not answer)"
    monkeypatch.setattr("builtins.input", mock.Mock(side_effect=KeyboardInterrupt))
    out = tools_module._tool_question({"question": "Which branch?"})
    assert out.content == "(the user did not answer)"


def test_tool_question_requires_question():
    with pytest.raises(ValueError, match="missing required argument 'question'"):
        tools_module._tool_question({})


def test_tool_question_on_interrupt_before_input(monkeypatch):
    """The interrupt hook fires before the answer prompt is shown."""
    _answer_iter(monkeypatch, ["a", "b", ""])
    calls: list = []
    tools_module._tool_question(
        {"question": "Which branch?"}, on_interrupt=lambda: calls.append("tick")
    )
    # Once, before the prompt appears (the read itself goes through the
    # unified prompt layer, which does not re-arm per line).
    assert calls == ["tick"]


def test_tool_question_deadline_closes_blocking_prompt(monkeypatch):
    """The deadline closes a blocking prompt like a Ctrl-C (SIGALRM)."""
    import time

    reads: list = []

    def fake_input(prompt):
        reads.append(prompt)
        # The read blocks past the deadline: the SIGALRM handler must
        # interrupt it (EINTR) and raise KeyboardInterrupt.
        time.sleep(2.0)
        return "should not be reached"

    monkeypatch.setattr("builtins.input", fake_input)
    t0 = time.monotonic()
    out = tools_module._tool_question(
        {"question": "Which branch?"}, deadline=time.monotonic() + 0.2
    )
    elapsed = time.monotonic() - t0
    assert out.content == "(the user did not answer)"
    assert len(reads) == 1  # the read started, then was closed by the alarm
    assert elapsed < 1.5  # cancelled well before the 2s read could finish


def test_tool_question_deadline_in_past(monkeypatch):
    """An already-passed deadline closes the prompt without reading it."""
    reads: list = []
    monkeypatch.setattr(
        "builtins.input",
        lambda prompt="": reads.append(prompt) or "should not be reached",
    )
    out = tools_module._tool_question(
        {"question": "Which branch?"}, deadline=time.monotonic() - 1
    )
    assert out.content == "(the user did not answer)"
    assert reads == []


def test_tool_question_deadline_watchdog_fallback(monkeypatch):
    """Without SIGALRM (non-main thread) a watchdog injects the cancel."""
    import threading
    import time

    reads: list = []

    def fake_input(prompt):
        reads.append(prompt)
        # The real injection cannot break this fake read (it is not a
        # C-level input()); the watchdog's attempt is recorded instead.
        time.sleep(1.0)
        return "should not be reached"

    injected: list = []

    def fake_inject(thread_id):
        injected.append(thread_id)
        return True

    monkeypatch.setattr("builtins.input", fake_input)
    monkeypatch.setattr(prompt_module, "inject_keyboard_interrupt", fake_inject)
    # Force the fallback path: the signal setup fails (as off the main
    # thread it would).
    monkeypatch.setattr(
        prompt_module.signal, "signal", mock.Mock(side_effect=ValueError("main thread"))
    )
    result: list = []
    worker_idents: list = []

    def run():
        worker_idents.append(threading.get_ident())
        result.append(
            tools_module._tool_question(
                {"question": "Which branch?"}, deadline=time.monotonic() + 0.2
            )
        )

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout=3)
    assert not thread.is_alive()
    # The fake read finished on its own; the watchdog still fired for it.
    assert len(reads) == 1
    assert injected == worker_idents  # the reading thread was the target
    assert result[0].content == "should not be reached"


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
    # One thread state set: injected.
    assert prompt_module.inject_keyboard_interrupt(123) is True
    assert calls[-1][1].value is KeyboardInterrupt
    # Unknown thread: nothing injected.
    assert prompt_module.inject_keyboard_interrupt(456) is False
    # More than one set (should not happen): the partial set is undone.
    assert prompt_module.inject_keyboard_interrupt(789) is True
    assert undone == [789]
    assert calls[-1][1] is None
    # A broken API: the injection fails softly.
    monkeypatch.setattr(
        ctypes.pythonapi,
        "PyThreadState_SetAsyncExc",
        mock.Mock(side_effect=OSError("nope")),
    )
    assert prompt_module.inject_keyboard_interrupt(1) is False


def test_execute_tool_non_input_tool_with_hooks(monkeypatch):
    """A hook for a non-input tool is ignored (the handler runs plainly)."""
    calls: list = []

    def fake_func(args):
        calls.append(args)
        return ToolOutput(content="ok")

    monkeypatch.setitem(tools_module._TOOL_FUNCTIONS, "run_shell", fake_func)
    out = execute_tool(
        "run_shell",
        {"command": "ls"},
        on_interrupt=lambda: None,
        deadline=time.monotonic() + 30,
    )
    assert out.content == "ok"
    assert calls == [{"command": "ls"}]


def test_tool_question_deadline_fired_watchdog_join(monkeypatch):
    """The fallback join waits for the watchdog once it fired."""
    import threading
    import time

    joined: list = []
    real_thread = threading.Thread

    class SpyThread(real_thread):
        def join(self, timeout=None):
            joined.append(timeout)
            return super().join(timeout=timeout)

    fired = threading.Event()

    def fake_input(prompt):
        # The read blocks until the watchdog fired, then ends.
        while not fired.is_set():
            time.sleep(0.02)
        return "late"

    real_inject = prompt_module.inject_keyboard_interrupt

    def fake_inject(thread_id):
        fired.set()
        return real_inject(thread_id)

    monkeypatch.setattr("builtins.input", fake_input)
    monkeypatch.setattr(prompt_module, "inject_keyboard_interrupt", fake_inject)
    monkeypatch.setattr(threading, "Thread", SpyThread)
    monkeypatch.setattr(
        prompt_module.signal, "signal", mock.Mock(side_effect=ValueError("main thread"))
    )
    out = tools_module._tool_question(
        {"question": "Which branch?"}, deadline=time.monotonic() + 0.2
    )
    # The KI fired mid-read (like the real injection does), so the
    # question ends like an empty one - but the fired branch of the
    # finally ran: the join waited for the watchdog.
    assert out.content == "(the user did not answer)"
    assert 1.0 in joined


def test_tool_question_deadline_interrupted_read(monkeypatch):
    """A read interrupted mid-way (Ctrl-C) ends the question."""
    lines = ["first", KeyboardInterrupt(), ""]

    def fake_input(prompt=""):
        line = lines.pop(0)
        if isinstance(line, BaseException):
            raise line
        return line

    monkeypatch.setattr("builtins.input", fake_input)
    out = tools_module._tool_question({"question": "Which branch?"})
    # The first line is kept, the interrupt ends the answer.
    assert out.content == "first"


def test_tool_question_deadline_watchdog_cancelled_join(monkeypatch):
    """The fallback join does not wait when the read ended early."""
    import threading
    import time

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
        prompt_module.signal, "signal", mock.Mock(side_effect=ValueError("main thread"))
    )
    out = tools_module._tool_question(
        {"question": "Which branch?"}, deadline=time.monotonic() + 30
    )
    assert out.content == "done"
    # The read ended long before the deadline: no injection, no wait.
    assert 0 in joined
    assert 1.0 not in joined


def test_execute_tool_question_with_interrupt_only(monkeypatch):
    """The interrupt hook alone also reaches the question tool."""
    _answer_iter(monkeypatch, ["master", ""])
    calls: list = []
    out = execute_tool(
        "question",
        {"question": "Which branch?"},
        on_interrupt=lambda: calls.append("i"),
    )
    assert out.content == "master"
    assert calls == ["i"]  # once, before the answer prompt is shown


def test_execute_tool_question_hooks(monkeypatch):
    """execute_tool passes the hooks to the question tool only."""
    _answer_iter(monkeypatch, ["master", ""])
    calls: list = []
    out = execute_tool(
        "question",
        {"question": "Which branch?"},
        on_interrupt=lambda: calls.append("i"),
        deadline=time.monotonic() + 30,
    )
    assert out.content == "master"
    assert calls == ["i"]  # once, before the answer prompt is shown
    # A non-interactive tool runs without the hooks (they are never passed).
    out = execute_tool("read_file", {"path": __file__})
    assert out.content
    assert calls == ["i"]


def test_execute_tool_question(monkeypatch):
    _answer_iter(monkeypatch, ["master", ""])
    out = execute_tool("question", {"question": "Which branch?"})
    assert out.content == "master"


def test_interactive_available(monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    assert tools_module.interactive_available() is True
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert tools_module.interactive_available() is False
    monkeypatch.setattr(
        sys.stdin, "isatty", mock.Mock(side_effect=AttributeError("closed"))
    )
    assert tools_module.interactive_available() is False


def test_advertised_tools_interactive_keeps_everything():
    listed = tools_module.advertised_tools(interactive=True)
    assert listed is tools_module.tools
    assert "question" in tools_module.tool_names(listed)


def test_advertised_tools_non_interactive_drops_question():
    listed = tools_module.advertised_tools(interactive=False)
    assert "question" not in tools_module.tool_names(listed)
    assert listed == [
        t for t in tools_module.tools if t["function"]["name"] != "question"
    ]


def test_advertised_tools_detects_tty(monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    assert tools_module.advertised_tools() is tools_module.tools
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert "question" not in tools_module.tool_names(tools_module.advertised_tools())


def test_advertised_tools_without_question_implementation():
    """A caller-supplied list without the question tool passes through."""
    only = [t for t in tools_module.tools if t["function"]["name"] != "question"]
    original = tools_module.tools
    tools_module.tools = only
    try:
        assert tools_module.advertised_tools(interactive=True) is only
    finally:
        tools_module.tools = original


def test_execute_tool_caps_output_content(tmp_path):
    p = tmp_path / "big.txt"
    p.write_text("x" * 100000, encoding="utf-8")
    with mock.patch.object(tools_module, "MAX_TOOL_TOKEN", 10):
        out = execute_tool("read_file", {"path": str(p)})
    assert out.content.startswith("[... output truncated to 10 tokens ...]\n")
    # The display panel still shows the (line-capped) full output.
    assert "x" in str(out.display.renderable.plain)
