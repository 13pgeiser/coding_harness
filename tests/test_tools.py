"""Tests for the local tool implementations in coding_harness.tools."""

import subprocess

import pytest

import coding_harness.tools as tools_mod
from coding_harness.tools import ToolExecution, execute_tool, tools

# --- Tool definitions ------------------------------------------------------


def test_all_tools_are_defined():
    names = {t["function"]["name"] for t in tools}
    assert names == {"run_shell", "read_file", "write_file", "edit_file", "multi_edit"}


@pytest.mark.parametrize(
    ("name", "required"),
    [
        ("run_shell", ["command"]),
        ("write_file", ["path", "content"]),
        ("edit_file", ["path", "old_text", "new_text"]),
        ("multi_edit", ["path", "edits"]),
        ("read_file", ["path"]),
    ],
)
def test_tool_schemas(name, required):
    spec = next(t for t in tools if t["function"]["name"] == name)
    assert spec["type"] == "function"
    assert spec["function"]["description"]
    assert spec["function"]["parameters"]["required"] == required


# --- run_shell ------------------------------------------------------------


def test_run_shell_captures_stdout():
    res = execute_tool("run_shell", {"command": "echo hello"})
    assert res.stdout == "hello\n"
    assert res.stderr == ""
    assert "hello" in res.result


def test_run_shell_captures_stderr_and_exit_code():
    res = execute_tool("run_shell", {"command": "echo oops >&2; exit 3"})
    assert res.stderr == "oops\n"
    assert "oops" in res.result


def test_run_shell_reports_stdout_and_stderr_sections():
    res = execute_tool("run_shell", {"command": "echo out; echo err >&2"})
    assert res.result.startswith("STDOUT:\nout\n")
    assert "STDERR:\nerr\n" in res.result
    # No stray blank line between the sections.
    assert "out\nSTDERR:" in res.result


def test_run_shell_uses_shell():
    # Piping only works because the command runs through a shell.
    res = execute_tool("run_shell", {"command": "echo abc | rev"})
    assert res.stdout == "cba\n"


# --- write_file / read_file ----------------------------------------------


def test_write_and_read_roundtrip(tmp_path):
    path = tmp_path / "a.txt"
    res = execute_tool(
        "write_file", {"path": str(path), "content": "line1\nline2\nline3\n"}
    )
    assert res.result == f"Successfully wrote to {path}"
    assert (
        execute_tool("read_file", {"path": str(path)}).result == "line1\nline2\nline3\n"
    )


def test_write_file_overwrites(tmp_path):
    path = tmp_path / "a.txt"
    execute_tool("write_file", {"path": str(path), "content": "first"})
    execute_tool("write_file", {"path": str(path), "content": "second"})
    assert execute_tool("read_file", {"path": str(path)}).result == "second"


def test_read_file_full_file_has_no_line_numbers(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("one\ntwo\n")
    assert execute_tool("read_file", {"path": str(path)}).result == "one\ntwo\n"


def test_read_file_range_is_numbered_and_inclusive(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("one\ntwo\nthree\n")
    res = execute_tool("read_file", {"path": str(path), "start_line": 2, "end_line": 3})
    assert res.result == "2: two\n3: three\n"


def test_read_file_start_line_only(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("one\ntwo\nthree\n")
    res = execute_tool("read_file", {"path": str(path), "start_line": 2})
    assert res.result == "2: two\n3: three\n"


def test_read_file_end_line_only(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("one\ntwo\nthree\n")
    res = execute_tool("read_file", {"path": str(path), "end_line": 2})
    assert res.result == "1: one\n2: two\n"


def test_read_file_range_beyond_end_is_clamped(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("one\ntwo\n")
    res = execute_tool(
        "read_file", {"path": str(path), "start_line": 2, "end_line": 99}
    )
    assert res.result == "2: two\n"


def test_read_file_rejects_invalid_range(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("one\ntwo\n")
    bad = execute_tool("read_file", {"path": str(path), "start_line": 0})
    assert "start_line must be >= 1" in bad.result
    bad = execute_tool("read_file", {"path": str(path), "start_line": 2, "end_line": 1})
    assert "must be >= start_line" in bad.result


def test_read_missing_file_reports_error(tmp_path):
    res = execute_tool("read_file", {"path": str(tmp_path / "nope.txt")})
    assert res.result.startswith("Error executing read_file:")


# --- edit_file -------------------------------------------------------------


def test_edit_file_replaces_unique_block(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("alpha\nbeta\ngamma\n")
    res = execute_tool(
        "edit_file",
        {"path": str(path), "old_text": "beta", "new_text": "BETA"},
    )
    # The result includes a human-friendly diff of the change.
    assert res.result.startswith(f"Successfully edited {path}:")
    assert "- beta" in res.result
    assert "+ BETA" in res.result
    assert path.read_text() == "alpha\nBETA\ngamma\n"


def test_edit_file_not_found_is_error(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("alpha\n")
    res = execute_tool(
        "edit_file", {"path": str(path), "old_text": "missing", "new_text": "x"}
    )
    assert "old_text not found" in res.result
    assert path.read_text() == "alpha\n"


def test_edit_file_non_unique_match_is_error(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("x\nx\n")
    res = execute_tool(
        "edit_file", {"path": str(path), "old_text": "x", "new_text": "y"}
    )
    assert "matches 2 locations" in res.result
    assert path.read_text() == "x\nx\n"


def test_edit_file_whitespace_matters(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("a  b\n")
    res = execute_tool(
        "edit_file", {"path": str(path), "old_text": "a b", "new_text": "c"}
    )
    assert "old_text not found" in res.result


# --- multi_edit -------------------------------------------------------------


def test_multi_edit_applies_all_edits(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("one\ntwo\nthree\n")
    res = execute_tool(
        "multi_edit",
        {
            "path": str(path),
            "edits": [
                {"old_text": "one", "new_text": "1"},
                {"old_text": "three", "new_text": "3"},
            ],
        },
    )
    assert res.result.startswith(f"Successfully applied 2 edit(s) to {path}:")
    # Every edit is shown as its own labelled diff.
    assert "edit #1:" in res.result and "edit #2:" in res.result
    assert "- one" in res.result and "+ 1" in res.result
    assert "- three" in res.result and "+ 3" in res.result
    assert path.read_text() == "1\ntwo\n3\n"


def test_multi_edit_edits_are_sequential(tmp_path):
    # The second edit must see the result of the first one.
    path = tmp_path / "a.txt"
    path.write_text("ab\n")
    res = execute_tool(
        "multi_edit",
        {
            "path": str(path),
            "edits": [
                {"old_text": "ab", "new_text": "cb"},
                {"old_text": "cb", "new_text": "z"},
            ],
        },
    )
    assert "Successfully applied 2 edit(s)" in res.result
    assert path.read_text() == "z\n"


def test_multi_edit_is_atomic_on_failure(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("keep me\n")
    res = execute_tool(
        "multi_edit",
        {
            "path": str(path),
            "edits": [
                {"old_text": "keep me", "new_text": "changed"},
                {"old_text": "not present", "new_text": "x"},
            ],
        },
    )
    assert "old_text not found" in res.result
    # The file must be untouched because one edit failed.
    assert path.read_text() == "keep me\n"


def test_multi_edit_rejects_empty_edit_list(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("x\n")
    res = execute_tool("multi_edit", {"path": str(path), "edits": []})
    assert "at least one edit" in res.result
    assert path.read_text() == "x\n"


# --- execute_tool dispatch --------------------------------------------------


def test_unknown_tool_is_reported():
    res = execute_tool("frobnicate", {})
    assert res.result == "Unknown tool: frobnicate"


def test_missing_shell_argument_is_reported():
    res = execute_tool("run_shell", {})
    assert res.result.startswith("Error executing run_shell:")


def test_run_shell_non_string_command_is_reported():
    res = execute_tool("run_shell", {"command": 42})
    assert res.result.startswith("Error executing run_shell:")
    assert "must be a string" in res.result


def test_run_shell_reports_non_zero_exit_code():
    res = execute_tool("run_shell", {"command": "exit 3"})
    assert "exit code: 3" in res.result


def test_run_shell_timeout_reports_timeout_and_kill():
    """The timeout is reported to the model, including the killed tree."""
    original = tools_mod.SHELL_TIMEOUT
    tools_mod.SHELL_TIMEOUT = 1.0
    try:
        res = execute_tool("run_shell", {"command": "sleep 300"})
    finally:
        tools_mod.SHELL_TIMEOUT = original
    assert "timed out" in res.result
    assert "killed" in res.result


def test_run_shell_timeout_leaves_no_dangling_processes(tmp_path):
    """The process tree of a timed-out command is fully reaped."""
    import os
    import time

    original = tools_mod.SHELL_TIMEOUT
    tools_mod.SHELL_TIMEOUT = 1.0
    marker = tmp_path / "pids"
    try:
        res = execute_tool(
            "run_shell",
            {
                "command": (
                    f"sleep 300 & child=$!; sleep 300 & grandchild=$!; "
                    f'echo "$child $grandchild" > {marker}; sleep 300'
                )
            },
        )
        assert "timed out" in res.result
        pids = [int(p) for p in marker.read_text().split()]
        time.sleep(0.3)
        for pid in pids:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                continue  # gone: exactly what we want
            except PermissionError:
                continue
            raise AssertionError(f"process {pid} is still alive after the timeout")
    finally:
        tools_mod.SHELL_TIMEOUT = original


def test_run_shell_keeps_output_of_timed_out_command():
    """Partial output written before the timeout is still reported."""
    original = tools_mod.SHELL_TIMEOUT
    tools_mod.SHELL_TIMEOUT = 1.0
    try:
        res = execute_tool("run_shell", {"command": "echo partial; sleep 300"})
    finally:
        tools_mod.SHELL_TIMEOUT = original
    assert res.stdout is not None and "partial" in res.stdout
    assert "timed out" in res.result


def test_write_file_non_string_content_is_reported(tmp_path):
    res = execute_tool("write_file", {"path": str(tmp_path / "a.txt"), "content": 42})
    assert res.result.startswith("Error executing write_file:")
    assert "must be a string" in res.result


def test_write_file_leaves_no_temp_files(tmp_path):
    execute_tool("write_file", {"path": str(tmp_path / "a.txt"), "content": "hello"})
    leftovers = [p for p in tmp_path.iterdir() if p.name != "a.txt"]
    assert leftovers == []


def test_read_file_handles_binary_content(tmp_path):
    path = tmp_path / "bin.dat"
    path.write_bytes(b"\x00\x01\xff\xfe not utf-8")
    res = execute_tool("read_file", {"path": str(path)})
    assert res.result.startswith("Error") or "\ufffd" in res.result


def test_read_file_rejects_non_integer_line(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("one\n")
    res = execute_tool("read_file", {"path": str(path), "start_line": "abc"})
    assert "must be integers" in res.result


def test_read_file_truncates_huge_files(tmp_path, monkeypatch):
    monkeypatch.setattr(tools_mod, "MAX_FILE_READ_CHARS", 50)
    path = tmp_path / "big.txt"
    path.write_text("aaaa\n" * 100)
    res = execute_tool("read_file", {"path": str(path)})
    assert "file truncated" in res.result
    assert len(res.result) < 500


def test_multi_edit_rejects_non_object_edits(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("x\n")
    res = execute_tool("multi_edit", {"path": str(path), "edits": ["not an object"]})
    assert res.result.startswith("Error executing multi_edit:")
    assert path.read_text() == "x\n"


def test_tool_execution_defaults():
    exec_ = ToolExecution(result="ok")
    assert exec_.stdout is None
    assert exec_.stderr is None


def test_run_shell_timeout_error_is_reported(monkeypatch):
    # Simulate the subprocess timeout path; the error must be surfaced to
    # the model instead of crashing the agent.
    def boom(*args: object, **kwargs: object) -> None:
        raise subprocess.TimeoutExpired(cmd="sleep", timeout=240)

    monkeypatch.setattr(tools_mod.subprocess.Popen, "wait", boom, raising=False)
    # A short-lived command: the timeout handling itself must not depend
    # on the actual duration of the command.
    res = execute_tool("run_shell", {"command": "true"})
    assert "Error executing run_shell" in res.result


# --- output capping (TOOL_OUTPUT_MAX_TOKEN) -----------------------------------


def test_read_file_result_is_capped(tmp_path, monkeypatch):
    monkeypatch.setattr(tools_mod, "cap_tool_output", lambda text: "CAPPED")
    path = tmp_path / "big.txt"
    path.write_text("x" * 1000)
    res = execute_tool("read_file", {"path": str(path)})
    assert res.result == "CAPPED"


def test_run_shell_result_is_capped():
    # A huge stdout must be capped in the result fed to the model, while
    # stdout/stderr keep the raw streams for the UI.
    command = "python3 -c \"print('a' * 100000)\""
    original = tools_mod.cap_tool_output
    tools_mod.cap_tool_output = lambda text: "CAPPED"  # ty: ignore[invalid-assignment]
    try:
        res = execute_tool("run_shell", {"command": command})
    finally:
        tools_mod.cap_tool_output = original
    assert res.result == "CAPPED"
    assert res.stdout is not None and len(res.stdout) > 1000


def test_edit_file_result_is_capped(tmp_path, monkeypatch):
    monkeypatch.setattr(tools_mod, "cap_tool_output", lambda text: "CAPPED")
    path = tmp_path / "a.txt"
    path.write_text("alpha\n")
    res = execute_tool(
        "edit_file", {"path": str(path), "old_text": "alpha", "new_text": "beta"}
    )
    assert res.result == "CAPPED"


def test_error_results_are_capped(tmp_path, monkeypatch):
    monkeypatch.setattr(tools_mod, "cap_tool_output", lambda text: "CAPPED")
    res = execute_tool("read_file", {"path": str(tmp_path / "missing.txt")})
    assert res.result == "CAPPED"


def test_write_file_result_is_short(tmp_path):
    res = execute_tool("write_file", {"path": str(tmp_path / "a.txt"), "content": "hi"})
    assert res.result == f"Successfully wrote to {tmp_path / 'a.txt'}"
