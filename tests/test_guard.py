"""Tests for the loop & repetition detection in coding_harness.guard."""

import json

from coding_harness import guard
from coding_harness.guard import (
    LoopAction,
    LoopGuard,
    action_key,
    error_signature,
    inject_intervention,
    prune_context,
)

# --- action_key ---------------------------------------------------------------


def test_action_key_stable_and_arg_sensitive():
    key = action_key("run_shell", '{"command": "ls"}')
    assert key == action_key("run_shell", '{"command": "ls"}')
    assert key != action_key("run_shell", '{"command": "ls -la"}')
    assert key != action_key("read_file", '{"path": "ls"}')


def test_action_key_ignores_json_formatting():
    a = action_key("read_file", '{"path": "f", "start_line": 1}')
    b = action_key("read_file", '{\n  "start_line": 1,\n  "path": "f"\n}')
    assert a == b


def test_action_key_handles_invalid_json():
    assert action_key("run_shell", "{not json") == action_key("run_shell", "{not json")
    assert action_key("run_shell", "{not json") != action_key("run_shell", "{}")


def test_action_key_is_a_hash():
    key = action_key("x", "{}")
    assert isinstance(key, str) and len(key) == 64


# --- error_signature ----------------------------------------------------------


def test_error_signature_none_for_success():
    assert error_signature("Successfully edited f.txt") is None
    assert error_signature("") is None


def test_error_signature_normalizes_durations_and_exit_codes():
    one = "Error executing run_shell: boom\nStep duration: 0.1s"
    two = "Error executing run_shell: boom\nStep duration: 12.7s"
    assert error_signature(one) == error_signature(two)


def test_error_signature_ignores_truncation_marker():
    a = "Error: [.. output truncated to 100 tokens ..]\nline\nStep duration: 1.0s"
    b = "Error:\nline\nStep duration: 2.0s"
    assert error_signature(a) == error_signature(b)


def test_error_signature_normalizes_exit_code():
    a = "Error executing run_shell: fail\nExit code: 1\nStep duration: 0.5s"
    b = "Error executing run_shell: fail\nExit code: 2\nStep duration: 0.6s"
    assert error_signature(a) == error_signature(b)


def test_error_signature_collapses_whitespace():
    assert error_signature("Error:  a \n  b") == error_signature("Error: a b")


# --- prune_context -------------------------------------------------------------


def _tool_messages(n):
    return [
        {
            "role": "tool",
            "tool_call_id": f"c{i}",
            "content": f"output {i}",
        }
        for i in range(n)
    ]


def test_prune_context_keeps_newest_and_ids():
    messages = [{"role": "user", "content": "task"}, *_tool_messages(6)]
    pruned = prune_context(messages, keep=2)
    assert pruned == ["c0", "c1", "c2", "c3"]
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    assert tool_msgs[0]["content"] == "[... earlier tool output pruned ...]"
    assert tool_msgs[4]["content"] == "output 4"
    assert tool_msgs[5]["content"] == "output 5"
    # The tool_call_id linkage survives.
    assert tool_msgs[0]["tool_call_id"] == "c0"


def test_prune_context_never_prunes_the_newest_result():
    messages = _tool_messages(1)
    assert prune_context(messages, keep=4) == []
    assert messages[0]["content"] == "output 0"


def test_prune_context_no_tool_messages():
    messages = [{"role": "user", "content": "hi"}]
    assert prune_context(messages) == []


def test_prune_context_non_string_content():
    messages = [
        {"role": "tool", "tool_call_id": "a"},
        {"role": "tool", "tool_call_id": "b"},
        {"role": "tool", "tool_call_id": "c"},
    ]
    assert prune_context(messages, keep=0) == ["a", "b"]
    assert messages[0]["content"] == "[... earlier tool output pruned ...]"
    # The newest tool result is never pruned, even with keep=0.
    assert messages[2] == {"role": "tool", "tool_call_id": "c"}


# --- LoopGuard: identical action detection ------------------------------------

# Shared by the progress-aware tests: a fake file-hash table.
STATES: dict[str, str] = {}


def make_guard(**kwargs):
    return LoopGuard(**kwargs)


def warn_then_block(g, name, arguments):
    """Return the (warning, block) pair of two identical repeats."""
    first = g.check(name, arguments)
    second = g.check(name, arguments)
    return first, second


def test_check_passes_for_fresh_call():
    g = make_guard()
    assert g.check("read_file", json.dumps({"path": "f.txt"})) is None


def test_check_first_repeat_is_a_soft_warning():
    g = make_guard()
    args = json.dumps({"command": "make check"})
    assert g.check("run_shell", args) is None
    g.record_result("run_shell", args, "all good")
    action = g.check("run_shell", args)
    assert isinstance(action, LoopAction)
    assert action.kind == "warning"
    assert action.tool_name == "run_shell"
    assert action.prune is False
    assert "looks like a loop" in action.message


def test_check_blocks_identical_repeat_on_the_second_offense():
    g = make_guard()
    args = json.dumps({"command": "make check"})
    assert g.check("run_shell", args) is None
    g.record_result("run_shell", args, "all good")
    # First offense: a soft warning, the call still runs (P5 + P6).
    warning = g.check("run_shell", args)
    assert warning.kind == "warning"
    assert warning.prune is False
    g.record_result("run_shell", args, "all good")
    # Second offense: blocked, and stale tool outputs are pruned.
    blocked = g.check("run_shell", args)
    assert isinstance(blocked, LoopAction)
    assert blocked.kind == "repeat"
    assert blocked.tool_name == "run_shell"
    assert blocked.prune is True
    assert "different approach" in blocked.message


def test_edit_rerun_after_a_file_change_is_free():
    """The run -> fix -> rerun cycle must never trip the repeat detector."""
    g = LoopGuard(file_hash=lambda path: STATES.get(path))
    STATES.clear()
    STATES["f.txt"] = "h1"
    args = json.dumps({"command": "make check"})
    g.record_result("run_shell", args, "all good")
    # A repeat (inside the window) is only a soft warning.
    assert g.check("run_shell", args).kind == "warning"
    # The model fixes the file: the edit is observable progress.
    edit_args = json.dumps({"path": "f.txt", "old_str": "a", "new_str": "b"})
    assert g.check("edit_file", edit_args, {"f.txt": "h1"}) is None
    STATES["f.txt"] = "h2"
    g.record_result("edit_file", edit_args, "ok", {"f.txt": "h1"})
    # Re-running the same command after the fix is completely free.
    assert g.check("run_shell", args) is None
    assert g.check("run_shell", args) is None


def test_repeat_detection_is_canonical():
    """Same arguments with different JSON formatting are the same action."""
    g = make_guard()
    g.record_result("run_shell", '{"command": "ls"}', "ok")
    assert g.check("run_shell", '{ "command" : "ls" }').kind == "warning"
    g.record_result("run_shell", '{ "command" : "ls" }', "ok")
    assert g.check("run_shell", '{ "command" : "ls" }').kind == "repeat"


def test_repeat_detection_respects_window():
    g = make_guard(window=2)
    args_a = json.dumps({"command": "a"})
    args_b = json.dumps({"command": "b"})
    args_c = json.dumps({"command": "c"})
    g.record_result("run_shell", args_a, "ok")
    g.record_result("run_shell", args_b, "ok")
    g.record_result("run_shell", args_c, "ok")
    # The window holds only b and c now; a has fallen out of it.
    assert g.check("run_shell", args_a) is None
    # b is still inside the window.
    assert g.check("run_shell", args_b).kind == "warning"


def test_read_only_calls_use_a_shorter_window():
    """Re-reading a file after an external change must stay free."""
    g = make_guard(window=10)
    args = json.dumps({"path": "f.txt"})
    # read_file gets READONLY_WINDOW (3), not the full window.
    for _ in range(guard.READONLY_WINDOW - 1):
        g.record_result("read_file", args, "ok")
    assert g.check("read_file", args).kind == "warning"
    g.record_result("run_shell", json.dumps({"command": "x"}), "ok")
    g.record_result("run_shell", json.dumps({"command": "y"}), "ok")
    # The read has fallen out of the shorter window: free again.
    assert g.check("read_file", args) is None


def test_repeat_detection_window_one_blocks_immediately():
    g = make_guard(window=1)
    args = "{}"
    g.record_result("read_file", args, "ok")
    assert g.check("read_file", args).kind == "warning"
    g.record_result("read_file", args, "ok")
    assert g.check("read_file", args).kind == "repeat"


def test_repeat_with_progress_is_allowed():
    """A repeat after the repo moved on is legitimate work, not a loop (P1)."""
    # A fake hash that never matches the passed digests, so the edit is
    # always seen as a real file change (observable progress).
    g = make_guard(file_hash=lambda p: f"real-{p}")
    args = json.dumps({"command": "make test"})
    # First call establishes the baseline (and a check position).
    g.check("run_shell", args)
    g.record_result("run_shell", args, "ok")
    # An edit that changes a file is observable progress, recorded after the
    # baseline check.
    g.check("edit_file", json.dumps({"path": "f.txt"}), {"f.txt": "v1"})
    g.record_result("edit_file", json.dumps({"path": "f.txt"}), "ok", {"f.txt": "v2"})
    # The same command again: the file change cleared the offense counters,
    # so it is treated as a fresh call, not a blocked loop (P1).
    assert g.check("run_shell", args) is None


def test_repeat_without_progress_is_flagged():
    """A repeat with no observable progress is a loop (the offense path)."""
    g = make_guard()
    args = json.dumps({"command": "make test"})
    g.record_result("run_shell", args, "ok")
    # No file change and no edit in between: _progressed() is False, so the
    # repeat is flagged (first offense -> warning).
    assert g.check("run_shell", args).kind == "warning"


def test_check_ignores_calls_without_name():
    g = make_guard()
    assert g.check("", "{not json") is None


# --- LoopGuard: near-duplicate run_shell commands -----------------------------


def near_repeat_args(const: str) -> str:
    """A long run_shell call (like the transcript's debug scripts), with the
    tweaked constant varied via ``const``."""
    command = (
        "cd /proj && python3 - <<'EOF'\n"
        "src = open('src/card.c').read()\n"
        f"old = 'do_chv[6] = {const};'\n"
        "new = 'do_chv[6] = 0x00; // reworked'\n"
        "assert src.count(old) == 1\n"
        "open('src/card.c','w').write(src.replace(old, new))\n"
        "print('ok')\n"
        "EOF\n"
        "gcc -O0 src/card.c build/lib.a -o /tmp/bin && /tmp/bin 2>&1"
    )
    return json.dumps({"command": command})


def test_near_repeat_blocked_for_long_similar_commands():
    """The transcript pattern: the same long debug script re-run with only the
    constant tweaked must be blocked even though the arguments differ.

    The first offense is a soft warning; the second is blocked (P5)."""
    g = make_guard()
    args_a = near_repeat_args("0x2E")
    args_b = near_repeat_args("0x2F")
    assert len(args_a) >= guard.NEAR_REPEAT_MIN_LENGTH
    assert g.check("run_shell", args_a) is None
    g.record_result("run_shell", args_a, "ok")
    # First offense: a soft warning, the call still runs (P5 + P6).
    warning = g.check("run_shell", args_b)
    assert warning is not None
    assert warning.kind == "warning"
    assert "near-identical command" in warning.message
    assert warning.prune is False
    g.record_result("run_shell", args_b, "ok")
    # Second offense (the *same* command again): blocked by the exact-
    # repeat detector (the warned key was promoted to 1), and stale tool
    # outputs are pruned.
    blocked = g.check("run_shell", args_b)
    assert blocked is not None
    assert blocked.kind == "repeat"
    assert blocked.tool_name == "run_shell"
    assert blocked.prune is True
    assert "different approach" in blocked.message


def test_morphing_command_loop_is_blocked():
    """Regression for the TASK.md incident: the model re-ran a long command
    with a tweaked echo counter (END49, END50, END51, ...), so every call
    had its own action key. Tagging the offense on the warned call's key
    could never block it (the warned key is never repeated exactly): the
    loop must be blocked via the dedicated near-duplicate counter."""

    # The commands mimic the incident: long greps with a tweaked echo
    # counter, above the NEAR_REPEAT_MIN_LENGTH floor.
    def morphing_args(n: int) -> str:
        return json.dumps(
            {
                "command": (
                    'cd /proj && grep -n "TU_ATTR_WEAK" tinyusb/src/class/hid/'
                    'hid_device.c | grep "descriptor_report_cb\\|get_report_cb" | '
                    'head -4; grep -n "TU_ATTR_WEAK" tinyusb/src/device/usbd.c | '
                    'grep "descriptor_device_cb\\|descriptor_configuration_cb" | '
                    f"head -4; echo END{n}"
                )
            }
        )

    g = make_guard()
    kinds = []
    for n in range(49, 62):
        args = morphing_args(n)
        assert len(args) >= guard.NEAR_REPEAT_MIN_LENGTH
        action = g.check("run_shell", args)
        kinds.append(action.kind if action else "-")
        if action is None or action.kind == "warning":
            g.record_result("run_shell", args, f"END{n}")
    # The loop is broken right away: the first variation is a soft warning,
    # the second is blocked (no more near-duplicates are checked once the
    # call is blocked).
    assert kinds == ["-", "warning"] + ["repeat"] * 11


def test_near_repeat_warning_then_blocked_even_when_exact_call_differs():
    """The warned call is a distinct long command; the block on the second
    offense must fire even though the warned key itself never repeats."""
    g = make_guard()
    args_a = near_repeat_args("0x2E")
    args_b = near_repeat_args("0x2F")
    args_c = near_repeat_args("0x30")
    g.record_result("run_shell", args_a, "ok")
    assert g.check("run_shell", args_b).kind == "warning"
    g.record_result("run_shell", args_b, "ok")
    # args_c is another variation, not an exact repeat of args_b: the
    # block must still fire via the near-duplicate counter.
    blocked = g.check("run_shell", args_c)
    assert blocked is not None
    assert blocked.kind == "repeat"
    assert blocked.prune is True


def test_near_repeat_ignores_short_commands():
    """Short legitimate variations stay free, however different they look."""
    g = make_guard()
    g.record_result(
        "run_shell", json.dumps({"command": "python3 -m pytest a.py"}), "ok"
    )
    assert (
        g.check("run_shell", json.dumps({"command": "python3 -m pytest b.py"})) is None
    )


def test_near_repeat_ignores_distant_long_commands():
    """Two long commands that share little must not trigger the detector."""
    g = make_guard()
    long_a = json.dumps({"command": "cat " + "alpha " * 60 + "src/a.c"})
    long_b = json.dumps({"command": "cat " + "omega " * 60 + "src/z.h"})
    assert len(long_a) >= guard.NEAR_REPEAT_MIN_LENGTH
    assert len(long_b) >= guard.NEAR_REPEAT_MIN_LENGTH
    g.record_result("run_shell", long_a, "ok")
    assert g.check("run_shell", long_b) is None


def test_near_repeat_only_applies_to_run_shell():
    g = make_guard()
    base = "x" * (guard.NEAR_REPEAT_MIN_LENGTH + 50)
    long_args = json.dumps({"content": base})
    other = json.dumps({"content": base.replace("x", "y")})
    assert abs(len(long_args) - len(other)) < 5  # same length, near-duplicates
    g.record_result("edit_file", long_args, "ok")
    assert g.check("edit_file", other) is None


def test_near_repeat_respects_window():
    g = make_guard(window=2)
    args_old = near_repeat_args("0x2E")
    g.record_result("run_shell", args_old, "ok")
    g.record_result("run_shell", json.dumps({"command": "unrelated short cmd"}), "ok")
    g.record_result("run_shell", json.dumps({"command": "another short cmd"}), "ok")
    # The old near-duplicate has fallen out of the window.
    assert g.check("run_shell", near_repeat_args("0x2F")) is None


def test_near_repeat_not_triggered_by_identical_exact_repeat():
    """An exactly identical call is caught by the exact detector first."""
    g = make_guard()
    args = near_repeat_args("0x2E")
    g.record_result("run_shell", args, "ok")
    assert g.check("run_shell", args).kind == "warning"


def test_near_repeat_compares_the_command_part_only():
    """The JSON wrapper (paths, quoting) must not skew the ratio (P8)."""
    command = "cd /p && " + "python3 - <<'EOF'\nprint('x')\nEOF\n" + "z" * 220
    body_a = json.dumps({"command": command, "timeout": 10})
    # Same command, only an extra (different) JSON field: near-duplicate.
    body_b = json.dumps({"command": command, "timeout": 999})
    assert len(command) >= guard.NEAR_REPEAT_MIN_LENGTH
    g = make_guard()
    g.record_result("run_shell", body_a, "ok")
    assert g.check("run_shell", body_b).kind == "warning"


def test_near_repeat_cleared_by_a_file_change():
    """A real fix between two near-identical commands makes the rerun free."""
    STATES.clear()
    STATES["f.txt"] = "h1"
    g = LoopGuard(file_hash=lambda path: STATES.get(path))
    args_a = near_repeat_args("0x2E")
    g.record_result("run_shell", args_a, "ok")
    assert g.check("run_shell", near_repeat_args("0x2F")).kind == "warning"
    assert g._near_count == 1
    # The fix: edit the file, so its hash really changes (the snapshot passed
    # to record_result is the pre-call state; the guard hashes the file now).
    edit_args = json.dumps({"path": "f.txt", "old_str": "a", "new_str": "b"})
    STATES["f.txt"] = "h2"
    g.record_result("edit_file", edit_args, "ok", {"f.txt": "h1"})
    # The file really changed (a fix): the shell window is cleared, the
    # near-duplicate offense counter is reset, and the near-identical rerun
    # after the fix is completely free.
    assert g._near_count == 0
    assert g.check("run_shell", near_repeat_args("0x2F")) is None
    assert g.check("run_shell", near_repeat_args("0x2F")) is None


def test_near_repeat_cleared_by_reset():
    g = make_guard()
    args_a = near_repeat_args("0x2E")
    g.record_result("run_shell", args_a, "ok")
    # A near-duplicate offense is remembered ...
    assert g.check("run_shell", near_repeat_args("0x2F")).kind == "warning"
    assert g._near_count == 1
    g.reset()
    assert g._near_count == 0
    assert g.check("run_shell", near_repeat_args("0x2F")) is None
    assert not g._shell_args


# --- LoopGuard: state oscillation detection -----------------------------------


def osc_guard():
    return LoopGuard(file_hash=lambda path: f"hash-{path}")


def test_oscillation_warns_then_blocks():
    """The first non-trivial cycle is a soft warning, the second is blocked."""
    g = osc_guard()
    state_a = {"f.txt": "h1"}
    state_b = {"f.txt": "h2"}
    # Step 1: edit with the file in state h1.
    assert g.check("edit_file", json.dumps({"n": 1}), state_a) is None
    g.record_result("edit_file", json.dumps({"n": 1}), "ok", state_a)
    # Step 2: edit with the file in state h2 (still no cycle: one state seen).
    assert g.check("edit_file", json.dumps({"n": 2}), state_b) is None
    g.record_result("edit_file", json.dumps({"n": 2}), "ok", state_b)
    # A read-only action in between: the model is doing other work, so the
    # next flip is a real cycle, not a plain undo.
    assert g.check("read_file", json.dumps({"path": "f.txt"}), state_b) is None
    g.record_result("read_file", json.dumps({"path": "f.txt"}), "", state_b)
    # Step 3: the file is back in state h1: it flipped h1 <-> h2. Other
    # actions happened in between, so this is a (soft) warning.
    action = g.check("edit_file", json.dumps({"n": 3}), state_a)
    assert action is not None
    assert action.kind == "oscillation"
    assert "f.txt" in action.message
    assert "looks like" in action.message
    assert action.prune is False
    # Step 4: the edit runs and the file goes back to h2 (a is remembered).
    g.record_result("edit_file", json.dumps({"n": 4}), "ok", state_a)
    # Step 5: the file returns to h1 again: the second cycle is blocked.
    action = g.check("edit_file", json.dumps({"n": 5}), state_a)
    assert action is not None
    assert action.kind == "oscillation"
    assert "keeps changing" in action.message
    assert action.prune is True


def test_oscillation_ignores_a_plain_undo():
    """An immediate rewrite back (no other action in between) is legitimate."""
    g = osc_guard()
    a = {"f.txt": "h1"}
    b = {"f.txt": "h2"}
    g.record_result("edit_file", json.dumps({"n": 1}), "ok", a)
    g.record_result("edit_file", json.dumps({"n": 2}), "ok", b)
    # Immediately rewriting back to h1: a plain undo, not a loop.
    assert g.check("edit_file", json.dumps({"n": 3}), a) is None
    g.record_result("edit_file", json.dumps({"n": 4}), "ok", a)
    # ... even when it happens twice.
    assert g.check("edit_file", json.dumps({"n": 5}), b) is None
    g.record_result("edit_file", json.dumps({"n": 6}), "ok", b)
    assert g.check("edit_file", json.dumps({"n": 7}), a) is None


def test_oscillation_stops_after_flagging():
    g = osc_guard()
    a = {"f.txt": "h1"}
    b = {"f.txt": "h2"}
    calls = iter(json.dumps({"n": i}) for i in range(20))
    # One warn+block cycle (see test_oscillation_warns_then_blocks): a
    # read-only action in between makes the flip a real cycle, not an undo.
    for state in (a, b):
        g.record_result("edit_file", next(calls), "ok", state)
    g.record_result("read_file", next(calls), "", b)
    assert g.check("edit_file", next(calls), a).kind == "oscillation"
    g.record_result("edit_file", next(calls), "ok", a)
    assert g.check("edit_file", next(calls), a).kind == "oscillation"
    # The second block clears the memory: the next flip is not flagged.
    assert g.check("edit_file", next(calls), b) is None
    g.record_result("edit_file", next(calls), "ok", b)
    assert g.check("edit_file", next(calls), b) is None


def test_oscillation_ignores_read_only_tools():
    g = osc_guard()
    a = {"f.txt": "h1"}
    b = {"f.txt": "h2"}
    calls = iter(json.dumps({"n": i}) for i in range(10))
    for _ in range(3):
        assert g.check("read_file", next(calls), a) is None
        g.record_result("read_file", "", "ok", a)
        assert g.check("read_file", next(calls), b) is None
        g.record_result("read_file", "", "ok", b)
    # Read-only tools never touch the oscillation memory.
    assert g._oscillation == {}


def test_oscillation_needs_state():
    """Without a pre-call state snapshot no oscillation can be detected."""
    g = osc_guard()
    assert g.check("edit_file", json.dumps({"n": 1}), None) is None
    assert g.check("edit_file", json.dumps({"n": 2}), {}) is None
    # An empty pre-call state records nothing.
    g.record_result("edit_file", json.dumps({"n": 3}), "ok", {})
    assert g.check("edit_file", json.dumps({"n": 4}), {"f.txt": "h1"}) is None


def test_oscillation_skips_unreadable_files():
    g = LoopGuard(file_hash=lambda path: None)
    # All hashes are None: nothing to compare.
    assert g.check("edit_file", "{}", {"f.txt": None}) is None


def test_oscillation_uses_file_hash_by_default(tmp_path):
    g = LoopGuard()
    p = tmp_path / "f.txt"
    p.write_text("v1", encoding="utf-8")
    state = {str(p): g._file_hash(str(p))}
    assert state[str(p)] is not None
    p.write_text("v2", encoding="utf-8")
    assert g._file_hash(str(p)) != state[str(p)]


def test_hash_file_missing_returns_none(tmp_path):
    assert guard.hash_file(str(tmp_path / "nope")) is None


# --- LoopGuard: error signature tracking --------------------------------------


def test_error_loop_blocks_only_the_failing_action():
    """After the error limit only a retry of the same failing call is
    blocked; unrelated tool calls stay available (P3)."""
    g = make_guard(error_repeat_limit=3)
    err = "Error executing run_shell: boom\nStep duration: 0.2s"
    args = json.dumps({"command": "make check"})
    assert g.check("run_shell", args) is None
    g.record_result("run_shell", args, err)
    assert g.check("run_shell", json.dumps({"command": "make check 2"})) is None
    g.record_result("run_shell", json.dumps({"command": "make check 2"}), err)
    assert g.check("run_shell", json.dumps({"command": "make check 3"})) is None
    g.record_result("run_shell", json.dumps({"command": "make check 3"}), err)
    # The error limit is hit: unrelated calls and read-only tools pass.
    assert g.check("run_shell", json.dumps({"command": "make check 4"})) is None
    assert g.check("read_file", json.dumps({"path": "f.txt"})) is None
    # A retry of the same failing action warns first (P5) ...
    action = g.check("run_shell", args)
    assert action is not None
    assert action.kind == "warning"
    g.record_result("run_shell", args, err)
    # ... and is blocked on the retry after that.
    action = g.check("run_shell", args)
    assert action is not None
    assert action.kind == "error"
    assert "different approach" in action.message


def test_error_counter_resets_on_success():
    g = make_guard(error_repeat_limit=2)
    err = "Error: boom"
    args = json.dumps({"command": "x"})
    g.record_result("run_shell", args, err)
    g.record_result("run_shell", json.dumps({"command": "y"}), "all good")
    g.record_result("run_shell", json.dumps({"command": "z"}), err)
    # Only one error in a row: no loop.
    assert g.check("run_shell", json.dumps({"command": "w"})) is None


def test_error_counter_needs_identical_signatures():
    g = make_guard(error_repeat_limit=2)
    g.record_result("run_shell", json.dumps({"c": 1}), "Error: boom one")
    g.record_result("run_shell", json.dumps({"c": 2}), "Error: boom two")
    # The signatures differ, so the run is not stuck in an error loop.
    assert g.check("run_shell", json.dumps({"c": 3})) is None


def test_error_signature_normalization_triggers_loop():
    """The same compiler error with different durations counts as a loop.

    The blocked call is a retry of the *last* failing action (P3)."""
    g = make_guard(error_repeat_limit=3)
    err1 = "Error executing run_shell: x.c:1: error: foo\nExit code: 1\nStep duration: 0.3s"
    err2 = "Error executing run_shell: x.c:1: error: foo\nExit code: 1\nStep duration: 9.9s"
    last_args = None
    for i in range(4):
        args = json.dumps({"command": f"make check {i}"})
        err = err1 if i < 3 else err2
        g.record_result("run_shell", args, err)
        last_args = args
    # The error limit is hit: the first retry of the failing action warns
    # (P5), the retry after that is blocked (P3).
    assert g.check("run_shell", last_args).kind == "warning"
    g.record_result("run_shell", last_args, err2)
    assert g.check("run_shell", last_args).kind == "error"


def test_record_result_ignores_empty_name():
    g = make_guard()
    g.record_result("", "{}", "ok")  # no crash, nothing recorded
    assert g.check("", "{}") is None


# --- LoopGuard: forced reflection (tool disabling) ----------------------------


def test_edit_tools_disabled_after_repeated_edit_loops():
    g = make_guard()
    args = json.dumps({"path": "f.txt", "old_str": "a", "new_str": "b"})
    err = "Error executing edit_file: nope"
    # The first identical edit runs and fails; the next repeat is a warning
    # (the call runs anyway), the one after is blocked.
    assert g.check("edit_file", args) is None
    g.record_result("edit_file", args, err)
    action = g.check("edit_file", args)
    assert action is not None and action.kind == "warning"
    g.note_intervention(action)
    g.record_result("edit_file", args, err)
    for _ in range(3):
        action = g.check("edit_file", args)
        assert action is not None and action.kind == "repeat"
        g.note_intervention(action)
    assert g.tools_disabled()
    assert g.reflection_required()
    action = g.check("edit_file", json.dumps({"path": "other", "old_str": "z"}))
    assert action is not None and action.kind == "reflection"
    # Read-only tools stay available (and are never in the lock).
    assert g.check("read_file", json.dumps({"path": "g.txt"})) is None
    assert g.check("run_shell", json.dumps({"command": "ls"})) is None
    assert not guard.EDIT_TOOLS.isdisjoint(g.tools_set())


def test_successful_different_result_decays_interventions():
    """Interventions without intervening success lock the edit tools; a
    successful, different result decays the count instead (P4)."""
    g = make_guard()
    for i in range(3):
        g.note_intervention(LoopAction("repeat", "m", tool_name="edit_file"))
    assert g.tools_disabled()
    g.clear_reflection()
    # Three interventions on edit_file, no success in between: locked again
    # as soon as the next one is recorded ... but a success decays first.
    g._interventions["edit_file"] = 2
    g.record_result("edit_file", json.dumps({"p": "ok"}), "Successfully edited")
    assert g._interventions["edit_file"] == 1
    g.note_intervention(LoopAction("repeat", "m", tool_name="edit_file"))
    assert g._interventions["edit_file"] == 2
    assert not g.tools_disabled()


def test_reflection_lock_blocks_every_edit_tool():
    g = make_guard()
    g._locked_tools |= guard.EDIT_TOOLS
    g._reflection_required = True
    for tool in sorted(guard.EDIT_TOOLS):
        action = g.check(tool, "{}")
        assert action is not None and action.kind == "reflection"
        assert "read_file" in action.message or "run_shell" in action.message


def test_clear_reflection_allows_resuming_after_text_reply():
    g = make_guard()
    g._reflection_required = True
    assert g.reflection_required()
    g.clear_reflection()
    assert not g.reflection_required()


def test_interventions_on_different_tools_do_not_lock():
    g = make_guard()
    # Repeats of run_shell alone must not disable the edit tools.
    for i in range(2):
        args = json.dumps({"command": f"x{i}"})
        assert g.check("run_shell", args) is None
        g.record_result("run_shell", args, "Error: x failed")
    assert not g.tools_disabled()
    # note_intervention on a non-edit tool also does not lock.
    g.note_intervention(LoopAction("repeat", "m", tool_name="run_shell"))
    assert not g.tools_disabled()


# --- intervention plumbing ------------------------------------------------------


def test_inject_intervention_appends_user_message():
    messages: list = []
    action = LoopAction("repeat", "stop that")
    inject_intervention(messages, action)
    assert messages == [{"role": "user", "content": "stop that"}]


def test_loop_action_defaults():
    action = LoopAction("error", "msg")
    assert action.tool_name is None
    assert action.prune is False


# --- tools_parameter / notes ----------------------------------------------------


def test_tools_parameter_without_lock_returns_same_list():
    g = make_guard()
    tools_list = [
        {"function": {"name": "read_file"}},
        {"function": {"name": "write_file"}},
    ]
    assert guard.tools_parameter(tools_list, g) is tools_list
    assert guard.tools_parameter(tools_list) is tools_list


def test_tools_parameter_drops_edit_tools_when_locked():
    g = make_guard()
    g._locked_tools |= guard.EDIT_TOOLS
    tools_list = [
        {"function": {"name": "read_file"}},
        {"function": {"name": "write_file"}},
        {"function": {"name": "edit_file"}},
        {"function": {"name": "multi_edit"}},
        {"function": {"name": "run_shell"}},
    ]
    filtered = guard.tools_parameter(tools_list, g)
    assert [t["function"]["name"] for t in filtered] == ["read_file", "run_shell"]


def test_loop_tools_note_mentions_disabled_tools():
    note = guard.loop_tools_note()
    assert "edit_file" in note and "multi_edit" in note and "write_file" in note


# --- defaults --------------------------------------------------------------------


def test_default_constants_sane():
    assert guard.ACTION_WINDOW >= 2
    assert guard.READONLY_WINDOW >= 1
    assert guard.ERROR_REPEAT_LIMIT >= 2
    assert "write_file" in guard.EDIT_TOOLS


def test_tuning_knobs_from_the_environment(monkeypatch):
    """The aggressiveness knobs are tunable via environment variables."""
    monkeypatch.setenv("CODING_HARNESS_ACTION_WINDOW", "7")
    monkeypatch.setenv("CODING_HARNESS_ERROR_REPEAT_LIMIT", "5")
    monkeypatch.setenv("CODING_HARNESS_NEAR_REPEAT_RATIO", "0.99")
    monkeypatch.setenv("CODING_HARNESS_NEAR_REPEAT_MIN_LENGTH", "42")
    import importlib

    import coding_harness.guard as guard_module

    reloaded = importlib.reload(guard_module)
    try:
        assert reloaded.ACTION_WINDOW == 7
        assert reloaded.ERROR_REPEAT_LIMIT == 5
        assert reloaded.NEAR_REPEAT_RATIO == 0.99
        assert reloaded.NEAR_REPEAT_MIN_LENGTH == 42
    finally:
        monkeypatch.delenv("CODING_HARNESS_ACTION_WINDOW")
        monkeypatch.delenv("CODING_HARNESS_ERROR_REPEAT_LIMIT")
        monkeypatch.delenv("CODING_HARNESS_NEAR_REPEAT_RATIO")
        monkeypatch.delenv("CODING_HARNESS_NEAR_REPEAT_MIN_LENGTH")
        importlib.reload(reloaded)


def test_env_helpers_fall_back_on_bad_values(monkeypatch):
    monkeypatch.setenv("X_INT", "not-a-number")
    monkeypatch.setenv("X_FLOAT", "also-bad")
    assert guard._env_int("X_INT", 4) == 4
    assert guard._env_int("X_MISSING", 9) == 9
    assert guard._env_float("X_FLOAT", 0.5) == 0.5
    assert guard._env_float("X_MISSING", 0.25) == 0.25


def test_command_part_falls_back_to_raw_arguments():
    assert guard._command_part('{"command": "ls"}') == "ls"
    assert guard._command_part("{not json") == "{not json"
    assert guard._command_part('{"timeout": 5}') == '{"timeout": 5}'
    assert guard._command_part('"ls"') == '"ls"'
