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


def make_guard(**kwargs):
    return LoopGuard(**kwargs)


def test_check_passes_for_fresh_call():
    g = make_guard()
    assert g.check("read_file", json.dumps({"path": "f.txt"})) is None


def test_check_blocks_identical_repeat():
    g = make_guard()
    args = json.dumps({"command": "make check"})
    assert g.check("run_shell", args) is None
    g.record_result("run_shell", args, "all good")
    action = g.check("run_shell", args)
    assert isinstance(action, LoopAction)
    assert action.kind == "repeat"
    assert action.tool_name == "run_shell"
    assert action.prune is True
    assert "different approach" in action.message


def test_repeat_detection_is_canonical():
    """Same arguments with different JSON formatting are the same action."""
    g = make_guard()
    g.record_result("run_shell", '{"command": "ls"}', "ok")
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
    assert g.check("run_shell", args_b).kind == "repeat"


def test_repeat_detection_window_one_blocks_immediately():
    g = make_guard(window=1)
    args = "{}"
    g.record_result("read_file", args, "ok")
    assert g.check("read_file", args).kind == "repeat"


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
    constant tweaked must be blocked even though the arguments differ."""
    g = make_guard()
    args_a = near_repeat_args("0x2E")
    args_b = near_repeat_args("0x2F")
    assert len(args_a) >= guard.NEAR_REPEAT_MIN_LENGTH
    assert g.check("run_shell", args_a) is None
    g.record_result("run_shell", args_a, "ok")
    action = g.check("run_shell", args_b)
    assert action is not None
    assert action.kind == "repeat"
    assert action.tool_name == "run_shell"
    assert action.prune is True
    assert "different approach" in action.message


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
    assert g.check("run_shell", args).kind == "repeat"


def test_near_repeat_cleared_by_reset():
    g = make_guard()
    args_a = near_repeat_args("0x2E")
    g.record_result("run_shell", args_a, "ok")
    g.reset()
    assert g.check("run_shell", near_repeat_args("0x2F")) is None
    assert not g._shell_args


# --- LoopGuard: state oscillation detection -----------------------------------


def osc_guard():
    return LoopGuard(file_hash=lambda path: f"hash-{path}")


def test_oscillation_detected_on_three_states():
    g = osc_guard()
    state_a = {"f.txt": "h1"}
    state_b = {"f.txt": "h2"}
    # Step 1: edit with the file in state h1.
    assert g.check("edit_file", json.dumps({"n": 1}), state_a) is None
    g.record_result("edit_file", json.dumps({"n": 1}), "ok", state_a)
    # Step 2: edit with the file in state h2 (still no cycle: one state seen).
    assert g.check("edit_file", json.dumps({"n": 2}), state_b) is None
    g.record_result("edit_file", json.dumps({"n": 2}), "ok", state_b)
    # Step 3: the file is back in state h1: it flipped h1 <-> h2.
    action = g.check("edit_file", json.dumps({"n": 3}), state_a)
    assert action is not None
    assert action.kind == "oscillation"
    assert "f.txt" in action.message
    assert action.prune is True


def test_oscillation_stops_after_flagging():
    g = osc_guard()
    a = {"f.txt": "h1"}
    b = {"f.txt": "h2"}
    calls = iter(json.dumps({"n": i}) for i in range(10))
    for _ in range(2):
        g.check("edit_file", next(calls), a)
        g.record_result("edit_file", "", "ok", a)
        assert g.check("edit_file", next(calls), b) is None
        g.record_result("edit_file", "", "ok", b)
    # One cycle flagged, memory cleared: the next flip is not flagged again.
    assert g.check("edit_file", next(calls), a).kind == "oscillation"
    g.record_result("edit_file", "", "ok", a)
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


def test_error_loop_flagged_after_three_identical_errors():
    g = make_guard(error_repeat_limit=3)
    err = "Error executing run_shell: boom\nStep duration: 0.2s"
    args = json.dumps({"command": "make check"})
    assert g.check("run_shell", args) is None
    g.record_result("run_shell", args, err)
    assert g.check("run_shell", json.dumps({"command": "make check 2"})) is None
    g.record_result("run_shell", json.dumps({"command": "make check 2"}), err)
    assert g.check("run_shell", json.dumps({"command": "make check 3"})) is None
    g.record_result("run_shell", json.dumps({"command": "make check 3"}), err)
    action = g.check("run_shell", json.dumps({"command": "make check 4"}))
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
    """The same compiler error with different durations counts as a loop."""
    g = make_guard(error_repeat_limit=3)
    err1 = "Error executing run_shell: x.c:1: error: foo\nExit code: 1\nStep duration: 0.3s"
    err2 = "Error executing run_shell: x.c:1: error: foo\nExit code: 1\nStep duration: 9.9s"
    for i in range(4):
        args = json.dumps({"command": f"make check {i}"})
        err = err1 if i < 3 else err2
        g.record_result("run_shell", args, err)
    assert g.check("run_shell", json.dumps({"command": "next"})).kind == "error"


def test_record_result_ignores_empty_name():
    g = make_guard()
    g.record_result("", "{}", "ok")  # no crash, nothing recorded
    assert g.check("", "{}") is None


# --- LoopGuard: forced reflection (tool disabling) ----------------------------


def test_edit_tools_disabled_after_repeated_edit_loops():
    g = make_guard()
    args = json.dumps({"path": "f.txt", "old_str": "a", "new_str": "b"})
    # The first identical edit runs; the next two are blocked as repeats and
    # each counts as an intervention (as the agent loop does).
    assert g.check("edit_file", args) is None
    g.record_result("edit_file", args, "Error executing edit_file: nope")
    for _ in range(3):
        action = g.check("edit_file", args)
        assert action is not None and action.kind == "repeat"
        g.note_intervention(action)
    # The last repeat was blocked, so nothing is recorded any more: only the
    # repeat detector ran and the interventions came from the agent loop.
    g.record_result("edit_file", args, "Error executing edit_file: nope")
    # After three edit interventions the editing tools are locked.
    assert g.tools_disabled()
    assert g.reflection_required()
    action = g.check("edit_file", json.dumps({"path": "other", "old_str": "z"}))
    assert action is not None and action.kind == "reflection"
    # Read-only tools stay available (and are never in the lock).
    assert g.check("read_file", json.dumps({"path": "g.txt"})) is None
    assert g.check("run_shell", json.dumps({"command": "ls"})) is None
    assert not guard.EDIT_TOOLS.isdisjoint(g.tools_set())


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
    assert guard.ERROR_REPEAT_LIMIT >= 2
    assert "write_file" in guard.EDIT_TOOLS
