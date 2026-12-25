"""Shared fake OpenAI-client builders for the test suites.

Both tests/test_agent.py (streaming chunks) and tests/test_compaction.py
(non-streaming completions) build the same ``SimpleNamespace``/``MagicMock``
shapes of the OpenAI client surface; the builders live here once so the two
suites stay consistent when the client usage changes.
"""

from types import SimpleNamespace
from unittest import mock

import pytest


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path, monkeypatch):
    """Run every test in its own temporary working directory.

    The suite is executed in parallel (pytest-xdist) and the harness reads
    process-global state from the working directory: ``os.getcwd()`` feeds
    the session-log path and the ``TASK.md`` check in ``main()``. With
    several workers sharing the repository directory, one test's ``main()``
    call could see another's ``.coding_harness_session.jsonl`` (resume
    prompt, session file deleted on a clean exit) or ``TASK.md``. An
    autouse chdir into a per-test ``tmp_path`` makes the working directory
    a per-test resource, like the tmp directories the tests already use.
    """
    monkeypatch.chdir(tmp_path)


# --- streaming chunks (test_agent) -------------------------------------------


def make_delta(content=None, reasoning=None, reasoning_only=False, tool_calls=None):
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    if reasoning is not None:
        if reasoning_only:
            delta.reasoning = reasoning
        else:
            delta.reasoning_content = reasoning
    return delta


def make_chunk(
    *,
    content=None,
    reasoning=None,
    reasoning_only=False,
    tool_calls=None,
    usage=None,
    with_choice=True,
):
    """Build a fake chat.completion.chunk."""
    delta = make_delta(content, reasoning, reasoning_only, tool_calls)
    choice = SimpleNamespace(delta=delta, finish_reason=None)
    return SimpleNamespace(
        usage=usage,
        choices=[choice] if with_choice else [],
    )


def make_usage(prompt_tokens):
    return SimpleNamespace(prompt_tokens=prompt_tokens)


def make_fragment(index, id=None, name=None, arguments=None):
    return SimpleNamespace(
        index=index, id=id, function=SimpleNamespace(name=name, arguments=arguments)
    )


def make_client(*streams):
    """Client whose chat.completions.create returns the given chunk streams."""
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = list(streams)
    return client


def tool_contents(messages):
    """All tool result messages of a conversation history, in order."""
    return [m for m in messages if isinstance(m, dict) and m.get("role") == "tool"]


# --- non-streaming completions (test_compaction) ------------------------------


def make_msg(role, content=None, tool_calls=None, tool_call_id=None):
    m = {"role": role, "content": content}
    if tool_calls is not None:
        m["tool_calls"] = tool_calls
    if tool_call_id is not None:
        m["tool_call_id"] = tool_call_id
    return m


def make_tool_call(cid="c1", name="read_file", arguments="{}"):
    return {
        "id": cid,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def fake_completion(content="checkpoint"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def fake_chunk(content="checkpoint"):
    """One streaming chat.completion.chunk carrying the given content."""
    delta = SimpleNamespace(content=content)
    choice = SimpleNamespace(delta=delta, finish_reason=None)
    return SimpleNamespace(usage=None, choices=[choice])


def fake_stream(content="checkpoint"):
    """An iterator of streaming chunks (one chunk per character would be
    too slow; the whole content in a single chunk is enough for the
    tests: the compaction call only assembles the delta contents)."""
    return iter([fake_chunk(content)])


def fake_client(content="checkpoint"):
    client = mock.MagicMock()
    # A fresh stream per call: the checkpoint call streams, and an
    # exhausted iterator would yield nothing on a second call (the
    # chunked summarization calls each need their own stream).
    client.chat.completions.create.side_effect = lambda **kw: fake_stream(content)
    return client
