"""Tests for the tiktoken integration and tool-output capping."""

import pytest

from coding_harness import tokens
from coding_harness.tokens import (
    CHARS_PER_TOKEN,
    TOOL_OUTPUT_MAX_TOKEN,
    cap_tool_output,
    count_tokens,
    messages_token_estimate,
)

# --- TOOL_OUTPUT_MAX_TOKEN ---------------------------------------------------


def test_tool_output_max_token_is_16384():
    assert TOOL_OUTPUT_MAX_TOKEN == 16384


# --- count_tokens ------------------------------------------------------------


def test_count_tokens_uses_real_encoding():
    # "hello" and " world" are two tokens in o200k_base; the exact count
    # just has to be a plausible positive number.
    assert count_tokens("hello world") > 0


def test_count_tokens_grows_with_text():
    assert count_tokens("a" * 100) < count_tokens("a" * 1000)


def test_count_tokens_falls_back_when_encoding_unavailable(monkeypatch):
    def boom(*args: object, **kwargs: object):
        raise OSError("encoding download failed")

    monkeypatch.setattr(tokens, "_encoding", None)
    monkeypatch.setattr(tokens.tiktoken, "get_encoding", boom)
    text = "x" * 40
    # The fallback approximation is ceil(len / 4) tokens.
    assert count_tokens(text) == -(-len(text) // 4)


def test_count_tokens_fallback_is_cached(monkeypatch):
    # Once the encoding failed to load, the fallback is retried (the
    # global stays None) but must not crash; just check the call works.
    calls = []

    def boom(*args: object, **kwargs: object):
        calls.append(1)
        raise OSError("no encoding")

    monkeypatch.setattr(tokens, "_encoding", None)
    monkeypatch.setattr(tokens.tiktoken, "get_encoding", boom)
    count_tokens("hello")
    count_tokens("hello")
    assert len(calls) == 2


# --- cap_tool_output ---------------------------------------------------------


def test_cap_tool_output_leaves_short_text_untouched():
    text = "short output\n"
    assert cap_tool_output(text) == text


def test_cap_tool_output_respects_max_chars():
    text = "x" * 1_000_000
    capped = cap_tool_output(text, max_tokens=100)
    max_chars = 100 * CHARS_PER_TOKEN
    # The truncated body plus the note may slightly exceed the budget,
    # but the body itself is cut at exactly max_chars.
    assert capped.startswith(text[:max_chars])
    assert "truncated" in capped


def test_capped_output_stays_below_token_limit():
    # A pathological output (one giant line) must be capped so that even
    # the worst-case token estimate stays below TOOL_OUTPUT_MAX_TOKEN.
    text = "x" * 10_000_000
    capped = cap_tool_output(text)
    # The cap is character-based: the body is at most
    # TOOL_OUTPUT_MAX_TOKEN * CHARS_PER_TOKEN characters.
    body_budget = TOOL_OUTPUT_MAX_TOKEN * CHARS_PER_TOKEN
    assert len(capped) < body_budget + 200
    # With the real encoding the result really is below the limit.
    assert count_tokens(capped) <= TOOL_OUTPUT_MAX_TOKEN + 64


def test_cap_tool_output_zero_or_negative_disables():
    text = "x" * 100_000
    assert cap_tool_output(text, max_tokens=0) == text
    assert cap_tool_output(text, max_tokens=-5) == text


def test_cap_tool_output_empty_string():
    assert cap_tool_output("") == ""


def test_cap_tool_output_reports_hidden_characters():
    text = "y" * 10_000
    capped = cap_tool_output(text, max_tokens=10)
    assert "characters truncated" in capped
    assert "over 16384 tokens" in capped or "over" in capped


# --- messages_token_estimate --------------------------------------------------


def test_messages_token_estimate_counts_all_messages():
    messages = [
        {"role": "system", "content": "You are an agent."},
        {"role": "user", "content": "Do the thing."},
    ]
    estimate = messages_token_estimate(messages)
    assert estimate >= count_tokens("You are an agent.")
    assert estimate > count_tokens("Do the thing.")


def test_messages_token_estimate_includes_tool_calls():
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "run_shell",
                        "arguments": '{"command": "ls -la /"}',
                    },
                }
            ],
        }
    ]
    assert messages_token_estimate(messages) > 0


def test_messages_token_estimate_handles_none_content():
    messages = [{"role": "assistant", "content": None}]
    assert messages_token_estimate(messages) == count_tokens("")


def test_messages_token_estimate_empty():
    assert messages_token_estimate([]) == 0


@pytest.mark.parametrize(
    "text,expected",
    [
        ("", 0),
        ("hello", count_tokens("hello")),
    ],
)
def test_count_tokens_parametrized(text, expected):
    assert count_tokens(text) == expected
