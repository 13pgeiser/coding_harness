"""Tests for the token counting helpers in coding_harness.tokens."""

from unittest import mock

import coding_harness.tokens as tokens_module
from coding_harness.tokens import (
    cap_tokens,
    count_tokens,
    decode_tokens,
    get_encoder,
    reset_encoder_cache,
    truncate_text,
)


def test_count_tokens_and_roundtrip():
    text = "hello world, this is a token counting test."
    encoder = get_encoder()
    assert encoder is not None
    assert count_tokens(text) == len(encoder.encode(text))
    assert decode_tokens(encoder.encode(text)) == text


def test_get_encoder_caches():
    assert get_encoder() is get_encoder()


def test_decode_tokens_without_encoder(monkeypatch):
    monkeypatch.setattr(tokens_module, "_encoder", None)
    monkeypatch.setattr(
        tokens_module.tiktoken,
        "get_encoding",
        mock.Mock(side_effect=ValueError("offline")),
    )
    assert get_encoder() is None
    assert decode_tokens([1, 2, 3]) == ""


def test_count_tokens_fallback_heuristic(monkeypatch):
    monkeypatch.setattr(tokens_module, "_encoder", None)
    monkeypatch.setattr(
        tokens_module.tiktoken,
        "get_encoding",
        mock.Mock(side_effect=ValueError("offline")),
    )
    assert count_tokens("abcd") == 1
    assert count_tokens("") == 1  # max(1, 0 // 4)
    assert count_tokens("x" * 40) == 10


def test_reset_encoder_cache(monkeypatch):
    # Keep the test hermetic even without a real tiktoken cache.
    monkeypatch.setattr(tokens_module, "_encoder", "cached")
    reset_encoder_cache()
    assert tokens_module._encoder is None
    # Restore a working encoder for the other tests.
    reset_encoder_cache()


def test_cap_tokens_keeps_tail_with_marker():
    text = " ".join(f"w{i}" for i in range(200))
    capped = cap_tokens(text, 10)
    assert capped.startswith("[... output truncated to 10 tokens ...]\n")
    assert count_tokens(capped.split("\n", 1)[1]) <= 10


def test_cap_tokens_noop_when_short():
    assert cap_tokens("short", 100) == "short"
    assert cap_tokens("short", 0) == "short"  # no limit


def test_cap_tokens_custom_marker():
    capped = cap_tokens(" ".join(f"w{i}" for i in range(200)), 10, marker="CUT")
    assert capped.startswith("CUT\n")


def test_cap_tokens_char_fallback(monkeypatch):
    monkeypatch.setattr(tokens_module, "_encoder", None)
    monkeypatch.setattr(
        tokens_module.tiktoken,
        "get_encoding",
        mock.Mock(side_effect=ValueError("offline")),
    )
    text = "x" * 400
    capped = cap_tokens(text, 10)
    assert capped.startswith("[... output truncated to 10 tokens ...]\n")
    assert len(capped.split("\n", 1)[1]) <= 40
    # A budget smaller than the text keeps only the tail.
    capped = cap_tokens("x" * 400, 0)
    assert capped == "x" * 400


def test_truncate_text_token_branch_uses_marker_template():
    """The token branch formats the marker with the dropped token count."""
    text = " ".join(f"w{i}" for i in range(200))
    result = truncate_text(text, 20, 5, 5, marker="[{dropped} {unit} gone]")
    assert "[390 tokens gone]" in result


def test_truncate_text_char_branch_uses_marker_template(monkeypatch):
    """The char fallback formats the marker with the dropped character count."""
    monkeypatch.setattr(
        "coding_harness.tokens.get_encoder",
        lambda: None,
    )
    text = "x" * 4000
    result = truncate_text(text, 100, 10, 10, marker="[{dropped} {unit} gone]")
    assert "gone]" in result


def test_truncate_text_char_branch_text_fits(monkeypatch):
    """Char fallback: text within the char budget is returned untouched."""
    monkeypatch.setattr("coding_harness.tokens.get_encoder", lambda: None)
    monkeypatch.setattr("coding_harness.tokens.count_tokens", lambda text: 999999)
    assert truncate_text("x" * 100, 10, 40, 40) == "x" * 100


def test_truncate_text_token_branch_ids_fit(monkeypatch):
    """Token branch: text whose ids fit the budget is returned untouched."""
    monkeypatch.setattr("coding_harness.tokens.count_tokens", lambda text: 999999)
    encoder = mock.Mock()
    encoder.encode.return_value = list(range(5))
    monkeypatch.setattr("coding_harness.tokens.get_encoder", lambda: encoder)
    assert truncate_text("hello", 10, 40, 40) == "hello"


def test_truncate_text_zero_max_is_noop():
    assert truncate_text("a" * 100, 0, 10, 10) == "a" * 100
